"""Self-RAG graph.

    redact -> scope_check -> decide_retrieval -> retrieve -> grade -> compress -> generate -> critique
                                                   ^                                             |
                                                   +---------- rewrite_query <-- not supported --+

* decide_retrieval: small-talk needs no retrieval; clinical questions do.
* grade: drops passages with low relevance.
* compress: keeps highest-overlap sentences, neighbours, and top-hit lead within ~1,200 chars.
* critique: groundedness + relevance; if weak, rewrite the query (abbreviation expansion
  offline, LLM rewrite online) and retrieve again, at most 2 times.
"""
from __future__ import annotations

import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agentkit.config import env
from agentkit.llm import get_llm
from agentkit.observability import traced
from agentkit.rag import HybridRetriever, groundedness, relevance, tokenize

from .ingest import load_guidelines
from .safety import REFUSAL, SAFETY_NOTICE, out_of_scope, redact_phi

MAX_ATTEMPTS = 2
MIN_RELEVANCE = 0.25
MIN_GROUNDED = 0.7
MAX_CONTEXT_CHARS = 1200
ABBREVIATIONS = {
    "htn": "hypertension blood pressure", "bp": "blood pressure", "t2dm": "type 2 diabetes",
    "dm": "diabetes", "sugar": "glucose hba1c diabetes", "a1c": "hba1c", "abpm": "ambulatory blood pressure monitoring",
    "hbpm": "home blood pressure monitoring", "handwash": "hand hygiene washing", "ecg": "12-lead ecg",
    "sglt2i": "sglt2 inhibitor", "acei": "ace inhibitor", "arb": "angiotensin receptor blocker",
    "ccb": "calcium channel blocker", "acr": "albumin creatinine ratio",
}
_retriever = None
_retriever_key = None


def reset_retriever() -> None:
    global _retriever, _retriever_key
    _retriever = None
    _retriever_key = None


def retriever() -> HybridRetriever:
    global _retriever, _retriever_key
    key = (env("INGEST_DIR", ""), env("EMBEDDING_MODEL", ""))
    if _retriever is None or _retriever_key != key:
        _retriever = HybridRetriever(load_guidelines())
        _retriever_key = key
    return _retriever


class QAState(TypedDict, total=False):
    question: str
    redacted_question: str
    phi_found: dict
    query: str
    needs_retrieval: bool
    out_of_scope: bool
    passages: list[dict]
    context: list[dict]
    answer: str
    citations: list[str]
    scores: dict
    attempts: int
    rewrites: list[str]


@traced("redact")
def redact(state: QAState) -> dict:
    text, found = redact_phi(state["question"])
    return {"redacted_question": text, "phi_found": found, "query": text, "attempts": 0, "rewrites": []}


@traced("scope_check")
def scope_check(state: QAState) -> dict:
    return {"out_of_scope": out_of_scope(state["redacted_question"])}


@traced("decide_retrieval")
def decide_retrieval(state: QAState) -> dict:
    small_talk = re.fullmatch(r"\s*(hi|hello|thanks|thank you|ok)[!. ]*", state["redacted_question"], re.IGNORECASE)
    return {"needs_retrieval": not small_talk}


@traced("retrieve")
def retrieve(state: QAState) -> dict:
    hits = retriever().search(state["query"], k=5)
    return {"passages": [{"id": h.doc.id, "text": h.doc.text, **h.doc.metadata} for h in hits],
            "attempts": state.get("attempts", 0) + 1}


@traced("grade")
def grade(state: QAState) -> dict:
    kept = [p for p in state["passages"] if relevance(state["query"], p["text"]) >= MIN_RELEVANCE]
    return {"passages": kept}


def _truncate_at_word(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].strip()
    return cut if cut else text[:limit]


@traced("compress")
def compress(state: QAState) -> dict:
    q = set(tokenize(state["query"]))
    context: list[dict] = []
    total_chars = 0

    for p_idx, p in enumerate(state.get("passages", [])[:3]):
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p["text"].strip()) if s.strip()]
        if not sents:
            continue

        scores = [len(q & set(tokenize(s))) for s in sents]
        best_idx = max(range(len(sents)), key=lambda i: scores[i])

        # Priority order: top-hit first sentence (never drop), best sentence, neighbours, then 2+ overlaps
        candidates: list[int] = []
        if p_idx == 0:
            candidates.append(0)
        for idx in (best_idx, best_idx + 1, best_idx - 1):
            if 0 <= idx < len(sents) and idx not in candidates:
                candidates.append(idx)
        for idx in sorted((i for i, sc in enumerate(scores) if sc >= 2), key=lambda i: (-scores[i], i)):
            if idx not in candidates:
                candidates.append(idx)

        chosen: list[int] = []
        for idx in candidates:
            trial = sorted([*chosen, idx])
            trial_text = " ".join(sents[i] for i in trial)
            if p_idx == 0 and not chosen:
                if len(trial_text) > MAX_CONTEXT_CHARS:
                    trial_text = _truncate_at_word(trial_text, MAX_CONTEXT_CHARS)
                    chosen = [idx]
                    break
                chosen = trial
            elif total_chars + len(trial_text) <= MAX_CONTEXT_CHARS:
                chosen = trial

        if not chosen:
            continue

        text = " ".join(sents[i] for i in chosen)
        if p_idx == 0 and len(text) > MAX_CONTEXT_CHARS:
            text = _truncate_at_word(text, MAX_CONTEXT_CHARS)

        total_chars += len(text)
        context.append({"id": p["id"], "guideline": p.get("guideline", ""), "text": text})
        if total_chars >= MAX_CONTEXT_CHARS:
            break

    return {"context": context}


def _extractive(context: list[dict]) -> str:
    return " ".join(f"{c['text']} [{c['id']}]" for c in context)


@traced("generate")
def generate(state: QAState) -> dict:
    ctx = state.get("context", [])
    if not ctx:
        return {"answer": "The guidelines in this assistant do not cover that question.", "citations": []}
    prompt = "\n\n".join(f"[{c['id']}] {c['text']}" for c in ctx)
    answer = get_llm().chat(
        [("system", ("Answer the clinician's question using only the guideline passages. Cite passage ids in square "
                     "brackets after each sentence. If the passages do not answer it, say so. No dosing for individual patients.")),
         ("user", f"Question: {state['redacted_question']}\n\nPassages:\n{prompt}")],
        fallback=lambda: _extractive(ctx),
    )
    cites = sorted(set(re.findall(r"\[([A-Za-z0-9_.-]+-\d+(?:\.\d+)*)\]", answer))) or [c["id"] for c in ctx]
    return {"answer": answer, "citations": cites}


@traced("critique")
def critique(state: QAState) -> dict:
    ctx_text = [c["text"] for c in state.get("context", [])]
    plain = re.sub(r"\[[A-Za-z0-9_.-]+\]", "", state.get("answer", ""))
    scores = {
        "groundedness": groundedness(plain, ctx_text) if ctx_text else 0.0,
        "relevance": relevance(state["query"], " ".join(ctx_text)) if ctx_text else 0.0,
    }
    return {"scores": scores}


@traced("rewrite_query")
def rewrite_query(state: QAState) -> dict:
    words = state["query"].split()
    expanded = " ".join(ABBREVIATIONS.get(w.lower().strip("?,."), w) for w in words)
    new_q = get_llm().chat(
        [("system", "Rewrite this clinical question as a search query for guideline text. Expand abbreviations. Return only the query."),
         ("user", state["query"])],
        fallback=lambda: expanded,
    )
    return {"query": new_q, "rewrites": state.get("rewrites", []) + [new_q]}


@traced("finalize")
def finalize(state: QAState) -> dict:
    if state.get("out_of_scope"):
        ctx = state.get("context", [])
        refs = f" Relevant sections: {', '.join(c['id'] for c in ctx)}." if ctx else ""
        return {"answer": f"{REFUSAL}{refs}\n\n{SAFETY_NOTICE}"}
    if not state.get("needs_retrieval", True):
        return {"answer": "Hello. Ask me a question about the loaded clinical guidelines.", "citations": []}
    return {"answer": f"{state['answer']}\n\n{SAFETY_NOTICE}"}


def route_after_decide(state: QAState) -> str:
    return "retrieve" if state["needs_retrieval"] else "finalize"


def route_after_grade(state: QAState) -> str:
    if state["passages"] or state["attempts"] >= MAX_ATTEMPTS:
        return "compress"
    return "rewrite_query"


def route_after_compress(state: QAState) -> str:
    return "finalize" if state.get("out_of_scope") else "generate"


def route_after_critique(state: QAState) -> str:
    s = state["scores"]
    supported = s["groundedness"] >= MIN_GROUNDED and s["relevance"] >= MIN_RELEVANCE
    return "finalize" if supported or state["attempts"] >= MAX_ATTEMPTS else "rewrite_query"


def build_graph():
    g = StateGraph(QAState)
    for name, fn in [("redact", redact), ("scope_check", scope_check), ("decide_retrieval", decide_retrieval),
                     ("retrieve", retrieve), ("grade", grade), ("compress", compress), ("generate", generate),
                     ("critique", critique), ("rewrite_query", rewrite_query), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "redact")
    g.add_edge("redact", "scope_check")
    g.add_edge("scope_check", "decide_retrieval")
    g.add_conditional_edges("decide_retrieval", route_after_decide, ["retrieve", "finalize"])
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route_after_grade, ["compress", "rewrite_query"])
    g.add_edge("rewrite_query", "retrieve")
    g.add_conditional_edges("compress", route_after_compress, ["generate", "finalize"])
    g.add_edge("generate", "critique")
    g.add_conditional_edges("critique", route_after_critique, ["finalize", "rewrite_query"])
    g.add_edge("finalize", END)
    return g.compile()


GRAPH = build_graph()


def ask(question: str) -> dict:
    out = GRAPH.invoke({"question": question})
    return {k: out.get(k) for k in ("answer", "citations", "scores", "rewrites", "phi_found", "out_of_scope")}
