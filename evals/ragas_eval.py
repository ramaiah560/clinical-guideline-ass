"""RAGAS evaluation for the Self-RAG clinical guideline pipeline.

Collects question, answer, contexts, and ground_truth for every golden case,
then runs ragas.evaluate with faithfulness, answer_relevancy, context_precision,
and context_recall using an OpenAI-compatible Groq/Gemini judge from agentkit's
provider settings and local BAAI/bge-small-en-v1.5 embeddings.

    python evals/ragas_eval.py
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from agentkit.config import env
from agentkit.evals import load_jsonl
from agentkit.llm import PROVIDERS, Provider
from clinical_agent.graph import GRAPH

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def _default_golden() -> Path:
    root = Path(__file__).parent
    ingest_dir = env("INGEST_DIR")
    if ingest_dir and Path(ingest_dir).exists():
        return root / "golden.jsonl"
    demo = root / "golden_demo.jsonl"
    return demo if demo.exists() else root / "golden.jsonl"


def collect_records(cases: list[dict]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for case in cases:
        out = GRAPH.invoke({"question": case["question"]})
        contexts = [c["text"] for c in out.get("context", []) if c.get("text")]
        ground_truth = case.get("ground_truth") or "; ".join(case.get("must_contain", []))
        records.append({
            "id": case.get("id", ""),
            "question": case["question"],
            "answer": out.get("answer", ""),
            "contexts": contexts,
            "ground_truth": ground_truth,
        })
    return records


def select_judge_provider() -> Provider | None:
    configured = [p.strip() for p in env("LLM_PROVIDERS", "groq,gemini,openrouter,ollama").split(",") if p.strip()]
    ordered = [p for p in configured if p in {"groq", "gemini"}]
    for fallback_name in ("groq", "gemini"):
        if fallback_name not in ordered:
            ordered.append(fallback_name)
    for name in ordered:
        prov = PROVIDERS.get(name)
        if prov and prov.key_env and env(prov.key_env):
            return prov
    return None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def run_ragas(golden_path: Path, out_path: Path, embedding_model: str = DEFAULT_EMBEDDING_MODEL) -> int:
    cases = load_jsonl(golden_path)
    records = collect_records(cases)

    try:
        import ragas  # type: ignore
        from ragas import evaluate  # type: ignore
        from ragas.embeddings import LangchainEmbeddingsWrapper  # type: ignore
        from ragas.llms import LangchainLLMWrapper  # type: ignore
        from ragas.metrics import (  # type: ignore
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:
        msg = f"Skipping RAGAS evaluation: ragas is not installed ({exc}). Install with: pip install ragas datasets sentence-transformers"
        print(msg)
        _write_json(out_path, {
            "status": "skipped",
            "reason": msg,
            "golden": golden_path.as_posix(),
            "n": len(records),
            "records": records,
        })
        return 0

    judge = select_judge_provider()
    if judge is None:
        msg = "Skipping RAGAS evaluation: no Groq or Gemini API key found (set GROQ_API_KEY or GEMINI_API_KEY)."
        print(msg)
        _write_json(out_path, {
            "status": "skipped",
            "reason": msg,
            "golden": golden_path.as_posix(),
            "n": len(records),
            "records": records,
        })
        return 0

    try:
        from datasets import Dataset  # type: ignore
        from langchain_core.embeddings import Embeddings
        from langchain_openai import ChatOpenAI
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError as exc:
        msg = f"Skipping RAGAS evaluation: missing dependency ({exc})."
        print(msg)
        _write_json(out_path, {
            "status": "skipped",
            "reason": msg,
            "golden": golden_path.as_posix(),
            "n": len(records),
        })
        return 0

    class _LocalEmbeddings(Embeddings):
        def __init__(self, model_name: str):
            self._model = SentenceTransformer(model_name)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return self._model.encode(texts, normalize_embeddings=True).tolist()

        def embed_query(self, text: str) -> list[float]:
            return self._model.encode([text], normalize_embeddings=True)[0].tolist()

    judge_model = env(judge.model_env, judge.default_model)
    llm = ChatOpenAI(
        model=judge_model,
        base_url=judge.base_url,
        api_key=env(judge.key_env),
        temperature=0.0,
    )
    evaluator_llm = LangchainLLMWrapper(llm)
    evaluator_embeddings = LangchainEmbeddingsWrapper(_LocalEmbeddings(embedding_model))

    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    if hasattr(ragas, "EvaluationDataset"):
        dataset = Dataset.from_dict({
            "user_input": [r["question"] for r in records],
            "response": [r["answer"] for r in records],
            "retrieved_contexts": [r["contexts"] or [""] for r in records],
            "reference": [r["ground_truth"] for r in records],
        })
    else:
        dataset = Dataset.from_dict({
            "question": [r["question"] for r in records],
            "answer": [r["answer"] for r in records],
            "contexts": [r["contexts"] or [""] for r in records],
            "ground_truth": [r["ground_truth"] for r in records],
        })

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )

    df = result.to_pandas()
    metric_cols = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    summary = {col: round(float(df[col].mean()), 4) for col in metric_cols if col in df.columns}
    payload = {
        "status": "ok",
        "golden": golden_path.as_posix(),
        "n": len(records),
        "judge_provider": judge.name,
        "judge_model": judge_model,
        "embedding_model": embedding_model,
        "scores": summary,
        "per_case": df.to_dict(orient="records"),
    }
    _write_json(out_path, payload)
    print(json.dumps({"status": "ok", "scores": summary}, indent=2))
    print(f"Saved RAGAS results to {out_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run RAGAS metrics on the golden evaluation set.")
    parser.add_argument("--golden", default=None, help="Path to golden JSONL file")
    parser.add_argument("--out", default="evals/ragas_results.json", help="Output JSON path")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args(argv)

    golden_path = Path(args.golden) if args.golden else _default_golden()
    return run_ragas(golden_path, Path(args.out), embedding_model=args.embedding_model)


if __name__ == "__main__":
    raise SystemExit(main())
