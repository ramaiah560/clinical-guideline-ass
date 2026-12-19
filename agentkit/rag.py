"""Hybrid retrieval: BM25 + optional dense embeddings, fused with Reciprocal Rank Fusion.

Dense embeddings use sentence-transformers when EMBEDDING_MODEL is set
(e.g. BAAI/bge-small-en-v1.5). Without it, BM25 alone is used, so retrieval
works offline with zero downloads.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from rank_bm25 import BM25Okapi

from .config import env

_token = re.compile(r"[a-z0-9]+")
STOP = set("the a an of to in and or for on with is are be by as at from that this it its was were".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _token.findall(text.lower()) if t not in STOP]


@dataclass
class Document:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Hit:
    doc: Document
    score: float


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    """Paragraph-aware chunking: pack paragraphs up to `size` characters."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if len(buf) + len(p) + 2 <= size:
            buf = f"{buf}\n\n{p}" if buf else p
        else:
            if buf:
                chunks.append(buf)
            while len(p) > size:
                chunks.append(p[:size])
                p = p[size - overlap :]
            buf = p
    if buf:
        chunks.append(buf)
    return chunks


class _Embedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]):
        return self.model.encode(texts, normalize_embeddings=True)


class HybridRetriever:
    def __init__(self, docs: list[Document], use_dense: bool | None = None):
        self.docs = docs
        self._bm25 = BM25Okapi([tokenize(d.text) or ["_"] for d in docs]) if docs else None
        self._tokens = [set(tokenize(d.text)) for d in docs]
        self._emb = None
        self._vectors = None
        model = env("EMBEDDING_MODEL")
        if (use_dense if use_dense is not None else bool(model)) and model and docs:
            try:
                self._emb = _Embedder(model)
                self._vectors = self._emb.encode([d.text for d in docs])
            except Exception:
                self._emb = None

    def search(self, query: str, k: int = 5, where: Callable[[Document], bool] | None = None) -> list[Hit]:
        if not self.docs:
            return []
        idx = [i for i, d in enumerate(self.docs) if where is None or where(d)]
        if not idx:
            return []
        bm = self._bm25.get_scores(tokenize(query))
        rankings = [sorted(idx, key=lambda i: bm[i], reverse=True)]
        if self._emb is None:
            # second lexical signal: query-term coverage (robust when BM25 IDF degenerates on tiny corpora)
            qt = set(tokenize(query))
            rankings.append(sorted(idx, key=lambda i: len(qt & self._tokens[i]), reverse=True))
        else:
            q = self._emb.encode([query])[0]
            dense = self._vectors @ q
            rankings.append(sorted(idx, key=lambda i: dense[i], reverse=True))
        # Reciprocal Rank Fusion
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)
        top = sorted(fused, key=fused.get, reverse=True)
        # drop docs with zero lexical overlap when there is no dense signal
        # (not `bm > 0`: BM25 IDF can be <= 0 for terms common to a small corpus)
        if self._emb is None:
            q = set(tokenize(query))
            top = [i for i in top if q & self._tokens[i]]
        return [Hit(self.docs[i], round(fused[i], 5)) for i in top[:k]]


def relevance(query: str, text: str) -> float:
    """Cheap relevance grade in [0,1]: share of query terms present in the text."""
    q = set(tokenize(query))
    if not q:
        return 0.0
    return len(q & set(tokenize(text))) / len(q)


def groundedness(answer: str, contexts: list[str]) -> float:
    """Share of answer sentences whose content words mostly appear in the context."""
    ctx = set(tokenize(" ".join(contexts)))
    sents = [s for s in re.split(r"(?<=[.!?])\s+", answer) if len(tokenize(s)) >= 3]
    if not sents:
        return 1.0
    ok = sum(1 for s in sents if len(set(tokenize(s)) & ctx) / len(set(tokenize(s))) >= 0.6)
    return round(ok / len(sents), 3)
