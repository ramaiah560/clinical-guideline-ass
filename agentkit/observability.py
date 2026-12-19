"""Lightweight tracing: spans per node / tool / LLM call, with cost and latency.

Spans are kept in memory per run (good for tests, the API and dashboards).
If `opentelemetry-sdk` is installed and OTEL_EXPORTER_OTLP_ENDPOINT is set,
the same spans are also exported to Jaeger / Tempo / any OTLP collector.
"""
from __future__ import annotations

import contextvars
import functools
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from .config import env

_current_run: contextvars.ContextVar["RunTrace | None"] = contextvars.ContextVar("run", default=None)

# USD per 1M tokens (input, output). Free tiers and local models cost 0.
PRICES = {
    "offline": (0.0, 0.0),
    "ollama": (0.0, 0.0),
    "groq": (0.0, 0.0),
    "gemini": (0.0, 0.0),
    "openrouter": (0.0, 0.0),
    "openai": (0.15, 0.60),
    "bedrock": (3.0, 15.0),
}


@dataclass
class Span:
    name: str
    kind: str
    start: float
    end: float | None = None
    attrs: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def ms(self) -> float:
        return round(((self.end or time.perf_counter()) - self.start) * 1000, 2)


@dataclass
class RunTrace:
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    spans: list[Span] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        llm = [s for s in self.spans if s.kind == "llm"]
        tokens_in = sum(s.attrs.get("tokens_in", 0) for s in llm)
        tokens_out = sum(s.attrs.get("tokens_out", 0) for s in llm)
        cost = 0.0
        for s in llm:
            pin, pout = PRICES.get(s.attrs.get("provider", "offline"), (0.0, 0.0))
            cost += s.attrs.get("tokens_in", 0) / 1e6 * pin + s.attrs.get("tokens_out", 0) / 1e6 * pout
        return {
            "run_id": self.run_id,
            "spans": len(self.spans),
            "llm_calls": len(llm),
            "tool_calls": sum(1 for s in self.spans if s.kind == "tool"),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": round(cost, 6),
            "total_ms": round(sum(s.ms for s in self.spans if s.kind == "node"), 2),
            "errors": [s.name for s in self.spans if s.error],
        }


def _otel_tracer():
    if not env("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return None
    try:  # optional dependency
        from opentelemetry import trace

        return trace.get_tracer("agentkit")
    except ImportError:
        return None


@contextmanager
def start_run(run_id: str | None = None) -> Iterator[RunTrace]:
    run = RunTrace(run_id=run_id or uuid.uuid4().hex[:12])
    token = _current_run.set(run)
    try:
        yield run
    finally:
        _current_run.reset(token)


def current_run() -> RunTrace | None:
    return _current_run.get()


@contextmanager
def span(name: str, kind: str = "node", **attrs: Any) -> Iterator[Span]:
    s = Span(name=name, kind=kind, start=time.perf_counter(), attrs=dict(attrs))
    otel = _otel_tracer()
    otel_cm = otel.start_as_current_span(name) if otel else None
    otel_span = otel_cm.__enter__() if otel_cm else None
    try:
        yield s
    except Exception as exc:  # record and re-raise
        s.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        s.end = time.perf_counter()
        run = _current_run.get()
        if run is not None:
            run.spans.append(s)
        if otel_span is not None:
            for k, v in s.attrs.items():
                if isinstance(v, (str, int, float, bool)):
                    otel_span.set_attribute(k, v)
            otel_cm.__exit__(None, None, None)


def traced(name: str | None = None, kind: str = "node") -> Callable:
    """Decorator: wrap a LangGraph node or tool function in a span."""

    def deco(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with span(name or fn.__name__, kind=kind):
                return fn(*args, **kwargs)

        return wrapper

    return deco
