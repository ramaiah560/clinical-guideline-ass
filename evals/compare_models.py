"""Compare base vs fine-tuned models on the golden set through the Self-RAG graph.

Usage:
    python evals/compare_models.py
    BASE_URL=http://localhost:11434/v1 BASE_MODEL=qwen2.5:7b-instruct \
    TUNED_URL=http://localhost:8010/v1 TUNED_MODEL=medquad \
        python evals/compare_models.py
"""
from __future__ import annotations

import argparse
import os
import pathlib
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from agentkit.config import env
from agentkit.evals import contains_all, load_jsonl
from agentkit.observability import start_run
from clinical_agent.graph import ask


def _default_golden() -> Path:
    root = Path(__file__).parent
    ingest_dir = env("INGEST_DIR")
    if ingest_dir and Path(ingest_dir).exists():
        return root / "golden.jsonl"
    demo = root / "golden_demo.jsonl"
    return demo if demo.exists() else root / "golden.jsonl"


def _citation_hit(case: dict, out: dict) -> float:
    cites = out.get("citations") or []
    return float(any(c.startswith(case["source"] + "-") for c in cites))


def _probe_endpoint(base_url: str, api_key: str | None = None, timeout_s: float = 3.0) -> tuple[bool, str]:
    if not base_url:
        return False, "endpoint URL not configured"
    url = base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        resp = httpx.get(url, headers=headers, timeout=timeout_s)
        if resp.status_code < 400:
            return True, "reachable"
        return False, f"HTTP {resp.status_code} from {url}"
    except (httpx.HTTPError, OSError) as exc:
        return False, f"unreachable ({type(exc).__name__}: {exc})"


@contextmanager
def _endpoint_env(base_url: str | None, model: str | None, *, offline: bool = False):
    keys = ("LLM_MODE", "LLM_PROVIDERS", "OLLAMA_ENABLED", "OLLAMA_BASE_URL", "OLLAMA_MODEL")
    prev = {k: os.environ.get(k) for k in keys}
    try:
        if offline:
            os.environ["LLM_MODE"] = "offline"
            os.environ["OLLAMA_ENABLED"] = "0"
        else:
            os.environ["LLM_MODE"] = "auto"
            os.environ["LLM_PROVIDERS"] = "ollama"
            os.environ["OLLAMA_ENABLED"] = "1"
            os.environ["OLLAMA_BASE_URL"] = base_url or ""
            os.environ["OLLAMA_MODEL"] = model or ""
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def evaluate_endpoint(
    label: str,
    cases: list[dict],
    base_url: str | None,
    model: str | None,
    *,
    api_key: str | None = None,
    offline: bool = False,
) -> dict:
    if not offline:
        ok, detail = _probe_endpoint(base_url or "", api_key=api_key)
        if not ok:
            return {
                "label": label,
                "url": base_url or "",
                "model": model or "",
                "status": "unavailable",
                "detail": detail,
                "n": len(cases),
            }

    scorer = contains_all(key="answer")
    ans_scores: list[float] = []
    cite_scores: list[float] = []
    ground_scores: list[float] = []
    latencies_ms: list[float] = []
    out_tokens: list[int] = []
    live_llm_calls = 0

    with _endpoint_env(base_url, model, offline=offline):
        for case in cases:
            t0 = time.perf_counter()
            with start_run() as run:
                out = ask(case["question"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            summary = run.summary()
            live_llm_calls += sum(
                1 for s in run.spans if s.kind == "llm" and s.attrs.get("provider") != "offline" and not s.error
            )

            ans_scores.append(scorer(case, out))
            cite_scores.append(_citation_hit(case, out))
            ground_scores.append(float((out.get("scores") or {}).get("groundedness", 0.0)))
            latencies_ms.append(elapsed_ms)
            out_tokens.append(int(summary.get("tokens_out", 0)))

    return {
        "label": label,
        "url": "offline" if offline else (base_url or ""),
        "model": "extractive-fallback" if offline else (model or ""),
        "status": "offline" if offline else ("ok" if live_llm_calls > 0 else "fallback-only"),
        "detail": "deterministic extractive fallback" if offline else f"{live_llm_calls} live LLM calls",
        "n": len(cases),
        "answer_contains": round(statistics.mean(ans_scores), 3) if ans_scores else 0.0,
        "citation_hit": round(statistics.mean(cite_scores), 3) if cite_scores else 0.0,
        "groundedness": round(statistics.mean(ground_scores), 3) if ground_scores else 0.0,
        "avg_latency_ms": round(statistics.mean(latencies_ms), 1) if latencies_ms else 0.0,
        "avg_output_tokens": round(statistics.mean(out_tokens), 1) if out_tokens else 0.0,
    }


def render_markdown(results: list[dict], golden_path: Path) -> str:
    lines = [
        "# Model Comparison: Base vs Fine-Tuned (Self-RAG)",
        "",
        f"Golden dataset: `{golden_path.as_posix()}` (`n={results[0]['n'] if results else 0}`)",
        "",
        "| Variant | Model | Endpoint | Status | answer_contains | citation_hit | groundedness | avg_latency_ms | avg_output_tokens |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        if r["status"] == "unavailable":
            lines.append(
                f"| {r['label']} | `{r['model']}` | `{r['url']}` | unavailable ({r['detail']}) | — | — | — | — | — |"
            )
        else:
            lines.append(
                f"| {r['label']} | `{r['model']}` | `{r['url']}` | {r['status']} "
                f"| {r['answer_contains']:.3f} | {r['citation_hit']:.3f} | {r['groundedness']:.3f} "
                f"| {r['avg_latency_ms']:.1f} | {r['avg_output_tokens']:.1f} |"
            )

    base = next((r for r in results if r["label"] == "Base" and r["status"] == "ok"), None)
    tuned = next((r for r in results if r["label"] == "Tuned (QLoRA)" and r["status"] == "ok"), None)
    if base and tuned:
        lines.extend([
            "",
            "## Delta (Tuned - Base)",
            "",
            f"- `answer_contains`: {tuned['answer_contains'] - base['answer_contains']:+.3f}",
            f"- `citation_hit`: {tuned['citation_hit'] - base['citation_hit']:+.3f}",
            f"- `groundedness`: {tuned['groundedness'] - base['groundedness']:+.3f}",
            f"- `avg_latency_ms`: {tuned['avg_latency_ms'] - base['avg_latency_ms']:+.1f} ms",
            f"- `avg_output_tokens`: {tuned['avg_output_tokens'] - base['avg_output_tokens']:+.1f}",
        ])
    elif any(r["status"] == "unavailable" for r in results):
        lines.extend([
            "",
            "> **Note:** One or both OpenAI-compatible endpoints were not reachable during this run.",
            "> Start Ollama (`ollama pull qwen2.5:7b-instruct`) and/or vLLM with the MedQuAD LoRA adapter",
            "> (`vllm serve Qwen/Qwen2.5-7B-Instruct --enable-lora --lora-modules medquad=outputs/qwen2.5-7b-medquad-qlora/adapter`),",
            "> then re-run `make compare`.",
        ])
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare base and fine-tuned OpenAI-compatible endpoints.")
    parser.add_argument("--base-url", default=env("BASE_URL", "http://localhost:11434/v1"))
    parser.add_argument("--base-model", default=env("BASE_MODEL", "qwen2.5:7b-instruct"))
    parser.add_argument("--tuned-url", default=env("TUNED_URL", "http://localhost:8010/v1"))
    parser.add_argument("--tuned-model", default=env("TUNED_MODEL", "medquad"))
    parser.add_argument("--golden", default=None, help="Path to golden JSONL file")
    parser.add_argument("--out", default="evals/model_comparison.md", help="Output markdown report path")
    parser.add_argument("--skip-offline-baseline", action="store_true")
    args = parser.parse_args(argv)

    golden_path = Path(args.golden) if args.golden else _default_golden()
    cases = load_jsonl(golden_path)

    results = []
    if not args.skip_offline_baseline:
        results.append(evaluate_endpoint("Offline Baseline", cases, None, None, offline=True))
    results.append(evaluate_endpoint("Base", cases, args.base_url, args.base_model, api_key=env("BASE_API_KEY")))
    results.append(evaluate_endpoint("Tuned (QLoRA)", cases, args.tuned_url, args.tuned_model, api_key=env("TUNED_API_KEY")))

    md = render_markdown(results, golden_path)
    out_path = Path(args.out)
    out_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
