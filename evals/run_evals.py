"""RAG evaluation on the golden set: answer correctness, citation hit rate, groundedness.

    python evals/run_evals.py              # offline: extractive answers
    OLLAMA_ENABLED=1 python evals/run_evals.py   # your local / fine-tuned model

For RAGAS metrics (faithfulness, context precision/recall), install `ragas`
and pass the same question / answer / contexts records to `ragas.evaluate`.
"""
import argparse
import pathlib
import sys
from pathlib import Path

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root on the path

from agentkit.evals import contains_all, load_jsonl, run_eval
from clinical_agent.graph import ask


def run(case: dict) -> dict:
    out = ask(case["question"])
    return {"answer": out["answer"], "cites": out["citations"] or [], "grounded": (out["scores"] or {}).get("groundedness", 0)}


def citation_hit(case: dict, out: dict) -> float:
    return float(any(c.startswith(case["source"] + "-") for c in out.get("cites", [])))


def grounded(case: dict, out: dict) -> float:
    return float(out.get("grounded", 0) >= 0.7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default=str(Path(__file__).parent / "golden.jsonl"))
    args = parser.parse_args()

    cases = load_jsonl(Path(args.golden))
    report = run_eval("clinical-rag", cases, run, {
        "answer_contains": contains_all(key="answer"), "citation_hit": citation_hit, "grounded": grounded,
    })
    print(report.to_markdown())
    for f in report.failures:
        print("  miss:", f)
    sys.exit(0 if report.passed({"answer_contains": 0.95, "citation_hit": 0.9}) else 1)
