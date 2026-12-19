"""Evaluation helpers: golden datasets, scorers, reports, CI thresholds."""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

Scorer = Callable[[dict, Any], float]  # (case, output) -> score in [0, 1]


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def exact(field_name: str = "expected", key: str | None = None) -> Scorer:
    def score(case: dict, out: Any) -> float:
        val = out.get(key) if key and isinstance(out, dict) else out
        return float(str(val).strip().lower() == str(case[field_name]).strip().lower())

    return score


def contains_all(field_name: str = "must_contain", key: str | None = None) -> Scorer:
    def score(case: dict, out: Any) -> float:
        text = str(out.get(key) if key and isinstance(out, dict) else out).lower()
        needles = case.get(field_name, [])
        return sum(1 for n in needles if n.lower() in text) / len(needles) if needles else 1.0

    return score


def numeric_close(field_name: str = "expected", key: str | None = None, rel_tol: float = 0.02) -> Scorer:
    def score(case: dict, out: Any) -> float:
        try:
            val = float(out.get(key) if key and isinstance(out, dict) else out)
            exp = float(case[field_name])
        except (TypeError, ValueError):
            return 0.0
        return float(abs(val - exp) <= rel_tol * max(1.0, abs(exp)))

    return score


@dataclass
class EvalReport:
    name: str
    scores: dict[str, float]
    n: int
    failures: list[dict] = field(default_factory=list)

    def passed(self, thresholds: dict[str, float]) -> bool:
        return all(self.scores.get(k, 0.0) >= v for k, v in thresholds.items())

    def to_markdown(self) -> str:
        rows = "\n".join(f"| {k} | {v:.3f} |" for k, v in self.scores.items())
        return f"### {self.name} (n={self.n})\n\n| metric | score |\n| --- | --- |\n{rows}\n"


def run_eval(name: str, cases: list[dict], run: Callable[[dict], Any], scorers: dict[str, Scorer]) -> EvalReport:
    per_metric: dict[str, list[float]] = {k: [] for k in scorers}
    failures = []
    for case in cases:
        try:
            out = run(case)
        except Exception as exc:
            out = {"error": str(exc)}
        for metric, fn in scorers.items():
            s = fn(case, out)
            per_metric[metric].append(s)
            if s < 1.0:
                failures.append({"case": case.get("id"), "metric": metric, "score": s})
    scores = {k: round(statistics.mean(v), 3) if v else 0.0 for k, v in per_metric.items()}
    return EvalReport(name=name, scores=scores, n=len(cases), failures=failures)
