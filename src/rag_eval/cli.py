"""Command line: ``rag-eval run data.jsonl``."""

from __future__ import annotations

import argparse
import json
import sys

from .dataset import load_jsonl
from .evaluate import evaluate
from .llm import ClaudeLLM


def check_thresholds(summary: dict[str, float], rules: list[str]) -> list[str]:
    """Failure messages for each ``metric=value`` rule the summary misses (absent metrics fail)."""
    failures = []
    for rule in rules:
        metric, _, value = rule.partition("=")
        try:
            threshold = float(value)
        except ValueError:
            raise SystemExit(f"invalid --fail-under rule {rule!r}; use METRIC=VALUE") from None
        actual = summary.get(metric)
        if actual is None or actual < threshold:
            shown = "missing" if actual is None else f"{actual:.3f}"
            failures.append(f"FAIL {metric}: {shown} < {threshold}")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-eval", description="Evaluate RAG retrieval and answers.")
    parser.add_argument("--model", help="Claude judge model (default: claude-opus-5-5)")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="score a JSONL dataset")
    run.add_argument("dataset")
    run.add_argument("-k", type=int, default=5, help="cutoff for retrieval metrics")
    run.add_argument("--no-judge", action="store_true", help="retrieval metrics only, no API calls")
    run.add_argument(
        "--fail-under", action="append", default=[], metavar="METRIC=VALUE",
        help="exit 1 when a metric mean is below VALUE, e.g. faithfulness=0.9 (repeatable)",
    )
    run.add_argument("--json", action="store_true", help="print summary and per-row scores as JSON")
    args = parser.parse_args(argv)

    examples = load_jsonl(args.dataset)
    llm = ClaudeLLM(args.model) if args.model and not args.no_judge else None
    report = evaluate(examples, llm, k=args.k, judge=not args.no_judge)
    if args.json:
        print(json.dumps({"summary": report.summary, "rows": report.rows}, indent=2))
    else:
        print(report.to_text())
    failures = check_thresholds(report.summary, args.fail_under)
    for failure in failures:
        print(failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
