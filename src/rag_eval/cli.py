"""Command line: ``rag-eval run data.jsonl``."""

from __future__ import annotations

import argparse
import json

from .dataset import load_jsonl
from .evaluate import evaluate
from .llm import ClaudeLLM


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-eval", description="Evaluate RAG retrieval and answers.")
    parser.add_argument("--model", help="Claude judge model (default: claude-opus-5-5)")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="score a JSONL dataset")
    run.add_argument("dataset")
    run.add_argument("-k", type=int, default=5, help="cutoff for retrieval metrics")
    run.add_argument("--workers", type=int, default=4, help="parallel judge calls (default: 4)")
    run.add_argument("--no-judge", action="store_true", help="retrieval metrics only, no API calls")
    run.add_argument("--json", action="store_true", help="print summary and per-row scores as JSON")
    args = parser.parse_args(argv)

    examples = load_jsonl(args.dataset)
    llm = ClaudeLLM(args.model) if args.model and not args.no_judge else None
    report = evaluate(examples, llm, k=args.k, judge=not args.no_judge, workers=args.workers)
    if args.json:
        print(json.dumps({"summary": report.summary, "rows": report.rows}, indent=2))
    else:
        print(report.to_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
