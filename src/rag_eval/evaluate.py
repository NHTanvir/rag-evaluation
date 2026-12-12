"""Run retrieval and judge metrics over a dataset and aggregate a report."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .dataset import Example
from .judge import answer_relevance, faithfulness
from .llm import LLM, ClaudeLLM
from .metrics import retrieval_scores


@dataclass
class Report:
    rows: list[dict[str, float]] = field(default_factory=list)

    @property
    def summary(self) -> dict[str, float]:
        """Mean of every metric across rows, ignoring NaN judge failures."""
        out: dict[str, float] = {}
        for key in sorted({k for row in self.rows for k in row}):
            values = [row[key] for row in self.rows if key in row and not math.isnan(row[key])]
            if values:
                out[key] = sum(values) / len(values)
        return out

    def to_text(self) -> str:
        width = max((len(k) for k in self.summary), default=6)
        lines = [f"{'metric':<{width}}  mean", f"{'-' * width}  -----"]
        lines += [f"{key:<{width}}  {value:.3f}" for key, value in self.summary.items()]
        return "\n".join(lines + [f"\n{len(self.rows)} examples"])

    def to_markdown(self) -> str:
        """GitHub-flavoured Markdown table for PR comments or ``$GITHUB_STEP_SUMMARY``."""
        lines = ["| Metric | Mean |", "|---|---|"]
        lines += [f"| `{key}` | {value:.3f} |" for key, value in self.summary.items()]
        return "\n".join(lines + ["", f"_{len(self.rows)} examples_"])


def score_example(example: Example, llm: LLM | None, k: int = 5, judge: bool = True) -> dict[str, float]:
    """Retrieval metrics when ids are given, judge metrics when an answer is given."""
    row: dict[str, float] = {}
    if example.relevant_ids:
        row.update(retrieval_scores(example.retrieved_ids, example.relevant_ids, k))
    if judge and example.answer and llm is not None:
        if example.contexts:
            row["faithfulness"] = faithfulness(llm, example.answer, example.contexts).score
        row["answer_relevance"] = answer_relevance(llm, example.question, example.answer)
    return row


def evaluate(examples: list[Example], llm: LLM | None = None, k: int = 5, judge: bool = True) -> Report:
    """Score every example; Claude is only created when judge metrics are needed."""
    if judge and llm is None and any(e.answer for e in examples):
        llm = ClaudeLLM()
    return Report([score_example(example, llm, k, judge) for example in examples])
