"""Evaluation examples and the JSONL loader."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass
class Example:
    question: str
    answer: str = ""
    contexts: list[str] = field(default_factory=list)
    retrieved_ids: list[str] = field(default_factory=list)
    relevant_ids: list[str] = field(default_factory=list)
    reference: str = ""


def load_jsonl(path: str | Path) -> list[Example]:
    """One JSON object per line; unknown keys are ignored, ``question`` is required."""
    known = {f.name for f in fields(Example)}
    examples = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            examples.append(Example(**{k: v for k, v in data.items() if k in known}))
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    return examples
