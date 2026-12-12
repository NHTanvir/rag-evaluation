"""LLM-as-a-judge answer metrics with Claude: faithfulness (hallucination check) and answer relevance."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

from .llm import LLM

SYSTEM = "You are a strict, impartial evaluator of retrieval-augmented generation (RAG) outputs."

FAITHFULNESS_PROMPT = """Check this RAG answer for hallucinations.

<context>
{context}
</context>

<answer>
{answer}
</answer>

Split the answer into short factual claims and decide, for each one, whether the context supports it.
Reply with only JSON: {{"claims": [{{"claim": "...", "supported": true}}]}}"""

RELEVANCE_PROMPT = """Rate how well the answer addresses the question, ignoring whether it is factually correct.

Question: {question}

Answer: {answer}

Scale: 1 = off-topic, 3 = partially answers, 5 = fully and directly answers.
Reply with only JSON: {{"score": 4, "reason": "one sentence"}}"""


def parse_json(raw: str) -> dict:
    """First JSON object in a model reply, or ``{}``."""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


@dataclass
class Faithfulness:
    score: float
    unsupported: list[str] = field(default_factory=list)


def faithfulness(llm: LLM, answer: str, contexts: list[str]) -> Faithfulness:
    """Share of the answer's claims supported by the contexts (NaN if the judge reply is unusable)."""
    prompt = FAITHFULNESS_PROMPT.format(context="\n\n---\n\n".join(contexts), answer=answer)
    data = parse_json(llm.complete(SYSTEM, prompt, effort="medium", max_tokens=8000))
    if not isinstance(data.get("claims"), list):
        return Faithfulness(math.nan)
    claims = [c for c in data["claims"] if isinstance(c, dict) and isinstance(c.get("claim"), str)]
    if not claims:
        return Faithfulness(1.0)
    unsupported = [c["claim"] for c in claims if c.get("supported") is not True]
    return Faithfulness(1 - len(unsupported) / len(claims), unsupported)


def answer_relevance(llm: LLM, question: str, answer: str) -> float:
    """Judge score 1-5 mapped to 0-1 (NaN if the judge reply is unusable)."""
    prompt = RELEVANCE_PROMPT.format(question=question, answer=answer)
    score = parse_json(llm.complete(SYSTEM, prompt, effort="low", max_tokens=4000)).get("score")
    if not isinstance(score, (int, float)) or not 1 <= score <= 5:
        return math.nan
    return (score - 1) / 4


CORRECTNESS_PROMPT = """Compare the answer with the reference answer and rate how well their facts agree.

Question: {question}

Reference answer: {reference}

Answer: {answer}

Scale: 1 = contradicts or misses the reference, 3 = partially matches, 5 = states all reference facts.
Reply with only JSON: {{"score": 4, "reason": "one sentence"}}"""


def answer_correctness(llm: LLM, question: str, answer: str, reference: str) -> float:
    """Agreement with a reference answer: judge score 1-5 mapped to 0-1 (NaN if the reply is unusable)."""
    prompt = CORRECTNESS_PROMPT.format(question=question, reference=reference, answer=answer)
    score = parse_json(llm.complete(SYSTEM, prompt, effort="medium", max_tokens=4000)).get("score")
    if not isinstance(score, (int, float)) or not 1 <= score <= 5:
        return math.nan
    return (score - 1) / 4
