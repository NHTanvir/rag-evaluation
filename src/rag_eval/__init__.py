"""RAG evaluation: retrieval metrics plus Claude LLM-as-a-judge answer metrics."""

from .dataset import Example, load_jsonl
from .evaluate import Report, evaluate, score_example
from .judge import Faithfulness, answer_correctness, answer_relevance, faithfulness
from .llm import LLM, ClaudeLLM
from .metrics import hit_rate, ndcg, precision, recall, reciprocal_rank, retrieval_scores

__version__ = "0.1.0"

__all__ = [
    "LLM",
    "ClaudeLLM",
    "Example",
    "Faithfulness",
    "Report",
    "answer_correctness",
    "answer_relevance",
    "evaluate",
    "faithfulness",
    "hit_rate",
    "load_jsonl",
    "ndcg",
    "precision",
    "recall",
    "reciprocal_rank",
    "retrieval_scores",
    "score_example",
]
