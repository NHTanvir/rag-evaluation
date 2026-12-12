"""Retrieval metrics for RAG: hit rate, recall, precision, MRR and nDCG at k (binary relevance)."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Sequence


def hit_rate(retrieved: Sequence[Hashable], relevant: set, k: int = 5) -> float:
    """1.0 when at least one relevant id is in the top ``k``."""
    return float(any(doc in relevant for doc in retrieved[:k]))


def recall(retrieved: Sequence[Hashable], relevant: set, k: int = 5) -> float:
    """Share of relevant ids that appear in the top ``k``."""
    return len(set(retrieved[:k]) & relevant) / len(relevant) if relevant else 0.0


def precision(retrieved: Sequence[Hashable], relevant: set, k: int = 5) -> float:
    """Share of the top ``k`` slots filled by relevant ids."""
    return sum(doc in relevant for doc in retrieved[:k]) / k if k else 0.0


def reciprocal_rank(retrieved: Sequence[Hashable], relevant: set) -> float:
    """1 / rank of the first relevant id, or 0.0 when none is retrieved."""
    return next((1 / rank for rank, doc in enumerate(retrieved, 1) if doc in relevant), 0.0)


def ndcg(retrieved: Sequence[Hashable], relevant: set, k: int = 5) -> float:
    """Normalised discounted cumulative gain at ``k``."""
    dcg = sum(1 / math.log2(rank + 1) for rank, doc in enumerate(retrieved[:k], 1) if doc in relevant)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def retrieval_scores(retrieved: Sequence[Hashable], relevant: Iterable[Hashable], k: int = 5) -> dict[str, float]:
    """All retrieval metrics for one query, keyed like ``recall@5``."""
    relevant = set(relevant)
    return {
        f"hit_rate@{k}": hit_rate(retrieved, relevant, k),
        f"recall@{k}": recall(retrieved, relevant, k),
        f"precision@{k}": precision(retrieved, relevant, k),
        "mrr": reciprocal_rank(retrieved, relevant),
        f"ndcg@{k}": ndcg(retrieved, relevant, k),
    }
