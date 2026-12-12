import pytest

from rag_eval.metrics import ndcg, precision, recall, reciprocal_rank, retrieval_scores

RETRIEVED = ["d3", "d1", "d7", "d2"]
RELEVANT = {"d1", "d2"}


def test_retrieval_scores_at_3():
    scores = retrieval_scores(RETRIEVED, RELEVANT, k=3)
    assert scores["hit_rate@3"] == 1.0
    assert scores["recall@3"] == 0.5
    assert scores["precision@3"] == pytest.approx(1 / 3)
    assert scores["mrr"] == 0.5
    assert scores["ndcg@3"] == pytest.approx(0.3869, abs=1e-4)


def test_ndcg_rewards_better_ordering():
    assert ndcg(RETRIEVED, RELEVANT, k=4) == pytest.approx(0.6509, abs=1e-4)
    assert ndcg(["d1", "d2", "d3"], RELEVANT, k=4) == pytest.approx(1.0)


def test_empty_cases():
    assert recall([], set()) == 0.0
    assert reciprocal_rank(["x"], {"y"}) == 0.0
    assert precision(["d1"], {"d1"}, k=5) == 0.2
