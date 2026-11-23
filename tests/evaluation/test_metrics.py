"""Ranking metrics behave as defined."""

import math

from csm.evaluation.metrics import mean_metric, ndcg_at_k, recall_at_k, reciprocal_rank


def test_recall():
    assert recall_at_k(["a", "b", "c"], {"a", "c", "z"}, 10) == 2 / 3
    assert recall_at_k(["a", "b", "c"], {"c"}, 2) == 0.0
    assert math.isnan(recall_at_k(["a"], set(), 10))


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == 1 / 3
    assert reciprocal_rank(["x"], {"a"}) == 0.0


def test_ndcg_perfect_and_imperfect():
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 10) == 1.0
    assert 0 < ndcg_at_k(["x", "a"], {"a"}, 10) < 1
    assert ndcg_at_k(["x", "y"], {"a"}, 10) == 0.0


def test_mean_metric_ignores_nan():
    assert mean_metric([1.0, float("nan"), 0.0]) == 0.5
    assert math.isnan(mean_metric([]))
