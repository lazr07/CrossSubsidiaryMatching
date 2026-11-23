"""Ranking metrics (Evaluation Protocol Section 6). Pure functions over id lists."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def recall_at_k(ranked: Sequence[str], positives: set[str], k: int) -> float:
    if not positives:
        return float("nan")
    return len(set(ranked[:k]) & positives) / len(positives)


def reciprocal_rank(ranked: Sequence[str], positives: set[str]) -> float:
    for i, item in enumerate(ranked, 1):
        if item in positives:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], positives: set[str], k: int) -> float:
    if not positives:
        return float("nan")
    gains = np.array([1.0 if r in positives else 0.0 for r in ranked[:k]])
    discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    dcg = float((gains * discounts).sum())
    ideal = float((np.ones(min(len(positives), k)) * discounts[: min(len(positives), k)]).sum())
    return dcg / ideal if ideal > 0 else 0.0


def mean_metric(values: Iterable[float]) -> float:
    arr = np.array(list(values), dtype=float)
    arr = arr[~np.isnan(arr)]
    return float(arr.mean()) if arr.size else float("nan")
