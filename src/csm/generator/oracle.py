"""Oracle and random rankers for calibration (design note Section 8, check 4).

The oracle reads the latents and the sealed function; it therefore lives inside
the generator package and must never be used as a baseline in the evaluation
proper. Its only purpose is to measure the ceiling that the hidden layer
imposes, so that real matchers can be read against it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from csm.evaluation.metrics import mean_metric, recall_at_k
from csm.evaluation.splits import TemporalSplit
from csm.generator.compatibility import SealedConfig, compatibility
from csm.generator.latent import LatentSet

ORACLE_BAND = (0.75, 0.95)
RANDOM_CEILING = 0.05


@dataclass(frozen=True)
class CalibrationResult:
    oracle_recall_at_10: float
    random_recall_at_10: float
    n_queries: int
    mean_candidates: float

    @property
    def within_band(self) -> bool:
        lo, hi = ORACLE_BAND
        return lo <= self.oracle_recall_at_10 <= hi and self.random_recall_at_10 < RANDOM_CEILING


def calibrate(
    profiles: LatentSet,
    opps: LatentSet,
    profile_frame: pd.DataFrame,
    opp_frame: pd.DataFrame,
    mask: np.ndarray,
    split: TemporalSplit,
    cfg: SealedConfig,
    formats: tuple[str, ...],
    seed: int,
    k: int = 10,
) -> CalibrationResult:
    rng = np.random.default_rng(seed)
    pid = profile_frame["profile_id"].to_numpy()
    opp_pos = {oid: j for j, oid in enumerate(opp_frame["opportunity_id"])}
    indexed = np.isin(pid, split.index_profile_ids)
    oracle_scores, random_scores, n_cand = [], [], []
    for oid, positives in split.queries.items():
        j = opp_pos[oid]
        cand = np.flatnonzero(mask[j] & indexed)
        if cand.size == 0:
            continue
        f = compatibility(profiles, opps, j, cfg, formats)[cand]  # noise-free: the oracle
        oracle_rank = pid[cand[np.argsort(-f)[:k]]].tolist()
        random_rank = pid[rng.choice(cand, size=min(k, cand.size), replace=False)].tolist()
        oracle_scores.append(recall_at_k(oracle_rank, positives, k))
        random_scores.append(recall_at_k(random_rank, positives, k))
        n_cand.append(cand.size)
    return CalibrationResult(
        oracle_recall_at_10=mean_metric(oracle_scores),
        random_recall_at_10=mean_metric(random_scores),
        n_queries=len(oracle_scores),
        mean_candidates=float(np.mean(n_cand)) if n_cand else 0.0,
    )
