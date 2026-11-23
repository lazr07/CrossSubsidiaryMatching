"""Temporal split (Evaluation Protocol Section 4; design note Section 7).

Index = profiles first seen before the split date.
Test queries = opportunities with at least one closed deal dated on/after the split.
Positives for a query = profiles it closed with on/after the split.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from csm.generator.timeline import months_to_date  # pure date arithmetic, not sealed

SPLIT_MONTH = 30
VALIDATION_START_MONTH = 24


@dataclass(frozen=True)
class TemporalSplit:
    split_date: str
    index_profile_ids: list[str]
    queries: dict[str, set[str]]  # opportunity_id -> positive profile ids

    @property
    def n_queries(self) -> int:
        return len(self.queries)


def temporal_split(
    profile: pd.DataFrame, deal: pd.DataFrame, origin: date, split_month: int = SPLIT_MONTH
) -> TemporalSplit:
    split = months_to_date(origin, split_month).isoformat()
    index_ids = profile.loc[profile.first_seen_date < split, "profile_id"].tolist()
    indexed = set(index_ids)
    post = deal[(deal.outcome == "closed") & (deal.deal_date >= split)]
    queries: dict[str, set[str]] = {}
    for opp_id, grp in post.groupby("opportunity_id"):
        pos = set(grp.profile_id) & indexed
        if pos:
            queries[str(opp_id)] = pos
    return TemporalSplit(split_date=split, index_profile_ids=index_ids, queries=queries)
