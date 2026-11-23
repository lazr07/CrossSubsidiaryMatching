"""Dates, exclusivity constraints and the candidate mask (design note Section 7).

Months are measured from the dataset origin. The candidate mask encodes which
(opportunity, profile) pairs were legitimately matchable: the profile was known
before the brief existed, the brief's owner was allowed to see the profile's
entity, and no exclusivity constraint was active and conflicting.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from csm.generator.config import Priors, Vocab
from csm.generator.latent import LatentSet

FIRST_SEEN_RANGE = (0.0, 33.0)
CREATED_RANGE = (3.0, 36.0)
DEAL_LAG_MONTHS = (1.0, 6.0)
EXCLUSIVITY_TYPES = ("brand_category", "format", "territory", "competitor")


def months_to_date(origin: date, months: float) -> date:
    return origin + timedelta(days=round(float(months) * 30.4375))


def to_iso(origin: date, months: np.ndarray) -> list[str | None]:
    return [None if np.isnan(m) else months_to_date(origin, m).isoformat() for m in months]


@dataclass
class Timeline:
    origin: date
    first_seen_m: np.ndarray  # (n_prof,)
    created_m: np.ndarray  # (n_opp,)


def assign_dates(profiles: LatentSet, opps: LatentSet, origin: date, seed: int) -> Timeline:
    rng = np.random.default_rng(seed)
    return Timeline(
        origin=origin,
        first_seen_m=rng.uniform(*FIRST_SEEN_RANGE, size=len(profiles)),
        created_m=rng.uniform(*CREATED_RANGE, size=len(opps)),
    )


def sample_exclusivity(
    profile_frame: pd.DataFrame, vocab: Vocab, priors: Priors, tl: Timeline, seed: int
) -> pd.DataFrame:
    """Rows for the exclusivity table: 8% get one constraint, 3% a representation lock."""
    rng = np.random.default_rng(seed)
    g = priors.global_
    n = len(profile_frame)
    entities = list(priors.entities)
    rows = []
    general = rng.random(n) < float(g["exclusivity_rate"])
    represent = rng.random(n) < float(g["representation_exclusive_rate"])
    for i in np.flatnonzero(general | represent):
        row = profile_frame.iloc[i]
        start = rng.uniform(0, 30)
        end = start + rng.uniform(6, 24)
        if represent[i]:
            ctype, cval = "representation", row.owning_entity_id
        else:
            ctype = str(rng.choice(EXCLUSIVITY_TYPES))
            if ctype == "brand_category":
                cval = str(rng.choice(vocab.brand_categories))
            elif ctype == "format":
                cval = str(rng.choice(vocab.attributes["formats"]))
            elif ctype == "territory":
                cval = str(rng.choice(vocab.attributes["territories"]))
            else:
                others = [e for e in entities if e != row.owning_entity_id]
                cval = str(rng.choice(others))
        rows.append(
            {
                "exclusivity_id": f"x-{row.profile_id}",
                "profile_id": row.profile_id,
                "constraint_type": ctype,
                "constraint_value": cval,
                "start_m": start,
                "end_m": end,
            }
        )
    return pd.DataFrame(rows)


def candidate_mask(
    profile_frame: pd.DataFrame,
    opp_frame: pd.DataFrame,
    exclusivity: pd.DataFrame,
    priors: Priors,
    tl: Timeline,
) -> np.ndarray:
    """Boolean (n_opp, n_prof) mask of legitimately matchable pairs."""
    n_opp, n_prof = len(opp_frame), len(profile_frame)
    p_ent = profile_frame["owning_entity_id"].to_numpy()
    o_ent = opp_frame["owning_entity_id"].to_numpy()

    # 1. temporal: profile known before the brief
    mask = tl.first_seen_m[None, :] < tl.created_m[:, None]

    # 2. policy: brief owner may see profile entity
    visible = np.zeros((n_opp, n_prof), dtype=bool)
    for viewer, targets in priors.policy.items():
        rows = o_ent == viewer
        cols = np.isin(p_ent, list(targets))
        visible[np.ix_(rows, cols)] = True
    mask &= visible

    # 3. exclusivity active at brief creation and conflicting
    if len(exclusivity):
        pid_index = {pid: k for k, pid in enumerate(profile_frame["profile_id"])}
        o_type = opp_frame["opportunity_type"].to_numpy()
        o_brand = opp_frame["brand_category"].to_numpy()
        o_formats = opp_frame["formats"].tolist()
        o_terr = opp_frame["territories"].tolist()
        for x in exclusivity.itertuples(index=False):
            i = pid_index[x.profile_id]
            active = (tl.created_m >= x.start_m) & (tl.created_m <= x.end_m)
            if x.constraint_type == "representation":
                conflict = o_ent != p_ent[i]
            elif x.constraint_type == "competitor":
                conflict = o_ent == x.constraint_value
            elif x.constraint_type == "brand_category":
                conflict = np.isin(o_type, ["brand_campaign", "artist_brand"]) & (
                    o_brand == x.constraint_value
                )
            elif x.constraint_type == "format":
                conflict = np.array([x.constraint_value in f for f in o_formats])
            else:
                conflict = np.array([x.constraint_value in t for t in o_terr])
            mask[active & conflict, i] = False
    return mask
