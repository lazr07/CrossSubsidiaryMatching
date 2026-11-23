"""The sealed compatibility function f(p, o) and deal sampling (design note Section 4).

This is the ONLY module permitted to read sealed_config.toml. Everything else
in the project, including the rest of the generator, treats the function as a
black box that emits deals.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from csm.generator.latent import LatentSet

_SEALED = Path(__file__).resolve().parent / "sealed_config.toml"

SCRIPTED_FORMATS = ("feature", "series", "limited_series")
BRAND_TYPES = ("brand_campaign", "artist_brand")
TERRITORY_FREE_TYPES = ("sync_licensing",)
HIGH_BUDGET_THRESHOLD = 0.75


@dataclass(frozen=True)
class SealedConfig:
    weights: dict[str, float]
    interactions: dict[str, float]
    sigma: float
    slope: float
    target_rate: float


def load_sealed(path: Path = _SEALED) -> SealedConfig:
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    return SealedConfig(
        weights={k: float(v) for k, v in raw["weights"].items()},
        interactions={k: float(v) for k, v in raw["interactions"].items()},
        sigma=float(raw["noise"]["sigma"]),
        slope=float(raw["link"]["slope"]),
        target_rate=float(raw["link"]["target_deals_per_opportunity"]),
    )


# ---------------------------------------------------------------------------
# Component agreement scores, each in [0, 1], vectorised over all profiles for
# one opportunity (row index j).
# ---------------------------------------------------------------------------
def _bhattacharyya(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.sqrt(p * q).sum(axis=1)


def _jaccard(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    inter = (a & b).sum(axis=1)
    union = (a | b).sum(axis=1)
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def _closeness(a: np.ndarray, b: float) -> np.ndarray:
    return 1.0 - np.abs(a - b)


def _interval_overlap(av: np.ndarray, start: float, end: float) -> np.ndarray:
    lo = np.maximum(av[:, 0], start)
    hi = np.minimum(av[:, 1], end)
    overlap = np.clip(hi - lo, 0.0, None)
    shortest = np.minimum(av[:, 1] - av[:, 0], end - start)
    return np.where(shortest > 0, overlap / np.maximum(shortest, 1e-9), 0.0)


def component_scores(
    profiles: LatentSet, opps: LatentSet, j: int, formats: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """All component scores for opportunity j against every profile."""
    s = {
        "genre": _bhattacharyya(profiles.z_genre, opps.z_genre[j]),
        "audience": _bhattacharyya(profiles.z_audience, opps.z_audience[j]),
        "tone": _bhattacharyya(profiles.z_tone, opps.z_tone[j]),
        "format": _jaccard(profiles.z_format, opps.z_format[j]),
        "territory": _jaccard(profiles.z_territory, opps.z_territory[j]),
        "language": _jaccard(profiles.z_language, opps.z_language[j]),
        "stage": _closeness(profiles.z_stage, float(opps.z_stage[j])),
        "budget": _closeness(profiles.z_budget, float(opps.z_budget[j])),
        "avail": _interval_overlap(profiles.z_avail, *map(float, opps.z_avail[j])),
        "prestige": _closeness(profiles.z_prestige, float(opps.z_prestige[j])),
        "network": _closeness(profiles.z_network, float(opps.z_network[j])),
        "momentum": _closeness(profiles.z_momentum, float(opps.z_momentum[j])),
        "voice": (profiles.z_voice == opps.z_voice[j]).astype(float),
    }
    if opps.types[j] in TERRITORY_FREE_TYPES:
        s["territory"] = np.zeros(len(profiles))  # music travels (I3, negative branch)
    return s


def compatibility(
    profiles: LatentSet,
    opps: LatentSet,
    j: int,
    cfg: SealedConfig,
    formats: tuple[str, ...],
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """f(p, o_j) for every profile p: weighted agreement + interactions + noise."""
    s = component_scores(profiles, opps, j, formats)
    f = sum(cfg.weights[k] * s[k] for k in cfg.weights)

    scripted = any(opps.z_format[j, formats.index(x)] for x in SCRIPTED_FORMATS)
    high_budget = float(opps.z_budget[j]) > HIGH_BUDGET_THRESHOLD
    brand = opps.types[j] in BRAND_TYPES
    cross = profiles.entity_ids != opps.entity_ids[j]

    v = cfg.interactions
    f = f + v["genre_if_scripted"] * s["genre"] * scripted
    f = f + v["stage_if_high_budget"] * s["stage"] * high_budget
    f = f + v["territory_if_brand"] * s["territory"] * brand
    f = f + v["network_if_cross_entity"] * s["network"] * cross
    if rng is not None and cfg.sigma > 0:
        f = f + rng.normal(0.0, cfg.sigma, size=len(profiles))
    return f


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def relative_fit(f: np.ndarray) -> np.ndarray:
    """Standardise f within one opportunity's candidate pool (design note Section 4, amended).

    Deals depend on how a candidate ranks against the brief's own alternatives,
    not on the absolute level of f, so every brief has a comparable chance of
    being filled. Monotone per query, so rankings are unchanged.
    """
    sd = f.std()
    return (f - f.mean()) / sd if sd > 0 else np.zeros_like(f)


def solve_intercept(f_sample: list[np.ndarray], slope: float, target_rate: float) -> float:
    """Bisection for b so that mean over opportunities of sum sigmoid(slope*z + b) = target."""
    # f is standardised (z-scores up to about 5), so b lies within roughly [-6*slope, 0].
    lo, hi = -6.0 * slope - 10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        rate = float(np.mean([_sigmoid(slope * f + mid).sum() for f in f_sample]))
        if rate > target_rate:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


@dataclass
class DealSample:
    opp_idx: np.ndarray
    prof_idx: np.ndarray
    outcome: np.ndarray  # 'closed' or 'pitched_declined'
    intercept: float
    deals_per_opportunity: float


def sample_deals(
    profiles: LatentSet,
    opps: LatentSet,
    candidate_mask: np.ndarray,
    formats: tuple[str, ...],
    seed: int,
    max_deals: int = 3,
    declined_per_opportunity: int = 2,
    cfg: SealedConfig | None = None,
    calibration_sample: int = 300,
) -> DealSample:
    """Sample closed deals and near-miss declines for every opportunity.

    candidate_mask[j, i] is True where profile i is a legitimate candidate for
    opportunity j (visible, available before the opportunity, not excluded).
    """
    cfg = cfg or load_sealed()
    rng = np.random.default_rng(seed)
    n_opp = len(opps)

    # 1. Calibrate the intercept on a sample of opportunities (noise-free f).
    sample_js = rng.choice(n_opp, size=min(calibration_sample, n_opp), replace=False)
    f_sample = [
        relative_fit(compatibility(profiles, opps, int(j), cfg, formats)[candidate_mask[j]])
        for j in sample_js
    ]
    b = solve_intercept(f_sample, cfg.slope, cfg.target_rate)

    # 2. Sample deals per opportunity with noisy f.
    oi, pi, out = [], [], []
    for j in range(n_opp):
        cand = np.flatnonzero(candidate_mask[j])
        if cand.size == 0:
            continue
        f = relative_fit(compatibility(profiles, opps, j, cfg, formats)[cand])
        if cfg.sigma > 0:
            f = f + rng.normal(0.0, cfg.sigma, size=f.size)  # noise in z-units
        p = _sigmoid(cfg.slope * f + b)
        hit = rng.random(cand.size) < p
        hits = cand[hit]
        if hits.size > max_deals:
            keep = np.argsort(-p[hit])[:max_deals]
            hits = hits[keep]
        for i in hits:
            oi.append(j)
            pi.append(int(i))
            out.append("closed")
        # near misses: highest-probability candidates that did not close
        miss = np.setdiff1d(cand, hits, assume_unique=True)
        if miss.size and declined_per_opportunity > 0:
            f_miss = f[np.isin(cand, miss)]
            top = miss[np.argsort(-f_miss)[:declined_per_opportunity]]
            for i in top:
                oi.append(j)
                pi.append(int(i))
                out.append("pitched_declined")
    outcome = np.array(out)
    closed = int((outcome == "closed").sum()) if outcome.size else 0
    return DealSample(
        opp_idx=np.array(oi, dtype=int),
        prof_idx=np.array(pi, dtype=int),
        outcome=outcome,
        intercept=b,
        deals_per_opportunity=closed / max(n_opp, 1),
    )
