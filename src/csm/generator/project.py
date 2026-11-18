"""Latent -> observable projection with noise (design note Section 5).

Produces the attribute columns of the `profile`, `profile_sensitive` and
`opportunity` tables. Text (text.py) and dates (timeline.py) are added later.
The never-observed latents (z_prestige, z_network) and the text-only latents
(z_momentum, z_voice) are deliberately absent from the output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from csm.generator.config import Vocab
from csm.generator.latent import LatentSet

TOP_K = {"genres": 3, "audience_segments": 2, "tone_tags": 2}


@dataclass(frozen=True)
class NoiseConfig:
    label_noise: float  # chance one listed top-k value is swapped for a random one
    drop_rate: float  # chance a true multi-hot element is dropped
    add_rate: float  # chance a false multi-hot element is added
    ordinal_noise: float  # chance an ordinal is shifted by +/-1
    unknown_availability: float  # chance availability is NULL (profiles only)

    @classmethod
    def from_global(cls, g: dict) -> NoiseConfig:
        return cls(
            label_noise=float(g["label_noise"]),
            drop_rate=float(g["drop_rate"]),
            add_rate=float(g["add_rate"]),
            ordinal_noise=float(g.get("ordinal_noise", g["label_noise"])),
            unknown_availability=float(g["unknown_availability"]),
        )


def _top_k_labels(
    z: np.ndarray, labels: tuple[str, ...], k: int, rng: np.random.Generator, noise: float
) -> list[list[str]]:
    """Top-k labels by latent mass, with label noise: swap one entry for a random label."""
    idx = np.argsort(-z, axis=1)[:, :k]
    out = []
    swap = rng.random(len(z)) < noise
    for row, do_swap in zip(idx, swap, strict=True):
        chosen = [labels[i] for i in row]
        if do_swap:
            pos = int(rng.integers(0, k))
            pool = [lab for lab in labels if lab not in chosen]
            chosen[pos] = str(rng.choice(pool))
        out.append(chosen)
    return out


def _noisy_multi_hot(
    z: np.ndarray, labels: tuple[str, ...], rng: np.random.Generator, drop: float, add: float
) -> list[list[str]]:
    keep = z & (rng.random(z.shape) >= drop)
    added = (~z) & (rng.random(z.shape) < add)
    obs = keep | added
    empty = ~obs.any(axis=1)  # never emit an empty list: fall back to the true top element
    if empty.any():
        obs[empty] = z[empty]
    return [[labels[i] for i in np.flatnonzero(row)] for row in obs]


def _ordinal(z: np.ndarray, rng: np.random.Generator, noise: float) -> np.ndarray:
    base = np.rint(1 + 4 * z).astype(int)
    shift = np.where(rng.random(len(z)) < noise, rng.choice([-1, 1], size=len(z)), 0)
    return np.clip(base + shift, 1, 5)


def _attributes(ls: LatentSet, vocab: Vocab, rng: np.random.Generator, n: NoiseConfig) -> dict:
    a = vocab.attributes
    return {
        "genres": _top_k_labels(ls.z_genre, a["genres"], TOP_K["genres"], rng, n.label_noise),
        "audience_segments": _top_k_labels(
            ls.z_audience, a["audience_segments"], TOP_K["audience_segments"], rng, n.label_noise
        ),
        "tone_tags": _top_k_labels(
            ls.z_tone, a["tone_tags"], TOP_K["tone_tags"], rng, n.label_noise
        ),
        "formats": _noisy_multi_hot(ls.z_format, a["formats"], rng, n.drop_rate, n.add_rate),
        "territories": _noisy_multi_hot(
            ls.z_territory, a["territories"], rng, n.drop_rate, n.add_rate
        ),
        "languages": _noisy_multi_hot(ls.z_language, a["languages"], rng, n.drop_rate, n.add_rate),
    }


def project_profiles(
    ls: LatentSet, vocab: Vocab, noise: NoiseConfig, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (profile attribute frame, profile_sensitive frame)."""
    assert ls.kind == "profile"
    rng = np.random.default_rng(seed)
    attrs = _attributes(ls, vocab, rng, noise)
    unknown = rng.random(len(ls)) < noise.unknown_availability
    frame = pd.DataFrame(
        {
            "profile_id": ls.ids,
            "owning_entity_id": ls.entity_ids,
            "owning_agent_id": ls.owner_agent_ids,
            "profile_type": ls.types,
            **attrs,
            "career_stage": _ordinal(ls.z_stage, rng, noise.ordinal_noise),
            "budget_band": _ordinal(ls.z_budget, rng, noise.ordinal_noise),
            "availability_start_m": np.where(unknown, np.nan, ls.z_avail[:, 0]),
            "availability_end_m": np.where(unknown, np.nan, ls.z_avail[:, 1]),
        }
    )
    sensitive = pd.DataFrame(
        {
            "profile_id": ls.ids,
            "gender": ls.sensitive["gender"],
            "ethnicity_proxy": ls.sensitive["ethnicity_proxy"],
            "age_band": ls.sensitive["age_band"],
            "recorded_basis": "synthetic",
        }
    )
    return frame, sensitive


def project_opportunities(
    ls: LatentSet, vocab: Vocab, noise: NoiseConfig, seed: int
) -> pd.DataFrame:
    assert ls.kind == "opportunity"
    rng = np.random.default_rng(seed)
    attrs = _attributes(ls, vocab, rng, noise)
    brand = np.isin(ls.types, ["brand_campaign", "artist_brand"])
    sync = ls.types == "sync_licensing"
    brand_category = np.where(
        brand, rng.choice(vocab.brand_categories, size=len(ls)), None
    )
    sync_media = np.where(sync, rng.choice(vocab.sync_media_types, size=len(ls)), None)
    # a quarter of opportunities state no career-stage preference
    stage_target = _ordinal(ls.z_stage, rng, noise.ordinal_noise).astype(object)
    stage_target[rng.random(len(ls)) < 0.25] = None
    return pd.DataFrame(
        {
            "opportunity_id": ls.ids,
            "owning_entity_id": ls.entity_ids,
            "owning_agent_id": ls.owner_agent_ids,
            "opportunity_type": ls.types,
            **attrs,
            "career_stage_target": stage_target,
            "budget_band": _ordinal(ls.z_budget, rng, noise.ordinal_noise),
            "window_start_m": ls.z_avail[:, 0],
            "window_end_m": ls.z_avail[:, 1],
            "brand_category": brand_category,
            "sync_media_type": sync_media,
        }
    )
