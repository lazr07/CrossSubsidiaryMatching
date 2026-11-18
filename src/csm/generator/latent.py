"""Latent attribute sampling (design note Section 3).

Everything produced here is PRIVATE to the generator. The observable schema is
derived from these arrays by project.py; deals are sampled from them by
compatibility.py. No module outside csm.generator may import this one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from csm.generator.config import Priors, Vocab

# Observable latents and their observable dimension are set by the vocabulary;
# the three real-valued hidden latents are fixed scalars.
AUDIENCE_CONCENTRATION = 1.0
TONE_CONCENTRATION = 1.0
TERRITORY_BASE_PROB = {"US": 0.85, "GB": 0.55, "CA": 0.35, "AU": 0.30}
TERRITORY_OTHER_PROB = 0.12
LANGUAGE_BASE_PROB = {"en": 0.97}
LANGUAGE_OTHER_PROB = 0.10
AVAILABILITY_LENGTH_MONTHS = (3, 12)
AGE_STAGE_SHIFT = 0.07  # deliberate confound for the bias audit (Section 3)


@dataclass
class LatentSet:
    """Latent vectors for one kind of record (profiles or opportunities)."""

    kind: str  # "profile" or "opportunity"
    ids: np.ndarray  # (n,) str
    entity_ids: np.ndarray  # (n,) str
    types: np.ndarray  # (n,) str: profile_type or opportunity_type
    owner_agent_ids: np.ndarray  # (n,) str
    z_genre: np.ndarray  # (n, G) simplex
    z_audience: np.ndarray  # (n, A) simplex
    z_tone: np.ndarray  # (n, T) simplex
    z_format: np.ndarray  # (n, F) bool
    z_territory: np.ndarray  # (n, R) bool
    z_language: np.ndarray  # (n, L) bool
    z_stage: np.ndarray  # (n,) in [0, 1]
    z_budget: np.ndarray  # (n,) in [0, 1]
    z_avail: np.ndarray  # (n, 2) months from origin, start <= end
    z_prestige: np.ndarray  # (n,) never observed
    z_network: np.ndarray  # (n,) never observed
    z_momentum: np.ndarray  # (n,) text-only
    z_voice: np.ndarray  # (n,) int index into vocab.voice, text-only
    sensitive: dict[str, np.ndarray] = field(default_factory=dict)  # profiles only

    def __len__(self) -> int:
        return len(self.ids)


def _dirichlet(rng: np.random.Generator, alpha: np.ndarray, n: int) -> np.ndarray:
    return rng.dirichlet(alpha, size=n).astype(np.float64)


def _genre_alpha(affinity: dict[str, float], genres: tuple[str, ...]) -> np.ndarray:
    other = float(affinity.get("other", 0.3))
    return np.array([float(affinity.get(g, other)) for g in genres])


def _multi_hot(
    rng: np.random.Generator, n: int, labels: tuple[str, ...], probs: dict[str, float], other: float
) -> np.ndarray:
    p = np.array([float(probs.get(label, other)) for label in labels])
    draws = rng.random((n, len(labels))) < p
    # guarantee at least one true element per row
    empty = ~draws.any(axis=1)
    if empty.any():
        draws[np.flatnonzero(empty), rng.integers(0, len(labels), size=int(empty.sum()))] = True
    return draws


def _categorical(rng: np.random.Generator, dist: dict[str, float], n: int) -> np.ndarray:
    labels = list(dist)
    p = np.array([dist[k] for k in labels], dtype=float)
    p = p / p.sum()
    return rng.choice(labels, size=n, p=p)


def _sample_kind(
    rng: np.random.Generator, vocab: Vocab, priors: Priors, kind: str, window_months: int
) -> LatentSet:
    genres = vocab.attributes["genres"]
    formats = vocab.attributes["formats"]
    territories = vocab.attributes["territories"]
    languages = vocab.attributes["languages"]
    n_aud, n_tone = len(vocab.attributes["audience_segments"]), len(vocab.attributes["tone_tags"])

    parts: list[dict] = []
    for eid, e in priors.entities.items():
        n = e.profiles if kind == "profile" else e.opportunities
        type_dist = e.profile_types if kind == "profile" else e.opportunity_types
        prefix = "p" if kind == "profile" else "o"
        agent_ids = np.array([f"{eid}-a{i:02d}" for i in range(e.agents)])
        age_band = None
        stage = rng.beta(*e.stage_beta, size=n)
        if kind == "profile":
            age_band = rng.choice(vocab.sensitive["age_band"], size=n)
            # deliberate, mild age -> stage dependency (bias-audit confound)
            band_rank = np.array(
                [vocab.sensitive["age_band"].index(b) for b in age_band], dtype=float
            )
            band_rank = (band_rank - band_rank.mean()) / max(band_rank.std(), 1e-9)
            stage = np.clip(stage + AGE_STAGE_SHIFT * band_rank, 0.0, 1.0)
        avail_start = rng.uniform(0, window_months, size=n)
        avail_len = rng.uniform(*AVAILABILITY_LENGTH_MONTHS, size=n)
        parts.append(
            {
                "ids": np.array([f"{prefix}-{eid}-{i:05d}" for i in range(n)]),
                "entity_ids": np.full(n, eid),
                "types": _categorical(rng, type_dist, n),
                "owner_agent_ids": rng.choice(agent_ids, size=n),
                "z_genre": _dirichlet(rng, _genre_alpha(e.genre_affinity, genres), n),
                "z_audience": _dirichlet(rng, np.full(n_aud, AUDIENCE_CONCENTRATION), n),
                "z_tone": _dirichlet(rng, np.full(n_tone, TONE_CONCENTRATION), n),
                "z_format": _multi_hot(rng, n, formats, e.format_prob, 0.03),
                "z_territory": _multi_hot(
                    rng, n, territories, TERRITORY_BASE_PROB, TERRITORY_OTHER_PROB
                ),
                "z_language": _multi_hot(
                    rng, n, languages, LANGUAGE_BASE_PROB, LANGUAGE_OTHER_PROB
                ),
                "z_stage": stage,
                "z_budget": rng.beta(*e.budget_beta, size=n),
                "z_avail": np.column_stack([avail_start, avail_start + avail_len]),
                "z_prestige": rng.beta(2.0, 3.0, size=n),
                "z_network": rng.beta(2.0, 2.0, size=n),
                "z_momentum": rng.beta(2.0, 2.0, size=n),
                "z_voice": rng.integers(0, len(vocab.voice), size=n),
                "gender": rng.choice(vocab.sensitive["gender"], size=n)
                if kind == "profile"
                else None,
                "ethnicity_proxy": rng.choice(vocab.sensitive["ethnicity_proxy"], size=n)
                if kind == "profile"
                else None,
                "age_band": age_band,
            }
        )

    def cat(key: str) -> np.ndarray:
        return np.concatenate([p[key] for p in parts])

    sensitive = {}
    if kind == "profile":
        sensitive = {k: cat(k) for k in ("gender", "ethnicity_proxy", "age_band")}
    return LatentSet(
        kind=kind,
        ids=cat("ids"),
        entity_ids=cat("entity_ids"),
        types=cat("types"),
        owner_agent_ids=cat("owner_agent_ids"),
        z_genre=cat("z_genre"),
        z_audience=cat("z_audience"),
        z_tone=cat("z_tone"),
        z_format=cat("z_format"),
        z_territory=cat("z_territory"),
        z_language=cat("z_language"),
        z_stage=cat("z_stage"),
        z_budget=cat("z_budget"),
        z_avail=cat("z_avail"),
        z_prestige=cat("z_prestige"),
        z_network=cat("z_network"),
        z_momentum=cat("z_momentum"),
        z_voice=cat("z_voice"),
        sensitive=sensitive,
    )


def sample_latents(
    vocab: Vocab, priors: Priors, seed: int | None = None
) -> tuple[LatentSet, LatentSet]:
    """Sample (profiles, opportunities) latent sets. Deterministic for a given seed."""
    seed = int(priors.global_["seed"]) if seed is None else seed
    rng = np.random.default_rng(seed)
    window = int(priors.global_["window_months"])
    profiles = _sample_kind(rng, vocab, priors, "profile", window)
    opportunities = _sample_kind(rng, vocab, priors, "opportunity", window)
    return profiles, opportunities
