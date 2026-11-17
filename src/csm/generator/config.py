"""Load and validate the generator's public configuration (vocab.toml, priors.toml).

The sealed compatibility configuration is NOT loaded here; see compatibility.py.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SCHEMA = _HERE.parent / "db" / "schema.sql"

ATTRIBUTE_FIELDS = (
    "formats", "genres", "audience_segments", "tone_tags", "territories", "languages"
)


class ConfigError(ValueError):
    """Raised when configuration is missing, malformed or inconsistent with the schema."""


@dataclass(frozen=True)
class Vocab:
    profile_types: tuple[str, ...]
    opportunity_types: tuple[str, ...]
    sync_media_types: tuple[str, ...]
    relationship_types: tuple[str, ...]
    attributes: dict[str, tuple[str, ...]]
    brand_categories: tuple[str, ...]
    voice: tuple[str, ...]
    sensitive: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class EntityPrior:
    entity_id: str
    name: str
    relationship_type: str
    onboarding_phase: int
    data_sharing_basis: str
    profiles: int
    opportunities: int
    agents: int
    profile_types: dict[str, float]
    opportunity_types: dict[str, float]
    genre_affinity: dict[str, float]
    format_prob: dict[str, float]
    stage_beta: tuple[float, float]
    budget_beta: tuple[float, float]


@dataclass(frozen=True)
class Priors:
    global_: dict[str, object]
    entities: dict[str, EntityPrior]
    policy: dict[str, tuple[str, ...]]


def _read_toml(path: Path) -> dict:
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"malformed TOML in {path}: {exc}") from exc


def schema_check_values(column: str, schema_path: Path = _SCHEMA) -> tuple[str, ...]:
    """Return the allowed values of a `CHECK (column IN (...))` constraint in schema.sql."""
    text = schema_path.read_text(encoding="utf-8")
    # Accept both `CHECK (col IN (...))` and `CHECK (col IS NULL OR col IN (...))`.
    pattern = re.compile(
        rf"CHECK\s*\((?:\s*{column}\s+IS\s+NULL\s+OR)?\s*{column}\s+IN\s*\(([^)]*)\)", re.S
    )
    m = pattern.search(text)
    if not m:
        raise ConfigError(f"no CHECK constraint for column {column!r} in schema")
    return tuple(v.strip().strip("'") for v in m.group(1).split(","))


def load_vocab(path: Path = _HERE / "vocab.toml") -> Vocab:
    raw = _read_toml(path)
    try:
        vocab = Vocab(
            profile_types=tuple(raw["profile"]["types"]),
            opportunity_types=tuple(raw["opportunity"]["types"]),
            sync_media_types=tuple(raw["opportunity"]["sync_media_types"]),
            relationship_types=tuple(raw["entity"]["relationship_types"]),
            attributes={k: tuple(raw["attributes"][k]) for k in ATTRIBUTE_FIELDS},
            brand_categories=tuple(raw["attributes"]["brand_categories"]),
            voice=tuple(raw["latent"]["voice"]),
            sensitive={k: tuple(v) for k, v in raw["sensitive"].items()},
        )
    except KeyError as exc:
        raise ConfigError(f"vocab.toml missing key {exc}") from exc
    _validate_vocab(vocab)
    return vocab


def _validate_vocab(vocab: Vocab) -> None:
    """Vocabulary must match the schema's CHECK lists exactly, and contain no duplicates."""
    for name, values in (
        ("profile_type", vocab.profile_types),
        ("opportunity_type", vocab.opportunity_types),
        ("relationship_type", vocab.relationship_types),
        ("sync_media_type", vocab.sync_media_types),
    ):
        expected = set(schema_check_values(name))
        if set(values) != expected:
            raise ConfigError(
                f"vocab {name} {sorted(values)} does not match schema CHECK list {sorted(expected)}"
            )
    for k, values in vocab.attributes.items():
        if len(set(values)) != len(values):
            raise ConfigError(f"duplicate values in vocab attribute {k!r}")
        if not values:
            raise ConfigError(f"empty vocab attribute {k!r}")


def load_priors(path: Path = _HERE / "priors.toml", vocab: Vocab | None = None) -> Priors:
    raw = _read_toml(path)
    vocab = vocab or load_vocab()
    try:
        entities: dict[str, EntityPrior] = {}
        for eid, e in raw["entities"].items():
            entities[eid] = EntityPrior(
                entity_id=eid,
                name=e["name"],
                relationship_type=e["relationship_type"],
                onboarding_phase=int(e["onboarding_phase"]),
                data_sharing_basis=e["data_sharing_basis"],
                profiles=int(e["profiles"]),
                opportunities=int(e["opportunities"]),
                agents=int(e["agents"]),
                profile_types=dict(e["profile_types"]),
                opportunity_types=dict(e["opportunity_types"]),
                genre_affinity=dict(e["genre_affinity"]),
                format_prob=dict(e["format_prob"]),
                stage_beta=(float(e["stage_beta"][0]), float(e["stage_beta"][1])),
                budget_beta=(float(e["budget_beta"][0]), float(e["budget_beta"][1])),
            )
        priors = Priors(
            global_=dict(raw["global"]),
            entities=entities,
            policy={k: tuple(v) for k, v in raw["policy"].items()},
        )
    except KeyError as exc:
        raise ConfigError(f"priors.toml missing key {exc}") from exc
    _validate_priors(priors, vocab)
    return priors


def _validate_priors(priors: Priors, vocab: Vocab) -> None:
    for eid, e in priors.entities.items():
        if e.relationship_type not in vocab.relationship_types:
            raise ConfigError(f"{eid}: unknown relationship_type {e.relationship_type!r}")
        for pt in e.profile_types:
            if pt not in vocab.profile_types:
                raise ConfigError(f"{eid}: unknown profile_type {pt!r}")
        for ot in e.opportunity_types:
            if ot not in vocab.opportunity_types:
                raise ConfigError(f"{eid}: unknown opportunity_type {ot!r}")
        for g in e.genre_affinity:
            if g != "other" and g not in vocab.attributes["genres"]:
                raise ConfigError(f"{eid}: unknown genre {g!r} in genre_affinity")
        for f in e.format_prob:
            if f not in vocab.attributes["formats"]:
                raise ConfigError(f"{eid}: unknown format {f!r} in format_prob")
        dists = (("profile_types", e.profile_types), ("opportunity_types", e.opportunity_types))
        for label, dist in dists:
            if abs(sum(dist.values()) - 1.0) > 1e-6:
                raise ConfigError(f"{eid}: {label} probabilities must sum to 1")
    for viewer, targets in priors.policy.items():
        if viewer not in priors.entities:
            raise ConfigError(f"policy: unknown viewer entity {viewer!r}")
        for t in targets:
            if t not in priors.entities:
                raise ConfigError(f"policy: {viewer} references unknown entity {t!r}")
    required = {"seed", "label_noise", "window_months", "origin_date"}
    missing = required - set(priors.global_)
    if missing:
        raise ConfigError(f"priors [global] missing {sorted(missing)}")
