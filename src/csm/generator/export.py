"""Assemble every table, write CSVs and load a SQLite database via schema.sql (Section 7, 10)."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from csm.evaluation.splits import temporal_split
from csm.generator.compatibility import load_sealed, sample_deals
from csm.generator.config import Priors, Vocab, load_priors, load_vocab
from csm.generator.latent import sample_latents
from csm.generator.oracle import calibrate
from csm.generator.project import NoiseConfig, project_opportunities, project_profiles
from csm.generator.text import bios, briefs
from csm.generator.timeline import (
    DEAL_LAG_MONTHS,
    assign_dates,
    candidate_mask,
    sample_exclusivity,
    to_iso,
)

SCHEMA = Path(__file__).resolve().parents[1] / "db" / "schema.sql"
JSON_COLS = ("formats", "genres", "audience_segments", "tone_tags", "territories", "languages")
TABLES = (
    "entity", "agent", "entity_policy", "profile", "profile_sensitive", "exclusivity",
    "opportunity", "deal",
)


def scaled_priors(priors: Priors, scale: float) -> Priors:
    """Shrink every entity's volumes by `scale` (for fast tests); 1.0 is the full dataset."""
    if scale == 1.0:
        return priors
    ents = {
        k: replace(e, profiles=max(20, int(e.profiles * scale)),
                   opportunities=max(5, int(e.opportunities * scale)))
        for k, e in priors.entities.items()
    }
    return replace(priors, entities=ents)


@dataclass
class World:
    """In-memory generation artefacts kept for calibration; never exported."""

    profiles: object
    opps: object
    profile_frame: pd.DataFrame
    opp_frame: pd.DataFrame
    mask: np.ndarray
    formats: tuple[str, ...]


def build_tables(
    vocab: Vocab, priors: Priors, seed: int
) -> tuple[dict[str, pd.DataFrame], dict, World]:
    t0 = time.perf_counter()
    g = priors.global_
    origin = date.fromisoformat(str(g["origin_date"]))
    noise = NoiseConfig.from_global(g)
    formats = vocab.attributes["formats"]

    profiles, opps = sample_latents(vocab, priors, seed=seed)
    pf, sens = project_profiles(profiles, vocab, noise, seed=seed + 1)
    of = project_opportunities(opps, vocab, noise, seed=seed + 2)
    tl = assign_dates(profiles, opps, origin, seed=seed + 3)
    excl = sample_exclusivity(pf, vocab, priors, tl, seed=seed + 4)
    mask = candidate_mask(pf, of, excl, priors, tl)
    deals = sample_deals(
        profiles, opps, mask, formats, seed=seed + 5,
        max_deals=int(g["max_deals_per_opportunity"]),
        declined_per_opportunity=int(g["declined_per_opportunity"]),
    )
    pf["bio_text"] = bios(profiles, pf, vocab, seed + 6)
    of["brief_text"] = briefs(opps, of, vocab, seed + 7)

    # ---- entity, agent, policy
    entity = pd.DataFrame(
        [
            {
                "entity_id": e.entity_id, "name": e.name,
                "relationship_type": e.relationship_type,
                "onboarding_phase": e.onboarding_phase,
                "data_sharing_basis": e.data_sharing_basis,
            }
            for e in priors.entities.values()
        ]
    )
    agent = pd.DataFrame(
        [
            {"agent_id": f"{eid}-a{i:02d}", "entity_id": eid,
             "display_name": f"Agent {eid} {i:02d}", "role": "agent", "active": 1}
            for eid, e in priors.entities.items() for i in range(e.agents)
        ]
    )
    policy = pd.DataFrame(
        [
            {"viewer_entity_id": v, "target_entity_id": t, "allowed": 1, "basis": "synthetic"}
            for v, targets in priors.policy.items() for t in targets
        ]
    )

    # ---- profile
    profile = pd.DataFrame(
        {
            "profile_id": pf.profile_id,
            "owning_entity_id": pf.owning_entity_id,
            "owning_agent_id": pf.owning_agent_id,
            "profile_type": pf.profile_type,
            "display_name": [b.split(" is ")[0] for b in pf.bio_text],
            "first_seen_date": to_iso(origin, tl.first_seen_m),
            **{c: pf[c].map(json.dumps) for c in JSON_COLS},
            "career_stage": pf.career_stage.astype(int),
            "budget_band": pf.budget_band.astype(int),
            "availability_start": to_iso(origin, pf.availability_start_m.to_numpy()),
            "availability_end": to_iso(origin, pf.availability_end_m.to_numpy()),
            "bio_text": pf.bio_text,
            "bio_last_updated": to_iso(origin, tl.first_seen_m),
            "source_system": "synthetic",
            "record_version": 1,
        }
    )
    exclusivity = pd.DataFrame(
        {
            "exclusivity_id": excl.exclusivity_id,
            "profile_id": excl.profile_id,
            "constraint_type": excl.constraint_type,
            "constraint_value": excl.constraint_value,
            "start_date": to_iso(origin, excl.start_m.to_numpy()),
            "end_date": to_iso(origin, excl.end_m.to_numpy()),
        }
    ) if len(excl) else pd.DataFrame(columns=[
        "exclusivity_id", "profile_id", "constraint_type", "constraint_value",
        "start_date", "end_date",
    ])

    # ---- deal
    closed = deals.outcome == "closed"
    lag = np.random.default_rng(seed + 8).uniform(*DEAL_LAG_MONTHS, size=len(deals.outcome))
    deal_m = tl.created_m[deals.opp_idx] + lag
    deal = pd.DataFrame(
        {
            "deal_id": [f"d-{k:06d}" for k in range(len(deals.outcome))],
            "opportunity_id": of.opportunity_id.to_numpy()[deals.opp_idx],
            "profile_id": pf.profile_id.to_numpy()[deals.prof_idx],
            "deal_date": to_iso(origin, deal_m),
            "outcome": deals.outcome,
            "source_entity_id": of.owning_entity_id.to_numpy()[deals.opp_idx],
            "target_entity_id": pf.owning_entity_id.to_numpy()[deals.prof_idx],
            "discovered_via": "unknown",
        }
    )

    # ---- opportunity
    has_closed = np.zeros(len(of), dtype=bool)
    has_closed[np.unique(deals.opp_idx[closed])] = True
    opportunity = pd.DataFrame(
        {
            "opportunity_id": of.opportunity_id,
            "owning_entity_id": of.owning_entity_id,
            "owning_agent_id": of.owning_agent_id,
            "opportunity_type": of.opportunity_type,
            "title": [b.split(":")[0] for b in of.brief_text],
            "created_date": to_iso(origin, tl.created_m),
            "status": np.where(has_closed, "closed", "open"),
            **{c: of[c].map(json.dumps) for c in JSON_COLS},
            "career_stage_target": of.career_stage_target.astype(object).where(
                of.career_stage_target.notna(), None
            ),
            "budget_band": of.budget_band.astype(int),
            "window_start": to_iso(origin, of.window_start_m.to_numpy()),
            "window_end": to_iso(origin, of.window_end_m.to_numpy()),
            "brand_category": of.brand_category.astype(object).where(
                of.brand_category.notna(), None
            ),
            "sync_media_type": of.sync_media_type.astype(object).where(
                of.sync_media_type.notna(), None
            ),
            "brief_text": of.brief_text,
            "source_system": "synthetic",
        }
    )

    entity.attrs["origin"] = origin.isoformat()
    tables = {
        "entity": entity, "agent": agent, "entity_policy": policy, "profile": profile,
        "profile_sensitive": sens, "exclusivity": exclusivity, "opportunity": opportunity,
        "deal": deal,
    }
    manifest = {
        "seed": seed,
        "origin_date": origin.isoformat(),
        "counts": {k: int(len(v)) for k, v in tables.items()},
        "closed_deals": int(closed.sum()),
        "deals_per_opportunity": round(deals.deals_per_opportunity, 3),
        "candidate_pairs": int(mask.sum()),
        "intercept_b": round(deals.intercept, 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    world = World(profiles, opps, pf, of, mask, formats)
    return tables, manifest, world


def run_calibration(tables: dict[str, pd.DataFrame], world: World, seed: int) -> dict:
    """Design note check 4: oracle ceiling and random floor on the temporal split."""
    origin = date.fromisoformat(tables["entity"].attrs.get("origin", "2024-01-01"))
    split = temporal_split(tables["profile"], tables["deal"], origin)
    res = calibrate(
        world.profiles, world.opps, world.profile_frame, world.opp_frame, world.mask,
        split, load_sealed(), world.formats, seed=seed + 9,
    )
    return {
        "split_date": split.split_date,
        "test_queries": res.n_queries,
        "mean_candidates_per_query": round(res.mean_candidates, 1),
        "oracle_recall_at_10": round(res.oracle_recall_at_10, 3),
        "random_recall_at_10": round(res.random_recall_at_10, 3),
        "within_band": res.within_band,
    }


def write_outputs(tables: dict[str, pd.DataFrame], manifest: dict, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        tables[name].to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    db_path = out / "synthetic.db"
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    try:
        con.executescript(SCHEMA.read_text(encoding="utf-8"))
        for name in TABLES:
            df = tables[name].astype(object).where(tables[name].notna(), None)
            assert name in TABLES  # identifiers are code constants, values are parameterised
            cols = ",".join(df.columns)
            qs = ",".join("?" * len(df.columns))
            sql = f"INSERT INTO {name} ({cols}) VALUES ({qs})"  # noqa: S608  # nosec B608
            con.executemany(sql, df.itertuples(index=False))
        con.commit()
    finally:
        con.close()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return db_path


def generate(seed: int, out: Path, scale: float = 1.0, calibration: bool = True) -> dict:
    vocab = load_vocab()
    priors = scaled_priors(load_priors(vocab=vocab), scale)
    tables, manifest, world = build_tables(vocab, priors, seed)
    manifest["scale"] = scale
    if calibration:
        manifest["calibration"] = run_calibration(tables, world, seed)
    write_outputs(tables, manifest, out)
    return manifest
