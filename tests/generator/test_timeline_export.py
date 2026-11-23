"""S1-6: dates, candidate mask, export to CSV and SQLite; design note checks 3 and 5."""

import hashlib
import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from csm.generator.export import TABLES, generate

SCALE = 0.05


@pytest.fixture(scope="module")
def out(tmp_path_factory) -> tuple[Path, dict]:
    d = tmp_path_factory.mktemp("synthetic")
    manifest = generate(seed=42, out=d, scale=SCALE)
    return d, manifest


def test_outputs_exist_and_counts_match_manifest(out):
    d, m = out
    for name in TABLES:
        assert (d / f"{name}.csv").exists()
        assert len(pd.read_csv(d / f"{name}.csv")) == m["counts"][name]
    assert (d / "synthetic.db").exists() and (d / "manifest.json").exists()
    assert m["counts"]["profile"] >= 400 and m["counts"]["deal"] > 0


def test_sqlite_loaded_with_constraints_on(out):
    d, m = out
    con = sqlite3.connect(d / "synthetic.db")
    con.execute("PRAGMA foreign_keys = ON")
    for name in TABLES:
        assert con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] == m["counts"][name]
    assert con.execute("PRAGMA foreign_key_check").fetchall() == []
    sens_cols = {r[1] for r in con.execute("PRAGMA table_info(profile)")}
    assert "gender" not in sens_cols
    con.close()


def test_temporal_integrity(out):
    """Check 3: every deal postdates both the profile and the opportunity."""
    d, _ = out
    deal = pd.read_csv(d / "deal.csv")
    prof = pd.read_csv(d / "profile.csv").set_index("profile_id")
    opp = pd.read_csv(d / "opportunity.csv").set_index("opportunity_id")
    assert (deal.deal_date > prof.loc[deal.profile_id, "first_seen_date"].to_numpy()).all()
    assert (deal.deal_date > opp.loc[deal.opportunity_id, "created_date"].to_numpy()).all()


def test_policy_and_exclusivity_respected(out):
    d, _ = out
    deal = pd.read_csv(d / "deal.csv")
    policy = pd.read_csv(d / "entity_policy.csv")
    allowed = set(zip(policy.viewer_entity_id, policy.target_entity_id, strict=True))
    pairs = zip(deal.source_entity_id, deal.target_entity_id, strict=True)
    assert all(p in allowed for p in pairs)
    excl = pd.read_csv(d / "exclusivity.csv")
    rep = excl[excl.constraint_type == "representation"]
    cross = deal[deal.source_entity_id != deal.target_entity_id]
    opp = pd.read_csv(d / "opportunity.csv").set_index("opportunity_id")
    for x in rep.itertuples():
        hits = cross[cross.profile_id == x.profile_id]
        created = opp.loc[hits.opportunity_id, "created_date"]
        assert not ((created >= x.start_date) & (created <= x.end_date)).any()


def test_deal_outcomes_and_status(out):
    d, m = out
    deal = pd.read_csv(d / "deal.csv")
    opp = pd.read_csv(d / "opportunity.csv")
    assert set(deal.outcome) <= {"closed", "pitched_declined"}
    closed_ids = set(deal.loc[deal.outcome == "closed", "opportunity_id"])
    assert set(opp.loc[opp.status == "closed", "opportunity_id"]) == closed_ids
    assert deal.groupby("opportunity_id").apply(
        lambda g: (g.outcome == "closed").sum(), include_groups=False
    ).max() <= 3
    assert abs(m["deals_per_opportunity"] - 1.2) < 0.5


def test_reproducible_byte_identical(tmp_path):
    """Check 5: same seed gives byte-identical CSV exports."""
    a, b = tmp_path / "a", tmp_path / "b"
    generate(seed=7, out=a, scale=SCALE)
    generate(seed=7, out=b, scale=SCALE)
    for name in TABLES:
        ha = hashlib.sha256((a / f"{name}.csv").read_bytes()).hexdigest()
        hb = hashlib.sha256((b / f"{name}.csv").read_bytes()).hexdigest()
        assert ha == hb, name


def test_json_columns_parse_and_nulls_are_as_designed(out):
    d, _ = out
    prof = pd.read_csv(d / "profile.csv")
    assert all(isinstance(json.loads(v), list) and json.loads(v) for v in prof.genres)
    assert 0.1 < prof.availability_start.isna().mean() < 0.3
