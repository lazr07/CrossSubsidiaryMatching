"""Schema constraints hold (pytest version of scripts/check_schema.py)."""

import sqlite3
from pathlib import Path

import pytest

SCHEMA = Path(__file__).resolve().parents[1] / "src" / "csm" / "db" / "schema.sql"

VALID_PROFILE = (
    "p1", "UTA", "a1", "talent", "Test Talent", "2024-01-01",
    '["feature"]', '["thriller"]', '["18-34"]', '["US"]', '["dark"]', '["en"]',
    3, 3, None, None, "A short biography.", "2026-01-01", "synthetic", 1,
)


@pytest.fixture
def con():
    c = sqlite3.connect(":memory:")
    c.executescript(SCHEMA.read_text(encoding="utf-8"))
    c.execute("INSERT INTO entity VALUES ('UTA','United Talent Agency','core',1,'internal')")
    c.execute("INSERT INTO agent VALUES ('a1','UTA','Agent One','agent',1)")
    c.execute("INSERT INTO profile VALUES (" + ",".join("?" * 20) + ")", VALID_PROFILE)
    return c


def test_all_tables_present(con):
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    expected = {"entity", "profile", "profile_sensitive", "opportunity", "deal", "match_review"}
    assert expected <= tables


def test_malformed_json_rejected(con):
    bad = list(VALID_PROFILE)
    bad[0], bad[6] = "p2", "not json"
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO profile VALUES (" + ",".join("?" * 20) + ")", bad)


def test_foreign_key_enforced(con):
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO profile_sensitive VALUES ('nope','f','x','30-39','synthetic')")


def test_enum_enforced(con):
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO entity VALUES ('X','Bad','made_up_type',1,'none')")


def test_music_opportunity_type_accepted(con):
    con.execute(
        "INSERT INTO opportunity VALUES ('o1','UTA','a1','sync_licensing','T','2026-01-01','open',"
        "'[\"sync\"]','[\"pop\"]','[\"18-34\"]','[\"US\"]','[\"aspirational\"]','[\"en\"]',"
        "NULL,3,NULL,NULL,NULL,'advert','brief','synthetic')"
    )
    assert con.execute("SELECT COUNT(*) FROM opportunity").fetchone()[0] == 1
