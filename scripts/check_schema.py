"""Build the harmonised schema in a temporary SQLite database and prove its constraints hold.

Run from the repository root:
    python scripts/check_schema.py

Exit code 0 means every check passed. Any failure prints the reason and exits 1.
"""
import sqlite3
import sys
from pathlib import Path

SCHEMA = Path(__file__).resolve().parents[1] / "src" / "db" / "schema.sql"

VALID_PROFILE = (
    "p1", "UTA", "a1", "talent", "Test Talent", "2024-01-01",
    '["feature"]', '["thriller"]', '["18-34"]', '["US"]', '["dark"]', '["en"]',
    3, 3, None, None, "A short biography.", "2026-01-01", "synthetic", 1,
)


def main() -> int:
    failures = []
    con = sqlite3.connect(":memory:")
    con.executescript(SCHEMA.read_text(encoding="utf-8"))

    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    expected = {
        "entity", "agent", "entity_policy", "profile", "profile_sensitive", "profile_visibility",
        "exclusivity", "opportunity", "deal", "embedding", "sentence_embedding",
        "ranking_config", "match_review", "audit_log",
    }
    missing = expected - tables
    if missing:
        failures.append(f"missing tables: {sorted(missing)}")

    con.execute("INSERT INTO entity VALUES ('UTA','United Talent Agency','core',1,'internal')")
    con.execute("INSERT INTO agent VALUES ('a1','UTA','Agent One','agent',1)")
    con.execute("INSERT INTO profile VALUES (" + ",".join("?" * 20) + ")", VALID_PROFILE)

    # 1. Malformed JSON in a set field must be rejected.
    bad = list(VALID_PROFILE)
    bad[0], bad[6] = "p2", "not json"
    try:
        con.execute("INSERT INTO profile VALUES (" + ",".join("?" * 20) + ")", bad)
        failures.append("malformed JSON in profile.formats was accepted")
    except sqlite3.IntegrityError:
        pass

    # 2. Foreign keys must be enforced.
    try:
        con.execute("INSERT INTO profile_sensitive VALUES ('does-not-exist','f','x','30-39','synthetic')")
        failures.append("foreign key on profile_sensitive was not enforced")
    except sqlite3.IntegrityError:
        pass

    # 3. Enumerated values must be enforced.
    try:
        con.execute("INSERT INTO entity VALUES ('X','Bad','made_up_type',1,'none')")
        failures.append("invalid relationship_type was accepted")
    except sqlite3.IntegrityError:
        pass

    if failures:
        print("SCHEMA CHECK FAILED")
        for f in failures:
            print(" -", f)
        return 1
    print(f"Schema check passed: {len(tables)} tables created, constraints enforced.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
