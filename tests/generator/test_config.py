"""S1-1: vocabulary and priors load, and disagree with the schema loudly."""

from pathlib import Path

import pytest

from csm.generator import config
from csm.generator.config import ConfigError, load_priors, load_vocab, schema_check_values


def test_vocab_loads_and_matches_schema():
    v = load_vocab()
    assert "artist" in v.profile_types
    assert "sync_licensing" in v.opportunity_types
    assert set(v.opportunity_types) == set(schema_check_values("opportunity_type"))
    assert len(v.attributes["genres"]) == 23


def test_priors_load_and_sum_to_expected_volumes():
    p = load_priors()
    assert sum(e.profiles for e in p.entities.values()) == 10_000
    assert sum(e.opportunities for e in p.entities.values()) == 2_000
    assert "UTA" in p.policy["CBG"] and "CBG" not in p.policy["KLUTCH"]


def test_vocab_mismatch_with_schema_is_rejected(tmp_path: Path):
    src = (config._HERE / "vocab.toml").read_text(encoding="utf-8")
    bad = src.replace('"artist"', '"wizard"')
    path = tmp_path / "vocab.toml"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ConfigError, match="profile_type"):
        load_vocab(path)


def test_priors_unknown_genre_is_rejected(tmp_path: Path):
    src = (config._HERE / "priors.toml").read_text(encoding="utf-8")
    bad = src.replace("sports = 4", "polka = 4")
    path = tmp_path / "priors.toml"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ConfigError, match="polka"):
        load_priors(path)


def test_priors_probabilities_must_sum_to_one(tmp_path: Path):
    bad = (config._HERE / "priors.toml").read_text(encoding="utf-8").replace(
        "profile_types = { athlete = 1.0 }", "profile_types = { athlete = 0.5 }"
    )
    path = tmp_path / "priors.toml"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ConfigError, match="sum to 1"):
        load_priors(path)


def test_missing_file_gives_clear_error(tmp_path: Path):
    with pytest.raises(ConfigError, match="not found"):
        load_vocab(tmp_path / "nope.toml")
