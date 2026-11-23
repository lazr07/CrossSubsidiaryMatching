"""S1-8 / design note check 4: oracle ceiling in band, random floor below it, at full scale."""

import pytest

from csm.generator.config import load_priors, load_vocab
from csm.generator.export import build_tables, run_calibration
from csm.generator.oracle import ORACLE_BAND, RANDOM_CEILING


@pytest.fixture(scope="module")
def calibration():
    vocab = load_vocab()
    priors = load_priors(vocab=vocab)
    tables, _, world = build_tables(vocab, priors, seed=42)
    return run_calibration(tables, world, seed=42)


def test_enough_test_queries(calibration):
    assert calibration["test_queries"] >= 300


def test_oracle_within_band(calibration):
    lo, hi = ORACLE_BAND
    assert lo <= calibration["oracle_recall_at_10"] <= hi, calibration


def test_random_below_floor(calibration):
    assert calibration["random_recall_at_10"] < RANDOM_CEILING, calibration
    assert calibration["within_band"] is True
