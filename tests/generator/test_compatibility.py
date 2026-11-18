"""S1-3: the compatibility function behaves as designed and deal sampling calibrates."""

import numpy as np
import pytest

from csm.generator.compatibility import (
    SealedConfig,
    compatibility,
    component_scores,
    load_sealed,
    sample_deals,
    solve_intercept,
)
from csm.generator.config import load_priors, load_vocab
from csm.generator.latent import sample_latents


@pytest.fixture(scope="module")
def world():
    vocab = load_vocab()
    priors = load_priors(vocab=vocab)
    profiles, opps = sample_latents(vocab, priors, seed=3)
    return vocab, profiles, opps, load_sealed()


def test_sealed_config_is_well_formed(world):
    _, _, _, cfg = world
    assert set(cfg.weights) >= {"genre", "format", "prestige", "network"}
    assert abs(sum(cfg.weights.values()) - 1.0) < 1e-6
    assert cfg.sigma >= 0 and cfg.slope > 0 and cfg.target_rate > 0


def test_component_scores_are_unit_interval(world):
    vocab, profiles, opps, _ = world
    s = component_scores(profiles, opps, 0, vocab.attributes["formats"])
    for k, v in s.items():
        assert v.shape == (len(profiles),), k
        assert v.min() >= -1e-9 and v.max() <= 1 + 1e-9, k


def test_sync_opportunities_ignore_territory(world):
    vocab, profiles, opps, _ = world
    j = int(np.flatnonzero(opps.types == "sync_licensing")[0])
    s = component_scores(profiles, opps, j, vocab.attributes["formats"])
    assert not s["territory"].any()


def test_cross_entity_interaction_rewards_network(world):
    vocab, profiles, opps, cfg = world
    j = 0
    formats = vocab.attributes["formats"]
    without = SealedConfig(
        weights=cfg.weights,
        interactions={**cfg.interactions, "network_if_cross_entity": 0.0},
        sigma=cfg.sigma,
        slope=cfg.slope,
        target_rate=cfg.target_rate,
    )
    diff = compatibility(profiles, opps, j, cfg, formats) - compatibility(
        profiles, opps, j, without, formats
    )
    s = component_scores(profiles, opps, j, formats)
    cross = profiles.entity_ids != opps.entity_ids[j]
    expected = cfg.interactions["network_if_cross_entity"] * s["network"] * cross
    assert np.allclose(diff, expected)
    assert diff[~cross].max() == 0.0 and diff[cross].min() >= 0.0


def test_noise_free_f_is_deterministic(world):
    vocab, profiles, opps, cfg = world
    a = compatibility(profiles, opps, 5, cfg, vocab.attributes["formats"])
    b = compatibility(profiles, opps, 5, cfg, vocab.attributes["formats"])
    assert np.array_equal(a, b)


def test_intercept_solver_hits_target():
    rng = np.random.default_rng(0)
    f_sample = [rng.normal(0.5, 0.1, size=500) for _ in range(20)]
    b = solve_intercept(f_sample, slope=14.0, target_rate=1.2)
    rate = np.mean([(1 / (1 + np.exp(-(14.0 * f + b)))).sum() for f in f_sample])
    assert abs(rate - 1.2) < 1e-3


def test_deal_sampling_calibrates_and_caps(world):
    vocab, profiles, opps, cfg = world
    n_opp = 200
    fields = {k: (v[:n_opp] if isinstance(v, np.ndarray) else v) for k, v in vars(opps).items()}
    sub = type(opps)(**fields)
    mask = np.ones((n_opp, len(profiles)), dtype=bool)
    ds = sample_deals(profiles, sub, mask, vocab.attributes["formats"], seed=1, cfg=cfg)
    assert 0.8 <= ds.deals_per_opportunity <= 1.6, ds.deals_per_opportunity
    closed = ds.outcome == "closed"
    per_opp = np.bincount(ds.opp_idx[closed], minlength=n_opp)
    assert per_opp.max() <= 3
    declined = np.bincount(ds.opp_idx[~closed], minlength=n_opp)
    assert declined.max() <= 2 and declined.min() >= 1
    pairs = set(zip(ds.opp_idx.tolist(), ds.prof_idx.tolist(), strict=True))
    assert len(pairs) == len(ds.opp_idx)
