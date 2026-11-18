"""S1-2: latent sampling has the right shapes, respects priors, and is reproducible."""

import numpy as np
import pytest

from csm.generator.config import load_priors, load_vocab
from csm.generator.latent import AGE_STAGE_SHIFT, sample_latents


@pytest.fixture(scope="module")
def latents():
    vocab = load_vocab()
    priors = load_priors(vocab=vocab)
    return vocab, priors, *sample_latents(vocab, priors, seed=7)


def test_shapes_match_design_note(latents):
    vocab, priors, profiles, opps = latents
    assert len(profiles) == 10_000 and len(opps) == 2_000
    assert profiles.z_genre.shape == (10_000, len(vocab.attributes["genres"]))
    assert profiles.z_audience.shape[1] == len(vocab.attributes["audience_segments"])
    assert profiles.z_format.shape[1] == len(vocab.attributes["formats"])
    assert profiles.z_avail.shape == (10_000, 2)
    assert set(profiles.sensitive) == {"gender", "ethnicity_proxy", "age_band"}
    assert opps.sensitive == {}


def test_simplexes_sum_to_one_and_reals_in_unit_interval(latents):
    _, _, profiles, _ = latents
    for z in (profiles.z_genre, profiles.z_audience, profiles.z_tone):
        assert np.allclose(z.sum(axis=1), 1.0)
    for z in (profiles.z_stage, profiles.z_budget, profiles.z_prestige, profiles.z_network):
        assert z.min() >= 0.0 and z.max() <= 1.0
    assert (profiles.z_avail[:, 1] > profiles.z_avail[:, 0]).all()


def test_multi_hot_never_empty(latents):
    _, _, profiles, opps = latents
    for ls in (profiles, opps):
        for z in (ls.z_format, ls.z_territory, ls.z_language):
            assert z.any(axis=1).all()


def test_entity_priors_shape_the_latents(latents):
    vocab, _, profiles, _ = latents
    genres = vocab.attributes["genres"]
    klutch = profiles.entity_ids == "KLUTCH"
    music = profiles.entity_ids == "MUSIC"
    sports_mass = profiles.z_genre[klutch][:, genres.index("sports")].mean()
    pop_mass = profiles.z_genre[music][:, genres.index("pop")].mean()
    assert sports_mass > 0.3 and pop_mass > 0.15
    assert set(profiles.types[klutch]) == {"athlete"}
    assert set(profiles.types[music]) == {"artist"}


def test_age_stage_confound_is_present_and_mild(latents):
    vocab, _, profiles, _ = latents
    ranks = np.array([vocab.sensitive["age_band"].index(b) for b in profiles.sensitive["age_band"]])
    r = np.corrcoef(ranks, profiles.z_stage)[0, 1]
    assert 0.1 < r < 0.5, f"confound correlation {r:.3f} outside intended band"
    assert AGE_STAGE_SHIFT > 0


def test_reproducible_for_same_seed_and_different_otherwise():
    vocab = load_vocab()
    priors = load_priors(vocab=vocab)
    a, _ = sample_latents(vocab, priors, seed=11)
    b, _ = sample_latents(vocab, priors, seed=11)
    c, _ = sample_latents(vocab, priors, seed=12)
    assert np.array_equal(a.z_genre, b.z_genre) and (a.ids == b.ids).all()
    assert not np.array_equal(a.z_genre, c.z_genre)
