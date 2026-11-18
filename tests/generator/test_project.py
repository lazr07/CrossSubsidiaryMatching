"""S1-4: observable projection applies the Section 5 rules and leaks no hidden latent."""

import numpy as np
import pytest

from csm.generator.config import load_priors, load_vocab
from csm.generator.latent import sample_latents
from csm.generator.project import NoiseConfig, project_opportunities, project_profiles

HIDDEN = ("z_prestige", "z_network", "z_momentum", "z_voice")


@pytest.fixture(scope="module")
def world():
    vocab = load_vocab()
    priors = load_priors(vocab=vocab)
    profiles, opps = sample_latents(vocab, priors, seed=5)
    noise = NoiseConfig.from_global(priors.global_)
    pf, sens = project_profiles(profiles, vocab, noise, seed=5)
    of = project_opportunities(opps, vocab, noise, seed=5)
    return vocab, profiles, opps, noise, pf, sens, of


def test_columns_and_shapes(world):
    vocab, profiles, opps, _, pf, sens, of = world
    assert len(pf) == len(profiles) and len(sens) == len(profiles) and len(of) == len(opps)
    assert "profile_id" in pf and "gender" not in pf and "gender" in sens
    assert pf["genres"].map(len).eq(3).all() and pf["tone_tags"].map(len).eq(2).all()
    assert pf["career_stage"].between(1, 5).all() and of["budget_band"].between(1, 5).all()
    assert not any(c.startswith("z_") for c in list(pf) + list(of) + list(sens))


def test_values_are_in_vocabulary(world):
    vocab, _, _, _, pf, _, of = world
    for col in ("genres", "formats", "territories", "languages"):
        allowed = set(vocab.attributes[col])
        assert all(set(v) <= allowed for v in pf[col]) and all(set(v) <= allowed for v in of[col])
    assert of.loc[of.opportunity_type == "sync_licensing", "sync_media_type"].notna().all()
    assert of.loc[of.opportunity_type == "brand_campaign", "brand_category"].notna().all()
    assert of.loc[of.opportunity_type == "casting", "brand_category"].isna().all()


def test_noise_rates_are_as_configured(world):
    vocab, profiles, _, noise, pf, _, _ = world
    genres = vocab.attributes["genres"]
    true_top = [[genres[i] for i in row] for row in np.argsort(-profiles.z_genre, axis=1)[:, :3]]
    swapped = np.mean([set(a) != set(b) for a, b in zip(true_top, pf["genres"], strict=True)])
    assert abs(swapped - noise.label_noise) < 0.03
    clean_stage = np.rint(1 + 4 * profiles.z_stage).astype(int)
    shifted = np.mean(pf["career_stage"].to_numpy() != clean_stage)
    assert 0.5 * noise.ordinal_noise < shifted <= noise.ordinal_noise + 0.01
    unknown = pf["availability_start_m"].isna().mean()
    assert abs(unknown - noise.unknown_availability) < 0.03


def test_multi_hot_never_empty(world):
    _, _, _, _, pf, _, of = world
    for frame in (pf, of):
        for col in ("formats", "territories", "languages"):
            assert frame[col].map(len).gt(0).all()


def test_hidden_latents_do_not_leak(world):
    """Design note check 2: no observable column correlates with a hidden latent."""
    _, profiles, _, _, pf, _, _ = world
    numeric = {
        "career_stage": pf["career_stage"].to_numpy(float),
        "budget_band": pf["budget_band"].to_numpy(float),
        "n_formats": pf["formats"].map(len).to_numpy(float),
        "n_territories": pf["territories"].map(len).to_numpy(float),
    }
    for hidden in ("z_prestige", "z_network", "z_momentum"):
        z = getattr(profiles, hidden)
        for name, col in numeric.items():
            r = abs(np.corrcoef(z, col)[0, 1])
            assert r < 0.3, f"{hidden} leaks into {name}: r={r:.2f}"


def test_projection_is_reproducible(world):
    vocab, profiles, _, noise, pf, _, _ = world
    again, _ = project_profiles(profiles, vocab, noise, seed=5)
    assert again.equals(pf)
