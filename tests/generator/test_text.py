"""S1-5: templated text is in range, carries the text-only latents, and is reproducible."""

import numpy as np
import pytest

from csm.generator.config import load_priors, load_vocab
from csm.generator.latent import sample_latents
from csm.generator.project import NoiseConfig, project_opportunities, project_profiles
from csm.generator.text import BIO_WORDS, BRIEF_WORDS, MOMENTUM, VOICE, bios, briefs


@pytest.fixture(scope="module")
def world():
    vocab = load_vocab()
    priors = load_priors(vocab=vocab)
    profiles, opps = sample_latents(vocab, priors, seed=9)
    noise = NoiseConfig.from_global(priors.global_)
    pf, _ = project_profiles(profiles, vocab, noise, seed=9)
    of = project_opportunities(opps, vocab, noise, seed=9)
    return vocab, profiles, opps, pf, of, bios(profiles, pf, vocab, 9), briefs(opps, of, vocab, 9)


def test_word_counts_in_design_range(world):
    *_, b, r = world
    bw = np.array([len(t.split()) for t in b])
    rw = np.array([len(t.split()) for t in r])
    assert bw.min() >= BIO_WORDS[0] and bw.max() <= BIO_WORDS[1], (bw.min(), bw.max())
    assert rw.min() >= BRIEF_WORDS[0] and rw.max() <= BRIEF_WORDS[1], (rw.min(), rw.max())


def test_voice_latent_is_expressed_in_text(world):
    vocab, profiles, _, _, _, b, _ = world
    for i in range(200):
        bank = VOICE[vocab.voice[int(profiles.z_voice[i])]]
        assert any(phrase in b[i] for phrase in bank), b[i]


def test_momentum_latent_is_expressed_in_text(world):
    _, profiles, _, _, _, b, _ = world
    high = [i for i in range(len(b)) if profiles.z_momentum[i] >= 0.75][:50]
    low = [i for i in range(len(b)) if profiles.z_momentum[i] < 0.45][:50]
    high_bank, low_bank = MOMENTUM[0][1], MOMENTUM[-1][1]
    assert all(any(p in b[i] for p in high_bank) for i in high)
    assert all(any(p in b[i] for p in low_bank) for i in low)
    assert not any(any(p in b[i] for p in low_bank) for i in high)


def test_observable_attributes_appear(world):
    _, _, _, pf, of, b, r = world
    row = pf.iloc[0]
    assert all(g.replace("_", " ") in b[0] or g in b[0] for g in row.genres)
    orow = of.iloc[0]
    assert str(int(orow.window_start_m)) in r[0]


def test_brief_mentions_brand_or_sync_specifics(world):
    _, _, _, _, of, _, r = world
    j = int(of.index[of.opportunity_type == "sync_licensing"][0])
    assert "placement is for" in r[j]
    k = int(of.index[of.opportunity_type == "brand_campaign"][0])
    assert "category" in r[k]


def test_reproducible(world):
    vocab, profiles, _, pf, _, b, _ = world
    assert bios(profiles, pf, vocab, 9) == b
    assert bios(profiles, pf, vocab, 10) != b
