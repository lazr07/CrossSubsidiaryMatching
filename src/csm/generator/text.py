"""Templated text generation, Stage A (design note Section 6).

Biographies (profiles) and briefs (opportunities) are assembled from the
observable attributes plus the two text-only latents, z_momentum and z_voice,
which appear in prose and nowhere else. Names are fictional and generated from
syllables, never drawn from real people or works.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from csm.generator.config import Vocab
from csm.generator.latent import LatentSet

BIO_WORDS = (80, 300)
BRIEF_WORDS = (60, 200)

_SYL_A = (
    "ka", "ri", "mo", "ta", "le", "no", "sa", "vi", "da", "ju", "el", "ora", "ben", "mi"
)
_SYL_B = ("lan", "ress", "ton", "wick", "mere", "ford", "quin", "holt", "vale", "stein", "aro")

HUMAN = {
    "limited_series": "limited series",
    "short_form": "short-form content",
    "live_event": "live events",
    "18-34": "18 to 34 year olds", "25-44": "25 to 44 year olds", "35-54": "35 to 54 year olds",
    "55+": "over-55s", "sports_fans": "sports fans", "mass_market": "a mass-market audience",
    "nonfiction": "non-fiction", "scifi": "science fiction", "hiphop": "hip-hop", "rnb": "R&B",
    "book_to_film": "book-to-screen adaptation", "brand_campaign": "brand campaign",
    "rights_sale": "rights sale", "athlete_crossover": "athlete crossover project",
    "sync_licensing": "sync licence", "artist_brand": "artist brand partnership",
    "US": "the United States", "GB": "the United Kingdom", "CA": "Canada", "AU": "Australia",
    "DE": "Germany", "FR": "France", "ES": "Spain", "IT": "Italy", "BR": "Brazil",
    "MX": "Mexico", "JP": "Japan", "KR": "South Korea",
    "en": "English", "es": "Spanish", "fr": "French", "de": "German", "pt": "Portuguese",
    "ja": "Japanese",
}

STAGE_WORDS = {1: "emerging", 2: "rising", 3: "established", 4: "leading", 5: "marquee"}
BUDGET_WORDS = {
    1: "micro-budget", 2: "modest-budget", 3: "mid-budget", 4: "high-budget", 5: "tentpole"
}

# z_momentum thresholds -> phrase bank (text-only latent)
MOMENTUM = (
    (
        0.75,
        (
            "following a breakout year",
            "on a sharply rising trajectory",
            "with momentum building fast after recent successes",
        ),
    ),
    (
        0.45,
        (
            "with a steady, consistent body of work",
            "maintaining a reliable presence",
            "with a well-paced career to date",
        ),
    ),
    (0.0, ("after a quieter recent period", "with interest having cooled in the last year",
           "looking to re-establish a profile")),
)

# z_voice -> phrase bank (text-only latent)
VOICE = {
    "minimalist": (
        "known for a spare, minimalist sensibility", "favouring restraint and precision"
    ),
    "maximalist": ("known for bold, maximalist work", "drawn to scale, spectacle and excess"),
    "satirical": ("known for a sharp, satirical edge", "with a taste for pointed social comedy"),
    "earnest": (
        "known for earnest, heartfelt storytelling", "with a sincere, open-hearted approach"
    ),
    "experimental": (
        "known for formally experimental work", "with an appetite for unusual structures"
    ),
    "mainstream": ("known for broad, mainstream appeal", "with instincts for the popular centre"),
}

TYPE_NOUN = {
    "talent": "performer", "ip": "property", "athlete": "athlete", "creator": "creator",
    "artist": "recording artist",
}


def _h(label: str) -> str:
    return HUMAN.get(label, label.replace("_", " "))


def _a(word: str) -> str:
    return ("an " if word[0].lower() in "aeiou" else "a ") + word


def _join(items: list[str]) -> str:
    items = [_h(i) for i in items]
    if len(items) <= 1:
        return items[0] if items else ""
    return ", ".join(items[:-1]) + " and " + items[-1]


def _name(rng: np.random.Generator) -> str:
    first = (rng.choice(_SYL_A) + rng.choice(_SYL_A)).capitalize()
    last = (rng.choice(_SYL_A) + rng.choice(_SYL_B)).capitalize()
    return f"{first} {last}"


def _title(rng: np.random.Generator) -> str:
    words = ("Harbour", "Signal", "Salt", "Velvet", "Lantern", "Hollow", "Meridian", "Paper",
             "Ember", "Static", "Orchard", "Glass")
    return f"The {rng.choice(words)} {rng.choice(words)}"


def _momentum_phrase(z: float, rng: np.random.Generator) -> str:
    for threshold, bank in MOMENTUM:
        if z >= threshold:
            return str(rng.choice(bank))
    return str(rng.choice(MOMENTUM[-1][1]))


def _pad(text: str, lo: int, rng: np.random.Generator, filler: tuple[str, ...]) -> str:
    while len(text.split()) < lo:
        text += " " + str(rng.choice(filler))
    return text


BIO_FILLER = (
    "Representatives describe a collaborative working style and a strong record with directors and "
    "producers alike.",
    "Recent conversations have centred on projects that stretch beyond the usual lane without "
    "losing the core audience.",
    "Press coverage has been warm, with particular attention to craft and reliability under "
    "pressure.",
    "The team is open to co-productions and to partners from adjacent markets where the fit is "
    "right.",
    "Availability is managed around existing commitments and can flex for the right opportunity.",
)
BRIEF_FILLER = (
    "The commissioning team expects to shortlist quickly and move to conversations within weeks.",
    "Partners should be comfortable with a collaborative development process and clear reporting.",
    "Prior relationships are useful but not required; fit with the audience is the first filter.",
    "Budget indications are approximate and will be confirmed at term-sheet stage.",
)


def bios(ls: LatentSet, frame: pd.DataFrame, vocab: Vocab, seed: int) -> list[str]:
    """One biography per profile, 80 to 300 words, built from frame attributes + text latents."""
    assert ls.kind == "profile" and len(frame) == len(ls)
    rng = np.random.default_rng(seed)
    out = []
    for i, row in enumerate(frame.itertuples(index=False)):
        name = _title(rng) if row.profile_type == "ip" else _name(rng)
        noun = TYPE_NOUN[row.profile_type]
        stage = STAGE_WORDS[int(row.career_stage)]
        voice = str(rng.choice(VOICE[vocab.voice[int(ls.z_voice[i])]]))
        momentum = _momentum_phrase(float(ls.z_momentum[i]), rng)
        avail = (
            "Availability is currently open to discussion."
            if pd.isna(row.availability_start_m)
            else f"Available from month {int(row.availability_start_m)} of the planning calendar "
            f"for roughly {int(row.availability_end_m - row.availability_start_m)} months."
        )
        text = (
            f"{name} is {_a(stage)} {noun} {momentum}, {voice}. "
            f"Work to date sits mainly in {_join(row.genres)}, across {_join(row.formats)}, "
            f"and tends to reach {_join(row.audience_segments)}. "
            f"The tone of the work is best described as {_join(row.tone_tags)}. "
            f"Core markets are {_join(row.territories)}, working in {_join(row.languages)}. "
            f"Typical projects sit in the {BUDGET_WORDS[int(row.budget_band)]} range. {avail}"
        )
        out.append(_pad(text, BIO_WORDS[0], rng, BIO_FILLER))
    return out


def briefs(ls: LatentSet, frame: pd.DataFrame, vocab: Vocab, seed: int) -> list[str]:
    """One brief per opportunity, 60 to 200 words."""
    assert ls.kind == "opportunity" and len(frame) == len(ls)
    rng = np.random.default_rng(seed)
    out = []
    for i, row in enumerate(frame.itertuples(index=False)):
        kind = _h(row.opportunity_type)
        voice = str(rng.choice(VOICE[vocab.voice[int(ls.z_voice[i])]]))
        momentum = _momentum_phrase(float(ls.z_momentum[i]), rng)
        stage = (
            f"The ideal partner is {STAGE_WORDS[int(row.career_stage_target)]}."
            if pd.notna(row.career_stage_target)
            else "No particular career stage is required."
        )
        extra = ""
        if pd.notna(row.brand_category):
            extra = f" The brand operates in the {_h(row.brand_category)} category."
        if pd.notna(row.sync_media_type):
            extra = f" The placement is for {_a(_h(row.sync_media_type))}."
        text = (
            f"{_title(rng)}: {_a(kind)} seeking a partner {voice}, ideally someone {momentum}. "
            f"The project is {_join(row.genres)} in tone, {_join(row.tone_tags)}, intended for "
            f"{_join(row.audience_segments)} in {_join(row.territories)} ({_join(row.languages)}). "
            f"Format: {_join(row.formats)}. Budget is {BUDGET_WORDS[int(row.budget_band)]}. "
            f"{stage}{extra} The window runs from month {int(row.window_start_m)} to month "
            f"{int(row.window_end_m)}."
        )
        out.append(_pad(text, BRIEF_WORDS[0], rng, BRIEF_FILLER))
    return out
