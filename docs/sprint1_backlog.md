# Sprint 1 Backlog

Sprint: 9 to 27 Nov 2026. Goal: harmonised schema, synthetic generator, ingestion pipeline, plausibility review.
Committed: 29 story points (all stories, including S1-9). Available effort estimated by the developer: about 25 hours from 17 Nov.
Estimates are the developer's own, made on 17 Nov 2026 before implementation began (K15).

| ID | Story | Acceptance criteria | Points | Status |
|---|---|---|---|---|
| S1-0 | Harmonised schema v1.1, data dictionary, pytest suite, CI pipeline | Done 16 to 17 Nov (not pointed; completed before estimation) | n/a | Done |
| S1-1 | Vocabulary and priors config (`vocab.toml`, `priors.toml`) and loader | Loader validates vocabularies against schema CHECK lists; mismatch test | 2 | Done |
| S1-2 | Latent sampling (`latent.py`) | Shapes per design note Section 3; seeded; reproducibility test | 3 | Done |
| S1-3 | Sealed compatibility function and deal sampling (`compatibility.py`, `sealed_config.toml`) | f(p,o) with four interaction terms and noise; deal rate about 1.2 per opportunity; sealed-import test | 5 | Done |
| S1-4 | Observable projection (`project.py`) | All Section 5 noise rules; leakage test passes | 3 | Done |
| S1-5 | Templated text, Stage A (`text.py`) | Bio 80 to 300 words, brief 60 to 200; text-only latents expressed | 3 | Done |
| S1-6 | Timeline, export and CLI (`timeline.py`, `export.py`, `cli.py`) | `python -m csm.generator --seed 42` writes CSVs and SQLite; temporal integrity test; under 2 min | 5 | Done |
| S1-7 | `NumpyFlatIndex` implementing `VectorIndex` | Isolation negative tests; persist/load round-trip; 10k x 384 search under 50 ms | 3 | Done |
| S1-8 | Oracle and random rankers, calibration test | Oracle Recall@10 in [0.75, 0.95]; random under 0.05 | 3 | Done |
| S1-9 | Plausibility review pack sent to Henry Hall | 30 profiles, 10 briefs, rating form; Stakeholder Log entry | 2 | |

## Definition of done (applies to every story)
- Code on a feature branch, merged to main through a PR with a green CI run.
- Tests for the acceptance criteria included in the same PR.
- `ruff check .` clean.
- Any design deviation from `synthetic_generator_design.md` noted in the PR description and, if material, in the Change Log.

## Retrospective (fill on 27 Nov)
- Points delivered:
- Velocity (delivered / 29):
- Hours actually spent:
- Keep:
- Change:
- Risk re-scores (S1 columns in tracker):
