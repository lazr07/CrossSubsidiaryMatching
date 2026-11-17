# Architecture Decision Records

Architecture decision records for the cross-subsidiary matching engine,
numbered in order of decision. New ADRs use `ADR-000-template.md`. A decision
is never edited after acceptance; it is superseded by a new ADR that links
back to it.

| ADR | Title | Status | Date |
|---|---|---|---|
| [ADR-001](ADR-001-build-not-buy.md) | Build an internal matching service rather than buy a commercial recommender | Accepted | 01 Oct 2026 |
| [ADR-002](ADR-002-synthetic-evaluation-data.md) | Evaluate the proof of concept on a principled synthetic dataset with a sealed compatibility function | Accepted | 21 Oct 2026 |
| [ADR-003](ADR-003-hybrid-ranking-with-decomposed-explanations.md) | Rank with a hybrid score and explain by decomposing it | Accepted | 21 Oct 2026 |
| [ADR-004](ADR-004-faiss-in-process-index.md) | Use an in-process FAISS index behind a VectorIndex interface | Superseded in part by ADR-005 | 21 Oct 2026 |
| [ADR-005](ADR-005-dependency-and-runtime-decisions.md) | Runtime and dependency decisions: NumPy index, TOML config, bandit CI-only, Python 3.12/3.15 | Accepted | 17 Nov 2026 |
