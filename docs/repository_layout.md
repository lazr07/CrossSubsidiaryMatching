# Repository Layout

    CrossSubsidiaryMatching/
      adr/                      architecture decision records (ADR-000 template, ADR-001 ...)
      docs/                     data dictionary, generator design, tracker, evaluation protocol
      src/csm/                  the Python package ("csm" = cross-subsidiary matching)
        db/schema.sql           harmonised schema (SQLite dialect)
        generator/              synthetic data generator (ADR-002); only package allowed to read sealed_config.yaml
        baselines/              rule-based (S1) and BM25 (S2) rankers
        matching/               interfaces.py, embedding providers, FAISS index, hybrid ranker, explanations
        api/                    FastAPI service
      tests/                    pytest suite; CI fails on any failure
      scripts/                  one-off utilities (check_schema.py, build_tracker.py)
      data/synthetic/           generated data, git-ignored except .gitkeep
      .github/workflows/ci.yml  lint (ruff), security scan (bandit), tests with coverage
      pyproject.toml            dependencies, pytest, coverage and ruff configuration

## Rules
- Every change lands through a pull request on a branch; main is protected.
- `src/csm/generator/sealed_config.yaml` is imported only by `csm.generator.compatibility`; test_sealed_import enforces this from Sprint 1.
- Coverage threshold (`fail_under` in pyproject.toml) starts at 0 and is raised at each sprint retrospective (Sprint 2 target 60, Sprint 3 target 75, Sprint 4 target 80). Each raise is a Sprint Metrics entry.
- Schema changes bump the version comment in schema.sql and get a data dictionary entry and a Change Log row.
