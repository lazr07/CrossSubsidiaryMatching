# ADR-005: Runtime and dependency decisions for the proof of concept (supersedes the FAISS choice in ADR-004)

| | |
|---|---|
| **Status** | Accepted |
| **Date** | 17 Nov 2026 |
| **Author** | Kean Manuel |
| **Consulted** | None required (POC environment); Lyndsay Yerbic informed |
| **KSBs evidenced** | K5, K26, S5, S17, S19, S22 |

## Context

Setting up the engineering scaffold on the author's laptop (Windows, Python
3.15.0, released October 2026) exposed four dependency problems in one
afternoon, with `pip` output retained as evidence:

1. `faiss-cpu` publishes no build for Python 3.15, so it cannot be installed.
2. `pyyaml` publishes no 3.15 build and attempts to compile a C extension,
   which fails without Microsoft C++ Build Tools.
3. `bandit` (security scanner) depends on `pyyaml` and so inherits problem 2.
4. `huggingface-hub` and `transformers`, which `sentence-transformers` needs,
   also depend on `pyyaml`, so it cannot simply be removed.

PyTorch 2.15, numpy, scipy, scikit-learn, pandas and transformers all have
3.15 Windows builds, so the core stack is viable. The question was whether to
change the environment (install an older Python, or a compiler) or change the
project (remove dependencies that are not essential).

## Decision

1. **Replace FAISS with a NumPy exact-search index** (`NumpyFlatIndex`)
   behind the existing `VectorIndex` interface. One float32 array per entity;
   search is a matrix product followed by a partial sort. `faiss-cpu` is
   removed from the dependencies. This supersedes the index choice in ADR-004;
   the interface, the per-entity isolation design and the negative tests in
   ADR-004 are unchanged.
2. **Use TOML, not YAML, for the project's own configuration files**
   (`vocab.toml`, `priors.toml`, `sealed_config.toml`), read with the
   standard-library `tomllib`. No `pyyaml` dependency is declared by the
   project.
3. **Install `pyyaml` in pure-Python mode** on developer machines where it
   arrives transitively (`PYYAML_FORCE_LIBYAML=0`). Functionally identical;
   only the optional C speed-up is absent, which is irrelevant for reading a
   handful of model config files.
4. **Run `bandit` in CI only**, as a separate optional dependency group
   (`security`), installed by the GitHub Actions job and not on laptops.
5. **Pin Python versions as follows:** `requires-python >= 3.12`; developer
   laptop on 3.15; CI on 3.12 (every dependency has a pre-built Linux wheel
   there). A second CI job on 3.15 will be added once the pipeline is stable,
   so the project is tested on both.

## Alternatives considered

### Option A: Install Python 3.12 on the laptop and keep FAISS and YAML
- **What it does well:** Zero project changes; every wheel pre-built.
- **Why it loses here:** It treats the environment as the problem when the
  real finding is that FAISS and YAML are not needed. At 10,000 vectors FAISS
  provides no measurable benefit over NumPy, and keeping it adds a native
  dependency and a Python-version ceiling to a service meant to be handed
  over. Retained as the fallback if 3.15 causes further problems.
- **Cost / effort / risk:** Low effort; carries unnecessary dependencies.

### Option B: Install Microsoft C++ Build Tools so source builds succeed
- **What it does well:** Makes any pure-source package installable; useful
  generally.
- **Why it loses here:** Six gigabytes of tooling to compile a YAML parser's
  optional speed-up. Would also mask the question of whether the dependency
  is needed at all. Still a reasonable thing to install later for other
  reasons.
- **Cost / effort / risk:** High disk and time cost; no design benefit.

### Option C (chosen): Remove non-essential dependencies, keep the modern Python
- **What it does well:** Fewer native dependencies; smaller attack surface
  for the security scan; `tomllib` is standard library; the index becomes
  thirty lines of inspectable NumPy that any team member can read; the
  `VectorIndex` seam is exercised for real, which validates the ADR-001
  "swappable components" claim rather than asserting it.
- **Why it wins here:** The POC gets simpler and the evaluation is
  unaffected (exact search returns identical neighbours to FAISS
  `IndexFlatIP`).
- **Cost / effort / risk:** About an hour to write and test `NumpyFlatIndex`;
  the HNSW fallback in ADR-004 is no longer available without reintroducing
  FAISS, so if the Sprint 3 latency benchmark fails the 2 s target, the
  remedy is caching or batching rather than an approximate index.

## Consequences

- **Positive:** Install is pure-wheel on both platforms; the index is
  transparent and deterministic; the dependency list is shorter; the
  evaluation protocol is unchanged (exact search either way).
- **Negative:** No approximate-search escape hatch at larger scale; the
  migration path in ADR-004 now reads "NumPy for POC, managed service or
  pgvector for production" rather than "FAISS then managed"; the
  specification's references to FAISS must be corrected at the April
  resubmission (Change Log C4).
- **Neutral / follow-on work:** Write `NumpyFlatIndex` and its isolation
  tests in Sprint 1; update the generator design note filenames from `.yaml`
  to `.toml`; add a 3.15 CI job after Sprint 2.

## Review trigger

Reopen if (1) the Sprint 3 latency benchmark shows retrieval above 1 s at
10,000 profiles; (2) the index grows beyond roughly 250,000 vectors, where
exact search starts to cost tens of milliseconds and memory becomes a factor;
or (3) a FAISS wheel for the project's Python version becomes available and
a measured benefit exists. Decision owner: Kean Manuel; US Tech & AI informed
at handover.

## Evidence links

- pip output 17 Nov 2026 (retained in docs/evidence/pip_3.15_install.txt)
- GitHub Actions: first failing run (Python 3.11 mismatch) and first green run, 17 Nov 2026
- ADR-001, ADR-004; Project Tracker Decision Log D11; Change Log C4; Weekly Log w/c 16 Nov
