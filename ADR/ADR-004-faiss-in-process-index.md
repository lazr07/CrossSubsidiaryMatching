# ADR-004: Use an in-process FAISS index behind a VectorIndex interface rather than a managed vector service

| | |
|---|---|
| **Status** | Accepted |
| **Date** | 21 Oct 2026 |
| **Author** | Kean Manuel |
| **Consulted** | [Alex Carter], US Tech & AI |
| **KSBs evidenced** | K5, K26, S17, K25 |

## Context

The matching engine needs nearest-neighbour search over text embeddings for
the first retrieval stage (ADR-003). The POC index holds about 10,000 profile
vectors of 384 or 768 dimensions depending on the embedding model, plus
sentence-level vectors for explanation evidence (roughly ten per profile, so
around 100,000 small vectors). The specification sets a p95 latency target of
under 2 seconds end to end and requires entity-level isolation: an agent must
never retrieve a profile from an entity they are not permitted to see.

Constraints: no production data, no procurement budget, one engineer, and a
stated intention (ADR-001) that infrastructure components be swappable at
migration. The US Tech & AI team's preference is to avoid new external services
during a POC.

## Decision

We will use FAISS as an in-process index, loaded into the FastAPI service at
start-up, accessed only through a `VectorIndex` interface with four
operations: `add(ids, vectors, entity_id)`, `search(vector, k, visible_entities)`,
`persist(path)` and `load(path)`. Entity isolation is enforced inside the
interface by maintaining one FAISS sub-index per entity and searching only the
sub-indexes in `visible_entities`, merging results by score. An exact
(`IndexFlatIP`) index is the default; an approximate index (HNSW) is switched
in only if the latency benchmark in Sprint 3 shows exact search exceeds its
budget.

## Alternatives considered

### Option A: Managed vector database (hosted service)
- **What it does well:** No operations; metadata filtering built in; scales to
  millions of vectors; hybrid search in some products.
- **Why it loses here:** Requires sending embeddings (which can leak profile
  content) to a third party, triggering a security review the POC cannot
  absorb; introduces cost and an external dependency for a 10,000-vector
  workload that fits in a few megabytes of memory. Recorded as the probable
  migration target if the index grows beyond a single machine.
- **Cost / effort / risk:** Low effort; recurring cost; data-boundary and
  procurement risk.

### Option B: pgvector in PostgreSQL
- **What it does well:** Keeps vectors next to the harmonised relational
  data; row-level security could implement entity isolation in the database;
  one system to operate.
- **Why it loses here:** Adds a PostgreSQL dependency to the development
  environment that the POC otherwise avoids (SQLite is sufficient for the
  harmonised store at this scale); approximate search quality and tuning are
  less mature than FAISS for the evaluation's purposes; and recall
  measurements would be entangled with database configuration. A strong
  candidate for production and noted as such in the migration path.
- **Cost / effort / risk:** Medium effort; low cost; moderate tuning risk.

### Option C: Elasticsearch or OpenSearch dense vector search
- **What it does well:** Lexical and dense retrieval in one engine, which
  would simplify running the BM25 baseline and the embedding retrieval side by
  side.
- **Why it loses here:** Heavy to run locally; operational overhead out of
  proportion to the POC; the evaluation protocol deliberately keeps BM25
  (rank-bm25 in Python) and vector search as separate, transparent
  implementations so that differences in results are attributable to the
  method rather than to engine configuration.
- **Cost / effort / risk:** High setup effort; low value at POC scale.

### Option D (chosen): In-process FAISS behind an interface
- **What it does well:** Exact search over 10,000 vectors in single-digit
  milliseconds on CPU; no network hop; no external approvals; per-entity
  sub-indexes give isolation that is simple to test; deterministic results
  make evaluation reproducible; the interface makes the swap claim in ADR-001
  concrete.
- **Why it wins here:** It satisfies latency, isolation and the no-external-
  service constraint with the least machinery, and it keeps the evaluation
  free of infrastructure confounds.
- **Cost / effort / risk:** Low effort; risk that per-entity sub-indexes
  become awkward if the number of entities grows large (not a POC concern).

## Consequences

- **Positive:** Fast, free, reproducible; isolation enforced in one place and
  covered by automated negative tests (a search with `visible_entities` =
  {A} must never return an id from entity B); the service has no runtime
  dependencies beyond Python packages.
- **Negative:** Index lives in the memory of a single process, so horizontal
  scaling or multi-instance deployment would require a shared index or a
  managed service; index rebuilds on data change are the project's problem;
  per-entity sub-indexes slightly complicate top-k merging and mean a profile
  visible to several entities must be stored once per entity or handled by a
  visibility map.
- **Neutral / follow-on work:** Write the `VectorIndex` interface and the
  FAISS implementation in Sprint 1 alongside the schema; add the negative
  isolation tests to the Sprint 2 test suite; benchmark flat versus HNSW in
  Sprint 3 and record the result in the Evaluation Report.

## Review trigger

Reopen if (1) the Sprint 3 benchmark shows p95 latency above 1 second for the
retrieval stage alone, leaving too little budget for re-ranking; (2) the
number of entities or visibility rules grows beyond what per-entity
sub-indexes handle cleanly; or (3) migration planning requires multi-instance
deployment. Decision owner: US Tech & AI lead.

## Evidence links

- Specification v1.1, Section 1 (objectives rows 5 and 7), Section 3
- Evaluation Protocol v1.0, Section 6 (latency metric) and Section 8
- Project Tracker: Decision Log D4; Risk R10
- ADR-001 (swappable components), ADR-003 (two-stage retrieval)
