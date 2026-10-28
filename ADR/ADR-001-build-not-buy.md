# ADR-001: Build an internal matching service rather than buy a commercial recommender

| | |
|---|---|
| **Status** | Accepted |
| **Date** | 01 Oct 2026 (recorded 28 Oct 2026 from specification discussions) |
| **Author** | Kean Manuel |
| **Consulted** | Lyndsay Yerbic (EMEA Tech & AI Team Lead); [Alex Carter], US Tech & AI |
| **KSBs evidenced** | K1, K2, K4, S1, S17 |

## Context

UTA's affiliated companies (UTA core, CBG, ROOF, KLUTCH, DBA, Fletcher & Co.,
MediaLink) each hold separate roster and opportunity data. Cross-subsidiary
matches are found today through personal relationships and chance. The
specification requires a system that (a) surfaces candidate matches across
entities, (b) respects entity-level legal boundaries that differ by relationship
type (fully owned, semi-independent, strategic partner), (c) keeps agents as
the decision-makers through a mandatory review step, and (d) explains every
suggestion in terms an agent recognises.

Three constraints shape the choice. First, the project is a six-month proof of
concept with one engineer and no procurement budget, so any option that
requires a vendor contract or security review is unlikely to be usable before
March 2027. Second, live roster data is confidential and will not leave the
organisation, which rules out any SaaS that needs the catalogue uploaded.
Third, the Tech & AI team wants reusable infrastructure it can extend to
further entities, so the solution must be something the team can own.

The capability map produced during scoping identifies four capabilities:
discovery (find candidates across rosters), matching (score fit), review
(agent accepts, rejects or annotates) and pitch (outside scope). Discovery and
matching are candidates for buying; review is specific to UTA's operating
model; the entity-isolation requirement cuts across all three.

## Decision

We will build the matching service in-house from open-source components
(sentence-transformers, FAISS, FastAPI, React) as a proof of concept, with the
vector index and embedding model placed behind interfaces so that either can
be swapped for a managed or commercial component at migration without
changing the matching or review logic.

## Alternatives considered

### Option A: Commercial recommendation platform (e.g. a retail or media recommender SaaS)
- **What it does well:** Mature ranking, A/B tooling, scaling, support. Fast to
  stand up for a single catalogue of products and a stream of user events.
- **Why it loses here:** Assumes one tenant, one catalogue and behavioural
  signals (clicks, purchases) that do not exist for talent matching. Cannot
  express per-entity legal boundaries or a mandatory human review step without
  custom work around the product. Requires uploading roster data to a vendor,
  which the confidentiality constraints forbid. Procurement and security review
  would consume most of the POC window.
- **Cost / effort / risk:** Licence cost unknown; high integration effort;
  high legal risk.

### Option B: Managed vector search service (e.g. a hosted vector database with built-in embedding)
- **What it does well:** Removes index operations; scales well; some offer
  hybrid lexical and vector search out of the box.
- **Why it loses here:** Solves only the discovery capability; matching rules,
  explanation and review still have to be built. Still requires data to leave
  the organisation unless a private deployment is negotiated. At 10,000
  profiles the operational benefit is negligible. Retained as the likely
  migration target for the index (see ADR-004).
- **Cost / effort / risk:** Low to medium cost; low effort for the index alone;
  medium legal risk.

### Option C: Process improvement only (shared spreadsheet or CRM views, no algorithm)
- **What it does well:** Zero engineering risk; immediate; no data science.
- **Why it loses here:** Does not scale past a few hundred profiles; relies on
  the same manual scanning that causes the problem; provides no systematic
  ranking and no measurable improvement in discovery. Rejected as the primary
  solution but its logic (attribute filters and heuristic ordering) is kept as
  baseline system S1 in the evaluation protocol, which gives the comparison a
  fair representation of "current practice made systematic".
- **Cost / effort / risk:** Negligible cost; low value.

### Option D (chosen): In-house build on open-source components
- **What it does well:** Full control over entity isolation, review workflow
  and explanation design; no data leaves the environment; no procurement;
  components the team already knows; directly reusable by the Tech & AI team.
- **Why it wins here:** It is the only option that satisfies all four
  requirements within the constraints. The POC scope (10,000 synthetic
  profiles, in-process index) keeps operational complexity low enough for one
  engineer.
- **Cost / effort / risk:** No licence cost; highest engineering effort of the
  four; the main risk is that in-house ranking quality falls short of a mature
  product, which the evaluation protocol is designed to measure honestly.

## Consequences

- **Positive:** Entity-aware data model and review step are first-class design
  elements rather than workarounds. Evaluation can be run end to end without
  external dependencies. Team ownership after handover is realistic.
- **Negative:** All ranking quality, scaling and operations are the project's
  responsibility. There is no vendor roadmap to lean on, and a production
  deployment would need hardening (observability, index rebuild strategy,
  model versioning) that is out of POC scope. The build competes for the
  single engineer's time with evaluation and documentation.
- **Neutral / follow-on work:** Interfaces for `EmbeddingProvider` and
  `VectorIndex` must be defined in Sprint 1 so that the swap claim is real.
  A make-versus-buy note will be revisited at handover with POC results in
  hand (see review trigger).

## Review trigger

Reopen if (1) the evaluation shows the hybrid system fails to beat the S1
baseline by a significant margin, since that would undermine the case for a
bespoke ranker; or (2) the organisation approves a private deployment of a
managed vector or recommender platform before migration. Decision owner at
review: US Tech & AI lead with EMEA input.

## Evidence links

- Specification v1.1, Section 1 (value paragraph, make-versus-buy sentence) and K2 row
- Project Tracker, Decision Log row D1
- Evaluation Protocol v1.0, Section 5 (system S1 as the process-only baseline)
