# ADR-003: Rank with a hybrid score (embeddings plus structured attributes plus business rules) and explain by decomposing that score

| | |
|---|---|
| **Status** | Accepted |
| **Date** | 21 Oct 2026 (formula fixed 29 Oct 2026) |
| **Author** | Kean Manuel |
| **Consulted** | [Jordan Lee], Talent Agent (design partner); [Alex Carter], US Tech & AI |
| **KSBs evidenced** | K5, K26, S3, S17, S18 |

## Context

Agents will only act on a suggestion they can see the reason for. The
specification requires every match to carry an explanation and sets a UAT
target that at least 80% of sampled explanations are rated understandable.
The business is relationship-driven and the design-partner agent's early view
is that a bare similarity score ("0.83") would be ignored.

Two technical facts constrain the design. First, the useful signal is split
between structured fields (format, territory, availability, career stage,
audience) and free text (biographies, loglines, briefs), and neither alone
captures fit. Second, there is no labelled training set: the POC has synthetic
deals, and real deals, if they ever arrive, will number in the hundreds, not
the tens of thousands a learned ranker needs to generalise.

Explanations also need to be faithful: they must describe what the ranker
actually did, not a plausible story generated afterwards. Post-hoc rationales
that diverge from the real scoring would mislead agents and would be hard to
defend ethically (B3) or technically.

## Decision

We will rank candidates with a linear fusion of normalised component scores,
apply business rules as hard filters rather than score penalties, and explain
each result by returning the individual weighted components of its score.

For a query opportunity q and candidate profile c:

    score(q, c) = w_sem * sim_sem(q, c) + sum over attributes a of w_a * sim_a(q, c)

where

- `sim_sem` is cosine similarity between the embeddings of the query text and
  the candidate text, rescaled to [0, 1] within the retrieved candidate set;
- `sim_a` is an attribute similarity in [0, 1] defined per attribute type:
  exact match for categorical fields (format, territory), Jaccard overlap for
  set-valued fields (genres, audience segments), a distance-decay function for
  ordinal fields (career stage, budget band), and interval overlap for
  availability windows;
- weights `w_sem` and `w_a` are non-negative and sum to 1, chosen by coordinate
  search on the validation split to maximise nDCG@10, then frozen before the
  test split is touched. Initial weights are set with the design-partner
  agent so that the first version reflects domain judgement rather than noise.

Business rules (exclusivity, active representation conflicts, territory
restrictions, entity-level visibility policy) are applied as filters before
ranking. A filtered candidate is never shown, and the filter reason is logged
for audit but not exposed in the agent interface.

Retrieval is two-stage: FAISS returns the top 200 candidates by `sim_sem`
from the entity-visible index, and the hybrid score re-ranks those 200. This
bounds latency while allowing structured attributes to promote candidates
whose text is weakly similar.

The explanation for each result is the ordered list of contributions
`w_sem * sim_sem` and `w_a * sim_a`, rendered as "why this match" bars, plus
the three query sentences and three candidate sentences with highest
sentence-level embedding similarity as supporting evidence for the semantic
component. Because the explanation is the score, it is faithful by
construction.

## Alternatives considered

### Option A: Embedding-only cosine similarity
- **What it does well:** Simplest pipeline; one model; captures semantic fit
  that keyword matching misses; FAISS makes it fast.
- **Why it loses here:** A cosine score cannot be explained in domain terms;
  it ignores hard structured facts (an actor unavailable in the production
  window is still "similar"); it has no place for business rules. Retained as
  systems S3a and S3b in the evaluation protocol so the added value of the
  structured and rule components is measured, not assumed (hypothesis H3).
- **Cost / effort / risk:** Low effort; high adoption risk.

### Option B: Learned re-ranker (gradient-boosted learning-to-rank, e.g. LightGBM LambdaMART, on the same features)
- **What it does well:** Learns non-linear interactions between features;
  state of practice in search; SHAP values give per-feature attributions.
- **Why it loses here:** Needs thousands of labelled query-candidate pairs to
  outperform a tuned linear fusion; the POC has synthetic deals only, and
  training a learner on synthetic deals risks learning the generator rather
  than the domain, which would reintroduce the circularity ADR-002 avoids.
  SHAP attributions are approximations rather than the score itself. Recorded
  as the natural next step once real deal data accumulates (see
  Recommendations in the final report).
- **Cost / effort / risk:** Medium effort; data-dependent; explanation
  fidelity lower.

### Option C: Cross-encoder re-ranking of the top candidates
- **What it does well:** Highest semantic accuracy for text-to-text relevance;
  widely used as a second stage after vector retrieval.
- **Why it loses here:** Re-scoring 200 pairs per query with a transformer
  cross-encoder would threaten the 2 s p95 latency target on CPU; it
  strengthens only the semantic component and still leaves structured fields
  and rules to be fused in; and it is no more explainable than Option A.
  Could replace `sim_sem` inside the fusion later if latency budget allows.
- **Cost / effort / risk:** Medium effort; latency risk; no explainability gain.

### Option D: LLM-generated rationale after ranking
- **What it does well:** Produces fluent, agent-friendly prose; low build
  effort; impressive in demos.
- **Why it loses here:** The rationale is generated independently of the
  score, so it can confidently describe reasons the ranker never used
  (unfaithful explanation). It adds per-query latency and cost, and it would
  send profile text to an external model unless self-hosted, which raises the
  same data-boundary concerns as ADR-001 Option A. Rejected for the core
  explanation; may be offered later as an optional summary layered on top of
  the faithful decomposition, clearly labelled as a summary.
- **Cost / effort / risk:** Low effort; fidelity, latency and data-boundary risk.

### Option E (chosen): Linear hybrid fusion with decomposed explanation
- **What it does well:** Faithful explanation at zero extra latency; combines
  text and structured signal; business rules are first-class; weights are
  inspectable and can be set with domain experts; works with no labelled
  training data; degrades gracefully to Option A if all attribute weights are
  zero, which makes the ablation clean.
- **Why it wins here:** It is the only option that satisfies explainability,
  latency and the no-training-data constraint at once, and it produces a
  baseline against which a learned ranker can later be justified with real
  evidence.
- **Cost / effort / risk:** Medium effort (attribute similarity functions,
  weight search, explanation rendering); risk that a linear model underfits
  interactions, which the protocol's comparison against S3a/S3b will reveal.

## Consequences

- **Positive:** Explanations are faithful and cheap; agents can see and
  challenge the weights; evaluation ablations (S4-a without structured
  features, S4-b without rules) map directly onto the formula; the design is
  model-agnostic so the embedding model can change without touching the
  explanation.
- **Negative:** A linear fusion cannot capture interactions such as "genre
  matters only for scripted formats"; attribute similarity functions encode
  hand-made assumptions that need documenting and testing; weight tuning on
  synthetic data may not transfer to real rosters and must be repeated at
  migration; rescaling `sim_sem` within the candidate set makes scores
  comparable within a query but not across queries, which the UI must not
  imply.
- **Neutral / follow-on work:** Define the attribute schema and similarity
  functions in Sprint 1 so the generator produces every field the ranker
  expects. Add a configuration file for weights with a version number, and
  log the weight version with every ranked response. Sentence-level evidence
  requires storing sentence embeddings alongside document embeddings.

## Review trigger

Reopen if (1) the evaluation shows S4 does not significantly beat S3b, which
would indicate the structured component adds nothing on this data; (2) UAT
clarity falls below 80% because the decomposition is too abstract for agents;
or (3) real deal data exceeding roughly 2,000 labelled pairs becomes
available, at which point Option B should be evaluated against the frozen
linear fusion using the same protocol. Decision owner: Kean Manuel with the
design-partner agent and US Tech & AI.

## Evidence links

- Specification v1.1, Section 1 (component 3 and 4; objectives rows 3 and 5)
- Evaluation Protocol v1.0, Sections 5 (S3a, S3b, S4, S4-a, S4-b) and 6
- Project Tracker: Decision Log D3; Risks R2, R10
- Design-partner agent conversation notes (Stakeholder Log, when held)
