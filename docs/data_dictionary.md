# Data Dictionary: Harmonised Cross-Entity Schema

Version 1.1, 17 Nov 2026. Change from 1.0: music domain added (Change Log C3) so the design partner, Henry Hall (Manager, Music Operations), can validate realism in his own field. Companion to `schema.sql`. Evidences K27 (artefacts), S3 (solution specification), B3 (data protection by design).

## Design principles

1. **Every record has an owning entity.** `profile.owning_entity_id` and `opportunity.owning_entity_id` are mandatory. Isolation (ADR-004) is a property of the data.
2. **Sensitive attributes are physically separated.** `profile_sensitive` is read only by the bias audit. The matching service's database role has no grant on it. In SQLite (POC) this is enforced by the service never opening a connection with that table in scope and by a test that greps the service code for the table name.
3. **One vocabulary for profiles and opportunities.** The same controlled vocabularies apply to both sides so that attribute similarity (ADR-003) is well defined.
4. **No latent variables.** The generator's latent attributes and compatibility function (ADR-002) are never written to this schema. Only their lossy projection is.
5. **Ground truth is temporal.** `deal` rows carry dates; `profile.first_seen_date` and `opportunity.created_date` make the temporal split (Evaluation Protocol Section 4) a pure query.

## Tables

### entity
One row per legal entity. `relationship_type` drives onboarding order and default policy. `data_sharing_basis` records why cross-entity visibility is lawful (agreement reference). In the POC it reads "synthetic".

### agent
Users of the system. `role` feeds RBAC: `agent` and `coordinator` can search and review within their visibility; `admin` can grant visibility; `readonly` can search only. No personal data beyond display name is held.

### entity_policy
Default visibility matrix. A viewer sees profiles of a target entity only if a row exists with `allowed = 1`. Rows are expected to be asymmetric (CBG may see UTA core, not the reverse). Absence of a row is a denial.

### profile
A person or property that can be matched to an opportunity.

| Column | Type | Allowed values / format | Used by |
|---|---|---|---|
| profile_type | text | talent, ip, athlete, creator, artist | filters, UI |
| first_seen_date | date | YYYY-MM-DD | temporal split |
| formats | JSON array | feature, series, limited_series, documentary, podcast, stage, book, short_form, live_event, album, single, tour, sync | sim_format (exact / overlap) |
| genres | JSON array | thriller, drama, comedy, romance, literary, crime, scifi, fantasy, horror, nonfiction, sports, lifestyle, family, action, pop, hiphop, rnb, rock, electronic, country, latin, classical, indie | sim_genre (Jaccard) |
| audience_segments | JSON array | kids, family, teen, 18-34, 25-44, 35-54, 55+, sports_fans, luxury, mass_market | sim_audience (Jaccard) |
| territories | JSON array | ISO-3166 alpha-2 | sim_territory (overlap) and hard filter |
| tone_tags | JSON array | dark, light, comedic, prestige, commercial, edgy, wholesome, aspirational | sim_tone (Jaccard) |
| languages | JSON array | ISO-639-1 | sim_language (overlap) |
| career_stage | int 1 to 5 | 1 emerging, 2 rising, 3 established, 4 leading, 5 marquee | sim_stage (distance decay) |
| budget_band | int 1 to 5 | 1 micro, 2 low, 3 mid, 4 high, 5 tentpole | sim_budget (distance decay) |
| availability_start / end | date or NULL | NULL = unknown, treated as available with reduced confidence | sim_availability (interval overlap) |
| bio_text | text | free text, 80 to 300 words | embedding (sim_sem) |
| source_system | text | originating system; 'synthetic' in POC | lineage |

### profile_sensitive
Bias-audit only. `gender`, `ethnicity_proxy`, `age_band` are synthetic in the POC. `recorded_basis` must name a lawful basis before any real value is stored. No index, no foreign key from any matching table, no grant to the service role.

### profile_visibility
Explicit grant of one profile to one entity, overriding `entity_policy`. Carries who granted it and when, which is the audit trail for cross-entity sharing (B3). Optional expiry.

### exclusivity
Hard constraints applied as filters before ranking (ADR-003). `constraint_type` values:
- `brand_category`: profile cannot be matched to brand briefs in `constraint_value` category while active
- `format`, `territory`: profile excluded from those formats or territories
- `competitor`: profile cannot be matched to opportunities owned by entity `constraint_value`
- `representation`: profile under exclusive representation elsewhere; excluded from all cross-entity matches

Filtered candidates are written to `audit_log` with action `filtered` and the constraint id, and are never shown.

### opportunity
A brief, project, rights package, casting need, sync request or artist-brand brief. Same vocabularies as `profile`. `sync_media_type` is required when `opportunity_type = sync_licensing`; `brand_category` is required for `brand_campaign` and `artist_brand`. `career_stage_target` may be NULL (no preference). `brand_category` is required when `opportunity_type = brand_campaign` (enforced in application validation, not DDL, so SQLite stays simple). `created_date` is the query-side date for the temporal split.

### deal
Ground truth as events. Only `outcome = closed` is a positive in evaluation; `pitched_declined` rows are retained for a future precision analysis and to make the data realistic. `discovered_via` is `unknown` for all synthetic rows and `engine` for any match accepted through the review UI, which lets the organisation measure the engine's contribution after migration.

### embedding, sentence_embedding
Derived, regenerable. Keyed by model name and version so two models can coexist for the comparison (protocol systems S3a, S3b). `source_text_hash` detects vectors that are stale relative to the text. Vectors are float32 blobs; FAISS indexes are built from these rows at service start.

### ranking_config
Frozen weight sets (ADR-003). Every ranked response and every `match_review` row records the `weight_version` used, so a reviewer's decision can always be tied to the exact formula they saw.

### match_review
The human-in-the-loop record. `score_breakdown` stores the explanation exactly as rendered, so UAT clarity ratings and later analysis refer to what the agent actually saw. `rank_shown` supports position-bias analysis.

### audit_log
Every search, profile view, review, filter event and visibility grant. Supports the B3 narrative and the security section of the final report.

## Controlled vocabulary governance
Vocabularies above are version 1.0. Additions require a Change Log entry and a regeneration of the synthetic data; the generator reads the same vocabulary file as the schema validator so the two cannot drift.

## PostgreSQL migration notes
- Replace JSON-array text columns with `text[]` and GIN indexes, or keep `jsonb`.
- Replace `profile_sensitive` isolation with a separate schema and `REVOKE` from the service role; add row-level security on `profile` keyed on `owning_entity_id` as defence in depth behind the `VectorIndex` isolation.
- `embedding.vector` becomes `vector(dim)` if pgvector is adopted (ADR-004 Option B).
- `audit_log.log_id` becomes `bigserial`.

## Open questions for the design partner (Henry Hall, Music Operations)
1. Are the format and genre vocabularies complete enough to describe real artists and briefs, in particular the music additions?
2. Is a 1 to 5 career stage meaningful across artists, actors, authors and athletes, or does music think in different terms (streams, touring tier)?
3. Should `availability` be modelled as multiple windows (tour legs, release cycles) rather than one?
4. For sync and artist-brand briefs, what fields does an operations team actually track that are missing here?
