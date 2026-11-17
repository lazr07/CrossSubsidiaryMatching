-- Cross-Subsidiary Matching Engine: harmonised schema
-- Version 1.1, 17 Nov 2026 (adds music domain: artist profiles, sync_licensing and artist_brand opportunities; Change Log C3). SQLite dialect (PostgreSQL migration notes in data_dictionary.md).
-- Set-valued fields are stored as JSON arrays of strings and validated with json_valid().
-- Dates are ISO-8601 text (YYYY-MM-DD).

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------------
-- Organisational structure
-- ---------------------------------------------------------------------------
CREATE TABLE entity (
    entity_id           TEXT PRIMARY KEY,                 -- e.g. 'UTA', 'CBG', 'KLUTCH'
    name                TEXT NOT NULL,
    relationship_type   TEXT NOT NULL CHECK (relationship_type IN
                            ('core', 'fully_owned', 'semi_independent', 'strategic_partner')),
    onboarding_phase    INTEGER NOT NULL CHECK (onboarding_phase BETWEEN 1 AND 3),
    data_sharing_basis  TEXT NOT NULL                     -- short description of the legal basis for sharing
);

CREATE TABLE agent (
    agent_id            TEXT PRIMARY KEY,
    entity_id           TEXT NOT NULL REFERENCES entity(entity_id),
    display_name        TEXT NOT NULL,
    role                TEXT NOT NULL CHECK (role IN ('agent', 'coordinator', 'admin', 'readonly')),
    active              INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1))
);

-- Default visibility between entities. Absence of a row means not visible.
CREATE TABLE entity_policy (
    viewer_entity_id    TEXT NOT NULL REFERENCES entity(entity_id),
    target_entity_id    TEXT NOT NULL REFERENCES entity(entity_id),
    allowed             INTEGER NOT NULL CHECK (allowed IN (0, 1)),
    basis               TEXT NOT NULL,                    -- why this policy exists (agreement reference)
    PRIMARY KEY (viewer_entity_id, target_entity_id)
);

-- ---------------------------------------------------------------------------
-- Profiles (talent, IP, athletes, creators)
-- ---------------------------------------------------------------------------
CREATE TABLE profile (
    profile_id          TEXT PRIMARY KEY,
    owning_entity_id    TEXT NOT NULL REFERENCES entity(entity_id),
    owning_agent_id     TEXT NOT NULL REFERENCES agent(agent_id),
    profile_type        TEXT NOT NULL CHECK (profile_type IN ('talent', 'ip', 'athlete', 'creator', 'artist')),
    display_name        TEXT NOT NULL,
    first_seen_date     TEXT NOT NULL,                    -- when the record became known; drives the temporal split
    -- structured attributes used by the ranker (ADR-003)
    formats             TEXT NOT NULL CHECK (json_valid(formats)),           -- e.g. ["feature","series","podcast"]
    genres              TEXT NOT NULL CHECK (json_valid(genres)),            -- e.g. ["thriller","literary"]
    audience_segments   TEXT NOT NULL CHECK (json_valid(audience_segments)), -- e.g. ["18-34","family"]
    territories         TEXT NOT NULL CHECK (json_valid(territories)),       -- ISO-3166 alpha-2 codes
    tone_tags           TEXT NOT NULL CHECK (json_valid(tone_tags)),         -- e.g. ["dark","comedic"]
    languages           TEXT NOT NULL CHECK (json_valid(languages)),         -- ISO-639-1 codes
    career_stage        INTEGER NOT NULL CHECK (career_stage BETWEEN 1 AND 5),   -- 1 emerging ... 5 marquee
    budget_band         INTEGER NOT NULL CHECK (budget_band BETWEEN 1 AND 5),    -- 1 micro ... 5 tentpole
    availability_start  TEXT,                             -- NULL means unknown
    availability_end    TEXT,
    -- free text used by the embedding service
    bio_text            TEXT NOT NULL,
    bio_last_updated    TEXT NOT NULL,
    -- record hygiene
    source_system       TEXT NOT NULL,                    -- originating CRM or feed; 'synthetic' in the POC
    record_version      INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX ix_profile_entity ON profile(owning_entity_id);
CREATE INDEX ix_profile_first_seen ON profile(first_seen_date);

-- Sensitive attributes: bias audit only. The matching service has no read grant on this table.
CREATE TABLE profile_sensitive (
    profile_id          TEXT PRIMARY KEY REFERENCES profile(profile_id),
    gender              TEXT,
    ethnicity_proxy     TEXT,
    age_band            TEXT,
    recorded_basis      TEXT NOT NULL                     -- 'synthetic' in the POC; lawful basis reference in production
);

-- Explicit sharing of one profile with another entity, overriding entity_policy.
CREATE TABLE profile_visibility (
    profile_id          TEXT NOT NULL REFERENCES profile(profile_id),
    entity_id           TEXT NOT NULL REFERENCES entity(entity_id),
    granted_by_agent_id TEXT NOT NULL REFERENCES agent(agent_id),
    granted_date        TEXT NOT NULL,
    expires_date        TEXT,
    PRIMARY KEY (profile_id, entity_id)
);

-- Exclusivity and conflict constraints used as hard filters (ADR-003).
CREATE TABLE exclusivity (
    exclusivity_id      TEXT PRIMARY KEY,
    profile_id          TEXT NOT NULL REFERENCES profile(profile_id),
    constraint_type     TEXT NOT NULL CHECK (constraint_type IN
                            ('brand_category', 'format', 'territory', 'competitor', 'representation')),
    constraint_value    TEXT NOT NULL,                    -- e.g. 'beverages', 'series', 'US', or an entity_id
    start_date          TEXT NOT NULL,
    end_date            TEXT
);
CREATE INDEX ix_exclusivity_profile ON exclusivity(profile_id);

-- ---------------------------------------------------------------------------
-- Opportunities (briefs, rights, projects) and ground truth
-- ---------------------------------------------------------------------------
CREATE TABLE opportunity (
    opportunity_id      TEXT PRIMARY KEY,
    owning_entity_id    TEXT NOT NULL REFERENCES entity(entity_id),
    owning_agent_id     TEXT NOT NULL REFERENCES agent(agent_id),
    opportunity_type    TEXT NOT NULL CHECK (opportunity_type IN
                            ('book_to_film', 'brand_campaign', 'rights_sale', 'athlete_crossover', 'casting',
                             'sync_licensing', 'artist_brand')),
    title               TEXT NOT NULL,
    created_date        TEXT NOT NULL,                    -- drives the temporal split for queries
    status              TEXT NOT NULL CHECK (status IN ('open', 'closed', 'withdrawn')),
    -- structured attributes (same vocabulary as profile)
    formats             TEXT NOT NULL CHECK (json_valid(formats)),
    genres              TEXT NOT NULL CHECK (json_valid(genres)),
    audience_segments   TEXT NOT NULL CHECK (json_valid(audience_segments)),
    territories         TEXT NOT NULL CHECK (json_valid(territories)),
    tone_tags           TEXT NOT NULL CHECK (json_valid(tone_tags)),
    languages           TEXT NOT NULL CHECK (json_valid(languages)),
    career_stage_target INTEGER CHECK (career_stage_target BETWEEN 1 AND 5),
    budget_band         INTEGER NOT NULL CHECK (budget_band BETWEEN 1 AND 5),
    window_start        TEXT,
    window_end          TEXT,
    brand_category      TEXT,                             -- populated for brand_campaign and artist_brand; used by exclusivity filter
    sync_media_type     TEXT CHECK (sync_media_type IS NULL OR sync_media_type IN
                            ('film', 'series', 'advert', 'game', 'trailer')),  -- populated for sync_licensing
    -- free text
    brief_text          TEXT NOT NULL,
    source_system       TEXT NOT NULL
);
CREATE INDEX ix_opportunity_entity ON opportunity(owning_entity_id);
CREATE INDEX ix_opportunity_created ON opportunity(created_date);

-- Ground truth: each row is an event. Only outcome='closed' counts as a positive in evaluation.
CREATE TABLE deal (
    deal_id             TEXT PRIMARY KEY,
    opportunity_id      TEXT NOT NULL REFERENCES opportunity(opportunity_id),
    profile_id          TEXT NOT NULL REFERENCES profile(profile_id),
    deal_date           TEXT NOT NULL,
    outcome             TEXT NOT NULL CHECK (outcome IN ('closed', 'pitched_declined', 'withdrawn')),
    source_entity_id    TEXT NOT NULL REFERENCES entity(entity_id),  -- entity owning the opportunity
    target_entity_id    TEXT NOT NULL REFERENCES entity(entity_id),  -- entity owning the profile
    discovered_via      TEXT CHECK (discovered_via IN ('relationship', 'engine', 'inbound', 'unknown')),
    UNIQUE (opportunity_id, profile_id, deal_date)
);
CREATE INDEX ix_deal_date ON deal(deal_date);
CREATE INDEX ix_deal_opportunity ON deal(opportunity_id);

-- ---------------------------------------------------------------------------
-- Derived data: embeddings
-- ---------------------------------------------------------------------------
CREATE TABLE embedding (
    owner_type          TEXT NOT NULL CHECK (owner_type IN ('profile', 'opportunity')),
    owner_id            TEXT NOT NULL,
    model_name          TEXT NOT NULL,                    -- e.g. 'all-MiniLM-L6-v2'
    model_version       TEXT NOT NULL,
    dim                 INTEGER NOT NULL,
    vector              BLOB NOT NULL,                    -- float32 little-endian, length dim
    source_text_hash    TEXT NOT NULL,                    -- sha256 of the text embedded; detects stale vectors
    created_at          TEXT NOT NULL,
    PRIMARY KEY (owner_type, owner_id, model_name, model_version)
);

CREATE TABLE sentence_embedding (
    owner_type          TEXT NOT NULL CHECK (owner_type IN ('profile', 'opportunity')),
    owner_id            TEXT NOT NULL,
    model_name          TEXT NOT NULL,
    model_version       TEXT NOT NULL,
    sentence_idx        INTEGER NOT NULL,
    sentence_text       TEXT NOT NULL,
    vector              BLOB NOT NULL,
    PRIMARY KEY (owner_type, owner_id, model_name, model_version, sentence_idx)
);

-- ---------------------------------------------------------------------------
-- Human-in-the-loop and audit
-- ---------------------------------------------------------------------------
CREATE TABLE ranking_config (
    weight_version      TEXT PRIMARY KEY,                 -- e.g. 'w-2027-01-15-a'
    weights_json        TEXT NOT NULL CHECK (json_valid(weights_json)),
    tuned_on_split      TEXT NOT NULL,                    -- 'validation' or 'expert_initial'
    frozen_at           TEXT NOT NULL,
    notes               TEXT
);

CREATE TABLE match_review (
    review_id           TEXT PRIMARY KEY,
    opportunity_id      TEXT NOT NULL REFERENCES opportunity(opportunity_id),
    profile_id          TEXT NOT NULL REFERENCES profile(profile_id),
    reviewer_agent_id   TEXT NOT NULL REFERENCES agent(agent_id),
    decision            TEXT NOT NULL CHECK (decision IN ('accept', 'reject', 'defer')),
    comment             TEXT,
    weight_version      TEXT NOT NULL REFERENCES ranking_config(weight_version),
    score_breakdown     TEXT NOT NULL CHECK (json_valid(score_breakdown)),  -- the explanation as shown
    rank_shown          INTEGER NOT NULL,
    reviewed_at         TEXT NOT NULL
);
CREATE INDEX ix_review_opportunity ON match_review(opportunity_id);

CREATE TABLE audit_log (
    log_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_agent_id      TEXT REFERENCES agent(agent_id),
    action              TEXT NOT NULL,                    -- 'search', 'view_profile', 'review', 'filtered', 'grant_visibility'
    target_type         TEXT,
    target_id           TEXT,
    detail_json         TEXT CHECK (detail_json IS NULL OR json_valid(detail_json)),
    occurred_at         TEXT NOT NULL
);
CREATE INDEX ix_audit_actor_time ON audit_log(actor_agent_id, occurred_at);
