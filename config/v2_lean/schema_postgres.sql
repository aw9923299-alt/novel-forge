BEGIN;
CREATE SCHEMA IF NOT EXISTS "novel_forge_v2";

CREATE TABLE IF NOT EXISTS "novel_forge_v2".ledger_snapshots (
    book_id TEXT NOT NULL,
    chapter_no INTEGER NOT NULL CHECK (chapter_no >= 0),
    ledger_json JSONB NOT NULL CHECK (jsonb_typeof(ledger_json) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, chapter_no)
);

CREATE TABLE IF NOT EXISTS "novel_forge_v2".chapter_plans (
    book_id TEXT NOT NULL,
    chapter_no INTEGER NOT NULL CHECK (chapter_no > 0),
    version INTEGER NOT NULL CHECK (version > 0),
    plan_json JSONB NOT NULL CHECK (jsonb_typeof(plan_json) = 'object'),
    human_approved BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, chapter_no, version)
);

CREATE TABLE IF NOT EXISTS "novel_forge_v2".chapter_skeletons (
    book_id TEXT NOT NULL,
    chapter_no INTEGER NOT NULL CHECK (chapter_no > 0),
    version INTEGER NOT NULL CHECK (version > 0),
    skeleton_json JSONB NOT NULL CHECK (jsonb_typeof(skeleton_json) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, chapter_no, version)
);

CREATE TABLE IF NOT EXISTS "novel_forge_v2".scene_drafts (
    book_id TEXT NOT NULL,
    chapter_no INTEGER NOT NULL CHECK (chapter_no > 0),
    scene_no INTEGER NOT NULL CHECK (scene_no BETWEEN 1 AND 4),
    version INTEGER NOT NULL CHECK (version > 0),
    prose TEXT NOT NULL,
    stale BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, chapter_no, scene_no, version)
);

CREATE TABLE IF NOT EXISTS "novel_forge_v2".chapter_artifacts (
    book_id TEXT NOT NULL,
    chapter_no INTEGER NOT NULL CHECK (chapter_no > 0),
    status TEXT NOT NULL CHECK (status IN ('planned', 'drafted', 'polished', 'committed')),
    raw_prose TEXT,
    polished_prose TEXT,
    audit_issues_json JSONB NOT NULL CHECK (jsonb_typeof(audit_issues_json) = 'array'),
    committed_deltas_json JSONB NOT NULL CHECK (jsonb_typeof(committed_deltas_json) = 'array'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, chapter_no)
);

CREATE TABLE IF NOT EXISTS "novel_forge_v2".llm_traces (
    trace_id TEXT NOT NULL,
    span_id TEXT NOT NULL,
    book_id TEXT NOT NULL,
    chapter_no INTEGER NOT NULL CHECK (chapter_no > 0),
    stage TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    evidence_json JSONB NOT NULL CHECK (jsonb_typeof(evidence_json) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (trace_id, span_id)
);

CREATE TABLE IF NOT EXISTS "novel_forge_v2".book_blueprints (
    book_id TEXT NOT NULL,
    freeze_id TEXT NOT NULL,
    blueprint_sha256 TEXT NOT NULL,
    blueprint_json JSONB NOT NULL CHECK (jsonb_typeof(blueprint_json) = 'object'),
    manifest_json JSONB NOT NULL CHECK (jsonb_typeof(manifest_json) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, freeze_id)
);

CREATE TABLE IF NOT EXISTS "novel_forge_v2".volume_arc_freezes (
    book_id TEXT NOT NULL,
    volume_no INT NOT NULL CHECK (volume_no > 0),
    freeze_id TEXT NOT NULL,
    arcs_sha256 TEXT NOT NULL,
    arcs_json JSONB NOT NULL CHECK (jsonb_typeof(arcs_json) = 'array'),
    manifest_json JSONB NOT NULL CHECK (jsonb_typeof(manifest_json) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, volume_no, freeze_id)
);

CREATE TABLE IF NOT EXISTS "novel_forge_v2".entity_event_index (
    book_id TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    chapter_no INT NOT NULL,
    entity_name TEXT NOT NULL,
    summary TEXT NOT NULL,
    state_snapshot_json JSONB NOT NULL,
    prose_excerpt TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, entity_type, entity_id, chapter_no)
);
CREATE INDEX IF NOT EXISTS idx_v2_entity_event_lookup
    ON "novel_forge_v2".entity_event_index (book_id, entity_type, entity_id, chapter_no DESC);

ALTER TABLE "novel_forge_v2".ledger_snapshots
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
ALTER TABLE "novel_forge_v2".chapter_plans
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
ALTER TABLE "novel_forge_v2".scene_drafts
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
ALTER TABLE "novel_forge_v2".chapter_artifacts
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
ALTER TABLE "novel_forge_v2".llm_traces
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

COMMIT;
