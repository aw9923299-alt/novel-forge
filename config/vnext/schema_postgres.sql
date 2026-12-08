CREATE SCHEMA IF NOT EXISTS novel_forge_vnext;

CREATE TABLE IF NOT EXISTS novel_forge_vnext.volume_compilations (
    book_id text NOT NULL,
    volume_no integer NOT NULL CHECK (volume_no > 0),
    ast_revision integer NOT NULL CHECK (ast_revision > 0),
    status text NOT NULL CHECK (status IN ('DRAFT', 'COMPILED', 'REJECTED')),
    base_world_chapter integer NOT NULL CHECK (base_world_chapter >= 0),
    roadmap_json jsonb NOT NULL,
    replay_report_json jsonb,
    ast_sha256 text NOT NULL CHECK (ast_sha256 ~ '^[0-9a-f]{64}$'),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (book_id, volume_no, ast_revision)
);

CREATE TABLE IF NOT EXISTS novel_forge_vnext.volume_ir_chapters (
    book_id text NOT NULL,
    volume_no integer NOT NULL,
    ast_revision integer NOT NULL,
    chapter_no integer NOT NULL CHECK (chapter_no > 0),
    lifecycle text NOT NULL CHECK (lifecycle IN (
        'DRAFT_IR', 'PATCHED_IR', 'LOCKED_IR', 'RENDERED_PROSE', 'PUBLISHED_FROZEN'
    )),
    chapter_ir_json jsonb NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (book_id, volume_no, ast_revision, chapter_no),
    FOREIGN KEY (book_id, volume_no, ast_revision)
        REFERENCES novel_forge_vnext.volume_compilations ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS novel_forge_vnext.world_events (
    book_id text NOT NULL,
    volume_no integer NOT NULL,
    ast_revision integer NOT NULL,
    event_id text NOT NULL,
    chapter_no integer NOT NULL,
    scene_no integer CHECK (scene_no > 0),
    seq_in_chapter integer NOT NULL CHECK (seq_in_chapter >= 0),
    origin text NOT NULL CHECK (origin IN ('ON_SCREEN', 'OFF_SCREEN_DAEMON', 'BACK_PATCH')),
    op text NOT NULL CHECK (op IN (
        'MOVE_ACTOR', 'TRANSFER_PROP', 'MUTATE_RESOURCE', 'SET_BELIEF',
        'CHANGE_RELATION', 'ADVANCE_CLOCK', 'PLANT_LATENT_CLUE', 'ACTOR_STATUS', 'RESOLVE_TRUTH'
    )),
    actor_id text,
    region text NOT NULL,
    entity_refs text[] NOT NULL,
    payload_json jsonb NOT NULL,
    preconditions text[] NOT NULL,
    observable_tell text NOT NULL,
    PRIMARY KEY (book_id, volume_no, ast_revision, event_id),
    UNIQUE (book_id, volume_no, ast_revision, chapter_no, seq_in_chapter),
    FOREIGN KEY (book_id, volume_no, ast_revision, chapter_no)
        REFERENCES novel_forge_vnext.volume_ir_chapters ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_vnext_world_events_entities
    ON novel_forge_vnext.world_events USING GIN (entity_refs);

CREATE INDEX IF NOT EXISTS idx_vnext_world_events_region
    ON novel_forge_vnext.world_events (book_id, region, chapter_no DESC);

CREATE TABLE IF NOT EXISTS novel_forge_vnext.back_patches (
    book_id text NOT NULL,
    volume_no integer NOT NULL,
    ast_revision integer NOT NULL,
    patch_id text NOT NULL,
    origin_chapter integer NOT NULL CHECK (origin_chapter > 0),
    target_chapter integer NOT NULL CHECK (target_chapter > 0),
    target_scene_no integer CHECK (target_scene_no > 0),
    tier text NOT NULL CHECK (tier IN ('T0_INERT', 'T1_LATENT_ENTITY', 'T2_CAUSAL_REWIRE')),
    status text NOT NULL CHECK (status IN ('PENDING', 'APPLIED', 'REJECTED')),
    patch_json jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (book_id, volume_no, ast_revision, patch_id),
    FOREIGN KEY (book_id, volume_no, ast_revision)
        REFERENCES novel_forge_vnext.volume_compilations ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS novel_forge_vnext.daemon_turns (
    book_id text NOT NULL,
    volume_no integer NOT NULL,
    ast_revision integer NOT NULL,
    turn_id text NOT NULL,
    daemon_id text NOT NULL,
    triggered_at_chapter integer NOT NULL CHECK (triggered_at_chapter > 0),
    trigger_reason text NOT NULL,
    fog_of_war_sha256 text NOT NULL,
    proposal_json jsonb NOT NULL,
    arbitration_status text NOT NULL CHECK (arbitration_status IN ('PENDING', 'ACCEPTED', 'REJECTED')),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (book_id, volume_no, ast_revision, turn_id),
    FOREIGN KEY (book_id, volume_no, ast_revision)
        REFERENCES novel_forge_vnext.volume_compilations ON DELETE CASCADE
);
