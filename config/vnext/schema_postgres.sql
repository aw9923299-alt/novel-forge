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

ALTER TABLE novel_forge_vnext.volume_compilations
    ADD COLUMN IF NOT EXISTS foreshadowing_edges_json jsonb NOT NULL DEFAULT '[]'::jsonb;

ALTER TABLE novel_forge_vnext.back_patches
    ADD COLUMN IF NOT EXISTS attempt_id text NOT NULL DEFAULT '';

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'novel_forge_vnext.volume_compilations'::regclass
          AND conname = 'vnext_compilation_status_check'
    ) THEN
        ALTER TABLE novel_forge_vnext.volume_compilations
            DROP CONSTRAINT volume_compilations_status_check,
            ADD CONSTRAINT vnext_compilation_status_check
                CHECK (status IN ('DRAFT', 'COMPILED', 'REJECTED', 'PARTIALLY_LOCKED', 'LOCKED'));
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'novel_forge_vnext.world_events'::regclass
          AND conname = 'vnext_world_event_op_check'
    ) THEN
        ALTER TABLE novel_forge_vnext.world_events
            DROP CONSTRAINT world_events_op_check,
            ADD CONSTRAINT vnext_world_event_op_check CHECK (op IN (
                'MOVE_ACTOR', 'TRANSFER_PROP', 'MUTATE_RESOURCE', 'SET_BELIEF', 'CHANGE_RELATION',
                'ADVANCE_CLOCK', 'PLANT_LATENT_CLUE', 'PLANT_LATENT_PROP', 'ACTOR_STATUS', 'RESOLVE_TRUTH'
            ));
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'novel_forge_vnext.back_patches'::regclass
          AND conname = 'vnext_back_patch_attempt_pkey'
    ) THEN
        ALTER TABLE novel_forge_vnext.back_patches
            DROP CONSTRAINT back_patches_pkey,
            ADD CONSTRAINT vnext_back_patch_attempt_pkey
                PRIMARY KEY (book_id, volume_no, ast_revision, patch_id, attempt_id);
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS novel_forge_vnext.run_checkpoints (
    book_id text NOT NULL,
    volume_no integer NOT NULL CHECK (volume_no > 0),
    phase text NOT NULL CHECK (phase IN ('pass0', 'pass1', 'pass4_scene', 'pass4_audit', 'pass4_commit')),
    unit_id text NOT NULL,
    run_key text NOT NULL,
    input_digest text NOT NULL CHECK (input_digest ~ '^[0-9a-f]{64}$'),
    base_commit_digest text NOT NULL CHECK (base_commit_digest ~ '^[0-9a-f]{64}$'),
    effective_blueprint_digest text NOT NULL CHECK (effective_blueprint_digest ~ '^[0-9a-f]{64}$'),
    stage_version text NOT NULL,
    payload_refs_json jsonb NOT NULL DEFAULT '{}',
    bounded_payload_json jsonb NOT NULL DEFAULT '{}',
    output_digest text NOT NULL DEFAULT '' CHECK (output_digest = '' OR output_digest ~ '^[0-9a-f]{64}$'),
    status text NOT NULL CHECK (status IN ('IN_PROGRESS', 'COMPLETED', 'STALE', 'FAILED')),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CHECK (status <> 'COMPLETED' OR output_digest <> ''),
    PRIMARY KEY (book_id, volume_no, phase, unit_id)
);
