from uuid import uuid4

import pytest

from novel_forge.v2.models import ChapterArtifact, EntityEventRecord, StateLedger
from novel_forge.v2.storage import InMemoryStoryStore, PostgresStoryStore
from novel_forge.vnext.models import ChapterIR, VolumeAST, WorldState, canonical_sha256
from novel_forge.vnext.storage import InMemoryVNextStore, PostgresVNextStore
from novel_forge.vnext.world_engine import WorldReplayEngine


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.postgres)])
def stores(request, tmp_path):
    if request.param == "memory":
        return InMemoryVNextStore(), InMemoryStoryStore(tmp_path)
    dsn = request.getfixturevalue("postgres_dsn")
    vnext = PostgresVNextStore(dsn)
    story = PostgresStoryStore(dsn, tmp_path, role="test")
    vnext.ensure_schema()
    story.ensure_schema()
    return vnext, story


def checkpoint(book, phase="pass1", **overrides):
    from novel_forge.vnext.checkpoints import RunCheckpoint

    data = dict(
        run_key="job",
        book_id=book,
        volume_no=1,
        phase=phase,
        unit_id="1",
        input_digest="a" * 64,
        base_commit_digest="b" * 64,
        effective_blueprint_digest="c" * 64,
        stage_version="v3.3-test",
        output_digest="d" * 64,
        status="COMPLETED",
    )
    return RunCheckpoint(**(data | overrides))


def test_staging_is_durable_replaceable_and_outside_authoritative_history(stores):
    store, _ = stores
    assert hasattr(store, "save_checkpoint")
    book = f"stage-{uuid4().hex}"
    cp = checkpoint(book, bounded_payload_json={"candidate": {"entity_refs": ["hero"]}})
    store.save_checkpoint(cp)
    store.save_checkpoint(cp)
    assert store.get_checkpoint(book, 1, "pass1", "1") == cp
    assert store.list_checkpoints(book, 1, "pass1") == [cp]
    assert store.get_volume_ast(book, 1) is None
    assert store.query_events_by_entities(book, ["hero"], [], 9, None) == []
    store.invalidate_checkpoints(book, 1, "pass1", ["1"])
    assert store.get_checkpoint(book, 1, "pass1", "1").status == "STALE"
    with pytest.raises(ValueError, match="invalidated"):
        store.save_checkpoint(cp)
    newer = checkpoint(book, run_key="changed", input_digest="f" * 64)
    store.save_checkpoint(newer)
    assert store.list_checkpoints(book, 1) == [newer]


def commit_inputs(stores):
    from novel_forge.vnext.checkpoints import chapter_ir_digest, final_text_hash

    store, story = stores
    book = f"render-{uuid4().hex}"
    chapter = ChapterIR(chapter_no=1, lifecycle="LOCKED_IR")
    ast = VolumeAST(book_id=book, volume_no=1, status="LOCKED", chapters=[chapter])
    world = WorldState(book_id=book)
    store.save_volume_compilation(ast, WorldReplayEngine.replay_volume(world, ast))
    previous = StateLedger(
        book_id=book, current_chapter=0, volume_arc_goal="", world_rules_summary=""
    )
    story.save_ledger_snapshot(previous)
    ledger = previous.model_copy(update={"current_chapter": 1})
    artifact = ChapterArtifact(status="committed", polished_prose="同一正文。")
    final = final_text_hash(artifact.polished_prose)
    cp = checkpoint(book, "pass4_commit", output_digest=final)
    revision = ast.model_copy(deep=True)
    revision.ast_revision += 1
    revision.chapters[0].lifecycle = "RENDERED_PROSE"
    revision.roadmap.update(
        commit_manifest={
            "1": {
                "input_digest": cp.input_digest,
                "final_text_hash": final,
                "chapter_ir_digest": chapter_ir_digest(chapter),
            }
        },
        rendered_chapters={"1": canonical_sha256(artifact.polished_prose)},
        entity_index_watermark=1,
    )
    cp.payload_refs_json["manifest_digest"] = canonical_sha256(
        revision.roadmap["commit_manifest"]["1"]
    )
    event = EntityEventRecord(
        entity_type="character",
        entity_id="x",
        entity_name="人",
        chapter_no=1,
        summary="抵达",
    )
    return dict(
        expected=ast,
        revision=revision,
        replay=WorldReplayEngine.replay_volume(world, revision),
        previous=previous,
        ledger=ledger,
        artifact=artifact,
        expected_drafts=[],
        entity_events=[event],
        checkpoint=cp,
    )


def test_authoritative_commit_rolls_back_both_stores_then_is_idempotent(
    stores, monkeypatch, tmp_path
):
    from novel_forge.vnext import storage

    assert hasattr(storage.VNextStore, "save_checkpoint")
    from novel_forge.vnext.commit_coordinator import commit_rendered_chapter

    vnext, story = stores
    data = commit_inputs(stores)
    book = data["previous"].book_id
    original_save = vnext.save_checkpoint

    def inject_fault(receipt):
        original_save(receipt)
        raise RuntimeError("failure while installing completion receipt")

    monkeypatch.setattr(vnext, "save_checkpoint", inject_fault)
    with pytest.raises(RuntimeError, match="completion receipt"):
        commit_rendered_chapter(vnext, story, **data)
    assert story.get_ledger(book, 1) is None
    assert story.get_chapter_artifact(book, 1) is None
    assert story.query_entity_history(book, "character", "x", before_chapter=2) == []
    assert vnext.get_volume_ast(book, 1) == data["expected"]
    assert vnext.list_checkpoints(book, 1) == []
    assert not (tmp_path / book / "ch01_final.md").exists()
    monkeypatch.setattr(vnext, "save_checkpoint", original_save)
    first = commit_rendered_chapter(vnext, story, **data)
    again = commit_rendered_chapter(vnext, story, **data)
    assert first == again == vnext.get_volume_ast(book, 1) == data["revision"]
    artifact = story.get_chapter_artifact(book, 1)
    assert artifact.polished_prose == data["artifact"].polished_prose
    assert artifact.audit_issues[:-1] == data["artifact"].audit_issues
    [marker] = [
        issue for issue in artifact.audit_issues if issue.category == "final_text_hash"
    ]
    assert (marker.severity, marker.excerpt) == (
        "info",
        data["checkpoint"].output_digest,
    )
    if isinstance(story, PostgresStoryStore):
        with story._connection() as conn:
            row = story._execute(
                conn,
                """SELECT audit_issues_json FROM {schema}.chapter_artifacts
                                          WHERE book_id=%s AND chapter_no=1""",
                (book,),
            ).fetchone()
            assert row[0][-1]["excerpt"] == data["checkpoint"].output_digest
    assert story.get_ledger(book, 1) == data["ledger"]
    assert vnext.get_checkpoint(book, 1, "pass4_commit", "1") == data["checkpoint"]
    conflicting = data["artifact"].model_copy(update={"polished_prose": "另一正文"})
    with pytest.raises(ValueError):
        commit_rendered_chapter(vnext, story, **(data | {"artifact": conflicting}))


def test_commit_rejects_manifest_not_bound_by_checkpoint(stores):
    from novel_forge.vnext.commit_coordinator import commit_rendered_chapter

    vnext, story = stores
    data = commit_inputs(stores)
    data["checkpoint"].payload_refs_json["manifest_digest"] = "f" * 64
    with pytest.raises(ValueError, match="manifest"):
        commit_rendered_chapter(vnext, story, **data)
    assert story.get_ledger(data["ledger"].book_id, 1) is None


@pytest.mark.postgres
def test_v32_five_table_upgrade_preserves_all_existing_rows(postgres_dsn):
    """Exercise both applications of the real migration against a private v3.2 schema."""
    from hashlib import sha256
    from pathlib import Path

    import psycopg
    from psycopg import sql

    ddl = (
        Path(__file__).resolve().parents[2] / "config/vnext/schema_postgres.sql"
    ).read_text(encoding="utf-8")
    boundary = "\nCREATE TABLE IF NOT EXISTS novel_forge_vnext.run_checkpoints ("
    before, marker, _ = ddl.partition(boundary)
    assert (
        marker
        and sha256(before.encode()).hexdigest()
        == "b11ff8a84aa68517f06d1232e13e0c54257d671515c0e18ccaca4ad603ad2dc7"
    )
    # Rollback removes only this invocation's unique shadow schema. Other sessions retain the test DB.
    schema = f"nf_upgrade_{uuid4().hex}"
    tables = [
        "volume_compilations",
        "volume_ir_chapters",
        "world_events",
        "back_patches",
        "daemon_turns",
    ]
    with psycopg.connect(postgres_dsn) as db, db.transaction(force_rollback=True):
        db.execute(before.replace("novel_forge_vnext", schema), prepare=False)
        db.execute(
            sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema))
        )
        db.execute(
            "INSERT INTO volume_compilations(book_id,volume_no,ast_revision,status,base_world_chapter,roadmap_json,ast_sha256) VALUES ('old',1,1,'COMPILED',0,'{}',repeat('a',64))"
        )
        db.execute(
            "INSERT INTO volume_ir_chapters(book_id,volume_no,ast_revision,chapter_no,lifecycle,chapter_ir_json) VALUES ('old',1,1,1,'DRAFT_IR','{}')"
        )
        db.execute(
            "INSERT INTO world_events VALUES ('old',1,1,'event',1,NULL,0,'ON_SCREEN','ADVANCE_CLOCK',NULL,'',ARRAY['actor'],'{}',ARRAY[]::text[],'')"
        )
        db.execute(
            "INSERT INTO back_patches(book_id,volume_no,ast_revision,patch_id,origin_chapter,target_chapter,tier,status,patch_json) VALUES ('old',1,1,'patch',2,1,'T0_INERT','APPLIED','{}')"
        )
        db.execute(
            "INSERT INTO daemon_turns(book_id,volume_no,ast_revision,turn_id,daemon_id,triggered_at_chapter,trigger_reason,fog_of_war_sha256,proposal_json,arbitration_status) VALUES ('old',1,1,'turn','daemon',1,'reason','fog','{}','ACCEPTED')"
        )

        def contents():
            return {
                name: db.execute(
                    sql.SQL("SELECT * FROM {}").format(sql.Identifier(name))
                ).fetchall()
                for name in tables
            }

        snapshots = contents()
        assert all(len(rows) == 1 for rows in snapshots.values())
        assert db.execute(
            "SELECT to_regclass(%s)", (f"{schema}.run_checkpoints",)
        ).fetchone() == (None,)
        for _ in range(2):
            db.execute(ddl.replace("novel_forge_vnext", schema), prepare=False)
            assert contents() == snapshots
            assert db.execute("SELECT count(*) FROM run_checkpoints").fetchone() == (0,)


@pytest.mark.postgres
def test_external_v2_connection_remains_owned_by_caller(postgres_dsn, tmp_path):
    import psycopg

    story = PostgresStoryStore(postgres_dsn, tmp_path, role="test")
    story.ensure_schema()
    book = f"shared-{uuid4().hex}"
    previous = StateLedger(
        book_id=book, current_chapter=0, volume_arc_goal="", world_rules_summary=""
    )
    story.save_ledger_snapshot(previous)
    chapter = previous.model_copy(update={"current_chapter": 1})
    artifact = ChapterArtifact(status="committed", polished_prose="共同事务。")
    event = EntityEventRecord(
        entity_type="character",
        entity_id="x",
        entity_name="人",
        chapter_no=1,
        summary="进场",
    )
    with psycopg.connect(postgres_dsn) as conn:
        with conn.transaction(force_rollback=True):
            story.commit_chapter(previous, chapter, artifact, conn=conn)
            story.save_entity_events(book, [event], conn=conn)
            assert story._read_ledger(conn, book, 1) == chapter
            assert story.get_ledger(book, 1) is None
        assert story.get_chapter_artifact(book, 1) is None
        assert not story.query_entity_history(book, "character", "x")
        assert not (tmp_path / book / "ch01_final.md").exists()


def test_legacy_adoption_rechecks_v2_under_book_lock_without_adding_new_receipts(
    stores,
):
    from novel_forge.vnext import commit_coordinator

    assert hasattr(commit_coordinator, "confirm_legacy_rendered_chapter")
    store, story = stores
    data = commit_inputs(stores)
    ast, ledger = data["expected"], data["ledger"]
    n, book = ledger.current_chapter, ledger.book_id
    revision = data["revision"]
    revision.roadmap.pop("commit_manifest")
    revision.roadmap.pop("entity_index_watermark")
    proof = WorldReplayEngine.replay_volume(WorldState(book_id=book), revision)
    args = dict(
        expected=ast,
        revision=revision,
        replay=proof,
        previous=data["previous"],
        ledger=ledger,
        artifact=data["artifact"],
        expected_drafts=[],
    )
    # During receipt-file validation another canonical writer may have rolled back the V2 commit.
    with pytest.raises(ValueError, match="legacy V2"):
        commit_coordinator.confirm_legacy_rendered_chapter(store, story, **args)
    assert store.get_volume_ast(book, 1) == ast
    story.commit_chapter(data["previous"], ledger, data["artifact"])
    result = commit_coordinator.confirm_legacy_rendered_chapter(store, story, **args)
    assert result == revision and store.get_volume_ast(book, 1) == revision
    assert store.get_checkpoint(book, 1, "pass4_commit", str(n)) is None
    assert story.get_chapter_artifact(book, n) == data["artifact"]
    # An unrelated V2 book snapshot cannot recreate a missing source compilation.
    store.delete_volume_revision(book, 1, revision.ast_revision)
    store.delete_volume_revision(book, 1, ast.ast_revision)
    with pytest.raises(ValueError, match="source revision"):
        commit_coordinator.confirm_legacy_rendered_chapter(store, story, **args)
