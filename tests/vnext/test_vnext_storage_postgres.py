from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import psycopg
import pytest

from novel_forge.vnext.models import canonical_sha256

from novel_forge.vnext import (
    BackPatchDirective,
    ChapterIR,
    DaemonMoveProposal,
    ImmutableChapterError,
    InMemoryVNextStore,
    PostgresVNextStore,
    SceneIR,
    SkeletonProsePair,
    VolumeAST,
    WorldReplayEngine,
    WorldState,
    append_skeleton_prose_pair,
)


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.postgres)])
def store(request):
    if request.param == "memory":
        return InMemoryVNextStore()
    result = PostgresVNextStore(request.getfixturevalue("postgres_dsn"))
    result.ensure_schema()
    return result


@pytest.fixture
def book():
    return f"vnext-{uuid4().hex}"


def _ast(book, chapters, *, revision=1, status="DRAFT"):
    return VolumeAST(
        book_id=book,
        volume_no=1,
        ast_revision=revision,
        status=status,
        roadmap={"arc": ["暗潮", "守闸"]},
        chapters=chapters,
    )


def test_transactional_ast_and_index_roundtrip(store, book, make_event):
    event1 = make_event(
        "CHANGE_RELATION",
        {"source_id": "captain", "target_id": "dockers", "stance": "欠债"},
        chapter=1,
        region="南湾",
        preconditions=["resource:captain.salt>=0"],
    )
    event2 = make_event(
        "MOVE_ACTOR",
        {"actor_id": "pilot", "location": "码头"},
        chapter=2,
        region="北湾",
        entity_refs=["dockers", "pilot"],
    )
    ast = _ast(
        book,
        [
            ChapterIR(chapter_no=2, scenes=[SceneIR(scene_no=1, events=[event2])]),
            ChapterIR(chapter_no=1, events=[event1]),
        ],
    )
    report = WorldReplayEngine.replay_volume(WorldState(book_id=book), ast)
    digest = store.save_volume_compilation(ast, report)
    assert len(digest) == 64
    assert (
        store.save_volume_compilation(
            ast, report.model_copy(update={"elapsed_ms": 999})
        )
        == digest
    )
    assert store.get_volume_ast(book, 1) == ast
    queried = store.query_events_by_entities(
        book,
        ["captain", "pilot"],
        ["南湾"],
        3,
        10,
        scope="selected_revision",
        selected_revision=(1, 1),
    )
    assert [event.event_id for event in queried] == [event2.event_id, event1.event_id]
    assert queried[0].scene_no == 1 and queried[0].entity_refs == ["dockers", "pilot"]
    assert queried[1].preconditions == event1.preconditions
    assert [
        event.event_id
        for event in store.query_events_by_entities(
            book,
            (),
            ["北湾"],
            3,
            1,
            scope="selected_revision",
            selected_revision=(1, 1),
        )
    ] == [event2.event_id]
    assert [
        event.event_id
        for event in store.query_events_by_entities(
            book,
            ["dockers"],
            (),
            2,
            1,
            scope="selected_revision",
            selected_revision=(1, 1),
        )
    ] == [event1.event_id]
    assert not store.query_events_by_entities("other-book", ["dockers"], (), 3, None)
    with pytest.raises(ValueError, match="does not bind"):
        store.save_volume_compilation(
            ast.model_copy(update={"roadmap": {"touched": True}}), report
        )
    with pytest.raises(ValueError, match="different evidence"):
        store.save_volume_compilation(ast)
    assert store.get_volume_ast(book, 1) == ast
    readback = store.get_volume_ast(book, 1)
    readback.roadmap.clear()
    assert store.get_volume_ast(book, 1).roadmap == ast.roadmap
    store.delete_volume_revision(book, 1, 1)
    assert store.get_volume_ast(book, 1) is None
    assert not store.query_events_by_entities(book, ["dockers"], (), 3, 10)


def test_chapter_update_replaces_event_index_and_preserves_prior_revision(
    store, book, make_event
):
    event = make_event(
        "CHANGE_RELATION",
        {"source_id": "pilot", "target_id": "captain", "stance": "enemy"},
    )
    old = ChapterIR(chapter_no=1, events=[event])
    prior = _ast(book, [old])
    store.save_volume_compilation(prior)
    store.save_volume_compilation(_ast(book, [old], revision=2, status="COMPILED"))
    changed_event = make_event(
        "ADVANCE_CLOCK", {"elapsed_days_delta": 1}, event_id="new"
    )
    updated = ChapterIR(chapter_no=1, lifecycle="PATCHED_IR", events=[changed_event])
    store.update_chapter_ir(book, 1, 2, updated)
    assert store.get_volume_ast(book, 1, 1) == prior
    latest = store.get_volume_ast(book, 1)
    assert latest.chapters == [updated] and latest.status == "DRAFT"
    assert not store.query_events_by_entities(
        book, ["pilot"], (), 2, 5, scope="selected_revision", selected_revision=(1, 2)
    )
    store.delete_volume_revision(book, 1, 2)
    assert store.get_volume_ast(book, 1) == prior
    assert store.query_events_by_entities(
        book, ["pilot"], (), 2, 1, scope="selected_revision", selected_revision=(1, 1)
    ) == [event]


def test_published_frozen_blocks_writes_deletes_and_revisions(store, book, make_event):
    event = make_event("ADVANCE_CLOCK", {"elapsed_days_delta": 1})
    chapter = ChapterIR(chapter_no=1, lifecycle="RENDERED_PROSE", events=[event])
    store.save_volume_compilation(_ast(book, [chapter]))
    frozen = chapter.model_copy(update={"lifecycle": "PUBLISHED_FROZEN"})
    store.update_chapter_ir(book, 1, 1, frozen)
    with pytest.raises(ImmutableChapterError):
        store.update_chapter_ir(book, 1, 1, chapter)
    with pytest.raises(ImmutableChapterError):
        store.save_volume_compilation(_ast(book, [chapter], revision=2))
    with pytest.raises(ImmutableChapterError):
        store.delete_volume_revision(book, 1, 1)
    assert store.get_volume_ast(book, 1, 1).chapters == [frozen]
    assert store.get_volume_ast(book, 1, 2) is None
    store.save_volume_compilation(_ast(book, [frozen], revision=2))
    assert store.get_volume_ast(book, 1, 2).chapters == [frozen]


def test_daemon_and_patch_evidence_share_compilation_lifetime(store, book, make_event):
    chapter = ChapterIR(chapter_no=1)
    event = make_event("ADVANCE_CLOCK", {"elapsed_days_delta": 1}, origin="BACK_PATCH")
    patch = BackPatchDirective(
        patch_id="bp-2",
        origin_chapter=2,
        target_chapter=1,
        tier="T1_LATENT_ENTITY",
        proposed_events=[event],
    )
    turn = DaemonMoveProposal(
        turn_id="turn-1",
        daemon_id="daemon-1",
        triggered_at_chapter=2,
        trigger_reason="北湾断航",
        fog_of_war_sha256="a" * 64,
        proposed_events=[event],
    )
    with pytest.raises(KeyError):
        store.save_back_patch(book, 1, 1, patch)
    store.save_volume_compilation(_ast(book, [chapter]))
    for _ in range(2):
        store.save_back_patch(book, 1, 1, patch)
        store.save_daemon_turn(book, 1, 1, turn)
    with pytest.raises(ValueError, match="different evidence"):
        store.save_daemon_turn(
            book, 1, 1, turn.model_copy(update={"trigger_reason": "replacement"})
        )
    assert store.list_back_patches(book, 1, 1) == [patch]
    assert store.list_daemon_turns(book, 1, 1) == [turn]
    store.delete_volume_revision(book, 1, 1)
    assert store.list_back_patches(book, 1, 1) == []
    assert store.list_daemon_turns(book, 1, 1) == []


@pytest.mark.postgres
def test_postgres_schema_is_idempotent_and_gin_supports_overlap(postgres_dsn):
    store = PostgresVNextStore(postgres_dsn)
    with ThreadPoolExecutor(max_workers=2) as executor:
        assert list(executor.map(lambda _: store.ensure_schema(), range(2))) == [
            None,
            None,
        ]
    with psycopg.connect(postgres_dsn) as db:
        tables = db.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'novel_forge_vnext'"
        ).fetchall()
        assert {row[0] for row in tables} == {
            "volume_compilations",
            "volume_ir_chapters",
            "world_events",
            "back_patches",
            "daemon_turns",
            "run_checkpoints",
        }
        indexes = dict(
            db.execute(
                "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'novel_forge_vnext'"
            ).fetchall()
        )
        assert "USING gin (entity_refs)" in indexes["idx_vnext_world_events_entities"]
        assert "idx_vnext_world_events_region" in indexes
        db.execute("SET LOCAL enable_seqscan = off")
        plan = db.execute(
            "EXPLAIN SELECT event_id FROM novel_forge_vnext.world_events WHERE entity_refs && %s::text[]",
            (["vnext-gin-a", "vnext-gin-b"],),
        ).fetchall()
        assert any(
            "Bitmap Index Scan on idx_vnext_world_events_entities" in row[0]
            for row in plan
        )


@pytest.mark.postgres
def test_postgres_event_write_failure_rolls_back_every_table(
    postgres_dsn, book, make_event, monkeypatch
):
    store = PostgresVNextStore(postgres_dsn)
    store.ensure_schema()
    good = make_event(
        "MUTATE_RESOURCE", {"owner_id": "captain", "resource_key": "salt", "delta": 1}
    )
    insert_events = store._index_events

    def fail_after_indexing(cursor, key, chapter):
        insert_events(cursor, key, chapter)
        raise RuntimeError("interrupted after indexing")

    monkeypatch.setattr(store, "_index_events", fail_after_indexing)
    ast = _ast(book, [ChapterIR(chapter_no=1, events=[good])])
    with pytest.raises(RuntimeError, match="interrupted after indexing"):
        store.save_volume_compilation(ast)
    assert store.get_volume_ast(book, 1) is None
    assert not store.query_events_by_entities(book, ["captain"], (), 2, 10)
    with psycopg.connect(postgres_dsn) as db:
        assert (
            db.execute(
                "SELECT count(*) FROM novel_forge_vnext.volume_ir_chapters WHERE book_id = %s",
                (book,),
            ).fetchone()[0]
            == 0
        )


def test_training_archive_concurrent_atomic_appends_and_validation(tmp_path):
    path = tmp_path / "samples" / "writer.jsonl"
    pair = SkeletonProsePair(
        book_id="沉潮账簿",
        volume_no=1,
        chapter_no=3,
        scene_no=1,
        scene_ir_json={"scene_no": 1, "goal": "找回残缺铜印"},
        world_slice_summary="陈潮把红缆递给魏岬",
        generated_prose="船靠岸了。\n只露出半截缆绳。",
        human_edited_prose="船尾贴住码头。",
        quality_tags=["clean-replay"],
    )
    chapters = range(3, 13)
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(
            executor.map(
                lambda chapter: append_skeleton_prose_pair(
                    path, pair.model_copy(update={"chapter_no": chapter})
                ),
                chapters,
            )
        )
    lines = [
        SkeletonProsePair.model_validate_json(row)
        for row in path.read_bytes().splitlines()
    ]
    assert sorted(lines, key=lambda item: item.chapter_no) == [
        pair.model_copy(update={"chapter_no": chapter}) for chapter in chapters
    ]
    existing = path.read_bytes() + b"{"
    path.write_bytes(existing)
    with pytest.raises(ValueError, match="partial last record"):
        append_skeleton_prose_pair(path, pair)
    assert path.read_bytes() == existing


def test_training_shards_are_immutable_and_merge_in_numeric_order(tmp_path):
    from novel_forge.vnext import training_archive as archive

    pair_data = dict(
        book_id="harbor",
        volume_no=1,
        scene_no=1,
        scene_ir_json={},
        world_slice_summary="渡口",
        generated_prose="起潮",
        schema_version=2,
        entry_state_hash="a" * 64,
        writer_input_hash=canonical_sha256({"system": "写手", "user": "入场"}),
        writer_input={"system": "写手", "user": "入场"},
        scene_contract_hash=canonical_sha256({}),
        commit_manifest_hash="d" * 64,
    )
    for n in (65536, 100, 99):
        pair = archive.SkeletonProsePair(chapter_no=n, **pair_data)
        path = archive.write_training_shard(tmp_path, pair)
        original = path.stat()
        assert path == tmp_path / f"training_shards/vol01/ch{n:02d}_s01.json"
        archive.write_training_shard(tmp_path, pair)
        assert path.stat().st_mtime_ns == original.st_mtime_ns
        with pytest.raises(ValueError, match="conflict"):
            archive.write_training_shard(
                tmp_path, pair.model_copy(update={"generated_prose": "退潮"})
            )
    target = tmp_path / "merged.jsonl"
    assert (
        archive.export_training_pairs_jsonl(tmp_path / "training_shards", target) == 3
    )
    raw = target.read_bytes()
    assert [
        archive.SkeletonProsePair.model_validate_json(s).chapter_no
        for s in raw.splitlines()
    ] == [99, 100, 65536]
    archive.export_training_pairs_jsonl(tmp_path / "training_shards", target)
    assert target.read_bytes() == raw


def test_export_preserves_legacy_book_rows_and_editor_corrections(tmp_path):
    from novel_forge.vnext import training_archive as archive

    target = tmp_path / "training_pairs.jsonl"
    first = archive.SkeletonProsePair(
        book_id="book",
        volume_no=1,
        chapter_no=1,
        scene_no=1,
        scene_ir_json={},
        world_slice_summary="码头",
        generated_prose="开门",
        human_edited_prose="推开门",
    )
    target.write_text(
        first.model_dump_json(exclude_unset=True) + "\n", encoding="utf-8"
    )
    second = first.model_copy(
        update={
            "chapter_no": 2,
            "schema_version": 2,
            "writer_input": {"system": "写手", "user": "码头"},
            "entry_state_hash": "1" * 64,
            "writer_input_hash": canonical_sha256({"system": "写手", "user": "码头"}),
            "scene_contract_hash": canonical_sha256({}),
            "commit_manifest_hash": "4" * 64,
            "human_edited_prose": None,
        }
    )
    archive.write_training_shard(tmp_path, second)
    assert (
        archive.export_training_pairs_jsonl(tmp_path / "training_shards", target) == 2
    )
    restored = [
        archive.SkeletonProsePair.model_validate_json(line)
        for line in target.read_bytes().splitlines()
    ]
    assert restored == [first, second]
