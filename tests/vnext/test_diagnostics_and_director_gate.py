import json
from uuid import uuid4

import psycopg
import pytest

from novel_forge.v2.llm_port import FakeLLMClient
from novel_forge.vnext import (
    BackPatchEngine,
    ChapterIR,
    ForeshadowingCompiler,
    ImmutableChapterError,
    InMemoryVNextStore,
    LockRejectedError,
    PostgresVNextStore,
    RevisionConflictError,
    VolumeDiagnosticScanner,
    WorldReplayEngine,
    canonical_sha256,
    export_director_review,
    freeze_published_chapters,
    import_manual_chapter_edit,
    lock_chapters,
)


def test_static_scan_finds_all_four_rules_and_respects_chronology(
    slice2_volume, make_event
):
    unknown = make_event(
        "TRANSFER_PROP",
        {"prop_id": "late-key", "from_location": "窗台", "to_holder_id": "CHAR-01"},
        chapter=6,
        preconditions=[
            "prop:late-key.holder==CHAR-01",
            "prop:offstage-tool.holder==CHAR-01",
        ],
    )
    plant = make_event(
        "PLANT_LATENT_CLUE",
        {"clue_id": "ambient-clue", "surface_desc": "有粉痕的墙角"},
        chapter=2,
    )
    ast, base = slice2_volume(6, events={2: [plant], 6: [unknown]})
    for chapter in ast.chapters[:4]:
        chapter.chapter_mode = "esc"
        chapter.tactics_tags = ["withdraw", "blackmail", "mislead"]
    ast.chapters[0].setup_ids_planted = ["orphan", "longline:harbor", "seeded"]
    ast.chapters[4].payoff_ids_resolved = ["seeded", "unseeded", "same-chapter"]
    ast.chapters[4].setup_ids_planted = ["same-chapter"]
    ast.chapters[5].chapter_mode = "volume_climax"
    report = VolumeDiagnosticScanner.scan(ast, base)
    assert not report.is_clean
    by_code = {}
    for item in report.items:
        by_code.setdefault(item.code, []).append(item)
    assert {x.entity_id for x in by_code["ORPHAN_SETUP"]} == {
        "orphan",
        "ambient-clue",
        "same-chapter",
    }
    assert {x.entity_id for x in by_code["UNSEEDED_PAYOFF"]} == {
        "unseeded",
        "same-chapter",
    }
    assert {x.entity_id for x in by_code["CLIMAX_DEUS_EX_MACHINA"]} == {
        "late-key",
        "offstage-tool",
    }
    assert len(by_code["PACING_FLATLINE"]) == 3
    assert not any(item.entity_id == "longline:harbor" for item in report.items)


def test_pass2_builds_t0_and_t1_and_stops_after_resolving_gaps(
    slice2_volume, make_event, make_patch, tide_blueprint
):
    ast, base = slice2_volume(10)
    ast.chapters[-1].chapter_mode = "volume_climax"
    ast.chapters[-1].payoff_ids_resolved = ["old-ledger", "salt-scrawl"]
    ast.chapters[0].lifecycle = "LOCKED_IR"
    inert = make_patch("inert", target=3, origin=10, setup_ids=["old-ledger"])
    latent = make_patch(
        "latent",
        target=5,
        origin=10,
        tier="T1_LATENT_ENTITY",
        events=[
            make_event(
                "PLANT_LATENT_CLUE",
                {"clue_id": "salt-scrawl", "surface_desc": "石阶上残留一圈盐纹"},
            ),
        ],
    )
    envelope = {
        "directives": [inert.model_dump(mode="json"), latent.model_dump(mode="json")]
    }
    envelope["directives"][1]["emitted_events"] = envelope["directives"][1].pop(
        "proposed_events"
    )
    fake = FakeLLMClient(responses_by_stage={"vnext_back_patch": json.dumps(envelope)})
    store = InMemoryVNextStore()
    store.save_volume_compilation(ast)
    result = ForeshadowingCompiler(
        fake, BackPatchEngine(WorldReplayEngine(), store)
    ).compile_pass2(ast, base, tide_blueprint, max_rounds=2)
    assert result.rounds_completed == 1 and result.diagnostics.is_clean
    assert len(fake.calls) == 1
    system, user, temperature, json_mode, stage = fake.calls[0]
    assert len(system) <= 900
    assert "UNSEEDED_PAYOFF" in user and '"GT-03":[20,25,true]' in user
    assert "不可变章 [1]" in user and '"1":0' in user
    assert (temperature, json_mode, stage) == (0.3, True, "vnext_back_patch")
    assert result.call_receipts[0].validation == "VALID"
    assert result.batch_reports[0].applied_count == 2
    assert [
        ch.chapter_no
        for ch in result.volume_ast.chapters
        if ch.lifecycle == "PATCHED_IR"
    ] == [3, 5]
    assert store.get_volume_ast(ast.book_id, 1) == result.volume_ast


def test_pass2_retries_malformed_provider_json_once_and_returns_warning(slice2_volume):
    ast, base = slice2_volume(10)
    ast.chapters[-1].payoff_ids_resolved = ["missing"]
    fake = FakeLLMClient(['{"directives":[],"directives":[]}', "bad"])
    result = ForeshadowingCompiler(
        fake, BackPatchEngine(WorldReplayEngine())
    ).compile_pass2(ast, base, max_rounds=9)
    assert result.volume_ast == ast and result.rounds_completed == 0
    assert result.warnings and [
        receipt.validation for receipt in result.call_receipts
    ] == ["INVALID", "INVALID"]
    assert len(fake.calls) == 2 and "上一响应未通过" in fake.calls[1][1]


def test_pass2_does_not_dispatch_when_only_pacing_warnings_remain(slice2_volume):
    ast, base = slice2_volume(4)
    for chapter in ast.chapters:
        chapter.chapter_mode = "escalation"
    fake = FakeLLMClient()
    result = ForeshadowingCompiler(
        fake, BackPatchEngine(WorldReplayEngine())
    ).compile_pass2(ast, base)
    assert not fake.calls and not result.batch_reports
    assert result.diagnostics.items[0].code == "PACING_FLATLINE"


@pytest.mark.parametrize("all_rejected", [False, True])
def test_pass2_caps_rounds_and_stops_when_nothing_applies(
    slice2_volume, make_patch, all_rejected
):
    ast, base = slice2_volume(10)
    ast.chapters[-1].payoff_ids_resolved = ["unfilled"]
    if all_rejected:
        ast.chapters[0].lifecycle = "LOCKED_IR"
    patches = [
        make_patch(f"p-{n}", target=1 if all_rejected else n + 1, origin=10)
        for n in range(1, 4)
    ]
    fake = FakeLLMClient(
        [json.dumps({"directives": [item.model_dump(mode="json")]}) for item in patches]
    )
    result = ForeshadowingCompiler(
        fake, BackPatchEngine(WorldReplayEngine())
    ).compile_pass2(ast, base, max_rounds=8)
    assert len(fake.calls) == result.rounds_completed == (1 if all_rejected else 2)
    assert result.volume_ast.ast_revision == (1 if all_rejected else 3)
    assert any(item.code == "UNSEEDED_PAYOFF" for item in result.diagnostics.items)


def test_director_review_exports_five_sections_and_no_frozen_json(
    tmp_path, slice2_volume, make_patch
):
    ast, base = slice2_volume(12)
    ast.chapters[0].lifecycle = "PUBLISHED_FROZEN"
    ast.chapters[1].lifecycle = "LOCKED_IR"
    ast, batch = BackPatchEngine(WorldReplayEngine()).apply_directives(
        ast, base, [make_patch("review-crib", origin=10, setup_ids=["lamp"])]
    )
    diagnostics = VolumeDiagnosticScanner.scan(ast, base)
    path = export_director_review(
        ast, tmp_path, batch.final_replay_report, diagnostics, batch_reports=[batch]
    )
    assert path.name == "vol01_rev2_director_review.md"
    review = path.read_text(encoding="utf-8")
    assert review.count("\n## ") == 5
    for text in (
        "伏笔连线",
        "review-crib",
        "APPLIED",
        "lamp",
        "潮窗快关了",
        "洗盐码头",
        "PUBLISHED_FROZEN",
    ):
        assert text in review
    files = list((tmp_path / "chapters").glob("*.json"))
    assert len(files) == 11
    assert not (tmp_path / "chapters/vol01_ch01_ir.json").exists()
    locked = ChapterIR.model_validate_json(
        (tmp_path / "chapters/vol01_ch02_ir.json").read_bytes()
    )
    assert locked.lifecycle == "LOCKED_IR"


def test_manual_import_commits_valid_edit_and_rejects_wrong_prop_owner(
    tmp_path, slice2_volume, make_event
):
    ast, base = slice2_volume(12)
    store = InMemoryVNextStore()
    store.save_volume_compilation(ast)
    path = tmp_path / "vol01_ch03_ir.json"
    changed = ast.chapters[2].model_copy(deep=True)
    changed.scenes[0].key_dialogue = ["要先把绳结解开。"]
    path.write_text(changed.model_dump_json(), encoding="utf-8")
    edited, replay = import_manual_chapter_edit(ast, base, path, store)
    assert replay.is_clean and edited.ast_revision == 2
    assert edited.chapters[2].scenes[0].key_dialogue == ["要先把绳结解开。"]
    assert (
        edited.chapters[2].ir_revision == 2
        and edited.chapters[2].lifecycle == "PATCHED_IR"
    )
    with pytest.raises(ValueError, match="IR revision is stale"):
        import_manual_chapter_edit(edited, base, path, store)
    changed = edited.chapters[2].model_copy(deep=True)
    changed.scenes[0].events = [
        make_event(
            "TRANSFER_PROP",
            {
                "prop_id": "PROP-SEAL",
                "from_holder_id": "CHAR-03",
                "to_holder_id": "CHAR-01",
            },
            chapter=3,
        )
    ]
    path.write_text(changed.model_dump_json(), encoding="utf-8")
    rejected, rejected_replay = import_manual_chapter_edit(edited, base, path, store)
    assert rejected == edited and rejected.ast_revision == 2
    assert [item.code for item in rejected_replay.violations] == [
        "PROP_OWNERSHIP_CONFLICT"
    ]
    assert rejected_replay.elapsed_ms < 200.0
    assert store.get_volume_ast(ast.book_id, 1) == edited
    locked = lock_chapters(edited, base, store, chapter_nos=[3])
    with pytest.raises(ImmutableChapterError):
        import_manual_chapter_edit(locked.volume_ast, base, path, store)


def test_sliding_window_blocks_old_patches_and_refuses_unrendered_chapters(
    slice2_volume, make_patch
):
    ast, base = slice2_volume(12)
    store = InMemoryVNextStore()
    store.save_volume_compilation(ast)
    result = lock_chapters(ast, base, store, sliding_lock_count=4)
    assert result.locked_chapters == [1, 2, 3, 4]
    assert result.volume_ast.status == "PARTIALLY_LOCKED"
    assert result.ast_sha256 == canonical_sha256(
        result.volume_ast.model_dump(mode="json")
    )
    assert [
        ch.chapter_no
        for ch in result.volume_ast.chapters
        if ch.lifecycle == "LOCKED_IR"
    ] == [1, 2, 3, 4]
    with pytest.raises(RevisionConflictError):
        lock_chapters(ast, base, store, sliding_lock_count=4)
    engine = BackPatchEngine(WorldReplayEngine(), store)
    patched, batch = engine.apply_directives(
        result.volume_ast,
        base,
        [
            make_patch("denied", target=2, origin=10),
            make_patch("allowed", target=7, origin=10),
        ],
    )
    assert [attempt.status for attempt in batch.results] == [
        "REJECTED_IMMUTABLE",
        "APPLIED",
    ]
    with pytest.raises(ImmutableChapterError):
        freeze_published_chapters(patched, store, [1, 7])
    assert store.get_volume_ast(ast.book_id, 1) == patched
    with pytest.raises(ImmutableChapterError, match="LOCKED_IR"):
        freeze_published_chapters(patched, store, [1])
    final = lock_chapters(patched, base, store)
    assert final.locked_chapters == list(range(5, 13))
    assert (
        final.volume_ast.status == "LOCKED"
        and final.volume_ast.chapters[0].lifecycle == "LOCKED_IR"
    )


def test_lock_rejects_complete_replay_violations_without_writes(
    slice2_volume, make_event
):
    bad = make_event(
        "MUTATE_RESOURCE",
        {"owner_id": "CHAR-01", "resource_key": "salt", "delta": -100},
        chapter=7,
    )
    ast, base = slice2_volume(12, events={7: [bad]})
    store = InMemoryVNextStore()
    store.save_volume_compilation(ast)
    with pytest.raises(LockRejectedError) as failure:
        lock_chapters(ast, base, store, sliding_lock_count=4)
    assert [(v.chapter_no, v.code) for v in failure.value.violations] == [
        (7, "INSUFFICIENT_RESOURCE")
    ]
    assert store.get_volume_ast(ast.book_id, 1) == ast


@pytest.mark.postgres
def test_postgres_audit_and_sliding_lock_revision_share_the_latest_volume(
    postgres_dsn, slice2_volume, make_patch, make_event
):
    ast, base = slice2_volume(12, book_id=f"slice2-{uuid4().hex}")
    store = PostgresVNextStore(postgres_dsn)
    store.ensure_schema()
    store.save_volume_compilation(ast, WorldReplayEngine.replay_volume(base, ast))
    lock = lock_chapters(ast, base, store, sliding_lock_count=4)
    engine = BackPatchEngine(WorldReplayEngine(), store)
    prop = make_event(
        "PLANT_LATENT_PROP",
        {"prop_id": "key", "name": "旧钥匙", "location": "洗盐码头"},
    )
    updated, report = engine.apply_directives(
        lock.volume_ast,
        base,
        [
            make_patch("blocked", target=2, origin=11),
            make_patch(
                "seed", target=7, origin=11, tier="T1_LATENT_ENTITY", events=[prop]
            ),
            make_patch("seed", target=8, origin=11),
        ],
    )
    assert [attempt.status for attempt in report.results] == [
        "REJECTED_IMMUTABLE",
        "APPLIED",
        "REJECTED_CONFLICT",
    ]
    fresh = PostgresVNextStore(postgres_dsn)
    assert fresh.get_volume_ast(ast.book_id, 1) == updated
    audits = fresh.list_back_patches(ast.book_id, 1, 3)
    assert len(audits) == 3 and len({row.attempt_id for row in audits}) == 3
    assert sorted(row.attempt.status for row in audits) == [
        "APPLIED",
        "REJECTED_CONFLICT",
        "REJECTED_IMMUTABLE",
    ]
    unchanged, rejected = engine.apply_directives(
        updated, base, [make_patch("blocked", target=9, origin=11)]
    )
    assert (
        rejected.results[0].status == "REJECTED_CONFLICT"
        and unchanged.ast_revision == 3
    )
    assert len(fresh.list_back_patches(ast.book_id, 1, 3)) == 4
    assert [
        (event.op, event.origin)
        for event in fresh.query_events_by_entities(
            ast.book_id,
            ["key"],
            [],
            12,
            1,
            scope="selected_revision",
            selected_revision=(1, 3),
        )
    ] == [("PLANT_LATENT_PROP", "BACK_PATCH")]
    with psycopg.connect(postgres_dsn) as db:
        revisions = db.execute(
            """
            SELECT ast_revision, status, ast_sha256 FROM novel_forge_vnext.volume_compilations
            WHERE book_id = %s ORDER BY ast_revision
            """,
            (ast.book_id,),
        ).fetchall()
    assert [(revision, status) for revision, status, _ in revisions] == [
        (1, "DRAFT"),
        (2, "PARTIALLY_LOCKED"),
        (3, "PARTIALLY_LOCKED"),
    ]
    assert revisions[1][2] == lock.ast_sha256
    with pytest.raises(ImmutableChapterError, match="LOCKED_IR"):
        freeze_published_chapters(updated, fresh, [1, 2])
    assert fresh.get_volume_ast(ast.book_id, 1) == updated


def test_freeze_requires_committed_proof_before_any_transition(slice2_volume):
    from novel_forge.vnext import director_gate
    from novel_forge.v2.storage import InMemoryStoryStore

    ast, base = slice2_volume(2)
    store = InMemoryVNextStore()
    store.save_volume_compilation(ast)
    locked = lock_chapters(ast, base, store).volume_ast
    with pytest.raises(director_gate.ChapterNotPublishedReadyError, match="LOCKED_IR"):
        freeze_published_chapters(
            locked, store, [1, 2], story_store=InMemoryStoryStore()
        )
    assert store.get_volume_ast(ast.book_id, 1) == locked
