import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from novel_forge.v2.models import (
    AuditIssue,
    ChapterArtifact,
    ChapterPlan,
    ChapterSkeleton,
    CharacterState,
    EntityEventRecord,
    InformationGap,
    LedgerPatch,
    OpenHook,
    PacingObservation,
    StateDelta,
    StateLedger,
    VolumeArcFreeze,
)
from novel_forge.v2 import (
    InMemoryStoryStore,
    PostgresStoryStore,
    StoryStore,
    prepare_blueprint_freeze,
)
from novel_forge.v2.blueprint import volume_arcs_digest
from novel_forge.v2.storage import _SCHEMA_DDL

TABLES = (
    "entity_event_index",
    "ledger_snapshots",
    "chapter_plans",
    "chapter_skeletons",
    "scene_drafts",
    "chapter_artifacts",
    "llm_traces",
    "book_blueprints",
    "volume_arc_freezes",
)


@pytest.fixture
def book_id():
    return f"渡口-{uuid4().hex}"


@pytest.fixture
def other_book_id():
    return f"另一本书-{uuid4().hex}"


@pytest.fixture(scope="module")
def postgres_url():
    url = os.environ.get("NOVEL_FORGE_DATABASE_URL", "").strip()
    if not url:
        pytest.skip("NOVEL_FORGE_DATABASE_URL is not configured for PostgreSQL tests")

    import psycopg
    from novel_forge.v2._database import close_all_pools

    with psycopg.connect(
        url,
        autocommit=True,
        connect_timeout=5,
        options="-c default_transaction_read_only=on",
    ) as db:
        database_name, read_only = db.execute(
            "SELECT current_database(), current_setting('transaction_read_only')"
        ).fetchone()
    assert read_only == "on"
    if not database_name.endswith("_test"):
        raise ValueError(
            f"database safety requires an _test suffix; refusing writes for {database_name!r}"
        )

    ddl = Path(__file__).resolve().parents[2] / "config/v2_lean/schema_postgres.sql"
    with psycopg.connect(url, autocommit=True, connect_timeout=5) as db:
        assert db.execute("SELECT current_database()").fetchone()[0] == database_name
        db.execute(ddl.read_text(encoding="utf-8"))
    yield url
    close_all_pools()


@pytest.fixture
def postgres_store(postgres_url, tmp_path, book_id, other_book_id):
    import psycopg
    from psycopg import sql

    store = PostgresStoryStore(postgres_url, tmp_path / "workspace", role="test")
    yield store
    with psycopg.connect(postgres_url, connect_timeout=5) as db:
        for table in TABLES:
            db.execute(
                sql.SQL("DELETE FROM {} WHERE book_id IN (%s, %s)").format(
                    sql.Identifier("novel_forge_v2", table)
                ),
                (book_id, other_book_id),
            )


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.postgres)])
def store(request, tmp_path, book_id, other_book_id) -> StoryStore:
    if request.param == "postgres":
        return request.getfixturevalue("postgres_store")
    return InMemoryStoryStore(tmp_path / "workspace")


def make_ledger(chapter_no, book_id, **fields):
    return StateLedger(
        book_id=book_id,
        current_chapter=chapter_no,
        world_rules_summary="夜里不能过河。",
        volume_arc_goal="找回遗失的货单。",
        **fields,
    )


def make_plan(chapter_no):
    return ChapterPlan(
        chapter_no=chapter_no,
        title_candidate="船票",
        inherited_consequence="上一班渡船没有等到送货的学徒。",
        core_conflict="仅有一张船票，两人都要赶在封桥前离开。",
        conflict_tags=["争夺船票"],
        scenes=[],
        planned_deltas=[],
        ending_hook_type="突发变故",
        ending_hook_final_beat="验票员从匣里取出两张票根。",
    )


def test_store_starts_with_no_records_for_a_new_book(store, book_id):
    assert store.get_ledger(book_id) is None
    assert store.get_recent_conflict_tags(book_id) == []
    assert store.get_latest_plan(book_id, 1) is None
    assert store.get_latest_working_prose(book_id, 1) is None


def test_world_summary_length_is_validated_in_characters():
    payload = make_ledger(0, "模型校验").model_dump()
    payload["world_rules_summary"] = "雾" * 1500
    assert len(StateLedger.model_validate(payload).world_rules_summary) == 1500
    payload["world_rules_summary"] += "起"
    with pytest.raises(ValidationError) as error:
        StateLedger.model_validate(payload)
    assert error.value.errors()[0]["loc"] == ("world_rules_summary",)


def test_frozen_blueprint_store_contract(
    store, book_id, other_book_id, blueprint_factory
):
    first = blueprint_factory(book_id)
    second = first.model_copy(update={"title": "后续冻结"})
    _, first_manifest = prepare_blueprint_freeze(first, store.workspace_dir, "first")
    _, second_manifest = prepare_blueprint_freeze(second, store.workspace_dir, "second")
    assert store.get_latest_frozen_blueprint(book_id) is None
    store.save_frozen_blueprint(second, second_manifest)
    store.save_frozen_blueprint(first, first_manifest)
    store.save_frozen_blueprint(first, first_manifest)
    assert store.get_latest_frozen_blueprint(book_id) == (second, second_manifest)
    assert store.get_latest_frozen_blueprint(other_book_id) is None
    assert store.get_latest_frozen_blueprint(
        book_id, blueprint_sha256=first_manifest.blueprint_sha256
    ) == (first, first_manifest)
    with pytest.raises(ValueError, match="immutable"):
        store.save_frozen_blueprint(
            second, second_manifest.model_copy(update={"freeze_id": "first"})
        )
    with pytest.raises(ValueError, match="SHA-256"):
        store.save_frozen_blueprint(first, second_manifest)
    read, _ = store.get_latest_frozen_blueprint(book_id)
    read.title = "读者改动"
    store.save_ledger_snapshot(make_ledger(0, book_id))
    store.rollback_to_chapter(book_id, 0)
    assert store.get_latest_frozen_blueprint(book_id) == (second, second_manifest)


def test_committed_pacing_append_is_idempotent_and_updates_both_mirrors(store, book_id):
    ledger = make_ledger(1, book_id)
    store.save_ledger_snapshot(ledger)
    observation = PacingObservation(
        chapter_no=1,
        scene_count=3,
        cast_ids=["船工", "守门人"],
        two_person_loop_streak=1,
        conflict_tags=["渡口争执"],
        pacing_guidance=[],
    )
    with pytest.raises(RuntimeError, match="committed chapter"):
        store.append_pacing_observation(ledger, observation)
    store.save_chapter_artifact(book_id, 1, status="committed", polished_prose="定稿")
    updated = store.append_pacing_observation(ledger, observation)
    assert updated.pacing_history == [observation]
    assert store.append_pacing_observation(ledger, observation) == updated
    assert store.get_ledger(book_id, 1) == updated
    directory = store.workspace_dir / book_id
    for filename in ("ch01_ledger.json", "ledger_ch01.json"):
        assert (
            StateLedger.model_validate_json((directory / filename).read_bytes())
            == updated
        )
    with pytest.raises(ValueError, match="immutable"):
        store.append_pacing_observation(
            updated, observation.model_copy(update={"scene_count": 4})
        )


def test_snapshots_accumulate_and_only_the_last_three_chapters_are_in_the_working_view(
    store,
    book_id,
    other_book_id,
):
    for chapter_no in (0, 1, 2, 3, 4):
        store.save_ledger_snapshot(
            make_ledger(
                chapter_no, book_id, recent_conflict_tags=[f"冲突 {chapter_no}", "渡口"]
            )
        )
    store.save_ledger_snapshot(make_ledger(8, other_book_id))

    assert store.get_ledger(book_id, 0) == make_ledger(
        0, book_id, recent_conflict_tags=["冲突 0", "渡口"]
    )
    assert store.get_ledger(book_id, 9) is None
    assert store.get_ledger(book_id).current_chapter == 4
    assert store.get_ledger(other_book_id).current_chapter == 8
    assert store.get_recent_conflict_tags(book_id) == [
        ["冲突 2", "渡口"],
        ["冲突 3", "渡口"],
        ["冲突 4", "渡口"],
    ]
    assert store.get_recent_conflict_tags(book_id, 2) == [
        ["冲突 1", "渡口"],
        ["冲突 2", "渡口"],
    ]
    assert store.get_recent_conflict_tags(book_id, 0) == []


def test_snapshot_retains_typed_information_gaps_hooks_and_characters(store, book_id):
    gap = InformationGap(
        gap_id="账簿",
        fact_truth="城门的交接账簿藏在船板下面。",
        holders=["船夫"],
        misled_targets={"守卫": "账簿已烧毁"},
        stakes="守卫能查出是谁伪造了调令。",
        status="active",
        introduced_chapter=1,
    )
    character = CharacterState(
        char_id="船夫",
        name="程平",
        status="injured",
        location="渡口",
        current_goal="带回账簿",
        resources=["木匣"],
        relationships={"守卫": "互不信任"},
        last_seen_chapter=1,
    )
    hook = OpenHook(
        hook_id="木匣",
        description="匣底刻着一串日期。",
        urgency="arc",
        status="open",
        introduced_chapter=1,
        due_by_chapter=3,
    )
    first = make_ledger(
        1,
        book_id,
        info_gaps={gap.gap_id: gap},
        characters={character.char_id: character},
        open_hooks={hook.hook_id: hook},
    )
    resolved = gap.model_copy(update={"status": "resolved"})
    second = make_ledger(2, book_id, info_gaps={gap.gap_id: resolved})
    store.save_ledger_snapshot(first)
    store.save_ledger_snapshot(second)

    assert store.get_ledger(book_id, 1) == first
    assert store.get_ledger(book_id).info_gaps[gap.gap_id] == resolved
    mirror = store.workspace_dir / book_id / "ch01_ledger.json"
    assert StateLedger.model_validate_json(mirror.read_bytes()) == first

    patch = LedgerPatch(
        new_characters=[character], info_gap_updates={gap.gap_id: resolved}
    )
    assert LedgerPatch.model_validate_json(patch.model_dump_json()) == patch


def test_snapshot_replay_repairs_mirror_and_changed_replay_is_rejected(store, book_id):
    ledger = make_ledger(1, book_id)
    store.save_ledger_snapshot(ledger)
    mirror = store.workspace_dir / book_id / "ch01_ledger.json"
    mirror.unlink()
    store.save_ledger_snapshot(ledger)
    assert StateLedger.model_validate_json(mirror.read_bytes()) == ledger
    with pytest.raises(ValueError, match="chapter_no 1 is immutable"):
        store.save_ledger_snapshot(
            ledger.model_copy(update={"volume_arc_goal": "换一个目标"})
        )
    assert store.get_ledger(book_id, 1) == ledger


def test_rollback_removes_later_versions_and_mirrors_for_one_book(
    store,
    book_id,
    other_book_id,
):
    chapters = ((book_id, 1), (book_id, 2), (book_id, 3), (other_book_id, 3))
    for target_book, chapter_no in chapters:
        store.save_ledger_snapshot(make_ledger(chapter_no, target_book))
        store.save_plan(target_book, make_plan(chapter_no))
        store.save_plan(target_book, make_plan(chapter_no), human_approved=True)
        store.save_scene_draft(target_book, chapter_no, 1, "第一版")
        store.save_scene_draft(target_book, chapter_no, 1, "第二版")
        store.save_chapter_artifact(
            target_book,
            chapter_no,
            status="polished",
            raw_prose="初稿",
            polished_prose="精修稿",
        )
    store.save_plan(book_id, make_plan(4))
    book_dir = store.workspace_dir / book_id
    unrelated = book_dir / "ch03_personal_notes.md"
    unrelated.write_text("私人笔记", encoding="utf-8")
    store.rollback_to_chapter(book_id, 1)
    store.rollback_to_chapter(book_id, 1)

    assert store.get_ledger(book_id).current_chapter == 1
    for chapter_no in (2, 3, 4):
        assert store.get_ledger(book_id, chapter_no) is None
        assert store.get_plan(book_id, chapter_no, version=1) is None
        assert store.get_plan(book_id, chapter_no, version=2) is None
        assert store.get_scene_draft(book_id, chapter_no, 1) is None
        assert store.get_scene_draft(book_id, chapter_no, 1, version=1) is None
        assert store.get_latest_working_prose(book_id, chapter_no) is None
    assert store.get_plan(book_id, 1, version=2) == make_plan(1)
    assert store.get_scene_draft(book_id, 1, 1).version == 2
    assert store.get_latest_working_prose(book_id, 1) == "精修稿"
    assert {path.name for path in book_dir.iterdir()} == {
        "ch01_ledger.json",
        "ch01_plan.json",
        "ch01_raw.md",
        "ch01_polished.md",
        unrelated.name,
    }
    assert store.get_ledger(other_book_id).current_chapter == 3
    assert (store.workspace_dir / other_book_id / "ch03_plan.json").exists()


def test_plan_workspace_round_trip_creates_new_approved_version(store, book_id):
    original = make_plan(2)
    assert store.save_plan(book_id, original) == 1
    path = store.workspace_dir / book_id / "ch02_plan.json"
    editable = json.loads(path.read_text(encoding="utf-8"))
    assert ChapterPlan.model_validate(editable) == original
    editable["title_candidate"] = "最后一班渡船"
    path.write_text(json.dumps(editable, ensure_ascii=False), encoding="utf-8")

    approved = store.load_plan_from_workspace(book_id, 2)

    assert approved.title_candidate == "最后一班渡船"
    assert store.get_latest_plan(book_id, 2) == approved
    assert store.get_plan(book_id, 2, version=1) == original
    assert store.is_plan_human_approved(book_id, 2, version=1) is False
    assert store.is_plan_human_approved(book_id, 2, version=2) is True
    assert store.is_plan_human_approved(book_id, 2) is True


def test_import_rejects_wrong_chapter_and_invalid_json_without_overwriting_plan(
    store, book_id
):
    original = make_plan(2)
    store.save_plan(book_id, original)
    path = store.workspace_dir / book_id / "ch02_plan.json"
    wrong_chapter = make_plan(3).model_dump_json()
    path.write_text(wrong_chapter, encoding="utf-8")
    with pytest.raises(ValueError, match="chapter_no must be 2, got 3"):
        store.load_plan_from_workspace(book_id, 2)
    assert path.read_text(encoding="utf-8") == wrong_chapter
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValidationError):
        store.load_plan_from_workspace(book_id, 2)
    assert store.get_plan(book_id, 2) == original
    assert store.get_plan(book_id, 2, version=2) is None
    assert store.get_plan(book_id, 3) is None


@pytest.mark.parametrize(
    "book_id", ["../outside", "..\\outside", "c:outside", "CON", ""]
)
def test_mirrored_writes_reject_book_ids_that_are_not_workspace_names(store, book_id):
    with pytest.raises(ValueError, match="book_id"):
        store.save_plan(book_id, make_plan(1))
    assert store.get_plan(book_id, 1) is None


def test_scene_versions_are_independent_and_preserve_stale_flag(store, book_id):
    first = store.save_scene_draft(book_id, 1, 1, "裸写")
    stale = store.save_scene_draft(book_id, 1, 1, "需重写", stale=True)
    next_scene = store.save_scene_draft(book_id, 1, 2, "下一场")
    assert (first.version, stale.version, next_scene.version) == (1, 2, 1)
    assert store.get_scene_draft(book_id, 1, 1, version=1) == first
    assert store.get_scene_draft(book_id, 1, 1) == stale
    assert stale.stale is True
    assert first.stale is False
    assert store.get_scene_draft(book_id, 1, 3) is None


def test_concurrent_plans_receive_distinct_versions_and_mirror_the_latest(
    store, book_id
):
    plans = [
        make_plan(1).model_copy(update={"title_candidate": f"渡口 {index}"})
        for index in range(6)
    ]
    with ThreadPoolExecutor(max_workers=4) as workers:
        versions = list(workers.map(lambda plan: store.save_plan(book_id, plan), plans))
    assert set(versions) == set(range(1, 7))
    mirror = store.workspace_dir / book_id / "ch01_plan.json"
    assert (
        ChapterPlan.model_validate_json(mirror.read_bytes()) == plans[versions.index(6)]
    )


def test_working_prose_reads_polished_then_raw_without_approval_or_audit_gate(
    store, book_id
):
    store.save_plan(book_id, make_plan(2))
    issue = AuditIssue(
        severity="critical_continuity",
        category="信息差",
        scene_no=1,
        excerpt="守卫提前知道账簿下落。",
        suggestion="补出消息来源。",
    )
    delta = StateDelta(
        dimension="resource",
        target_id="账簿",
        before="遗失",
        after="找回",
        irreversible_reason="城门守卫已看到副本。",
    )
    store.save_chapter_artifact(
        book_id,
        2,
        status="drafted",
        raw_prose="  裸写稿\n",
        polished_prose="精修稿\n",
        audit_issues=[issue],
        committed_deltas=[delta],
    )
    book_dir = store.workspace_dir / book_id
    assert store.get_latest_working_prose(book_id, 2) == "精修稿\n"
    assert (book_dir / "ch02_polished.md").read_bytes() == "精修稿\n".encode()
    assert (book_dir / "ch02_raw.md").read_bytes() == "  裸写稿\n".encode()
    artifact = store.get_chapter_artifact(book_id, 2)
    assert artifact.audit_issues == [issue]
    assert artifact.committed_deltas == [delta]

    store.save_chapter_artifact(book_id, 2, status="drafted", raw_prose="仅有裸写稿")
    assert store.get_latest_working_prose(book_id, 2) == "仅有裸写稿"
    assert not (book_dir / "ch02_polished.md").exists()
    store.save_chapter_artifact(book_id, 3, status="planned")
    assert store.get_latest_working_prose(book_id, 3) is None
    assert store.get_latest_working_prose(book_id, 4) is None

    store.save_chapter_artifact(
        book_id, 4, status="drafted", raw_prose="裸写", polished_prose=""
    )
    assert store.get_latest_working_prose(book_id, 4) == ""
    store.save_chapter_artifact(book_id, 5, status="drafted", raw_prose="")
    assert store.get_latest_working_prose(book_id, 5) == ""


def test_mirror_failure_leaves_committed_data_available_for_recovery(
    store, monkeypatch, book_id
):
    plan = make_plan(1)
    mirror_path = store.workspace_dir / book_id / "ch01_plan.json"

    def unavailable(path, content):
        raise OSError("workspace unavailable")

    with monkeypatch.context() as patched:
        patched.setattr(store, "_atomic_write", unavailable)
        with pytest.raises(OSError, match="workspace unavailable"):
            store.save_plan(book_id, plan)
    assert store.get_plan(book_id, 1, version=1) == plan
    assert not mirror_path.exists()

    store.sync_chapter_mirrors(book_id, 1)

    assert ChapterPlan.model_validate_json(mirror_path.read_bytes()) == plan
    assert store.get_plan(book_id, 1, version=2) is None


def test_snapshots_are_detached_from_callers(store, book_id):
    ledger = make_ledger(1, book_id, recent_conflict_tags=["原始冲突"])
    store.save_ledger_snapshot(ledger)
    ledger.recent_conflict_tags.append("事后修改")
    readback = store.get_ledger(book_id)
    assert readback.recent_conflict_tags == ["原始冲突"]
    readback.recent_conflict_tags.clear()
    assert store.get_ledger(book_id).recent_conflict_tags == ["原始冲突"]


def test_rollback_repairs_workspace_when_projection_is_retried(
    store, book_id, monkeypatch
):
    store.save_ledger_snapshot(make_ledger(2, book_id))
    store.save_plan(book_id, make_plan(2))
    store.save_chapter_artifact(book_id, 2, status="drafted", raw_prose="裸写稿")
    mirror = store.workspace_dir / book_id / "ch02_plan.json"

    def unavailable(directory, chapter_no):
        raise OSError("workspace unavailable")

    with monkeypatch.context() as patched:
        patched.setattr(store, "_remove_future_mirrors", unavailable)
        with pytest.raises(OSError, match="workspace unavailable"):
            store.rollback_to_chapter(book_id, 1)
    assert store.get_ledger(book_id, 2) is None
    assert store.get_plan(book_id, 2) is None
    assert store.get_latest_working_prose(book_id, 2) is None
    assert mirror.exists()

    store.rollback_to_chapter(book_id, 1)
    assert not mirror.exists()


def test_exported_ddl_matches_runtime_bootstrap():
    exported = (
        Path(__file__).resolve().parents[2] / "config/v2_lean/schema_postgres.sql"
    )
    body = _SCHEMA_DDL.replace("{schema}", '"novel_forge_v2"')
    assert exported.read_text(encoding="utf-8") == f"BEGIN;{body}\nCOMMIT;\n"


def test_in_memory_store_can_run_without_a_workspace(monkeypatch, tmp_path, book_id):
    monkeypatch.chdir(tmp_path)
    store = InMemoryStoryStore()
    store.ensure_schema()
    plan = make_plan(1)
    store.save_plan(book_id, plan)
    store.save_ledger_snapshot(make_ledger(1, book_id))
    store.ensure_schema()
    store.sync_chapter_mirrors(book_id, 1)
    assert store.get_latest_plan(book_id, 1) == plan
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError, match="workspace_dir"):
        store.load_plan_from_workspace(book_id, 1)
    store.rollback_to_chapter(book_id, 0)
    assert store.get_latest_plan(book_id, 1) is None
    assert store.get_ledger(book_id) is None


def test_invalidate_latest_scene_versions_from_a_scene_inclusively(store, book_id):
    scene_three = store.save_scene_draft(book_id, 2, 3, "第三场")
    scene_one = store.save_scene_draft(book_id, 2, 1, "第一场")
    old_scene_two = store.save_scene_draft(book_id, 2, 2, "旧第二场")
    scene_two = store.save_scene_draft(book_id, 2, 2, "新第二场")
    other_chapter = store.save_scene_draft(book_id, 3, 2, "下章第二场")
    assert store.get_scene_drafts(book_id, 2) == [scene_one, scene_two, scene_three]
    assert store.get_scene_drafts(book_id, 1) == []

    store.mark_scenes_stale(book_id, 2, from_scene_no=2)
    store.mark_scenes_stale(book_id, 2, from_scene_no=2)
    assert store.get_scene_drafts(book_id, 2) == [
        scene_one,
        scene_two.model_copy(update={"stale": True}),
        scene_three.model_copy(update={"stale": True}),
    ]
    assert store.get_scene_draft(book_id, 2, 2, version=1) == old_scene_two
    assert store.get_scene_drafts(book_id, 3) == [other_chapter]
    fresh = store.save_scene_draft(book_id, 2, 2, "修复后第二场")
    assert fresh.version == 3
    assert store.get_scene_drafts(book_id, 2)[1] == fresh
    with pytest.raises(ValueError, match="from_scene_no"):
        store.mark_scenes_stale(book_id, 2, from_scene_no=0)


def test_trace_replay_is_immutable_until_its_chapter_is_rolled_back(
    store, book_id, other_book_id
):
    def record(owner, chapter, cost):
        store.record_llm_trace(
            owner,
            chapter,
            trace_id=owner,
            span_id=str(chapter),
            stage="plan",
            provider="test",
            model="fixture",
            evidence={"usage": {"cost": cost}},
        )

    record(book_id, 1, 0)
    record(book_id, 2, 0)
    record(book_id, 2, 0)
    record(other_book_id, 2, 0)
    with pytest.raises(ValueError, match="immutable"):
        record(book_id, 2, 1)

    store.rollback_to_chapter(book_id, 1)

    record(book_id, 2, 1)
    with pytest.raises(ValueError, match="immutable"):
        record(book_id, 1, 1)
    with pytest.raises(ValueError, match="immutable"):
        record(other_book_id, 2, 1)


def make_entity_event(chapter, summary="本章退场"):
    return EntityEventRecord(
        entity_type="character",
        entity_id="char-1",
        entity_name="闻澄",
        chapter_no=chapter,
        summary=summary,
        state_snapshot={"location": "北码头"},
        prose_excerpt="闻澄离开北码头。",
    )


def test_entity_event_and_recent_committed_prose_contract(
    store, book_id, other_book_id
):
    first = make_entity_event(1)
    second = make_entity_event(2)
    replacement = make_entity_event(2, "更新后的事件")
    base = make_ledger(0, book_id)
    store.save_ledger_snapshot(base)
    store.commit_chapter(
        base,
        make_ledger(1, book_id),
        ChapterArtifact(status="committed", polished_prose="第一章"),
        entity_events=[first],
    )
    store.save_entity_events(book_id, [second])
    store.save_entity_events(book_id, [replacement, replacement])
    store.save_entity_events(other_book_id, [second])
    assert store.query_entity_history(book_id, "character", "char-1") == [
        replacement,
        first,
    ]
    assert store.query_entity_history(
        book_id, "character", "char-1", before_chapter=2
    ) == [first]
    assert store.query_entity_history(book_id, "character", "char-1", limit=1) == [
        replacement
    ]
    assert store.query_entity_history(book_id, "faction", "char-1") == []
    store.save_chapter_artifact(book_id, 2, status="polished", polished_prose="仅精修")
    store.save_chapter_artifact(book_id, 3, status="committed", polished_prose="第三章")
    assert store.list_recent_final_prose(book_id, 4) == [(3, "第三章"), (1, "第一章")]
    assert store.list_recent_final_prose(book_id, 3, limit=1) == [(1, "第一章")]
    assert store.list_recent_final_prose(other_book_id, 4) == []
    store.rollback_to_chapter(book_id, 1)
    assert store.query_entity_history(book_id, "character", "char-1") == [first]
    assert store.query_entity_history(other_book_id, "character", "char-1") == [second]
    assert store.list_recent_final_prose(book_id, 4) == [(1, "第一章")]


@pytest.mark.postgres
def test_postgres_schema_and_snapshot_readback_across_store_instances(
    postgres_url, postgres_store, book_id
):
    import psycopg

    postgres_store.ensure_schema()
    postgres_store.ensure_schema()
    with psycopg.connect(postgres_url, connect_timeout=5) as db:
        tables = db.execute(
            """
            SELECT tablename FROM pg_tables WHERE schemaname = 'novel_forge_v2'
            """
        ).fetchall()
        columns = db.execute(
            """
            SELECT table_name, column_name, data_type FROM information_schema.columns
            WHERE table_schema = 'novel_forge_v2' AND right(column_name, 5) = '_json'
            """
        ).fetchall()
        timestamps = db.execute(
            """
            SELECT table_name, data_type, column_default FROM information_schema.columns
            WHERE table_schema = 'novel_forge_v2' AND column_name = 'created_at'
            """
        ).fetchall()
    assert {name for (name,) in tables} == set(TABLES)
    assert set(timestamps) == {
        (table, "timestamp with time zone", "now()") for table in TABLES
    }
    assert set(columns) == {
        ("ledger_snapshots", "ledger_json", "jsonb"),
        ("chapter_plans", "plan_json", "jsonb"),
        ("chapter_skeletons", "skeleton_json", "jsonb"),
        ("chapter_artifacts", "audit_issues_json", "jsonb"),
        ("chapter_artifacts", "committed_deltas_json", "jsonb"),
        ("entity_event_index", "state_snapshot_json", "jsonb"),
        ("llm_traces", "evidence_json", "jsonb"),
        ("book_blueprints", "blueprint_json", "jsonb"),
        ("book_blueprints", "manifest_json", "jsonb"),
        ("volume_arc_freezes", "arcs_json", "jsonb"),
        ("volume_arc_freezes", "manifest_json", "jsonb"),
    }

    ledger = make_ledger(1, book_id)
    postgres_store.save_ledger_snapshot(ledger)
    reopened = PostgresStoryStore(None, postgres_store.workspace_dir, role="test")
    assert reopened.get_ledger(book_id, 1) == ledger


@pytest.mark.postgres
def test_postgres_blueprint_readback_across_store_instances(
    postgres_url, postgres_store, book_id, blueprint_factory
):
    blueprint = blueprint_factory(book_id)
    _, manifest = prepare_blueprint_freeze(blueprint, postgres_store.workspace_dir)
    postgres_store.save_frozen_blueprint(blueprint, manifest)
    reopened = PostgresStoryStore(
        postgres_url, postgres_store.workspace_dir, role="test"
    )
    reopened.ensure_schema()
    assert reopened.get_latest_frozen_blueprint(book_id) == (blueprint, manifest)


@pytest.mark.postgres
def test_postgres_rollback_is_atomic_when_a_later_delete_fails(
    postgres_url, postgres_store, book_id, monkeypatch, skeleton_factory
):
    import psycopg

    postgres_store.save_ledger_snapshot(make_ledger(2, book_id))
    event = make_entity_event(2)
    postgres_store.save_entity_events(book_id, [event])
    postgres_store.save_plan(book_id, make_plan(2))
    assert postgres_store.save_skeleton(book_id, 2, skeleton_factory(2)) == 1
    postgres_store.save_scene_draft(book_id, 2, 1, "初稿")
    postgres_store.save_chapter_artifact(book_id, 2, status="drafted", raw_prose="初稿")
    postgres_store.record_llm_trace(
        book_id,
        2,
        trace_id=book_id,
        span_id="span",
        stage="plan",
        provider="test",
        model="fixture",
        evidence={"cost": 0},
    )
    mirror = postgres_store.workspace_dir / book_id / "ch02_plan.json"

    monkeypatch.setenv("NOVEL_FORGE_DB_LOCK_TIMEOUT", "200ms")
    short_timeout_store = PostgresStoryStore(
        postgres_url, postgres_store.workspace_dir, role="test"
    )
    with psycopg.connect(postgres_url, connect_timeout=5) as blocker:
        assert blocker.execute(
            """
            SELECT 1 FROM novel_forge_v2.llm_traces
            WHERE book_id = %s AND chapter_no = 2 FOR UPDATE
            """,
            (book_id,),
        ).fetchone() == (1,)
        with pytest.raises(psycopg.errors.LockNotAvailable):
            short_timeout_store.rollback_to_chapter(book_id, 1)

    assert postgres_store.get_ledger(book_id, 2) is not None
    assert postgres_store.query_entity_history(book_id, "character", "char-1") == [
        event
    ]
    assert postgres_store.get_plan(book_id, 2) == make_plan(2)
    assert postgres_store.get_latest_skeleton(book_id, 2) == skeleton_factory(2)
    assert postgres_store.get_scene_draft(book_id, 2, 1).prose == "初稿"
    assert postgres_store.get_latest_working_prose(book_id, 2) == "初稿"
    assert mirror.exists()
    with psycopg.connect(postgres_url, connect_timeout=5) as db:
        assert db.execute(
            "SELECT evidence_json FROM novel_forge_v2.llm_traces WHERE trace_id = %s",
            (book_id,),
        ).fetchone() == ({"cost": 0},)

    postgres_store.rollback_to_chapter(book_id, 1)
    assert postgres_store.get_ledger(book_id, 2) is None
    assert postgres_store.query_entity_history(book_id, "character", "char-1") == []
    assert postgres_store.get_plan(book_id, 2) is None
    assert postgres_store.get_latest_skeleton(book_id, 2) is None
    assert postgres_store.get_scene_draft(book_id, 2, 1) is None
    assert postgres_store.get_chapter_artifact(book_id, 2) is None
    assert not mirror.exists()
    with psycopg.connect(postgres_url, connect_timeout=5) as db:
        assert (
            db.execute(
                "SELECT evidence_json FROM novel_forge_v2.llm_traces WHERE trace_id = %s",
                (book_id,),
            ).fetchone()
            is None
        )


@pytest.mark.postgres
def test_custom_schema_bootstraps_existing_v2_data_via_a_connection_factory(
    postgres_url, tmp_path, book_id
):
    import psycopg
    from psycopg import sql
    from psycopg.rows import dict_row
    from psycopg.types.json import Jsonb

    schema = f"v2-contract-{uuid4().hex}"
    identifier = sql.Identifier(schema)
    plan = make_plan(1)
    with psycopg.connect(postgres_url, connect_timeout=5) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(identifier))
        db.execute(
            sql.SQL(
                """
            CREATE TABLE {}.chapter_plans (
                book_id TEXT NOT NULL, chapter_no INTEGER NOT NULL,
                version INTEGER NOT NULL, plan_json JSONB NOT NULL,
                human_approved BOOLEAN NOT NULL, PRIMARY KEY (book_id, chapter_no, version)
            )
            """
            ).format(identifier)
        )
        db.execute(
            sql.SQL("INSERT INTO {}.chapter_plans VALUES (%s, 1, 1, %s, TRUE)").format(
                identifier
            ),
            (book_id, Jsonb(plan.model_dump(mode="json"))),
        )

    def connect():
        return psycopg.connect(
            postgres_url, connect_timeout=5, autocommit=True, row_factory=dict_row
        )

    try:
        store = PostgresStoryStore(connect, tmp_path / "workspace", schema)
        store.ensure_schema()
        store.ensure_schema()
        assert store.get_latest_plan(book_id, 1) == plan
        assert store.is_plan_human_approved(book_id, 1)
        assert store.get_ledger(book_id) is None
        assert store.save_plan(book_id, plan) == 2
        with psycopg.connect(postgres_url, connect_timeout=5) as db:
            assert db.execute(
                sql.SQL("SELECT COUNT(created_at) FROM {}.chapter_plans").format(
                    identifier
                )
            ).fetchone() == (2,)
            assert db.execute(
                "SELECT COUNT(*) FROM novel_forge_v2.chapter_plans WHERE book_id = %s",
                (book_id,),
            ).fetchone() == (0,)
    finally:
        with psycopg.connect(postgres_url, connect_timeout=5) as db:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(identifier))


def test_skeleton_round_trip_versions_and_rollback(
    store, book_id, other_book_id, skeleton_factory
):
    first = skeleton_factory()
    assert store.get_latest_skeleton(book_id, 1) is None
    assert store.save_skeleton(book_id, 1, first) == 1
    directory = store.workspace_dir / book_id
    mirror = directory / "ch01_skeleton.json"
    original = ChapterSkeleton.model_validate_json(mirror.read_bytes())
    assert original == first
    assert "<scene" in (directory / "ch01_skeleton.md").read_text(encoding="utf-8")
    original.scenes[0].physical_blocking = "人工调整了铜扣交接"
    mirror.write_text(original.model_dump_json(), encoding="utf-8")
    edited = store.load_skeleton_from_workspace(book_id, 1)
    assert edited.version == 2
    assert edited.scenes[0].physical_blocking == "人工调整了铜扣交接"
    assert store.get_latest_skeleton(book_id, 1) == edited
    assert store.get_latest_skeleton(book_id, 1) != first
    assert store.save_skeleton(book_id, 1, edited) == 3
    assert store.save_skeleton(book_id, 2, skeleton_factory(2)) == 1
    assert store.save_skeleton(other_book_id, 2, skeleton_factory(2)) == 1

    store.rollback_to_chapter(book_id, 1)
    assert store.get_latest_skeleton(book_id, 2) is None
    assert store.get_latest_skeleton(other_book_id, 2) is not None
    assert store.get_latest_skeleton(book_id, 1).version == 3
    assert not (directory / "ch02_skeleton.json").exists()
    assert not (directory / "ch02_skeleton.md").exists()


@pytest.mark.postgres
def test_postgres_skeleton_readback_across_store_instances(
    postgres_url, postgres_store, book_id, skeleton_factory
):
    skeleton = skeleton_factory()
    assert postgres_store.save_skeleton(book_id, 1, skeleton) == 1
    reopened = PostgresStoryStore(
        postgres_url, postgres_store.workspace_dir, role="test"
    )
    reopened.ensure_schema()
    assert reopened.get_latest_skeleton(book_id, 1) == skeleton


def test_volume_arc_freezes_are_immutable_and_scoped(
    store, book_id, other_book_id, blueprint_factory
):
    blueprint = blueprint_factory(book_id)
    arcs = [blueprint.arcs[-1]]
    windows = [{"truth_id": "secret", "reveal_window_start": 5, "reveal_window_end": 6}]
    freeze = VolumeArcFreeze(
        book_id=book_id,
        volume_no=2,
        freeze_id="volume-2",
        arcs=arcs,
        calibrated_truth_windows=windows,
        arcs_sha256=volume_arcs_digest(arcs, windows),
        frozen_at="2026-12-06T00:00:00+00:00",
    )
    baseline = make_ledger(3, book_id)
    store.save_ledger_snapshot(baseline)
    store.save_volume_arc_freeze(freeze, expected_ledger=baseline)
    store.save_volume_arc_freeze(freeze)
    assert store.get_volume_arc_freezes(book_id) == [freeze]
    assert store.get_volume_arc_freezes(other_book_id) == []
    with pytest.raises(ValueError, match="immutable"):
        store.save_volume_arc_freeze(
            freeze.model_copy(update={"frozen_at": "2026-12-06T01:00:00+00:00"})
        )
    with pytest.raises(ValueError, match="SHA-256"):
        store.save_volume_arc_freeze(
            freeze.model_copy(update={"calibrated_truth_windows": []})
        )
    store.save_ledger_snapshot(make_ledger(4, book_id))
    successor = freeze.model_copy(update={"freeze_id": "revised"})
    with pytest.raises(ValueError, match="前沿已变"):
        store.save_volume_arc_freeze(successor, expected_ledger=baseline)
    store.rollback_to_chapter(book_id, 3)
    store.save_volume_arc_freeze(successor, expected_ledger=baseline)
    assert {record.freeze_id for record in store.get_volume_arc_freezes(book_id)} == {
        "volume-2",
        "revised",
    }


@pytest.mark.postgres
def test_postgres_volume_arc_freeze_readback_across_instances(
    postgres_url,
    postgres_store,
    book_id,
    blueprint_factory,
):
    arcs = [blueprint_factory(book_id).arcs[-1]]
    freeze = VolumeArcFreeze(
        book_id=book_id,
        volume_no=2,
        freeze_id="v2",
        arcs=arcs,
        arcs_sha256=volume_arcs_digest(arcs, []),
        frozen_at="2026-12-06T00:00:00+00:00",
    )
    postgres_store.save_volume_arc_freeze(freeze)
    reopened = PostgresStoryStore(
        postgres_url, postgres_store.workspace_dir, role="test"
    )
    assert reopened.get_volume_arc_freezes(book_id) == [freeze]
