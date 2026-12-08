import json
from pathlib import Path

import pytest
from test_blueprint_and_freeze import draft_responses, plan_for

from novel_forge.v2 import (
    AuditIssue,
    BlueprintBuilder,
    BlueprintValidationError,
    BlueprintValidator,
    ChapterSkeleton,
    ContextAssembler,
    ContinuityAuditor,
    FakeLLMClient,
    InMemoryStoryStore,
    SceneBoundaryReplayError,
    SceneRelayWriter,
    SkeletonBuilder,
    StateLedger,
    prepare_blueprint_freeze,
)
from novel_forge.v2.cli import main, make_parser
from novel_forge.v2.llm_port import ProviderOutputTruncated, _model_override
from novel_forge.v2.pipeline import DEFAULT_CONFIG

PROMPTS = DEFAULT_CONFIG / "prompts"


def report(*issues):
    return json.dumps(
        {"issues": [issue.model_dump() for issue in issues]}, ensure_ascii=False
    )


def issue(scene_no, excerpt, severity="warn"):
    return AuditIssue(
        severity=severity,
        category="continuity",
        scene_no=scene_no,
        excerpt=excerpt,
        suggestion=f"修正{excerpt}",
    )


def test_blueprint_retries_each_layer_and_calibrates_truth_windows(
    tmp_path, blueprint_factory
):
    blueprint = blueprint_factory()
    blueprint.ground_truths[0].reveal_window_start = 7
    blueprint.ground_truths[0].reveal_window_end = 8
    theme, outline, arcs = draft_responses(blueprint)
    overlap = json.loads(outline)
    overlap["volumes"][1]["chapter_start"] = 3
    calibrated = json.loads(arcs)
    calibrated["calibrated_truth_windows"] = [
        {
            "truth_id": blueprint.ground_truths[0].truth_id,
            "reveal_window_start": 2,
            "reveal_window_end": 3,
        },
    ]
    cyclic = json.loads(json.dumps(calibrated))
    cyclic["arcs"][0]["related_arc_ids"] = [cyclic["arcs"][1]["arc_id"]]
    fake = FakeLLMClient(
        responses_by_stage={
            "blueprint_theme_world": ["{}", theme],
            "blueprint_outline_cast": [json.dumps(overlap), outline],
            "blueprint_arcs": [json.dumps(cyclic), json.dumps(calibrated)],
        }
    )
    builder = BlueprintBuilder(fake, BlueprintValidator(), PROMPTS, tmp_path)
    premise = "港工必须在涨水前公开账目。全书两卷、六章、三个核心人物。"
    builder.draft_all(blueprint.book_id, premise)
    result = builder.assemble_blueprint(blueprint.book_id, blueprint.title)
    for stage, expected in (
        ("blueprint_theme_world", "ground_truths"),
        ("blueprint_outline_cast", "volumes[1].chapter_start"),
        ("blueprint_arcs", "循环依赖"),
    ):
        calls = [call for call in fake.calls if call[-1] == stage]
        assert len(calls) == 2
        assert expected in calls[1][1]
        if stage == "blueprint_outline_cast":
            assert all(premise in call[1] for call in calls)
    assert result.arcs == blueprint.arcs
    assert result.ground_truths[0].truth == blueprint.ground_truths[0].truth
    assert result.ground_truths[0].reveal_window_start == 2
    assert result.ground_truths[0].reveal_window_end == 3
    assert result.ground_truths[1:] == blueprint.ground_truths[1:]


def test_blueprint_retry_exhaustion_preserves_last_good_draft(
    tmp_path, blueprint_factory
):
    blueprint = blueprint_factory()
    fake = FakeLLMClient([draft_responses(blueprint)[0], "invalid", "{}"])
    builder = BlueprintBuilder(
        fake, BlueprintValidator(), PROMPTS, tmp_path, max_retries=1
    )
    builder.draft_theme_world(blueprint.book_id, "原前提")
    path = tmp_path / blueprint.book_id / "blueprint" / "01_theme_world.json"
    original = path.read_bytes()
    with pytest.raises(BlueprintValidationError, match="ground_truths"):
        builder.draft_theme_world(blueprint.book_id, "新前提")
    assert path.read_bytes() == original
    assert len(fake.calls) == 3


def test_skeleton_model_route(monkeypatch):
    keys = (
        "NOVEL_FORGE_V2_SKELETON_MODEL",
        "NOVEL_FORGE_V2_PLANNER_MODEL",
        "NOVEL_FORGE_V2_DEFAULT_MODEL",
        "NOVEL_FORGE_PLANNING_MODEL",
    )
    for key in keys:
        monkeypatch.setenv(key, key)
    for key in keys:
        assert all(
            _model_override(stage) == key
            for stage in ("chapter_skeleton", "skeleton_revision")
        )
        monkeypatch.delenv(key)


def setup_store(tmp_path, plan):
    store = InMemoryStoryStore(tmp_path)
    book_id = "test-book"
    store.save_ledger_snapshot(
        StateLedger(
            book_id=book_id,
            current_chapter=plan.chapter_no - 1,
            world_rules_summary="潮落才开闸。",
            volume_arc_goal="追回铜扣",
        )
    )
    store.save_plan(book_id, plan)
    return store, book_id


def test_skeleton_retries_then_revises_all_scenes_in_one_call(
    tmp_path, skeleton_factory
):
    plan = plan_for(1)
    plan.scenes.append(
        plan.scenes[-1].model_copy(update={"scene_no": 4, "goal": "封存铜扣"})
    )
    store, book = setup_store(tmp_path, plan)
    initial = skeleton_factory(plan=plan)
    invalid = initial.model_copy(update={"scenes": initial.scenes[:-1]})
    revised = initial.model_copy(deep=True)
    revised.scenes[0].exit_physical_state = "林荷把铜扣交给裴槐"
    revised.scenes[1].entry_physical_state = "铜扣始终在裴槐手里"
    revised.scenes[3].key_dialogue_beats[0] = "我妈说过。"
    findings = [
        issue(1, "铜扣分身", "critical_continuity"),
        issue(2, "裴槐瞬移", "critical_continuity"),
        issue(4, "你妈说过"),
    ]
    fake = FakeLLMClient(
        responses_by_stage={
            "chapter_skeleton": [invalid.model_dump_json(), initial.model_dump_json()],
            "continuity_audit": report(*findings),
            "skeleton_revision": revised.model_dump_json(),
        }
    )
    builder = SkeletonBuilder(
        store, fake, ContextAssembler(store), ContinuityAuditor(store, fake), PROMPTS
    )
    assert builder.build_skeleton(book, 1).version == 1
    assert "必须包含规划中的 4 场" in fake.calls[1][1]
    result, warnings = builder.audit_and_revise_skeleton(book, 1)
    assert result.version == 2
    assert result.scenes == revised.scenes
    assert (
        result.audit_issues
        == warnings
        == [finding.model_copy(update={"severity": "warn"}) for finding in findings]
    )
    revisions = [call for call in fake.calls if call[-1] == "skeleton_revision"]
    assert len(revisions) == 1 and revisions[0][2:4] == (0.25, True)
    assert sum(call[-1] == "continuity_audit" for call in fake.calls) == 1
    assert all(finding.excerpt in revisions[0][1] for finding in findings)
    assert store.get_latest_skeleton(book, 1) == result


def test_skeleton_build_retries_with_shorter_directions_after_truncation(
    tmp_path, skeleton_factory, monkeypatch
):
    plan = plan_for(1)
    store, book = setup_store(tmp_path, plan)
    expected = skeleton_factory(plan=plan)
    fake = FakeLLMClient([expected.model_dump_json()])
    complete = fake.complete
    users = []

    def truncate_once(system, user, **options):
        users.append(user)
        if len(users) == 1:
            raise ProviderOutputTruncated()
        return complete(system, user, **options)

    monkeypatch.setattr(fake, "complete", truncate_once)
    builder = SkeletonBuilder(
        store, fake, ContextAssembler(store), ContinuityAuditor(store, fake)
    )
    assert builder.build_skeleton(book, 1, max_retries=1) == expected
    assert len(users) == 2
    assert "finish_reason=length" in users[1]
    assert "精简动作和对白要点" in users[1]


def test_skeleton_revision_parse_failure_keeps_original_and_records_warning(
    tmp_path, skeleton_factory
):
    plan = plan_for(1)
    store, book = setup_store(tmp_path, plan)
    original = skeleton_factory(plan=plan)
    store.save_skeleton(book, 1, original)
    fake = FakeLLMClient(
        responses_by_stage={
            "continuity_audit": report(issue(3, "称谓口误")),
            "skeleton_revision": "broken response",
        }
    )
    builder = SkeletonBuilder(
        store, fake, ContextAssembler(store), ContinuityAuditor(store, fake)
    )
    result, warnings = builder.audit_and_revise_skeleton(book, 1)
    assert result.scenes == original.scenes
    assert result.audit_issues == warnings
    assert warnings[-1].category == "skeleton_revision_failed"
    assert [call[-1] for call in fake.calls] == [
        "continuity_audit",
        "skeleton_revision",
    ]


def test_writer_receives_only_current_script_and_next_boundary_and_rejects_replay(
    tmp_path, skeleton_factory, caplog
):
    plan = plan_for(1)
    store, book = setup_store(tmp_path, plan)
    skeleton = skeleton_factory(plan=plan)
    store.save_skeleton(book, 1, skeleton)
    next_prose = (
        "裴槐把验票钳倒过来，顺着铜环内侧刮下三层盐粉，才露出细得几乎看不见的签收记号。"
    )
    fake = FakeLLMClient(
        responses_by_stage={
            "scene_writing": ["第一场。", "第二场。", next_prose],
            "scene_patching": "第二场增加一句。" + next_prose,
        }
    )
    writer = SceneRelayWriter(store, fake, ContextAssembler(store))
    drafts = writer.draft_chapter(book, 1)
    user = fake.calls[1][1]
    assert "locked_physical_script" in user
    assert "独有动作【2】" in user and "独有动作【1】" not in user
    boundary = user.split("【严禁越界：以下属于下一场内容，本场绝不可提前写出】")[1]
    assert "独有动作【3】" in boundary and "第三句" not in boundary
    with pytest.raises(SceneBoundaryReplayError, match="第 3 场"):
        writer.patch_scene(book, 1, 2)
    assert "严禁把后场动作、对白或事件抄写进本场" in fake.calls[-1][1]
    assert store.get_scene_drafts(book, 1) == drafts
    assert "候选稿复读第 3 场开头" in caplog.text


def test_real_pipeline_entrypoints_run_two_frozen_blueprint_chapters(
    tmp_path, blueprint_factory, skeleton_factory, plan_replay_report
):
    blueprint = blueprint_factory()
    book = blueprint.book_id
    store = InMemoryStoryStore(tmp_path / "workspace")
    freeze_dir, _ = prepare_blueprint_freeze(
        blueprint, store.workspace_dir, "integration"
    )
    anchor = tmp_path / "style.md"
    anchor.write_text("他把钳子放回木板。\n", encoding="utf-8")
    plans = [plan_for(chapter) for chapter in (1, 2)]
    skeletons = [skeleton_factory(plan.chapter_no, plan=plan) for plan in plans]
    revised = skeletons[1].model_copy(deep=True)
    revised.scenes[0].physical_blocking = "核清铜扣交接"
    fake = FakeLLMClient(
        responses_by_stage={
            "story_planning": [plan.model_dump_json() for plan in plans],
            "plan_replay_check": plan_replay_report(),
            "chapter_skeleton": [skeleton.model_dump_json() for skeleton in skeletons],
            "skeleton_revision": revised.model_dump_json(),
            "continuity_audit": [
                report(),
                report(
                    issue(2, "你妈/我妈"),
                    issue(3, "先解锁再取出密封账簿", "critical_continuity"),
                    issue(1, "信息级记录", "info"),
                ),
                report(issue(1, "旧骨架的铜扣交接不清")),
                report(),
            ],
            "scene_writing": [
                "场景一正文",
                "场景二有一句口误",
                "场景三正文",
                "第二章一场",
                "第二章二场",
                "第二章三场",
            ],
            "prose_polishing": ["第一章已修正正文", "第二章精修正文"],
            "delta_extraction": ["{}", "{}"],
        }
    )
    assert (
        main(
            [
                "init",
                book,
                "--from-blueprint",
                str(freeze_dir),
                "--style-anchor",
                str(anchor),
            ],
            store=store,
        )
        == 0
    )
    calls = []

    def edit(prompt):
        calls.append(prompt)
        path = Path(store.workspace_dir) / book / "ch01_skeleton.json"
        skeleton = ChapterSkeleton.model_validate_json(path.read_bytes())
        skeleton.scenes[0].physical_blocking = "人工把铜扣交给裴槐"
        path.write_text(skeleton.model_dump_json(), encoding="utf-8")
        return ""

    assert (
        main(
            ["run", book, "1", "--auto", "--pause-skeleton"],
            store=store,
            llm=fake,
            input_fn=edit,
        )
        == 0
    )
    assert len(calls) == 1
    first_chapter_calls = len(fake.calls)
    assert main(["run", book, "2", "--auto"], store=store, llm=fake) == 0
    assert (
        store.get_latest_skeleton(book, 1).scenes[0].physical_blocking
        == "人工把铜扣交给裴槐"
    )
    assert store.get_ledger(book).current_chapter == 2
    assert [item.chapter_no for item in store.get_ledger(book).pacing_history] == [1, 2]
    for chapter in (1, 2):
        assert store.get_chapter_artifact(book, chapter).status == "committed"
    polish_prompts = [call[1] for call in fake.calls if call[-1] == "prose_polishing"]
    assert "你妈/我妈" in polish_prompts[0] and "你妈/我妈" not in polish_prompts[1]
    assert "先解锁再取出密封账簿" in polish_prompts[0]
    assert "信息级记录" not in polish_prompts[0]
    assert "旧骨架的铜扣交接不清" not in polish_prompts[1]
    assert sum(call[-1] == "continuity_audit" for call in fake.calls) == 4
    expected_tail = [
        "scene_writing",
        "scene_writing",
        "scene_writing",
        "continuity_audit",
        "prose_polishing",
        "delta_extraction",
    ]
    assert [call[-1] for call in fake.calls[:first_chapter_calls]] == [
        "story_planning",
        "chapter_skeleton",
        "continuity_audit",
        *expected_tail,
    ]
    assert [call[-1] for call in fake.calls[first_chapter_calls:]] == [
        "story_planning",
        "plan_replay_check",
        "chapter_skeleton",
        "continuity_audit",
        "skeleton_revision",
        *expected_tail,
    ]
    assert (
        make_parser()
        .parse_args(["skeleton", book, "2", "--no-auto-revise"])
        .no_auto_revise
    )
    assert (
        make_parser().parse_args(["run", book, "2", "--pause-skeleton"]).pause_skeleton
    )
    assert make_parser().parse_args(["run", book, "2", "--no-skeleton"]).no_skeleton


@pytest.mark.parametrize(
    ("flags", "patch_expected"),
    [
        (["--enable-prose-repair"], True),
        (["--enable-prose-repair", "--no-auto-repair"], False),
    ],
)
def test_skeleton_prose_repair_flag_preserves_single_final_audit(
    tmp_path,
    skeleton_factory,
    flags,
    patch_expected,
):
    plan = plan_for(1)
    store, book = setup_store(tmp_path, plan)
    store.save_skeleton(book, 1, skeleton_factory(plan=plan))
    for number, prose in enumerate(("第一场。", "第二场。", "第三场。"), 1):
        store.save_scene_draft(book, 1, number, prose)
    finding = issue(2, "铜扣无故移动", "critical_continuity")
    fake = FakeLLMClient(
        responses_by_stage={
            "continuity_audit": report(finding),
            "scene_patching": "第二场先放下铜扣再离开。",
            "prose_polishing": "精修正文。",
            "delta_extraction": "{}",
        }
    )
    assert main(["finalize", book, "1", *flags], store=store, llm=fake) == 0
    stages = [call[-1] for call in fake.calls]
    optional_patch = ["scene_patching"] if patch_expected else []
    assert stages == [
        "continuity_audit",
        *optional_patch,
        "prose_polishing",
        "delta_extraction",
    ]
    assert finding.excerpt in fake.calls[-2][1]
