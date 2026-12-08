import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from novel_forge.v2 import (
    BlueprintBuilder,
    BlueprintValidationError,
    BlueprintValidator,
    ChapterPipeline,
    ChapterPlan,
    ContextAssembler,
    FakeLLMClient,
    InMemoryStoryStore,
    LedgerPatch,
    PacingObserver,
    PreFlightValidator,
    SceneCard,
    StateDelta,
    StateLedger,
    blueprint_to_initial_ledger,
    prepare_blueprint_freeze,
    verify_blueprint_freeze,
)
from novel_forge.v2.cli import main
from novel_forge.v2.llm_port import BLUEPRINT_STAGES, _model_override
from novel_forge.v2.pipeline import DEFAULT_CONFIG


@pytest.mark.parametrize(
    ("field", "edit"),
    [
        ("theme.opposing_answers", lambda book: book.theme.opposing_answers.pop()),
        ("theme.value_conflicts", lambda book: book.theme.value_conflicts.clear()),
        ("world_rules", lambda book: book.world_rules.clear()),
        ("world_rules[0].cost", lambda book: setattr(book.world_rules[0], "cost", " ")),
        ("world_rules[0].rule", lambda book: setattr(book.world_rules[0], "rule", "")),
        (
            "world_rules[1].rule_id",
            lambda book: book.world_rules.append(book.world_rules[0]),
        ),
        ("volumes[1].volume_no", lambda book: setattr(book.volumes[1], "volume_no", 3)),
        (
            "volumes[0].chapter_start",
            lambda book: setattr(book.volumes[0], "chapter_start", 4),
        ),
        (
            "volumes[1].chapter_start",
            lambda book: setattr(book.volumes[1], "chapter_start", 3),
        ),
        (
            "ground_truths[0].reveal_window",
            lambda book: setattr(book.ground_truths[0], "reveal_window_start", 2),
        ),
        (
            "ground_truths[2].reveal_window",
            lambda book: setattr(book.ground_truths[2], "reveal_window_end", 7),
        ),
        (
            "ground_truths[3].truth_id",
            lambda book: book.ground_truths.append(book.ground_truths[0]),
        ),
        (
            "characters[0].voice_anchors",
            lambda book: book.characters[0].voice_anchors.clear(),
        ),
        (
            "characters[0].desire",
            lambda book: setattr(book.characters[0], "desire", ""),
        ),
        ("characters[0].need", lambda book: setattr(book.characters[0], "need", " ")),
        (
            "characters[0].false_belief",
            lambda book: setattr(book.characters[0], "false_belief", ""),
        ),
        (
            "characters[3].char_id",
            lambda book: book.characters.append(book.characters[0]),
        ),
        ("arcs[2].arc_id", lambda book: book.arcs.append(book.arcs[0])),
        (
            "arcs[0].related_arc_ids",
            lambda book: book.arcs[0].related_arc_ids.append("dock"),
        ),
        (
            "arcs[0].related_arc_ids",
            lambda book: book.arcs[0].related_arc_ids.append("unknown"),
        ),
        (
            "arcs.related_arc_ids",
            lambda book: book.arcs[0].related_arc_ids.append("well"),
        ),
        ("arcs[0].chapter_start", lambda book: setattr(book.arcs[0], "chapter_end", 4)),
    ],
)
def test_blueprint_validation_blocks_each_invalid_field(
    tmp_path, blueprint_factory, field, edit
):
    blueprint = blueprint_factory()
    assert BlueprintValidator.validate(blueprint).passed
    edit(blueprint)
    result = BlueprintValidator.validate(blueprint)
    assert not result.passed
    assert any(error.startswith(field) for error in result.errors)
    with pytest.raises(BlueprintValidationError) as raised:
        prepare_blueprint_freeze(blueprint, tmp_path)
    assert raised.value.result == result
    assert not list(tmp_path.iterdir())


def draft_responses(blueprint):
    payload = blueprint.model_dump(mode="json")
    return [
        json.dumps({key: payload[key] for key in keys}, ensure_ascii=False)
        for keys in (
            ("theme", "world_rules", "ground_truths"),
            ("volumes", "characters"),
            ("arcs",),
        )
    ]


def test_blueprint_stages_read_human_edits_and_preserve_run_evidence(
    tmp_path, blueprint_factory
):
    blueprint = blueprint_factory()
    fake = FakeLLMClient(draft_responses(blueprint))
    builder = BlueprintBuilder(
        fake, BlueprintValidator(), DEFAULT_CONFIG / "prompts", tmp_path
    )
    builder.draft_theme_world(blueprint.book_id, "港工被要求逆潮开闸。")
    directory = tmp_path / blueprint.book_id / "blueprint"
    path = directory / "01_theme_world.json"
    edited = json.loads(path.read_text(encoding="utf-8"))
    edited["theme"]["opposing_answers"][0] = "人工改为封存账目"
    path.write_text(json.dumps(edited, ensure_ascii=False), encoding="utf-8")
    builder.draft_outline_cast(blueprint.book_id)
    builder.draft_arcs(blueprint.book_id)
    assert [call[-1] for call in fake.calls] == [
        "blueprint_theme_world",
        "blueprint_outline_cast",
        "blueprint_arcs",
    ]
    assert all(call[3] and len(call[0]) <= 1000 for call in fake.calls)
    assert all("人工改为封存账目" in call[1] for call in fake.calls[1:])
    assembled = builder.assemble_blueprint(blueprint.book_id, blueprint.title)
    assert assembled.theme.opposing_answers[0] == "人工改为封存账目"
    assert assembled.volumes == blueprint.volumes
    assert assembled.arcs == blueprint.arcs

    runs = {
        evidence["stage"]: evidence
        for path in directory.glob("draft_runs/*/call.json")
        if (evidence := json.loads(path.read_text(encoding="utf-8")))
    }
    assert set(runs) == BLUEPRINT_STAGES
    assert runs["blueprint_outline_cast"]["model"] == "fake"
    for run in directory.glob("draft_runs/*"):
        assert (run / "inputs.json").is_file()
        gate = json.loads((run / "gate.json").read_text(encoding="utf-8"))
        assert gate["evidence"]["status"] == "passed"
        assert gate["trace_id"] == run.name


def test_blueprint_model_route_priority(monkeypatch):
    keys = (
        "NOVEL_FORGE_V2_BLUEPRINT_MODEL",
        "NOVEL_FORGE_V2_PLANNER_MODEL",
        "NOVEL_FORGE_V2_DEFAULT_MODEL",
        "NOVEL_FORGE_PLANNING_MODEL",
        "NOVEL_FORGE_DRAFT_MODEL",
    )
    for index, key in enumerate(keys):
        monkeypatch.setenv(key, str(index))
    assert _model_override("story_planning") == "1"
    for index, key in enumerate(keys):
        assert all(_model_override(stage) == str(index) for stage in BLUEPRINT_STAGES)
        monkeypatch.delenv(key)
    assert all(_model_override(stage) == "" for stage in BLUEPRINT_STAGES)


def test_freeze_canonical_hash_immutable_publish_and_tamper_detection(
    tmp_path, blueprint_factory
):
    blueprint = blueprint_factory()
    freeze_dir, manifest = prepare_blueprint_freeze(blueprint, tmp_path, "proof")
    canonical = json.dumps(
        blueprint.model_dump(mode="json"), ensure_ascii=False, sort_keys=True
    )
    expected = "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert manifest.blueprint_sha256 == expected
    assert freeze_dir.parent == tmp_path / blueprint.book_id / "blueprint" / "frozen"
    assert {path.name for path in freeze_dir.iterdir()} == {
        "frozen_blueprint.json",
        "freeze_manifest.json",
        "blueprint_summary.md",
    }
    assert blueprint.title in (freeze_dir / "blueprint_summary.md").read_text(
        encoding="utf-8"
    )
    assert verify_blueprint_freeze(freeze_dir) == (blueprint, manifest)
    with pytest.raises(FileExistsError):
        prepare_blueprint_freeze(
            blueprint.model_copy(update={"title": "改稿"}), tmp_path, "proof"
        )
    path = freeze_dir / "frozen_blueprint.json"
    path.write_text(blueprint.model_dump_json(), encoding="utf-8")
    assert verify_blueprint_freeze(freeze_dir) == (blueprint, manifest)
    path.write_text(
        blueprint.model_copy(update={"title": "篡改"}).model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256"):
        verify_blueprint_freeze(freeze_dir)


def test_freeze_never_exposes_partial_output_or_overwrites_concurrent_publisher(
    tmp_path, blueprint_factory, monkeypatch
):
    from novel_forge.v2 import blueprint as module

    blueprint = blueprint_factory()
    write = module._atomic_text

    def fail_summary(path, content):
        if path.name == "blueprint_summary.md":
            raise OSError("fault while writing summary")
        write(path, content)

    with monkeypatch.context() as patch:
        patch.setattr(module, "_atomic_text", fail_summary)
        with pytest.raises(OSError, match="summary"):
            prepare_blueprint_freeze(blueprint, tmp_path, "parallel")
    root = tmp_path / blueprint.book_id / "blueprint" / "frozen"
    assert list(root.iterdir()) == []

    def freeze(title):
        try:
            changed = blueprint.model_copy(update={"title": title})
            return prepare_blueprint_freeze(changed, tmp_path, "parallel")
        except FileExistsError:
            return None

    with ThreadPoolExecutor(2) as workers:
        results = [
            result for result in workers.map(freeze, ("甲", "乙")) if result is not None
        ]
    assert len(results) == 1
    path, manifest = results[0]
    assert verify_blueprint_freeze(path)[1] == manifest
    assert list(root.iterdir()) == [path]


def test_frozen_blueprint_maps_into_a_bounded_initial_ledger(
    tmp_path, blueprint_factory
):
    blueprint = blueprint_factory()
    blueprint.world_rules[0].rule *= 450
    _, manifest = prepare_blueprint_freeze(blueprint, tmp_path)
    ledger = blueprint_to_initial_ledger(blueprint, manifest)
    assert ledger.current_chapter == 0
    assert ledger.blueprint_sha256 == manifest.blueprint_sha256
    assert ledger.volume_arc_goal == "追回旧账"
    assert len(ledger.world_rules_summary) <= 1500
    assert ledger.characters["lin"].location == "北码头"
    assert ledger.characters["lin"].current_goal == blueprint.characters[0].desire
    assert ledger.characters["lin"].resources == ["验票钳"]
    assert ledger.characters["lin"].relationships == {"港务处": "欠账"}
    assert {key: gap.fact_truth for key, gap in ledger.info_gaps.items()} == {
        truth.truth_id: truth.truth for truth in blueprint.ground_truths[:2]
    }


def plan_for(chapter_no):
    return ChapterPlan(
        chapter_no=chapter_no,
        title_candidate="铜闸扣",
        inherited_consequence="前章踩断的闸扣沉到了船底，船工必须等潮水退去才能找回。",
        core_conflict="港工争夺出潮时机",
        conflict_tags=["港务争执", f"变故-{chapter_no}"],
        scenes=[
            SceneCard(
                scene_no=number,
                location="码头",
                cast_ids=["lin", "pei"] if number != 1 else ["lin"],
                goal=goal,
                obstacle="潮水上涨",
                turn="浮标移位",
                concrete_details=["裂开的铜环"],
                exit_state="船稳住了",
            )
            for number, goal in enumerate(("找回船钳", "核对港印", "保住泊位"), 1)
        ],
        planned_deltas=[
            StateDelta(
                dimension="resource",
                target_id=target,
                before="无",
                after="有",
                irreversible_reason="当众签收",
            )
            for target in ("lin", "pei")
        ],
        ending_hook_type="发现",
        ending_hook_final_beat="井绳自行绷紧。",
    )


def initialize(store, tmp_path, blueprint):
    freeze_dir, _ = prepare_blueprint_freeze(blueprint, store.workspace_dir, "f1")
    anchor = tmp_path / "style.md"
    anchor.write_text("水绕着木桩转了一圈。", encoding="utf-8")
    return ChapterPipeline(store).init_book_from_blueprint(
        blueprint.book_id, freeze_dir, anchor
    )


def test_blueprint_slices_reach_planner_scene_writer_and_auditor(
    tmp_path, blueprint_factory
):
    blueprint = blueprint_factory()
    book = blueprint.book_id
    store = InMemoryStoryStore(tmp_path / "workspace")
    ledger = initialize(store, tmp_path, blueprint)
    gap = ledger.info_gaps["next"]
    assert gap.fact_truth == blueprint.ground_truths[1].truth

    fake = FakeLLMClient(
        responses_by_stage={
            "story_planning": plan_for(1).model_dump_json(),
            "scene_writing": ["泊位浮出旧牌。", "他把铜钳递还。", "水下漂来木牌。"],
            "continuity_audit": '{"issues":[]}',
            "prose_polishing": "木牌碰了一下船边。",
            "delta_extraction": "{}",
        }
    )
    pipeline = ChapterPipeline(store, fake)
    pipeline.plan(book, 1)
    pipeline.draft(book, 1)
    pipeline.finalize(book, 1)
    prompts = {}
    for system, user, _, _, stage in fake.calls:
        prompts.setdefault(stage, (system, user))
    planner = prompts["story_planning"][1]
    assert all(
        marker in planner
        for marker in (
            '"reveal_allowed"',
            '"early_leak_forbidden"',
            "旧账缺角是刻意留下的",
            "引潮的铜像藏在北井底",
            "林荷需要学会交付信任",
            "两紧一缓",
            "追回旧账",
        )
    )
    assert "拿到引潮物证" not in planner
    writer = prompts["scene_writing"][1]
    assert "遇事先报水位" in writer and '"dock": "迟疑"' in writer
    assert all(
        secret not in writer
        for secret in (
            "只用短句作答",
            "用绳结打比方",
            "引潮的铜像藏在北井底",
            "渔票背印着另一枚港印",
            "林荷需要学会交付信任",
        )
    )
    audit_system, audit = prompts["continuity_audit"]
    assert "提前" in audit_system or "开启前" in audit_system
    assert all(
        marker in audit
        for marker in (
            "禁止逆潮开闸",
            "销蚀铜闸扣",
            "持红缆可越闸",
            "引潮的铜像藏在北井底",
        )
    )
    context = ContextAssembler(store).build_planning_context(book, 4)
    assert context.volume_arc_goal == "验明引潮装置"

    newer = blueprint.model_copy(update={"title": "后来的设计"}, deep=True)
    newer.volumes[1].volume_goal = "另一卷目标"
    _, manifest = prepare_blueprint_freeze(newer, store.workspace_dir, "f2")
    store.save_frozen_blueprint(newer, manifest)
    assert (
        ContextAssembler(store).build_planning_context(book, 4).volume_arc_goal
        == "验明引潮装置"
    )


def test_preflight_rejects_duplicate_goals_and_unseen_known_delta_target(
    tmp_path, blueprint_factory
):
    blueprint = blueprint_factory()
    store = InMemoryStoryStore(tmp_path / "workspace")
    ledger = initialize(store, tmp_path, blueprint)
    plan = plan_for(1)
    assert PreFlightValidator.validate_plan(plan, ledger).passed
    plan.scenes[2].goal = plan.scenes[0].goal
    plan.planned_deltas[0].target_id = "fang"
    result = PreFlightValidator.validate_plan(plan, ledger)
    assert not result.passed
    assert {error.split("：")[0] for error in result.errors} == {
        "scenes[2].goal",
        "planned_deltas[0].target_id",
    }
    plan.scenes[2].goal = "封存锁扣"
    plan.planned_deltas[0].target_id = "新物件"
    assert PreFlightValidator.validate_plan(plan, ledger).passed


def test_saved_legacy_plan_with_repeated_goals_can_still_finish():
    book = "legacy"
    store = InMemoryStoryStore()
    store.save_ledger_snapshot(
        StateLedger(
            book_id=book,
            current_chapter=0,
            world_rules_summary="潮落后封闸。",
            volume_arc_goal="找回账簿",
        )
    )
    plan = plan_for(1)
    plan.scenes[1].goal = plan.scenes[0].goal
    store.save_plan(book, plan)
    for scene in plan.scenes:
        store.save_scene_draft(book, 1, scene.scene_no, f"第 {scene.scene_no} 场")

    pipeline = ChapterPipeline(store, FakeLLMClient(['{"issues":[]}', "定稿", "{}"]))
    assert pipeline.finalize(book, 1).current_chapter == 1
    assert store.get_chapter_artifact(book, 1).status == "committed"


def test_pacing_after_commit_and_recovery_injects_chapter_three_guidance(
    tmp_path, blueprint_factory, monkeypatch, plan_replay_report
):
    blueprint = blueprint_factory()
    book = blueprint.book_id
    store = InMemoryStoryStore(tmp_path / "workspace")
    initialize(store, tmp_path, blueprint)
    closing_plan = plan_for(3).model_copy(
        update={
            "chapter_mode": "volume_climax",
            "ending_hook_type": "volume_closure",
            "mandatory_payoffs": [
                blueprint.arcs[0].goal,
            ],
        }
    )
    fake = FakeLLMClient(
        responses_by_stage={
            "story_planning": closing_plan.model_dump_json(),
            "plan_replay_check": plan_replay_report(),
            "continuity_audit": ['{"issues":[]}', '{"issues":[]}'],
            "prose_polishing": ["第一章定稿。", "第二章定稿。"],
            "delta_extraction": [LedgerPatch().model_dump_json()] * 2,
        }
    )
    pipeline = ChapterPipeline(store, fake)
    for chapter in (1, 2):
        store.save_plan(book, plan_for(chapter))
        for scene in (1, 2, 3):
            store.save_scene_draft(
                book, chapter, scene, f"第 {chapter} 章第 {scene} 场"
            )
        if chapter == 1:

            def unavailable(*args):
                raise OSError("pacing snapshot temporarily unavailable")

            with monkeypatch.context() as patch:
                patch.setattr(store, "append_pacing_observation", unavailable)
                with pytest.raises(OSError, match="pacing snapshot"):
                    pipeline.finalize(book, chapter)
            assert store.get_chapter_artifact(book, chapter).status == "committed"
            assert store.get_ledger(book).pacing_history == []
        ledger = pipeline.finalize(book, chapter)
        assert pipeline.finalize(book, chapter) == ledger

    observations = ledger.pacing_history
    assert [item.two_person_loop_streak for item in observations] == [1, 2]
    assert observations[-1].cast_ids == ["lin", "pei"]
    assert any("第三角色" in note for note in observations[-1].pacing_guidance)
    assert any("短暂喘息" in note for note in observations[-1].pacing_guidance)
    assert len(fake.calls) == 6
    pipeline.plan(book, 3)
    planner = next(call[1] for call in fake.calls if call[-1] == "story_planning")
    assert "已连续 2 章仅双人博弈" in planner and "第三角色" in planner
    after = ledger.model_copy(update={"current_chapter": 3})
    chapter_three = PacingObserver(blueprint).observe_chapter(3, plan_for(3), after)
    assert any("港务争执" in note for note in chapter_three.pacing_guidance)
    assert any("场景密度" in note for note in chapter_three.pacing_guidance)
    pipeline.rollback(book, 1)
    assert [item.chapter_no for item in store.get_ledger(book).pacing_history] == [1]


def test_cli_draft_freeze_verify_and_init_latest(tmp_path, blueprint_factory, capsys):
    blueprint = blueprint_factory()
    book = blueprint.book_id
    store = InMemoryStoryStore(tmp_path / "workspace")
    premise, style = tmp_path / "premise.md", tmp_path / "style.md"
    premise.write_text("潮汐倒转，港工必须查账。", encoding="utf-8")
    style.write_text("水打在舷边。", encoding="utf-8")
    fake = FakeLLMClient(draft_responses(blueprint))
    assert (
        main(
            [
                "blueprint",
                "draft",
                book,
                "--premise",
                str(premise),
                "--title",
                "手选书名",
            ],
            store=store,
            llm=fake,
        )
        == 0
    )
    assert main(["blueprint", "freeze", book, "--freeze-id", "run1"], store=store) == 0
    assert main(["blueprint", "verify", book], store=store) == 0
    assert (
        main(
            ["init", book, "--from-blueprint", "latest", "--style-anchor", str(style)],
            store=store,
        )
        == 0
    )
    saved, manifest = store.get_latest_frozen_blueprint(book)
    assert saved.title == "手选书名"
    assert manifest.blueprint_sha256 == store.get_ledger(book).blueprint_sha256
    assert manifest.blueprint_sha256 in capsys.readouterr().out
