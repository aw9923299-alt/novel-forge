import hashlib
import json
from types import SimpleNamespace

import pytest
from test_blueprint_and_freeze import initialize, plan_for

from novel_forge.v2 import (
    AuditIssue,
    BlueprintValidator,
    ChapterPipeline,
    CharacterPatch,
    ChronicleEntry,
    ContextAssembler,
    ContinuityAuditor,
    ExistingProviderLLMAdapter,
    FakeLLMClient,
    FrozenBlueprintManifest,
    InMemoryStoryStore,
    InformationGap,
    LedgerPatch,
    OpenHook,
    PacingObserver,
    PreFlightValidator,
    PropPatch,
    PropState,
    ProsePolisher,
    StateDeltaExtractor,
    StateLedger,
    apply_ledger_patch,
    compact_hot_ledger,
    verify_blueprint_freeze,
)
from novel_forge.v2.cli import main
from novel_forge.v2.llm_port import ProviderCompletionError, parse_json_strict


@pytest.fixture
def initialized(tmp_path, blueprint_factory):
    blueprint = blueprint_factory()
    store = InMemoryStoryStore(tmp_path / "workspace")
    return store, blueprint, initialize(store, tmp_path, blueprint)


def test_delta_updates_only_changed_fields_and_ages_from_latest_change(initialized):
    _, blueprint, initial = initialized
    first = initial.info_gaps["first"]
    opened = OpenHook(
        hook_id="closed-hook",
        description="一根绳把闸扣牵回船上。" * 50,
        urgency="arc",
        status="open",
        introduced_chapter=0,
    )
    initial.open_hooks[opened.hook_id] = opened
    patch = LedgerPatch(
        character_updates={
            "lin": CharacterPatch(
                resources_add=["旧港印", "旧港印"],
                resources_remove=["验票钳"],
                relationships_upsert={"裴槐": "见证人"},
            )
        },
        info_gap_updates={
            first.gap_id: first.model_copy(update={"status": "resolved"})
        },
        hook_updates={opened.hook_id: opened.model_copy(update={"status": "paid_off"})},
    )
    ledger = apply_ledger_patch(initial, patch, volumes=blueprint.volumes)
    assert list(patch.character_updates) == ["lin"]
    assert ledger.characters["lin"].resources == ["旧港印"]
    assert ledger.characters["lin"].relationships == {
        "港务处": "欠账",
        "裴槐": "见证人",
    }
    assert initial.characters["lin"].resources == ["验票钳"]
    assert ledger.characters["pei"] == initial.characters["pei"]
    assert ledger.info_gaps["first"].last_changed_chapter == 1
    assert ledger.open_hooks[opened.hook_id].last_changed_chapter == 1

    for _ in range(3):
        ledger = apply_ledger_patch(ledger, LedgerPatch(), volumes=blueprint.volumes)
    assert ledger.current_chapter == 4
    assert "first" in ledger.info_gaps and ledger.open_hooks
    ledger = apply_ledger_patch(ledger, LedgerPatch(), volumes=blueprint.volumes)
    assert ledger.current_chapter == 5
    assert set(ledger.info_gaps) == {"next"}
    assert not ledger.open_hooks
    assert len(ledger.archived_chronicle) == 1
    (entry,) = ledger.archived_chronicle
    assert entry.volume_no == 1 and entry.chapter_range == "1"
    assert entry.resolved_truth_ids == ["first"]
    assert entry.archived_hook_ids == ["closed-hook"]
    assert len(entry.summary) <= 200
    assert compact_hot_ledger(ledger) == ledger


def test_hot_ledger_stays_bounded_over_a_hundred_chapters():
    ledger = StateLedger(
        book_id="long", current_chapter=0, world_rules_summary="", volume_arc_goal=""
    )
    for chapter in range(1, 101):
        ledger = apply_ledger_patch(
            ledger,
            LedgerPatch(
                new_info_gaps=[
                    InformationGap(
                        gap_id=f"truth-{chapter}",
                        fact_truth="账册公布",
                        stakes="欠款",
                        status="resolved",
                        introduced_chapter=chapter,
                    )
                ]
            ),
        )
        assert len(ledger.info_gaps) <= 4
    assert len(ledger.archived_chronicle) == 96
    assert list(ledger.tactics_history) == list(range(93, 101))


def test_truncated_delta_retries_and_commits_only_valid_result(initialized):
    store, blueprint, initial = initialized
    plan = plan_for(1)
    payload = LedgerPatch(
        character_updates={"lin": CharacterPatch(resources_add=["潮尺"])},
        chapter_tactics=["借潮反推"],
    )
    llm = FakeLLMClient(['{"character_updates":{"lin":', payload.model_dump_json()])
    updated = StateDeltaExtractor(store, llm).extract_and_commit(
        blueprint.book_id, plan, "水落下去。林荷从柱下捞出潮尺。"
    )
    assert [call[-1] for call in llm.calls] == ["delta_extraction"] * 2
    assert "仅返回最关键的 3 条变更，每项 ≤ 20 字" in llm.calls[1][0]
    assert store.get_ledger(blueprint.book_id, 0) == initial
    assert store.get_chapter_artifact(blueprint.book_id, 1).status == "committed"
    assert updated.recent_tactics == ["借潮反推"]
    assert updated.characters["lin"].last_seen_chapter == 1
    assert updated.characters["fang"] == initial.characters["fang"]


def test_provider_truncation_retries_but_uncertain_delivery_does_not(initialized):
    store, blueprint, _ = initialized

    class FakeWithFailure(FakeLLMClient):
        def __init__(self, retriable):
            super().__init__(["{}"])
            self.error = ProviderCompletionError(
                "incomplete_output", retriable=retriable
            )

        def complete(self, *args, **kwargs):
            if self.error is not None:
                error, self.error = self.error, None
                raise error
            return super().complete(*args, **kwargs)

    plan = plan_for(1)
    with pytest.raises(ProviderCompletionError, match="incomplete_output"):
        StateDeltaExtractor(store, FakeWithFailure(False)).extract_and_commit(
            blueprint.book_id, plan, "潮平。"
        )
    assert store.get_ledger(blueprint.book_id).current_chapter == 0
    updated = StateDeltaExtractor(store, FakeWithFailure(True)).extract_and_commit(
        blueprint.book_id, plan, "潮平。"
    )
    assert updated.current_chapter == 1


def test_prop_unique_owner_and_real_stage_prompt_injection(
    tmp_path, blueprint_factory, skeleton_factory
):
    blueprint = blueprint_factory()
    book_id = blueprint.book_id
    blueprint.key_props = [
        PropState(prop_id="copper-ruler", name="铜潮尺", holder_id="lin")
    ]
    blueprint.characters[0].initial_resources.append("铜潮尺")
    store = InMemoryStoryStore(tmp_path / "workspace")
    initial = initialize(store, tmp_path, blueprint)
    assert "铜潮尺" not in initial.characters["lin"].resources

    plan = plan_for(1)
    patch = LedgerPatch(
        prop_updates=[
            PropPatch(
                prop_id="copper-ruler",
                holder_id="pei",
                transfer_evidence="林荷把铜潮尺递给裴槐",
            )
        ],
        character_updates={"lin": CharacterPatch(resources_add=["铜潮尺"])},
    )
    llm = FakeLLMClient(
        responses_by_stage={
            "story_planning": plan.model_dump_json(),
            "chapter_skeleton": skeleton_factory(plan=plan).model_dump_json(),
            "scene_writing": ["她沿桩顶走。", "裴槐接过铜潮尺。", "闸口松了。"],
            "continuity_audit": ['{"issues":[]}'] * 2,
            "prose_polishing": "裴槐接过铜潮尺，转身按住闸口。",
            "delta_extraction": patch.model_dump_json(exclude_unset=True),
        }
    )
    pipeline = ChapterPipeline(store, llm)
    pipeline.plan(book_id, 1)
    pipeline.skeleton(book_id, 1)
    pipeline.draft(book_id, 1)
    after = pipeline.finalize(book_id, 1)
    assert after.props["copper-ruler"].holder_id == "pei"
    assert not after.props["copper-ruler"].location
    assert after.props["copper-ruler"].last_changed_chapter == 1
    assert "铜潮尺" not in after.characters["lin"].resources
    assert initial.props["copper-ruler"].holder_id == "lin"
    dropped = apply_ledger_patch(
        after,
        LedgerPatch(
            prop_updates=[
                PropPatch(
                    prop_id="copper-ruler",
                    location="井边",
                    transfer_evidence="铜尺落在井沿",
                ),
            ]
        ),
    )
    assert dropped.props["copper-ruler"].holder_id is None
    assert dropped.props["copper-ruler"].location == "井边"
    with pytest.raises(ValueError, match="唯一持有者"):
        PropState(prop_id="missing", name="失踪道具")
    with pytest.raises(ValueError, match="不可为空或重复"):
        apply_ledger_patch(after, LedgerPatch(prop_updates=[patch.prop_updates[0]] * 2))
    prompts = {
        stage
        for _, user, _, _, stage in llm.calls
        if "【关键道具唯一归属表】" in user and "copper-ruler" in user
    }
    assert {
        "story_planning",
        "chapter_skeleton",
        "scene_writing",
        "continuity_audit",
    } <= prompts


def test_absent_core_after_three_chapters_and_previous_tactic_overlap(initialized):
    store, blueprint, initial = initialized
    ledger = initial
    for chapter in range(1, 4):
        planned = plan_for(chapter)
        tag = "松动窗棂脱身" if chapter % 2 else "调动巡船"
        ledger = apply_ledger_patch(
            ledger, LedgerPatch(chapter_tactics=[tag]), chapter_cast={"lin", "pei"}
        )
        observation = PacingObserver().observe_chapter(
            chapter, planned, ledger, blueprint
        )
        ledger.pacing_history.append(observation)
        store.save_ledger_snapshot(ledger)
        if chapter < 3:
            assert not observation.absent_core_chars
    assert observation.absent_core_chars == {"fang": 3}
    assert observation.repeated_tactics == ["松动窗棂脱身"]
    assert any("禁止只靠无名跑腿传话" in note for note in observation.pacing_guidance)
    repeated = plan_for(4).model_copy(update={"tactics_used": ["松动窗棂 脱身！"]})
    assert any(
        "Jaccard" in issue
        for issue in PreFlightValidator.validate_plan(repeated, ledger).errors
    )
    revised = plan_for(4).model_copy(update={"tactics_used": ["转移潮尺"]})
    llm = FakeLLMClient([repeated.model_dump_json(), revised.model_dump_json()])
    assert ChapterPipeline(store, llm).plan(blueprint.book_id, 4) == revised
    assert "方沉（fang）已连续缺席 3 章" in llm.calls[0][1]
    assert "tactics_used" in llm.calls[1][1]


def test_finale_plan_retries_and_auditor_checks_explicit_payoffs(initialized):
    store, blueprint, initial = initialized
    book_id = blueprint.book_id
    store.save_ledger_snapshot(
        initial.model_copy(
            update={
                "current_chapter": 5,
                "archived_chronicle": [
                    ChronicleEntry(
                        volume_no=1,
                        chapter_range="1",
                        summary="旧账已查明",
                        resolved_truth_ids=["first"],
                    )
                ],
            }
        )
    )
    context = ContextAssembler(store).build_planning_context(book_id, 6)
    assert context.expected_chapter_mode == "finale"
    assert any("清算真相 secret" in item for item in context.expected_payoffs)
    assert not any("清算真相 first" in item for item in context.expected_payoffs)
    assert blueprint.arcs[1].goal in context.expected_payoffs
    assert not any("失去庇护" in item for item in context.expected_payoffs)
    assert "井盖移位" not in context.expected_payoffs
    good = plan_for(6).model_copy(
        update={
            "chapter_mode": "finale",
            "ending_hook_type": "series_finale",
            "mandatory_payoffs": list(context.expected_payoffs),
        }
    )
    new_crisis = good.model_copy(update={"ending_hook_type": "sudden_crisis"})
    volume_hook = good.model_copy(update={"ending_hook_type": "volume_closure"})
    assert not PreFlightValidator.validate_plan(new_crisis, context.ledger).passed
    assert PreFlightValidator.validate_plan(
        volume_hook.model_copy(update={"chapter_mode": "volume_climax"}), context.ledger
    ).passed
    missing = good.model_copy(update={"mandatory_payoffs": []})
    issue = AuditIssue(
        severity="critical_continuity",
        category="收官未兑现",
        scene_no=3,
        excerpt="木板上多了三行刻痕。",
        suggestion=f"兑现{blueprint.arcs[1].goal}。",
    )
    llm = FakeLLMClient(
        responses_by_stage={
            "story_planning": [
                volume_hook.model_dump_json(),
                missing.model_dump_json(),
                good.model_dump_json(),
            ],
            "continuity_audit": [
                json.dumps({"issues": [issue.model_dump()]}, ensure_ascii=False)
            ],
            "prose_polishing": ["井盖移开了。"],
        }
    )
    pipeline = ChapterPipeline(store, llm)
    assert pipeline.plan(book_id, 6) == good
    assert "全书终章必须使用 series_finale" in llm.calls[1][1]
    assert "漏列冻结蓝图" in llm.calls[2][1]
    assert ContinuityAuditor(store, llm).audit(
        book_id, good, context.ledger, issue.excerpt
    ) == [issue]
    assert "收官未兑现" in llm.calls[3][0]
    assert "收官必兑现清单" in llm.calls[3][1]
    assert blueprint.arcs[1].goal in llm.calls[3][1]
    assert "井盖移位" not in llm.calls[3][1]
    ProsePolisher(store, llm).polish(
        book_id, good, issue.excerpt, residual_warnings=[issue]
    )
    assert "禁止增加新危机" in llm.calls[4][0]
    assert issue.suggestion in llm.calls[4][1]


def test_finale_turning_points_only_appear_in_read_only_volume_reference(
    tmp_path, blueprint_factory, skeleton_factory
):
    blueprint = blueprint_factory()
    book = blueprint.book_id
    earlier_volume, volume = blueprint.volumes
    earlier_volume.chapter_end = 6
    volume.chapter_start, volume.chapter_end = 7, 8
    volume.turning_points = ["卸下旧榜", "移交扣押令", "公开北井证词"]
    earlier_arc, prior_arc = blueprint.arcs
    earlier_arc.chapter_end = 6
    prior_arc.chapter_start = prior_arc.chapter_end = 7
    prior_arc.goal = "揭开北井的证词"
    payoff = "将结算刻上潮尺"
    blueprint.arcs.append(
        prior_arc.model_copy(
            update={
                "arc_id": "engraving",
                "related_arc_ids": [prior_arc.arc_id],
                "chapter_start": 8,
                "chapter_end": 8,
                "goal": payoff,
                "mandatory_payoffs": [payoff],
            }
        )
    )
    store = InMemoryStoryStore(tmp_path / "workspace")
    initial = initialize(store, tmp_path, blueprint)
    initial.current_chapter = 7
    initial.info_gaps["first"].status = "resolved"
    initial.archived_chronicle = [
        ChronicleEntry(
            volume_no=1,
            chapter_range="2-5",
            summary="港印与铜像皆已查明",
            resolved_truth_ids=["next", "secret"],
        )
    ]
    store.save_ledger_snapshot(initial)
    context = ContextAssembler(store).build_planning_context(book, 8)
    assert context.expected_chapter_mode == "finale"
    assert context.expected_payoffs == (payoff,)
    assert not any(
        item in json.dumps(context.blueprint_slice, ensure_ascii=False)
        for item in volume.turning_points
    )
    plan = plan_for(8).model_copy(
        update={
            "chapter_mode": "finale",
            "ending_hook_type": "series_finale",
            "mandatory_payoffs": [payoff],
        }
    )
    skeleton = skeleton_factory(8, plan=plan)
    llm = FakeLLMClient(
        [plan.model_dump_json(), skeleton.model_dump_json(), '{"issues": []}']
    )
    pipeline = ChapterPipeline(store, llm)
    assert pipeline.plan(book, 8) == plan
    assert pipeline.skeleton(book, 8) == skeleton
    user = llm.calls[0][1]
    _, reference = user.split("【本卷大局参考（前序章节已演完的转折严禁在本章重演）】")
    reference = reference.split("##", 1)[0]
    assert volume.volume_goal in reference
    assert all(
        item in reference and user.count(item) == 1 for item in volume.turning_points
    )
    assert f'expected_payoffs: ["{payoff}"]' in user


def test_roll_volume_cli_retries_and_next_chapter_uses_new_freeze(
    tmp_path, blueprint_factory
):
    blueprint = blueprint_factory()
    book_id = blueprint.book_id
    next_arc = blueprint.arcs.pop().model_copy(
        update={
            "name": "井口公开作证",
            "chapter_mode": "reversal",
            "mandatory_payoffs": ["实名公开港印"],
        }
    )
    assert BlueprintValidator.validate(blueprint).passed
    store = InMemoryStoryStore(tmp_path / "workspace")
    initial = initialize(store, tmp_path, blueprint)
    store.save_ledger_snapshot(
        initial.model_copy(
            update={
                "current_chapter": 3,
                "archived_chronicle": [
                    ChronicleEntry(
                        volume_no=1, chapter_range="3", summary="铜闸扣已断且旧账公开"
                    )
                ],
            }
        )
    )
    invalid = next_arc.model_copy(update={"chapter_start": 5})
    windows = [{"truth_id": "secret", "reveal_window_start": 5, "reveal_window_end": 6}]
    llm = FakeLLMClient(
        [
            json.dumps({"arcs": [invalid.model_dump()]}),
            json.dumps(
                {"arcs": [next_arc.model_dump()], "calibrated_truth_windows": windows}
            ),
        ]
    )
    args = [
        "blueprint",
        "roll-volume",
        book_id,
        "--volume",
        "2",
        "--freeze-id",
        "roll-2",
    ]
    assert main(args, store=store, llm=llm) == 0
    assert "铜闸扣已断且旧账公开" in llm.calls[0][1]
    assert "完整章域" in llm.calls[1][1]
    assert len(llm.calls) == 2
    (freeze,) = store.get_volume_arc_freezes(book_id)
    assert freeze.arcs == [next_arc] and freeze.calibrated_truth_windows == windows
    assert store.get_latest_frozen_blueprint(book_id)[0].arcs == blueprint.arcs
    assert (
        store.workspace_dir
        / book_id
        / "blueprint/volume_freezes/vol02/roll-2/volume_arc_freeze.json"
    ).is_file()
    assert main(args, store=store, llm=llm) == 0
    assert len(llm.calls) == 2
    context = ContextAssembler(store).build_planning_context(book_id, 4)
    assert context.expected_chapter_mode == "reversal"
    assert context.expected_payoffs == ("实名公开港印",)
    assert context.blueprint_slice["arcs"][0]["name"] == "井口公开作证"
    assert context.blueprint_slice["early_leak_forbidden"][0]["truth_id"] == "secret"
    assert (
        context.blueprint_slice["early_leak_forbidden"][0]["reveal_window_start"] == 5
    )


def test_reasoner_reads_only_message_content(monkeypatch):
    monkeypatch.setenv("NOVEL_FORGE_ENVIRONMENT", "development")
    monkeypatch.delenv("NOVEL_FORGE_NO_MODEL_DISPATCH", raising=False)
    monkeypatch.setenv("NOVEL_FORGE_V2_EXTRACTOR_MODEL", "deepseek-reasoner")
    store = InMemoryStoryStore()
    llm = ExistingProviderLLMAdapter(
        SimpleNamespace(provider="deepseek"), store=store, book_id="long", chapter_no=1
    )
    sent = []

    def send(payload):
        sent.append(payload)
        return {
            "id": "mock",
            "model": "deepseek-reasoner",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "reasoning_content": 'thoughts {"invalid": true}',
                        "content": "{}",
                    },
                }
            ],
        }

    monkeypatch.setattr(llm, "_send_local", send)
    output = llm.complete(
        "system", "user", temperature=0.2, json_mode=True, stage="delta_extraction"
    )
    assert parse_json_strict(output.text, LedgerPatch) == LedgerPatch()
    assert sent[0]["model"] == "deepseek-reasoner" and "temperature" not in sent[0]
    [(stage, evidence)] = store.get_llm_calls("long", 1)
    assert stage == "delta_extraction"
    assert evidence["temperature_status"] == "omitted_for_reasoning_model"


def test_provider_rejection_retries_only_unsupported_temperature(monkeypatch):
    monkeypatch.setenv("NOVEL_FORGE_ENVIRONMENT", "development")
    monkeypatch.delenv("NOVEL_FORGE_NO_MODEL_DISPATCH", raising=False)
    monkeypatch.setenv("NOVEL_FORGE_V2_PLANNER_MODEL", "new-model")
    store = InMemoryStoryStore()
    llm = ExistingProviderLLMAdapter(
        SimpleNamespace(provider="openai"), store=store, book_id="long", chapter_no=1
    )
    sent = []

    class UnsupportedTemperature(Exception):
        status_code = 400
        body = {"param": "temperature", "code": "unsupported_value"}

    def send(payload):
        sent.append(payload.copy())
        if "temperature" in payload:
            raise UnsupportedTemperature
        return {"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]}

    monkeypatch.setattr(llm, "_send_local", send)
    assert (
        llm.complete("system", "user", temperature=0.2, stage="story_planning").text
        == "{}"
    )
    assert "temperature" in sent[0] and "temperature" not in sent[1]
    spans = {row.span_id: row.evidence for row in store._traces.values()}
    assert spans["temperature_rejected"]["outcome"] == "unsupported_temperature"
    assert spans["call"]["temperature_status"] == "omitted_for_reasoning_model"


def test_legacy_blueprint_and_snapshot_can_continue(tmp_path, blueprint_factory):
    blueprint = blueprint_factory()
    directory = tmp_path / "legacy"
    directory.mkdir()
    book = blueprint.model_dump(mode="json")
    del book["key_props"]
    for arc in book["arcs"]:
        del arc["chapter_mode"]
        del arc["mandatory_payoffs"]
    source = json.dumps(book, ensure_ascii=False, sort_keys=True)
    path = directory / "frozen_blueprint.json"
    path.write_text(source, encoding="utf-8")
    manifest = FrozenBlueprintManifest(
        book_id=blueprint.book_id,
        freeze_id=directory.name,
        frozen_at="2026-12-06T00:00:00Z",
        blueprint_sha256="sha256:" + hashlib.sha256(source.encode()).hexdigest(),
        blueprint_path=str(path),
    )
    (directory / "freeze_manifest.json").write_text(
        manifest.model_dump_json(), encoding="utf-8"
    )
    found, _ = verify_blueprint_freeze(directory)
    assert found == blueprint
    store = InMemoryStoryStore(tmp_path / "workspace")
    style = tmp_path / "real-style.md"
    style.write_text("潮水起得慢。", encoding="utf-8")
    saved = ChapterPipeline(store).init_book_from_blueprint(
        blueprint.book_id, directory, style
    )
    original = saved.model_dump(mode="json")
    for field in ("props", "archived_chronicle", "recent_tactics", "tactics_history"):
        del original[field]
    legacy = StateLedger.model_validate_json(json.dumps(original))
    assert legacy == saved
    plan = plan_for(1)
    llm = FakeLLMClient(["{}"])
    assert (
        StateDeltaExtractor(store, llm)
        .extract_and_commit(
            blueprint.book_id, plan, "潮平，船工把灯收了。", expected_ledger=legacy
        )
        .current_chapter
        == 1
    )
