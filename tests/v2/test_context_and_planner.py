import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from novel_forge.v2._providers.contracts import (
    ProviderControlLevel,
    ProviderInvocationRequest,
    ProviderInvocationResult,
)
from novel_forge.v2.context_assembler import ContextAssembler, extract_tail_prose
from novel_forge.v2.llm_port import (
    ExistingProviderLLMAdapter,
    FakeLLMClient,
    LLMResponse,
    ProviderOutputTruncated,
    llm_trace_context,
    parse_json_strict,
)
from novel_forge.v2.models import (
    ChapterArtifact,
    ChapterPlan,
    CharacterState,
    InformationGap,
    OpenHook,
    SceneCard,
    StateDelta,
    StateLedger,
)
from novel_forge.v2.pipeline import ChapterPipeline
from novel_forge.v2.planner import ConflictPlanner, PlanningGateError
from novel_forge.v2.storage import InMemoryStoryStore
from novel_forge.v2.validator import PreFlightValidator

CONFIG = Path(__file__).resolve().parents[2] / "config" / "v2_lean"
BOOK = "渡口"


def make_character(char_id, last_seen_chapter):
    return CharacterState(
        char_id=char_id,
        name=char_id,
        status="alive",
        location="码头",
        current_goal="找回账簿",
        last_seen_chapter=last_seen_chapter,
    )


def make_gap(gap_id, *, holders=(), misled=None, status="active"):
    return InformationGap(
        gap_id=gap_id,
        fact_truth=f"{gap_id}的真相",
        holders=list(holders),
        misled_targets=misled or {},
        stakes="丢掉渡船",
        status=status,
        introduced_chapter=1,
    )


def make_hook(hook_id, urgency, status="open"):
    return OpenHook(
        hook_id=hook_id,
        description=hook_id,
        urgency=urgency,
        status=status,
        introduced_chapter=1,
    )


def make_delta(target_id):
    return StateDelta(
        dimension="resource",
        target_id=target_id,
        before="握在手里",
        after="交给守门人",
        irreversible_reason="守门人已在众人面前封存。",
    )


def make_plan(chapter_no=2, *, planned_deltas=2):
    return ChapterPlan(
        chapter_no=chapter_no,
        title_candidate="闸门下的账簿",
        inherited_consequence="前章打开的闸门淹了码头并冲走守夜人的钥匙。",
        core_conflict="用账簿交换开闸的许可",
        conflict_tags=["交换许可", "公开问责"],
        scenes=[
            SceneCard(
                scene_no=number,
                location="码头",
                cast_ids=["船主", "守门人"],
                goal=f"赶在涨水前核对第 {number} 处值守点",
                obstacle="石阶被倒下的木桩封住",
                turn="船主把账簿托出水面",
                concrete_details=["裂开的账簿铜角"],
                exit_state="守门人留下船主，放走船工",
            )
            for number in (1, 2, 3)
        ],
        planned_deltas=[
            make_delta(f"筹码-{number}") for number in range(planned_deltas)
        ],
        ending_hook_type="物件变化",
        ending_hook_final_beat="闸门下浮出一串仍系着红绳的钥匙。",
    )


def save_ledger(store, chapter_no, **values):
    ledger = StateLedger(
        book_id=BOOK,
        current_chapter=chapter_no,
        world_rules_summary="闸门只在白天打开。",
        volume_arc_goal="查清沉船账目",
        recent_conflict_tags=["追逃"],
        **values,
    )
    store.save_ledger_snapshot(ledger)
    return ledger


def stored_spans(store, span):
    return [record for (_, span_id), record in store._traces.items() if span_id == span]


@pytest.fixture
def store(tmp_path):
    return InMemoryStoryStore(tmp_path / "workspace")


def make_planner(store, fake):
    return ConflictPlanner(
        store, fake, ContextAssembler(store), PreFlightValidator(), CONFIG / "prompts"
    )


@pytest.mark.parametrize(
    ("prose", "limit", "expected"),
    [
        (" 完整一段\n", 20, " 完整一段\n"),
        ("开头多余字\n 完整末段", 8, " 完整末段"),
        ("长长开头\n整段", 2, "整段"),
        ("没有换行的尾部", 3, "的尾部"),
        ("不丢掉末行\n", 4, "掉末行\n"),
        ("保留原文", 0, ""),
    ],
)
def test_extract_tail_prose_preserves_an_original_complete_paragraph_when_possible(
    prose, limit, expected
):
    assert extract_tail_prose(prose, limit) == expected


def test_planning_prompt_contains_exact_previous_raw_tail_and_recent_deltas(store):
    characters = {
        f"角色-{number}": make_character(f"角色-{number}", number)
        for number in range(14)
    }
    hooks = {
        "far": make_hook("far", "long_term"),
        "closed": make_hook("closed", "immediate", "paid_off"),
        "near": make_hook("near", "immediate"),
        "arc": make_hook("arc", "arc"),
    }
    gaps = {
        "kept": make_gap("kept", holders=["角色-13"]),
        "partial": make_gap("partial", holders=["角色-12"], status="partially_exposed"),
        "lost": make_gap("lost", holders=["角色-13"], status="resolved"),
    }
    save_ledger(store, 4, characters=characters, open_hooks=hooks, info_gaps=gaps)
    save_ledger(store, 9, characters={"future": make_character("future", 9)})
    for number in (1, 2, 3):
        store.save_chapter_artifact(
            BOOK,
            number,
            status="committed",
            committed_deltas=[make_delta(f"已提交-{number}")],
        )
    tail = "　闸门内侧传来三声敲击。\n船主把木桩踢进了水里。"
    store.save_chapter_artifact(
        BOOK,
        4,
        status="drafted",
        raw_prose="残余段落" * 500 + "\n" + tail,
        committed_deltas=[make_delta("已提交-4")],
    )
    assert not store.is_plan_human_approved(BOOK, 4)
    context = ContextAssembler(store).build_planning_context(BOOK, 5)
    assert context.previous_chapter_tail == tail
    assert [c.last_seen_chapter for c in context.active_characters] == list(
        range(13, 1, -1)
    )
    assert [hook.hook_id for hook in context.open_hooks] == ["near", "arc", "far"]
    assert {gap.gap_id for gap in context.active_info_gaps} == {"kept", "partial"}
    assert [delta.target_id for delta in context.recent_deltas] == [
        "已提交-2",
        "已提交-3",
        "已提交-4",
    ]

    plan = make_plan(5)
    fake = FakeLLMClient([plan.model_dump_json()])
    assert make_planner(store, fake).plan_chapter(BOOK, 5) == plan
    system, user, temperature, json_mode, stage = fake.calls[0]
    assert "<previous_chapter_tail>\n" + tail + "\n</previous_chapter_tail>" in user
    assert "残余段落" not in user and "已提交-1" not in user and "future" not in user
    assert all(
        text in user for text in ("查清沉船账目", "已提交-2", "已提交-4", '"$defs"')
    )
    assert (temperature, json_mode, stage) == (0.45, True, "story_planning")
    assert len(system) <= 1200
    assert (
        json.loads(user.split("## 目标 JSON Schema\n\n", 1)[1])
        == ChapterPlan.model_json_schema()
    )
    assert store.get_latest_plan(BOOK, 5) == plan
    assert not store.is_plan_human_approved(BOOK, 5)


def test_scene_context_limits_cast_and_intersecting_gaps(store, tmp_path):
    characters = {name: make_character(name, 1) for name in ("船主", "守门人", "船工")}
    gaps = {
        "持有": make_gap("持有", holders=["船主"]),
        "被误导": make_gap("被误导", holders=["船工"], misled={"守门人": "账簿烧了"}),
        "无关": make_gap("无关", holders=["船工"]),
        "已解决": make_gap("已解决", holders=["船主"], status="resolved"),
    }
    save_ledger(store, 1, characters=characters, info_gaps=gaps)
    style = tmp_path / "style_anchor.md"
    style.write_text("样章\n\n“先开闸。”\n", encoding="utf-8")
    context = ContextAssembler(store, style).build_scene_context(
        BOOK,
        2,
        make_plan(),
        2,
        "上一场原文",
        "下一场原文开头",
    )
    assert [character.char_id for character in context.active_characters] == [
        "船主",
        "守门人",
    ]
    assert {gap.gap_id for gap in context.active_info_gaps} == {"持有", "被误导"}
    assert context.style_anchor == style.read_text(encoding="utf-8")
    assert context.prev_scene_prose == "上一场原文"
    assert context.next_scene_head == "下一场原文开头"
    default = ContextAssembler(store).build_scene_context(
        BOOK, 2, make_plan(), 1, "", ""
    )
    assert default.style_anchor == (CONFIG / "style_anchor.md").read_text(
        encoding="utf-8"
    )


def test_preflight_retries_with_precise_error_and_fenced_output_is_traced(store):
    save_ledger(store, 1)
    plan = make_plan()
    fenced = (
        "规划如下：\n\x60\x60\x60json\n"
        + plan.model_dump_json()
        + "\n\x60\x60\x60\n规划完毕。"
    )
    fake = FakeLLMClient(
        responses_by_stage={
            "story_planning": [
                make_plan(planned_deltas=1).model_dump_json(),
                LLMResponse(fenced, "fixture-model", 210, 88, 12.5),
            ],
        }
    )
    saved = make_planner(store, fake).plan_chapter(BOOK, 2)
    assert saved == plan == parse_json_strict(fenced, ChapterPlan)
    assert len(fake.calls) == 2
    assert "planned_deltas：至少需要 2 条" in fake.calls[1][1]
    assert store.get_plan(BOOK, 2, version=1) == saved
    assert store.get_plan(BOOK, 2, version=2) is None
    path = store.workspace_dir / BOOK / "ch02_plan.json"
    assert ChapterPlan.model_validate_json(path.read_bytes()) == saved

    calls = stored_spans(store, "call")
    gates = stored_spans(store, "gate")
    assert len({trace.trace_id for trace in calls}) == 2
    assert [trace.stage for trace in calls] == ["story_planning", "story_planning"]
    assert [trace.trace_id for trace in gates] == [trace.trace_id for trace in calls]
    assert [trace.evidence["status"] for trace in gates] == ["rejected", "passed"]
    assert calls[1].model == "fixture-model"
    assert calls[1].evidence["prompt_tokens"] == 210
    assert calls[1].evidence["completion_tokens"] == 88
    assert calls[1].evidence["latency_ms"] == 12.5
    assert gates[1].evidence["plan_version"] == 1


def test_finale_retry_preserves_both_hook_and_confirmed_replay_failures(
    store, plan_replay_report
):
    previous = save_ledger(store, 0)
    source_quote = "他把欠粮的数写上石栏，没写管事的姓名"
    prose = f"{source_quote}。人群涌向门房。\n\n" + "潮声远了。" * 400
    artifact = ChapterArtifact(status="committed", polished_prose=prose)
    prefix = previous.model_copy(update={"current_chapter": 1})
    store.commit_chapter(previous, prefix, artifact)
    corrected = make_plan().model_copy(
        update={
            "chapter_mode": "finale",
            "ending_hook_type": "series_finale",
            "mandatory_payoffs": ["交公账簿", "守门人当众受审"],
        }
    )
    corrected.scenes[0].goal = "追上已经涌向门房的人群，拦下冒名的管事"
    wrong_hook = corrected.model_copy(update={"ending_hook_type": "volume_closure"})
    replay = corrected.model_copy(deep=True)
    planned_excerpt = "在廊下公示粮仓缺额，继续隐去经手人"
    replay.scenes[0].goal = planned_excerpt
    evidence = {
        "previous_status": "completed",
        "planned_use": "attempt",
        "previous_excerpt": source_quote,
        "planned_excerpt": planned_excerpt,
    }
    llm = FakeLLMClient(
        responses_by_stage={
            "story_planning": [
                wrong_hook.model_dump_json(),
                replay.model_dump_json(),
                corrected.model_dump_json(),
            ],
            "plan_replay_check": [
                '{"replays":[',
                plan_replay_report(opening_goal=evidence),
                plan_replay_report(
                    opening_goal={**evidence, "previous_excerpt": "没有出现过的动作"}
                ),
            ],
        }
    )
    assert make_planner(store, llm).plan_chapter(BOOK, 2) == corrected
    planning = [call[1] for call in llm.calls if call[-1] == "story_planning"]
    replay_checks = [call for call in llm.calls if call[-1] == "plan_replay_check"]
    assert len(planning) == len(replay_checks) == 3
    assert source_quote not in planning[0]
    assert source_quote in replay_checks[0][1]
    assert "上次输出截断" in replay_checks[1][0]
    assert len(replay_checks[1][0]) < len(replay_checks[0][0])
    assert replay_checks[1][1] == replay_checks[0][1]
    hook_error = "ending_hook_type：全书终章必须使用 series_finale。"
    replay_error = "scenes[0]：重演第 1 章已完成的动作"
    assert hook_error not in planning[0]
    assert hook_error in planning[1] and replay_error not in planning[1]
    assert planning[2].startswith(planning[0])
    assert planning[2].count(hook_error) == 1
    assert replay_error in planning[2] and planned_excerpt in planning[2]
    assert store.get_plan(BOOK, 2, version=1) == corrected
    assert store.get_plan(BOOK, 2, version=2) is None
    assert store.get_chapter_artifact(BOOK, 1) == artifact
    assert store.get_ledger(BOOK) == prefix


def test_manual_plan_replay_keeps_previously_saved_plan(store, plan_replay_report):
    previous = save_ledger(store, 0)
    previous_excerpt = "她已经拉响了封港的钟"
    store.commit_chapter(
        previous,
        previous.model_copy(update={"current_chapter": 1}),
        ChapterArtifact(status="committed", polished_prose=previous_excerpt + "。"),
    )
    saved = make_plan()
    store.save_plan(BOOK, saved)
    edited = saved.model_copy(deep=True)
    edited.scenes[0].turn = "再次鸣钟宣布封港"
    path = store.workspace_dir / BOOK / "ch02_plan.json"
    path.write_text(edited.model_dump_json(), encoding="utf-8")
    replay = {
        "scene_no": 1,
        "field": "turn",
        "previous_excerpt": previous_excerpt,
        "planned_excerpt": edited.scenes[0].turn,
    }
    llm = FakeLLMClient(
        responses_by_stage={"plan_replay_check": plan_replay_report(replay)}
    )
    with pytest.raises(ValueError, match="重演"):
        ChapterPipeline(store, llm).draft(BOOK, 2, reread=True)
    assert store.get_plan(BOOK, 2, version=1) == saved
    assert store.get_plan(BOOK, 2, version=2) is None
    assert [call[-1] for call in llm.calls] == ["plan_replay_check"]


@pytest.fixture
def chen_chao_opening(store):
    path = Path(__file__).parent / "fixtures" / "chen_chao_opening_replay.json"
    sample = json.loads(path.read_bytes())
    before = save_ledger(store, 6)
    after = before.model_copy(update={"current_chapter": sample["previous_chapter"]})
    prose = sample["completed_disclosure"] + "\n\n" + sample["previous_ending"]
    store.commit_chapter(
        before,
        after,
        ChapterArtifact(status="committed", polished_prose=prose),
    )
    return sample


def test_live_opening_replay_is_replanned_when_second_attempt_was_interrupted(
    store, chen_chao_opening, plan_replay_report
):
    sample = chen_chao_opening
    candidate = make_plan(sample["chapter"])
    candidate.scenes[0] = candidate.scenes[0].model_copy(
        update=sample["replayed_opening_plan"]
    )
    corrected = candidate.model_copy(deep=True)
    corrected.scenes[0] = corrected.scenes[0].model_copy(
        update=sample["continuation_opening_plan"]
    )
    evidence = {
        "previous_status": "completed",
        "planned_use": "attempt",
        "previous_excerpt": sample["completed_disclosure_quote"],
        "planned_excerpt": candidate.scenes[0].goal,
    }
    llm = FakeLLMClient(
        responses_by_stage={
            "story_planning": [
                candidate.model_dump_json(),
                corrected.model_dump_json(),
            ],
            "plan_replay_check": [
                '{"replays":[]}',
                plan_replay_report(opening_goal=evidence),
                plan_replay_report(),
            ],
        }
    )
    assert "没有往下写任何字" in sample["replayed_opening_prose"]
    assert make_planner(store, llm).plan_chapter(BOOK, sample["chapter"]) == corrected
    audit = llm.calls[1]
    assert sample["completed_disclosure_quote"] in audit[1]
    assert candidate.scenes[0].goal in audit[1]
    assert candidate.scenes[0].exit_state in audit[1]
    assert "这次受阻或结果不同" in audit[0]
    assert "漏查首场目标" in llm.calls[2][0]
    assert any(
        span.evidence.get("reason") == "opening_goal_unchecked"
        for span in stored_spans(store, "gate")
    )
    assert "重演第 7 章已完成的动作" in llm.calls[3][1]
    assert candidate.scenes[0].goal in llm.calls[3][1]
    assert store.get_plan(BOOK, sample["chapter"], version=1) == corrected


@pytest.mark.parametrize("planned_use", ["reference", "consequence", "attempt"])
def test_live_opening_allows_reference_consequences_or_an_unfinished_step(
    store, chen_chao_opening, plan_replay_report, planned_use
):
    sample = chen_chao_opening
    continued = make_plan(sample["chapter"])
    opening = sample["continuation_opening_plan"].copy()
    previous_status = "completed"
    earlier_quote = sample["completed_disclosure_quote"]
    if planned_use == "reference":
        opening["goal"] = f"以对白回指上章：{sample['continuation_dialogue']}"
    elif planned_use == "attempt":
        opening["goal"] = "把真实缺口和完整账目刻上潮尺"
        previous_status = "unfinished"
        earlier_quote = "我让它自己上潮尺。"
    continued.scenes[0] = continued.scenes[0].model_copy(update=opening)
    evidence = {
        "previous_status": previous_status,
        "planned_use": planned_use,
        "previous_excerpt": earlier_quote,
        "planned_excerpt": opening["goal"],
    }
    llm = FakeLLMClient(
        responses_by_stage={
            "story_planning": continued.model_dump_json(),
            "plan_replay_check": plan_replay_report(opening_goal=evidence),
        }
    )
    assert make_planner(store, llm).plan_chapter(BOOK, sample["chapter"]) == continued
    assert [call[-1] for call in llm.calls] == ["story_planning", "plan_replay_check"]


def test_invalid_json_wrong_types_and_wrong_chapter_exhaust_the_gate_without_saving(
    store,
):
    save_ledger(store, 1)
    bad_type = (
        make_plan().model_dump_json().replace('"chapter_no":2', '"chapter_no":"2"', 1)
    )
    fake = FakeLLMClient(['{"chapter_no":}', bad_type, make_plan(3).model_dump_json()])
    with pytest.raises(PlanningGateError) as caught:
        make_planner(store, fake).plan_chapter(BOOK, 2, max_retries=2)
    error = caught.value
    assert (error.book_id, error.chapter_no, error.attempts) == (BOOK, 2, 3)
    assert [failure.phase for failure in error.failures] == [
        "json",
        "json",
        "preflight",
    ]
    assert "JSON" in fake.calls[1][1] and "chapter_no" in fake.calls[2][1]
    assert "chapter_no：目标为 2" in error.failures[-1].issues[-1]
    assert store.get_latest_plan(BOOK, 2) is None
    assert store.get_latest_plan(BOOK, 3) is None


def test_port_exception_does_not_consume_another_attempt(store):
    save_ledger(store, 1)
    fake = FakeLLMClient()
    with pytest.raises(RuntimeError, match="No fake response"):
        make_planner(store, fake).plan_chapter(BOOK, 2)
    assert len(fake.calls) == 1
    assert stored_spans(store, "call")[0].evidence["outcome"] == "error"
    assert store.get_latest_plan(BOOK, 2) is None


def test_strict_parser_accepts_prose_framing_and_rejects_duplicate_keys_and_coercion():
    plan = make_plan()
    text = plan.model_dump_json()
    assert parse_json_strict(f"下面为规划：\n{text}\n生成结束。", ChapterPlan) == plan
    with pytest.raises(ValueError, match="chapter_no|duplicate"):
        parse_json_strict('{"chapter_no":3,' + text[1:], ChapterPlan)
    with pytest.raises(ValidationError):
        parse_json_strict(
            text.replace('"chapter_no":2', '"chapter_no":"2"', 1), ChapterPlan
        )


def test_provider_adapter_can_record_each_standalone_call_for_a_bound_chapter(store):
    fake = FakeLLMClient(
        [
            LLMResponse("第一次响应", "fixture-model", 20, 7, 2),
            LLMResponse("第二次响应", "fixture-model", 22, 9, 2),
        ]
    )

    class FixtureProvider:
        provider = "fake_provider"
        capability_profile = SimpleNamespace(
            control_level=ProviderControlLevel.FIXTURE_CONTROLLED
        )

        def invoke(self, request):
            result = fake.complete(**request.request_payload)
            return ProviderInvocationResult(
                outcome="success",
                handle=None,
                evidence={
                    "raw_output_text": result.text,
                    "model_id": result.model,
                    "usage": {
                        "input_tokens": result.prompt_tokens,
                        "output_tokens": result.completion_tokens,
                    },
                    "cost": {"amount": "0", "currency": "USD", "source": "fake"},
                },
                request_sent=False,
            )

    def bind(system, user, *, temperature, json_mode, stage):
        ordinal = str(len(fake.calls) + 1)
        return ProviderInvocationRequest(
            provider=FixtureProvider.provider,
            model="fixture-model",
            capability="chapter.plan",
            stage=stage,
            stable_idempotency_key=f"key-{ordinal}",
            request_payload=dict(
                system=system,
                user=user,
                temperature=temperature,
                json_mode=json_mode,
                stage=stage,
            ),
            request_hash=f"request-{ordinal}",
            timeout_seconds=1,
            trace_id=f"provider-trace-{ordinal}",
            correlation_id=f"correlation-{ordinal}",
            operation_id=f"operation-{ordinal}",
            external_effect_id=f"effect-{ordinal}",
        )

    client = ExistingProviderLLMAdapter(
        FixtureProvider(), bind, store=store, book_id=BOOK, chapter_no=2
    )
    assert (
        client.complete(
            "责编", "一", temperature=0.45, json_mode=True, stage="story_planning"
        ).text
        == "第一次响应"
    )
    assert (
        client.complete(
            "责编", "二", temperature=0.45, json_mode=True, stage="story_planning"
        ).text
        == "第二次响应"
    )
    assert fake.calls == [
        ("责编", "一", 0.45, True, "story_planning"),
        ("责编", "二", 0.45, True, "story_planning"),
    ]
    records = stored_spans(store, "call")
    assert len(records) == 2
    assert len({record.trace_id for record in records}) == 2
    assert {
        (record.book_id, record.chapter_no, record.stage) for record in records
    } == {(BOOK, 2, "story_planning")}
    assert [record.evidence["provider_trace_id"] for record in records] == [
        "provider-trace-1",
        "provider-trace-2",
    ]
    assert [record.evidence["prompt_tokens"] for record in records] == [20, 22]
    assert [record.evidence["completion_tokens"] for record in records] == [7, 9]
    assert all(
        record.model == "fixture-model" and record.evidence["latency_ms"] >= 0
        for record in records
    )
    assert all(record.evidence["cost"]["amount"] == "0" for record in records)

    with llm_trace_context(store, BOOK, 3):
        with pytest.raises(ValueError, match="different book or chapter"):
            client.complete(
                "责编", "三", temperature=0.45, json_mode=True, stage="story_planning"
            )
    assert len(fake.calls) == len(stored_spans(store, "call")) == 2


@pytest.mark.parametrize(
    ("stage", "env_key"),
    [
        ("story_planning", "NOVEL_FORGE_V2_PLANNER_MODEL"),
        ("scene_writing", "NOVEL_FORGE_V2_WRITER_MODEL"),
        ("scene_patching", "NOVEL_FORGE_V2_WRITER_MODEL"),
        ("prose_polishing", "NOVEL_FORGE_V2_POLISHER_MODEL"),
        ("continuity_audit", "NOVEL_FORGE_V2_AUDITOR_MODEL"),
        ("plan_replay_check", "NOVEL_FORGE_V2_AUDITOR_MODEL"),
        ("delta_extraction", "NOVEL_FORGE_V2_EXTRACTOR_MODEL"),
    ],
)
def test_local_sdk_forwards_both_wire_options_and_stage_model(
    monkeypatch, store, stage, env_key
):
    monkeypatch.setenv("NOVEL_FORGE_ENVIRONMENT", "development")
    monkeypatch.delenv("NOVEL_FORGE_NO_MODEL_DISPATCH", raising=False)
    monkeypatch.setenv("NOVEL_FORGE_V2_DEFAULT_MODEL", "shared-fixture")
    monkeypatch.setenv(env_key, "stage-fixture")
    sent = []
    adapter = _local_sdk_fixture(store, sent)
    result = adapter.complete(
        "JSON", "user", temperature=0.45, json_mode=True, stage=stage
    )
    assert result.model == "stage-fixture"
    (request,) = sent
    assert request["model"] == "stage-fixture"
    assert request["temperature"] == 0.45
    assert request["response_format"] == {"type": "json_object"}
    assert request["timeout"] == "repository-timeout"
    assert "max_completion_tokens" not in request
    assert stored_spans(store, "call")[0].evidence["temperature_applied"] is True


def _local_sdk_fixture(store, sent):
    def create(**request):
        assert stored_spans(store, "intent")
        sent.append(request)
        return SimpleNamespace(
            model_dump=lambda: {
                "model": request["model"],
                "id": "fixture-response",
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
            }
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    provider = SimpleNamespace(
        provider="openai",
        transport=SimpleNamespace(
            client=client,
            _generation_timeout=lambda: "repository-timeout",
        ),
    )
    return ExistingProviderLLMAdapter(provider, store=store, book_id=BOOK, chapter_no=1)


def test_reasoning_model_omits_temperature_and_records_reason(
    monkeypatch, store, caplog
):
    monkeypatch.setenv("NOVEL_FORGE_ENVIRONMENT", "development")
    monkeypatch.delenv("NOVEL_FORGE_NO_MODEL_DISPATCH", raising=False)
    monkeypatch.delenv("NOVEL_FORGE_V2_PLANNER_MODEL", raising=False)
    monkeypatch.setenv("NOVEL_FORGE_V2_DEFAULT_MODEL", "gpt-5-fixture")
    monkeypatch.setenv("NOVEL_FORGE_PLANNING_MODEL", "legacy-model")
    sent = []
    adapter = _local_sdk_fixture(store, sent)
    adapter.complete("system", "user", temperature=0.45, stage="story_planning")
    assert sent[0]["model"] == "gpt-5-fixture"
    assert "temperature" not in sent[0] and "response_format" not in sent[0]
    assert "omits temperature" in caplog.text
    assert (
        stored_spans(store, "call")[0].evidence["temperature_status"]
        == "omitted_for_reasoning_model"
    )
    monkeypatch.delenv("NOVEL_FORGE_V2_DEFAULT_MODEL")
    adapter.complete("system", "user", temperature=0.3, stage="story_planning")
    assert sent[1]["model"] == "legacy-model" and sent[1]["temperature"] == 0.3


def test_deepseek_trace_keeps_requested_and_served_model_and_budget(
    monkeypatch, store, caplog
):
    monkeypatch.setenv("NOVEL_FORGE_ENVIRONMENT", "development")
    monkeypatch.delenv("NOVEL_FORGE_NO_MODEL_DISPATCH", raising=False)
    monkeypatch.setenv("NOVEL_FORGE_V2_PLANNER_MODEL", "deepseek-reasoner")
    monkeypatch.setenv("NOVEL_FORGE_V2_MAX_TOKENS", "12000")
    monkeypatch.delenv("NOVEL_FORGE_V2_PLANNER_MAX_TOKENS", raising=False)
    sent = []
    receipts = iter(["stop", "length"])

    def transport(request, *, timeout):
        assert request.full_url == "https://api.deepseek.com/chat/completions"
        sent.append(json.loads(request.data))
        reason = next(receipts)
        return BytesIO(
            json.dumps(
                {
                    "id": "fixture-receipt",
                    "model": "deepseek-flash",
                    "usage": {
                        "completion_tokens": 12000 if reason == "length" else 5,
                        "completion_tokens_details": {"reasoning_tokens": 3},
                    },
                    "choices": [
                        {
                            "finish_reason": reason,
                            "message": {"content": "{" if reason == "length" else "{}"},
                        }
                    ],
                }
            ).encode()
        )

    provider = SimpleNamespace(
        provider="deepseek", _transport=transport, _api_key="fixture"
    )
    adapter = ExistingProviderLLMAdapter(
        provider, store=store, book_id=BOOK, chapter_no=1
    )

    result = adapter.complete(
        "JSON", "prompt", temperature=0.4, json_mode=True, stage="story_planning"
    )
    assert result.model == "deepseek-flash" and result.text == "{}"
    with pytest.raises(ProviderOutputTruncated, match="finish_reason=length"):
        adapter.complete(
            "JSON", "prompt", temperature=0.4, json_mode=True, stage="story_planning"
        )

    assert all(request["model"] == "deepseek-reasoner" for request in sent)
    assert all(request["max_tokens"] == 12000 for request in sent)
    assert all("max_completion_tokens" not in request for request in sent)
    successful, truncated = stored_spans(store, "call")
    for trace in (successful, truncated):
        assert trace.evidence["requested_model"] == "deepseek-reasoner"
        assert trace.evidence["returned_model"] == "deepseek-flash"
        assert trace.evidence["model_mismatch"] is True
        assert trace.evidence["max_output_tokens"] == 12000
        assert trace.evidence["reasoning_tokens"] == 3
    assert (
        "requested_model=deepseek-reasoner returned_model=deepseek-flash" in caplog.text
    )
    assert successful.evidence["finish_reason"] == "stop"
    assert truncated.evidence["finish_reason"] == "length"
    assert truncated.evidence["truncated"] is True
    assert truncated.evidence["outcome"] == "incomplete_output"
    assert truncated.evidence["completion_tokens"] == 12000


def test_openai_token_overrides_take_precedence_and_use_wire_key(monkeypatch, store):
    monkeypatch.setenv("NOVEL_FORGE_ENVIRONMENT", "development")
    monkeypatch.delenv("NOVEL_FORGE_NO_MODEL_DISPATCH", raising=False)
    monkeypatch.setenv("NOVEL_FORGE_V2_DEFAULT_MODEL", "fixture-model")
    monkeypatch.setenv("NOVEL_FORGE_V2_MAX_TOKENS", "10000")
    monkeypatch.setenv("NOVEL_FORGE_V2_PLANNER_MAX_TOKENS", "12000")
    monkeypatch.setenv("NOVEL_FORGE_V2_AUDITOR_MAX_TOKENS", "14000")
    sent = []
    adapter = _local_sdk_fixture(store, sent)
    for stage in ("skeleton_revision", "continuity_audit", "delta_extraction"):
        adapter.complete("JSON", "prompt", temperature=0.4, json_mode=True, stage=stage)
    assert [request["max_completion_tokens"] for request in sent] == [
        12000,
        14000,
        10000,
    ]
    assert all("max_tokens" not in request for request in sent)

    monkeypatch.setenv("NOVEL_FORGE_V2_MAX_TOKENS", "0")
    with pytest.raises(ValueError, match="NOVEL_FORGE_V2_MAX_TOKENS"):
        adapter.complete("JSON", "prompt", temperature=0.4, stage="delta_extraction")
    assert len(sent) == 3


def test_planner_reuses_existing_retry_for_explicit_truncation(store):
    plan = make_plan()
    save_ledger(store, plan.chapter_no - 1)

    class TruncatedOnce(FakeLLMClient):
        def complete(self, system, user, *, temperature, json_mode=False, stage=""):
            if not self.calls:
                self.calls.append((system, user, temperature, json_mode, stage))
                raise ProviderOutputTruncated()
            return super().complete(
                system, user, temperature=temperature, json_mode=json_mode, stage=stage
            )

    llm = TruncatedOnce([plan.model_dump_json()])
    assert (
        make_planner(store, llm).plan_chapter(BOOK, plan.chapter_no, max_retries=1)
        == plan
    )
    assert len(llm.calls) == 2
    assert "触及输出上限（finish_reason=length）" in llm.calls[-1][1]
