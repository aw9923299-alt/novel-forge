import json
from pathlib import Path

import pytest

from novel_forge.v2 import InMemoryStoryStore, SceneRelayWriter
from novel_forge.v2.context_assembler import ContextAssembler
from novel_forge.v2.delta_extractor import StateDeltaExtractor, apply_ledger_patch
from novel_forge.v2.dual_editor import ContinuityAuditor, ProsePolisher
from novel_forge.v2.llm_port import FakeLLMClient, ProviderCompletionError
from novel_forge.v2.models import (
    AuditIssue,
    ChapterPlan,
    InformationGap,
    LedgerPatch,
    SceneCard,
    StateLedger,
)
from novel_forge.v2.storage import SceneDraftConflictError

BOOK = "旧渡口"
CHAPTER = 2
STYLE_ANCHOR = (
    Path(__file__).resolve().parents[2] / "config" / "v2_lean" / "style_anchor.md"
)


@pytest.fixture
def store(tmp_path):
    store = InMemoryStoryStore(tmp_path / "workspace")
    store.save_ledger_snapshot(
        StateLedger(
            book_id=BOOK,
            current_chapter=1,
            world_rules_summary="闸门只在白天打开。",
            volume_arc_goal="接回河对岸的船工。",
        )
    )
    store.save_plan(
        BOOK,
        ChapterPlan(
            chapter_no=CHAPTER,
            title_candidate="绕桩",
            inherited_consequence="上一章冲下来的木桩封死了渡船的去路。",
            core_conflict="抢在涨潮前挪开木桩",
            conflict_tags=["争抢时间"],
            scenes=[
                SceneCard(
                    scene_no=number,
                    location="渡口",
                    cast_ids=[],
                    goal=f"完成第 {number} 场的搬运",
                    obstacle="水流卷紧了缆绳",
                    turn="石桩下面露出一截铁链",
                    concrete_details=["一把短钩"],
                    exit_state="铁链上浮",
                )
                for number in range(1, 5)
            ],
            planned_deltas=[],
            ending_hook_type="动作",
            ending_hook_final_beat="铁链另一头拖出了一只空箱。",
        ),
    )
    return store


def writer(store, fake):
    return SceneRelayWriter(store, fake, ContextAssembler(store))


def seed_drafts(store):
    return [
        store.save_scene_draft(BOOK, CHAPTER, scene_no, f"第 {scene_no} 场原文")
        for scene_no in range(1, 5)
    ]


def test_relay_reads_previous_working_chapter_and_passes_exact_scene_prose(store):
    chapter_tail = "　石桩旁有两只湿脚印。\n"
    store.save_chapter_artifact(
        BOOK,
        1,
        status="drafted",
        raw_prose="上一段的文字" * 450 + "\n" + chapter_tail,
    )
    prose = [
        "潮水刚淹过第一阶。\n\n　他提起铁钩。\r\n \r\n“先别走。”\r\n",
        "船工系紧缆绳。\n他把铜锁遗在踏板上。\n渡工离开了码头。",
        "绳扣落进水里。",
        "铁链绷直，水下浮出一只开着盖的箱子。",
    ]
    fake = FakeLLMClient(prose)
    result = writer(store, fake).relay_chapter(BOOK, CHAPTER)

    assert [draft.prose for draft in result] == prose
    assert [draft.version for draft in result] == [1, 1, 1, 1]
    assert all(not draft.stale for draft in result)
    assert store.get_scene_drafts(BOOK, CHAPTER) == result
    for call, previous in zip(fake.calls, [chapter_tail, *prose[:-1]], strict=True):
        _, prompt, temperature, json_mode, stage = call
        assert f"<preceding_prose>\n{previous}\n</preceding_prose>" in prompt
        assert (temperature, json_mode, stage) == (0.85, False, "scene_writing")
    assert "上一段的文字" not in fake.calls[0][1]
    assert STYLE_ANCHOR.read_text(encoding="utf-8") in fake.calls[0][1]
    assert "铁链另一头拖出了一只空箱。" in fake.calls[-1][1]
    assert "铁链另一头拖出了一只空箱。" not in result[-1].prose
    assert "【必须无缝承接的当前物理现场】" not in fake.calls[0][1]
    for call, expected in zip(
        fake.calls[1:],
        [
            "　他提起铁钩。\n\n“先别走。”",
            "他把铜锁遗在踏板上。\n\n渡工离开了码头。",
            prose[2],
        ],
        strict=True,
    ):
        system, user, *_ = call
        assert "【必须无缝承接的当前物理现场】" in user
        assert f"<physical_scene_anchor>\n{expected}\n</physical_scene_anchor>" in user
        assert "已写出的物理事实优先于场景卡预设" in system
        assert "1～2 句" in system and "逐字一致" in system
    system, user, *_ = fake.calls[-1]
    assert "自然融入结尾动作与对白中完成收笔" in system
    assert "禁止照抄或另附钩子概括" in user
    assert "\n\n## 章末落点\n\n" not in user
    calls = [record for (_, span), record in store._traces.items() if span == "call"]
    assert [record.evidence["scene_no"] for record in calls] == [1, 2, 3, 4]


def test_patch_changes_only_target_and_invalidates_later_latest_versions(store):
    originals = seed_drafts(store)
    latest_third = store.save_scene_draft(BOOK, CHAPTER, 3, "第三场的新开头")
    other_chapter = store.save_scene_draft(BOOK, CHAPTER + 1, 1, "下章正文")
    plan = store.get_latest_plan(BOOK, CHAPTER)
    updated = plan.scenes[1].model_copy(update={"turn": "铁链断在水下"})
    fake = FakeLLMClient(responses_by_stage={"scene_patching": "船工抖开断链。"})
    rewritten = writer(store, fake).patch_scene(
        BOOK,
        CHAPTER,
        2,
        "删掉本场的重复动作。",
        updated_scene_card=updated,
    )

    assert (
        rewritten.scene_no,
        rewritten.prose,
        rewritten.version,
        rewritten.stale,
    ) == (
        2,
        "船工抖开断链。",
        2,
        False,
    )
    assert len(fake.calls) == 1
    _, user, temperature, _, stage = fake.calls[0]
    assert (temperature, stage) == (0.8, "scene_patching")
    assert originals[0].prose in user and originals[1].prose in user
    assert latest_third.prose in user and "删掉本场的重复动作。" in user
    assert "铁链断在水下" in user
    assert store.get_latest_plan(BOOK, CHAPTER) == plan
    assert store.get_scene_draft(BOOK, CHAPTER, 2, version=1) == originals[1]
    assert store.get_scene_draft(BOOK, CHAPTER, 3, version=1) == originals[2]
    assert store.get_scene_drafts(BOOK, CHAPTER) == [
        originals[0],
        rewritten,
        latest_third.model_copy(update={"stale": True}),
        originals[3].model_copy(update={"stale": True}),
    ]
    assert store.get_scene_drafts(BOOK, CHAPTER + 1) == [other_chapter]

    resume = FakeLLMClient(["接上断链的新第三场。", "铁链另一头拖出了一只空箱。"])
    resumed = writer(store, resume).relay_chapter(BOOK, CHAPTER, from_scene_no=3)
    assert resumed[:2] == [originals[0], rewritten]
    assert rewritten.prose in resume.calls[0][1]
    assert resumed[2].prose in resume.calls[1][1]
    assert [draft.version for draft in resumed] == [1, 2, 3, 2]
    assert all(not draft.stale for draft in resumed)


def test_failed_scene_can_resume_after_last_durable_revision(store):
    fake = FakeLLMClient(["写好的第一场。", " \n "])
    with pytest.raises(ValueError, match="第 2 场返回空白"):
        writer(store, fake).relay_chapter(BOOK, CHAPTER)
    prefix = store.get_scene_drafts(BOOK, CHAPTER)
    assert [draft.prose for draft in prefix] == ["写好的第一场。"]

    resume = FakeLLMClient(
        ["第二场补齐了。", "第三场继续。", "铁链另一头拖出了一只空箱。"]
    )
    resumed = writer(store, resume).relay_chapter(BOOK, CHAPTER, from_scene_no=2)
    assert resumed[0] == prefix[0]
    assert prefix[0].prose in resume.calls[0][1]
    assert [draft.version for draft in resumed] == [1, 1, 1, 1]


def test_empty_patch_does_not_change_any_existing_draft(store):
    original = seed_drafts(store)
    fake = FakeLLMClient(["  \n"])
    with pytest.raises(ValueError, match="返回空白"):
        writer(store, fake).patch_scene(BOOK, CHAPTER, 2)
    assert store.get_scene_drafts(BOOK, CHAPTER) == original
    assert store.get_scene_draft(BOOK, CHAPTER, 2, version=2) is None


def test_patch_rejects_a_response_based_on_a_concurrently_replaced_predecessor(store):
    original = seed_drafts(store)

    class ConcurrentFake(FakeLLMClient):
        def complete(self, *args, **kwargs):
            response = super().complete(*args, **kwargs)
            store.save_scene_draft(
                BOOK, CHAPTER, 1, "并发重写的第一场。", invalidate_following=True
            )
            return response

    fake = ConcurrentFake(["依据旧前场写出的第二场。"])
    with pytest.raises(SceneDraftConflictError, match="草稿已变化"):
        writer(store, fake).patch_scene(BOOK, CHAPTER, 2)
    assert len(fake.calls) == 1
    assert store.get_scene_draft(BOOK, CHAPTER, 2, version=2) is None
    assert store.get_scene_drafts(BOOK, CHAPTER)[1:] == [
        draft.model_copy(update={"stale": True}) for draft in original[1:]
    ]
    assert any(
        record.evidence.get("reason") == "draft_context_changed"
        for record in store._traces.values()
    )


def test_patch_with_stale_predecessor_stops_before_calling_llm(store):
    seed_drafts(store)
    store.mark_scenes_stale(BOOK, CHAPTER, from_scene_no=2)
    fake = FakeLLMClient(["不会被调用"])
    with pytest.raises(ValueError, match="第 2 场无有效草稿"):
        writer(store, fake).patch_scene(BOOK, CHAPTER, 3)
    assert fake.calls == []


def test_patch_with_cascade_redrafts_only_following_scenes(store):
    baseline = seed_drafts(store)
    fake = FakeLLMClient(
        responses_by_stage={
            "scene_patching": "重写了第二场。",
            "scene_writing": ["第三场承接。", "铁链另一头拖出了一只空箱。"],
        }
    )
    patched = writer(store, fake).patch_scene(BOOK, CHAPTER, 2, cascade=True)
    drafts = store.get_scene_drafts(BOOK, CHAPTER)
    assert drafts[0] == baseline[0] and drafts[1] == patched
    assert [scene.version for scene in drafts] == [1, 2, 2, 2]
    assert not any(scene.stale for scene in drafts)
    assert patched.prose in fake.calls[1][1]
    assert baseline[2].prose not in fake.calls[0][1]
    assert store.get_latest_working_prose(BOOK, CHAPTER) == "\n\n".join(
        scene.prose for scene in drafts
    )


def test_patch_prompt_bounds_neighbors(store):
    seed_drafts(store)
    store.save_scene_draft(BOOK, CHAPTER, 1, "截去前文" + "前" * 800)
    store.save_scene_draft(BOOK, CHAPTER, 3, "后" * 300 + "截去后文")
    fake = FakeLLMClient(["第二场重写。"])
    writer(store, fake).patch_scene(BOOK, CHAPTER, 2)
    prompt = fake.calls[0][1]
    assert f"<preceding_prose>\n{'前' * 800}\n</preceding_prose>" in prompt
    assert f"<next_scene_head>\n{'后' * 300}\n</next_scene_head>" in prompt
    assert "截去前文" not in prompt and "截去后文" not in prompt


def test_last_scene_patch_and_polish_keep_the_model_ending_without_appending_hook(
    store,
):
    seed_drafts(store)
    plan = store.get_latest_plan(BOOK, CHAPTER)
    patched_prose = "船工走过堤顶。\n\n堤外，铁链拖出一只敞开的箱子。"
    refined = "船工翻过堤顶。堤外，一只开口的空箱被铁链拖出水面。"
    fake = FakeLLMClient([patched_prose, refined])
    draft = writer(store, fake).patch_scene(BOOK, CHAPTER, 4)
    assert draft.prose == patched_prose
    raw = patched_prose + "\n\n" + plan.ending_hook_final_beat
    result = ProsePolisher(store, fake).polish(BOOK, plan, raw)
    assert result == refined and plan.ending_hook_final_beat not in result
    system, user, *_ = fake.calls[1]
    assert "严禁逐字照抄或硬追加 ending_hook_final_beat" in system
    assert "末尾两段" in user and "人物位置倒退" in user
    assert user.count(plan.ending_hook_final_beat) == 1


def test_editor_warning_and_final_prose_delta_committed_together(store):
    plan = store.get_latest_plan(BOOK, CHAPTER)
    issue = AuditIssue(
        severity="critical_continuity",
        category="knowledge",
        scene_no=2,
        excerpt="守门人看见了账簿。",
        suggestion="核对知情人。",
    )
    gap = InformationGap(
        gap_id="账簿",
        fact_truth="印戳被掉包",
        holders=["守门人"],
        stakes="渡船归属",
        status="active",
        introduced_chapter=2,
    )
    fake = FakeLLMClient(
        responses_by_stage={
            "prose_polishing": "守门人用手指抹过印戳。",
            "continuity_audit": '{"issues":[' + issue.model_dump_json() + "]}",
            "delta_extraction": LedgerPatch(new_info_gaps=[gap]).model_dump_json(),
        }
    )
    raw = "渡船过了石桩。\n命运的齿轮开始转动。"
    prose = ProsePolisher(store, fake).polish(BOOK, plan, raw)
    assert "第 2 行" in fake.calls[0][1]
    issues = ContinuityAuditor(store, fake).audit(
        BOOK, plan, store.get_ledger(BOOK), prose
    )
    assert issues == [issue]
    result = StateDeltaExtractor(store, fake).extract_and_commit(
        BOOK, plan, prose, raw_prose=raw, audit_issues=issues
    )
    assert result.info_gaps == {"账簿": gap}
    assert prose in fake.calls[2][1] and raw not in fake.calls[2][1]
    artifact = store.get_chapter_artifact(BOOK, CHAPTER)
    assert (artifact.status, artifact.polished_prose, artifact.audit_issues) == (
        "committed",
        prose,
        issues,
    )
    assert store.get_ledger(BOOK, CHAPTER) == result
    assert [call[2:] for call in fake.calls] == [
        (0.35, False, "prose_polishing"),
        (0.2, True, "continuity_audit"),
        (0.2, True, "delta_extraction"),
    ]
    directory = store.workspace_dir / BOOK
    final = directory / "ch02_final.md"
    ledger = directory / "ledger_ch02.json"
    assert final.read_text(encoding="utf-8") == prose
    assert StateLedger.model_validate_json(ledger.read_bytes()) == result
    final.unlink()
    ledger.unlink()
    store.sync_chapter_mirrors(BOOK, CHAPTER)
    assert final.is_file() and ledger.is_file()
    store.rollback_to_chapter(BOOK, 1)
    assert not final.exists() and not ledger.exists()


def test_apply_ledger_patch_does_not_share_mutable_state(store):
    previous = store.get_ledger(BOOK)
    patch = LedgerPatch(chapter_conflict_tags=["新冲突"])
    updated = apply_ledger_patch(previous, patch)
    updated.recent_conflict_tags.append("额外标签")
    assert previous.current_chapter == 1 and updated.current_chapter == 2
    assert previous.recent_conflict_tags == []
    assert patch.chapter_conflict_tags == ["新冲突"]


@pytest.mark.parametrize("responses", [[], ["无法核查。"]])
def test_invalid_audit_degrades_to_warning(store, responses):
    fake = FakeLLMClient(responses)
    issues = ContinuityAuditor(store, fake).audit(
        BOOK,
        store.get_latest_plan(BOOK, CHAPTER),
        store.get_ledger(BOOK),
        "渡船靠岸了。",
    )
    assert [issue.category for issue in issues] == ["audit_unavailable"]


@pytest.mark.parametrize("provider_truncation", [False, True])
def test_truncated_audit_retries_with_short_prompt_and_fresh_trace(
    store, monkeypatch, provider_truncation
):
    issue = {
        "severity": "critical_continuity",
        "category": "物件分身",
        "scene_no": 1,
        "excerpt": "两人各持同一张票",
        "suggestion": "只留一人持票",
    }
    fake = FakeLLMClient(['{"issues":[', json.dumps({"issues": [issue]})])
    complete = fake.complete

    def first_attempt(*args, **kwargs):
        response = complete(*args, **kwargs)
        if provider_truncation and len(fake.calls) == 1:
            raise ProviderCompletionError("incomplete_output")
        return response

    monkeypatch.setattr(fake, "complete", first_attempt)
    plan = store.get_latest_plan(BOOK, CHAPTER)
    auditor = ContinuityAuditor(store, fake)
    result = auditor.audit(
        BOOK, plan, store.get_ledger(BOOK), "两人各持同一张票。", skeleton_version=2
    )
    assert result == [AuditIssue.model_validate(issue)]
    assert len(fake.calls) == 2
    assert "上次核查输出截断" in fake.calls[1][0]
    assert "章骨架" in fake.calls[1][0]
    assert len(fake.calls[1][0]) < len(fake.calls[0][0])
    assert fake.calls[0][1] == fake.calls[1][1]
    gates = [row for row in store._traces.values() if row.span_id == "gate"]
    assert [row.evidence["status"] for row in gates] == ["retrying", "warn_only"]
    assert [row.evidence["attempt"] for row in gates] == [1, 2]
    assert gates[1].evidence["retry_of"] == gates[0].trace_id
    assert gates[1].trace_id != gates[0].trace_id
    assert all(row.evidence["skeleton_version"] == 2 for row in gates)


@pytest.mark.parametrize("uncertain", [False, True])
def test_audit_retry_is_bounded_and_uncertain_provider_result_is_not_retried(
    store, monkeypatch, uncertain
):
    fake = FakeLLMClient(['{"issues":[', '{"issues":[', '{"issues":[]}'])
    complete = fake.complete

    def first_attempt(*args, **kwargs):
        response = complete(*args, **kwargs)
        if uncertain:
            raise ProviderCompletionError("incomplete_output", retriable=False)
        return response

    monkeypatch.setattr(fake, "complete", first_attempt)
    result = ContinuityAuditor(store, fake).audit(
        BOOK,
        store.get_latest_plan(BOOK, CHAPTER),
        store.get_ledger(BOOK),
        "短场正文。",
        final_check=True,
    )
    assert [issue.category for issue in result] == ["audit_unavailable"]
    assert len(fake.calls) == (1 if uncertain else 2)
