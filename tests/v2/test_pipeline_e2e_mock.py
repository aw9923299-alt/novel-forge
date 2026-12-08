import json
from pathlib import Path

import pytest

from novel_forge.v2.cli import (
    _JsonTransportClient,
    _StageProviderClient,
    main,
    make_parser,
)
from novel_forge.v2.llm_port import FakeLLMClient, LLMResponse
from novel_forge.v2.models import (
    AuditIssue,
    ChapterPlan,
    InformationGap,
    LedgerPatch,
    SceneCard,
    StateDelta,
    StateLedger,
)
from novel_forge.v2.pipeline import ChapterPipeline
from novel_forge.v2.storage import InMemoryStoryStore

BOOK = "白沙渡"


def plan_for(chapter):
    return ChapterPlan(
        chapter_no=chapter,
        title_candidate=f"水痕 {chapter}",
        inherited_consequence="上一章的铁链被拉紧后，木箱在守卫面前浮出水面。",
        core_conflict="抢在封闸前取回箱里的账簿",
        conflict_tags=[f"变化-{chapter}"],
        scenes=[
            SceneCard(
                scene_no=n,
                location="渡口",
                cast_ids=[],
                goal=("取到铁链", "查验锁扣", "固定回程船")[n - 1],
                obstacle="桥板松动",
                turn="浮标被扯低",
                concrete_details=["赤铜锁"],
                exit_state="船已系牢",
            )
            for n in (1, 2, 3)
        ],
        planned_deltas=[
            StateDelta(
                dimension="resource",
                target_id=f"绳索-{n}",
                before="未系",
                after="系住",
                irreversible_reason="守卫已封缆",
            )
            for n in (1, 2)
        ],
        ending_hook_type="实物",
        ending_hook_final_beat="第二个箱子浮出水面。",
    )


def prepare_finalize(tmp_path, scenes=()):
    store = InMemoryStoryStore(tmp_path / "workspace")
    store.save_ledger_snapshot(
        StateLedger(
            book_id=BOOK,
            current_chapter=0,
            world_rules_summary="闸门白天开放。",
            volume_arc_goal="找回渡口账簿。",
        )
    )
    store.save_plan(BOOK, plan_for(1))
    for scene_no, prose in enumerate(scenes, 1):
        store.save_scene_draft(BOOK, 1, scene_no, prose)
    return store


def continuity_issue(scene_no, excerpt, severity="critical_continuity"):
    return AuditIssue(
        severity=severity,
        category="physical_continuity",
        scene_no=scene_no,
        excerpt=excerpt,
        suggestion=f"修正{excerpt}",
    )


def audit_report(*issues):
    return json.dumps({"issues": [issue.model_dump() for issue in issues]})


@pytest.mark.parametrize("persisted_heading", [False, True])
def test_duplicate_leading_chapter_headings_are_removed(tmp_path, persisted_heading):
    store = prepare_finalize(tmp_path, ("场一。", "场二。", "场三。"))
    body = "木箱浮出水面。\n\n### 第 ２ 章是账簿上的题记\n船工翻到下一页。"
    headed = "\ufeff\r\n## 第 1 章 旧标题\r\n\r\n### 第一章 副本\r\n\r\n" + body
    pipeline = ChapterPipeline(store)
    if persisted_heading:
        store.save_ledger_snapshot(
            store.get_ledger(BOOK).model_copy(update={"current_chapter": 1})
        )
        store.save_chapter_artifact(BOOK, 1, status="committed", polished_prose=headed)
    else:
        fake = FakeLLMClient([audit_report(), headed, "{}"])
        pipeline = ChapterPipeline(store, fake)
        pipeline.finalize(BOOK, 1)
        assert "旧标题" not in fake.calls[-1][1]

    out = tmp_path / "export"
    manuscript = pipeline.export_book(BOOK, out).read_text(encoding="utf-8")
    assert manuscript.count("## 第 1 章") == 1
    assert "旧标题" not in manuscript and "副本" not in manuscript
    assert body in manuscript
    expected_candidate = headed if persisted_heading else body
    assert (out / "chapter-1-candidate.txt").read_bytes().decode(
        "utf-8"
    ) == expected_candidate
    assert store.get_chapter_artifact(BOOK, 1).polished_prose == expected_candidate


def test_finalize_patches_two_ranked_scenes_and_feeds_reassembled_raw_to_polish(
    tmp_path,
):
    first = "前场早段" + "前" * 800
    second = "闸锁凭空落到手里。"
    third = "后" * 300 + "后场远处"
    store = prepare_finalize(tmp_path, (first, second, third))
    raw_file = store.workspace_dir / BOOK / "ch01_raw.md"
    revised_second, revised_third = "船工拾起踏板上的闸锁。", "纸页漂过下游的闸口。"
    expected_raw = "\n\n".join((first, revised_second, revised_third))
    polished = "船工捡回闸锁。账页顺水漂过了闸口。"
    findings = [
        continuity_issue(3, "纸页逆水漂"),
        continuity_issue(1, "水位过低"),
        continuity_issue(2, "锁凭空落下"),
        continuity_issue(2, "人物回到岸上"),
        continuity_issue(3, "锁号错误"),
        continuity_issue(3, "已离场者答话"),
        continuity_issue(2, "只需提示", severity="warn"),
    ]
    remaining = continuity_issue(3, "水流方向仍模糊")

    class InspectingLLM(FakeLLMClient):
        def complete(self, *args, **kwargs):
            if kwargs["stage"] == "prose_polishing":
                assert raw_file.read_text(encoding="utf-8") == expected_raw
                assert store.get_chapter_artifact(BOOK, 1).raw_prose == expected_raw
            return super().complete(*args, **kwargs)

    fake = InspectingLLM(
        responses_by_stage={
            "continuity_audit": [audit_report(*findings), audit_report(remaining)],
            "scene_patching": [revised_second, revised_third],
            "prose_polishing": polished,
            "delta_extraction": LedgerPatch().model_dump_json(),
        }
    )

    assert ChapterPipeline(store, fake).finalize(BOOK, 1).current_chapter == 1
    assert [call[-1] for call in fake.calls] == [
        "continuity_audit",
        "scene_patching",
        "scene_patching",
        "continuity_audit",
        "prose_polishing",
        "delta_extraction",
    ]
    initial_audit, patch_second, patch_third, followup, polish, extract = [
        call[1] for call in fake.calls
    ]
    for number, prose in enumerate((first, second, third), 1):
        assert f'<scene scene_no="{number}">\n{prose}\n</scene>' in initial_audit
    for finding in (findings[2], findings[3]):
        assert finding.excerpt in patch_second and finding.suggestion in patch_second
    assert "只需提示" not in patch_second and findings[0].excerpt not in patch_second
    assert f"<preceding_prose>\n{'前' * 800}\n</preceding_prose>" in patch_second
    assert f"<next_scene_head>\n{'后' * 300}\n</next_scene_head>" in patch_second
    assert "前场早段" not in patch_second and "后场远处" not in patch_second
    assert revised_second in patch_third and findings[0].suggestion in patch_third
    assert revised_second in followup and revised_third in followup
    assert expected_raw in polish and second not in polish and third not in polish
    assert polished in extract and expected_raw not in extract
    artifact = store.get_chapter_artifact(BOOK, 1)
    assert artifact.audit_issues == findings
    assert artifact.auto_repair.auto_patched_scenes == [2, 3]
    assert [
        (issue.category, issue.scene_no) for issue in artifact.auto_repair.warnings
    ] == [
        ("scene_limit", 1),
        ("residual", 3),
    ]
    assert all(issue.severity == "warn" for issue in artifact.auto_repair.warnings)
    drafts = store.get_scene_drafts(BOOK, 1)
    assert [draft.version for draft in drafts] == [1, 2, 2]
    assert not any(draft.stale for draft in drafts)
    assert store.get_scene_draft(BOOK, 1, 2, version=1).prose == second


def test_finalize_keeps_predecessor_when_local_patch_copies_successor(tmp_path):
    opening = (
        "阿澄扶着锈栏杆绕到沉箱背面。小季掀开箱盖，拧松铜扣，把卡住锁孔的断钥匙拨了出来。"
        "她等潮水从靴边退下去，才从箱底拈出一张湿漉漉的寄存单。纸角贴着掌心，蓝色的日期还没全洇开。"
        "第三个字被旧油封住，她用衣角轻轻擦了一下。"
    )
    first, second, third = (
        "她从闸边回来。",
        "守门人先松开绳结。",
        "小季捧着钥匙走到沉箱旁。",
    )
    fourth = opening + "\n\n她认出寄存人的笔迹，把单子交给小季。"
    store = prepare_finalize(tmp_path, (first, second, third, fourth))
    plan = store.get_latest_plan(BOOK, 1)
    store.save_plan(
        BOOK,
        plan.model_copy(
            update={
                "scenes": [
                    *plan.scenes,
                    plan.scenes[-1].model_copy(update={"scene_no": 4}),
                ]
            }
        ),
    )
    revised_second = "守门人解开锁链，把绳子收回腰上。"
    copied_third = "\n\n".join((opening[:47], opening[47:], "她收起铜扣。"))
    expected_raw = "\n\n".join((first, revised_second, third, fourth))
    issues = [
        continuity_issue(4, "寄存单编号"),
        continuity_issue(3, "补足开箱前的站位"),
        continuity_issue(2, "腰间绳子的位置"),
    ]
    replay_warning = AuditIssue(
        severity="critical_continuity",
        category="boundary_replay",
        scene_no=4,
        excerpt="锁已经松了，她又把钥匙插进同一把锁。",
        suggestion="保留打开箱盖的动作，删掉第二次试钥匙。",
    )
    fake = FakeLLMClient(
        [
            audit_report(*issues),
            revised_second,
            copied_third,
            audit_report(replay_warning),
            expected_raw,
            LedgerPatch().model_dump_json(),
        ]
    )

    assert ChapterPipeline(store, fake).finalize(BOOK, 1).current_chapter == 1
    assert [call[-1] for call in fake.calls] == [
        "continuity_audit",
        "scene_patching",
        "scene_patching",
        "continuity_audit",
        "prose_polishing",
        "delta_extraction",
    ]
    assert opening in fake.calls[2][1]
    assert expected_raw in fake.calls[-2][1] and expected_raw in fake.calls[-1][1]
    assert replay_warning.excerpt in fake.calls[-2][1]
    assert replay_warning.suggestion in fake.calls[-2][1]
    assert replay_warning.suggestion not in fake.calls[-1][1]
    artifact = store.get_chapter_artifact(BOOK, 1)
    assert artifact.raw_prose == artifact.polished_prose == expected_raw
    assert artifact.raw_prose.count("小季掀开箱盖") == 1
    assert artifact.auto_repair.auto_patched_scenes == [2]
    assert [(i.category, i.scene_no) for i in artifact.auto_repair.warnings] == [
        ("scene_limit", 4),
        ("following_scene_replay", 3),
        ("boundary_replay", 4),
    ]
    assert [draft.version for draft in store.get_scene_drafts(BOOK, 1)] == [1, 2, 1, 1]
    assert any(
        record.evidence.get("reason") == "following_scene_replay"
        and record.evidence["following_scene_no"] == 4
        and record.evidence["replayed_chars"] >= len(opening)
        for record in store._traces.values()
    )


@pytest.mark.parametrize("command", ["finalize", "run"])
def test_cli_opt_out_keeps_audit_and_reports_stage_tokens(tmp_path, capsys, command):
    scenes = ["场景一", "场景二", "场景三"]
    store = prepare_finalize(tmp_path, scenes if command == "finalize" else ())
    issue = continuity_issue(2, "账页回到了上游")
    fake = FakeLLMClient(
        responses_by_stage={
            "scene_writing": [LLMResponse(prose, "fake", 10, 5, 0) for prose in scenes],
            "continuity_audit": LLMResponse(audit_report(issue), "fake", 90, 20, 0),
            "prose_polishing": LLMResponse("精修正文", "fake", None, 7, 0),
            "delta_extraction": LedgerPatch().model_dump_json(),
        }
    )
    options = ["--auto", "--no-skeleton"] if command == "run" else []
    assert (
        main([command, BOOK, "1", "--no-auto-repair", *options], store=store, llm=fake)
        == 0
    )
    assert "scene_patching" not in [call[-1] for call in fake.calls]
    assert store.get_chapter_artifact(BOOK, 1).audit_issues == [issue]
    summary = capsys.readouterr().out
    assert "continuity_audit  1 次，已记 Token 110（输入 90，输出 20）" in summary
    assert (
        "prose_polishing  1 次，已记 Token 7（输入 0，输出 7），未完整计量 1 次"
        in summary
    )
    if command == "run":
        assert "scene_writing  3 次，已记 Token 45（输入 30，输出 15）" in summary


def test_finalize_does_not_patch_advisory_findings(tmp_path):
    store = prepare_finalize(tmp_path, ("第一场", "第二场", "第三场"))
    issues = [
        continuity_issue(1, "补一个细节", severity="info"),
        continuity_issue(2, "核对物件", severity="warn"),
    ]
    fake = FakeLLMClient(
        [audit_report(*issues), "精修正文", LedgerPatch().model_dump_json()]
    )
    assert ChapterPipeline(store, fake).finalize(BOOK, 1).current_chapter == 1
    assert [call[-1] for call in fake.calls] == [
        "continuity_audit",
        "prose_polishing",
        "delta_extraction",
    ]
    assert store.get_chapter_artifact(BOOK, 1).audit_issues == issues


def test_finalize_commits_when_scene_is_unlocated_or_patch_fails(tmp_path):
    scenes = ("第一场", "第二场", "第三场")
    store = prepare_finalize(tmp_path, scenes)
    issues = [
        continuity_issue(None, "没有场号"),
        continuity_issue(0, "场号为零"),
        continuity_issue(9, "超出范围"),
        continuity_issue(1, "修补时付费模型无输出"),
    ]
    report = json.loads(audit_report(*issues))
    del report["issues"][0]["scene_no"]
    fake = FakeLLMClient(
        [json.dumps(report), " \n", "精修正文", LedgerPatch().model_dump_json()]
    )
    assert ChapterPipeline(store, fake).finalize(BOOK, 1).current_chapter == 1
    assert [call[-1] for call in fake.calls] == [
        "continuity_audit",
        "scene_patching",
        "prose_polishing",
        "delta_extraction",
    ]
    artifact = store.get_chapter_artifact(BOOK, 1)
    assert artifact.raw_prose == "\n\n".join(scenes)
    assert artifact.polished_prose in fake.calls[-1][1]
    assert artifact.audit_issues == issues
    assert artifact.auto_repair.auto_patched_scenes == []
    assert [warning.category for warning in artifact.auto_repair.warnings] == [
        "unlocated",
        "unlocated",
        "unlocated",
        "patch_failed",
    ]


def test_finalize_retry_reuses_saved_repair_after_polish_failure(tmp_path):
    store = prepare_finalize(tmp_path, ("第一场", "第二场", "第三场"))
    issue = continuity_issue(1, "位置倒退")
    fake = FakeLLMClient(
        [
            audit_report(issue),
            "修补第一场",
            audit_report(),
            " ",
            "重试精修",
            LedgerPatch().model_dump_json(),
        ]
    )
    pipeline = ChapterPipeline(store, fake)
    with pytest.raises(ValueError, match="精修返回空白"):
        pipeline.finalize(BOOK, 1)
    artifact = store.get_chapter_artifact(BOOK, 1)
    assert artifact.status == "drafted"
    assert artifact.auto_repair.auto_patched_scenes == [1]
    assert pipeline.finalize(BOOK, 1).current_chapter == 1
    assert [call[-1] for call in fake.calls[4:]] == [
        "prose_polishing",
        "delta_extraction",
    ]
    assert store.get_chapter_artifact(BOOK, 1).audit_issues == [issue]


def test_finalize_preserves_saved_patch_when_its_gate_trace_fails(
    tmp_path, monkeypatch
):
    store = prepare_finalize(tmp_path, ("第一场", "第二场", "第三场"))
    record_trace = store.record_llm_trace

    def fail_patch_gate(*args, **kwargs):
        if kwargs["stage"] == "scene_patching" and kwargs["span_id"] == "gate":
            raise OSError("gate span unavailable")
        return record_trace(*args, **kwargs)

    monkeypatch.setattr(store, "record_llm_trace", fail_patch_gate)
    fake = FakeLLMClient(
        [
            audit_report(continuity_issue(2, "锁号转错")),
            "修补第二场",
            audit_report(),
            "精修正文",
            LedgerPatch().model_dump_json(),
        ]
    )
    assert ChapterPipeline(store, fake).finalize(BOOK, 1).current_chapter == 1
    assert "修补第二场" in fake.calls[-2][1]
    assert store.get_chapter_artifact(BOOK, 1).auto_repair.auto_patched_scenes == [2]


def test_three_chapters_manual_edit_patch_information_gap_export_and_rollback(
    tmp_path, capsys
):
    workspace = tmp_path / "workspace"
    store = InMemoryStoryStore(workspace)
    brief = tmp_path / "brief.md"
    brief.write_text(
        "# 世界规则\n闸门白天开放。\n# 卷纲目标\n找回渡口账簿。", encoding="utf-8"
    )
    anchor = tmp_path / "style.md"
    anchor.write_text("有人把铜锁推过桌面。\n", encoding="utf-8")
    gap = InformationGap(
        gap_id="真相",
        fact_truth="箱锁被掉包",
        holders=["船工"],
        misled_targets={"守门人": "箱里是粮"},
        stakes="谁可过闸",
        status="active",
        introduced_chapter=1,
    )
    partial = gap.model_copy(
        update={"status": "partially_exposed", "holders": ["船工", "守门人"]}
    )
    resolved = partial.model_copy(update={"status": "resolved", "misled_targets": {}})
    tail = "　他把铜锁推向岸边。"
    chapter_one = "前段文字" * 400 + "\n" + tail
    audit = {
        "issues": [
            {
                "severity": "warn",
                "category": "knowledge",
                "scene_no": 1,
                "excerpt": "铜锁",
                "suggestion": "核对知情顺序。",
            }
        ]
    }
    fake = FakeLLMClient(
        responses_by_stage={
            "story_planning": [plan_for(n).model_dump_json() for n in (1, 2, 3)],
            "scene_writing": [f"接力正文 {n}。" for n in range(10)],
            "scene_patching": "改写后，船工藏起铜锁。",
            "prose_polishing": [chapter_one, "锁眼留着盐霜。", "推起闸板的是守门人。"],
            "continuity_audit": [json.dumps(audit), '{"issues":[]}', '{"issues":[]}'],
            "delta_extraction": [
                LedgerPatch(
                    new_info_gaps=[gap], chapter_conflict_tags=["变化-1"]
                ).model_dump_json(),
                LedgerPatch(
                    info_gap_updates={gap.gap_id: partial},
                    chapter_conflict_tags=["变化-2"],
                ).model_dump_json(),
                LedgerPatch(
                    info_gap_updates={gap.gap_id: resolved},
                    chapter_conflict_tags=["变化-3"],
                ).model_dump_json(),
            ],
        }
    )
    assert (
        main(["init", BOOK, str(brief), "--style-anchor", str(anchor)], store=store)
        == 0
    )
    assert store.get_ledger(BOOK).volume_arc_goal == "找回渡口账簿。"

    def confirm(prompt):
        assert "ch01_plan.json" in prompt
        path = workspace / BOOK / "ch01_plan.json"
        current = json.loads(path.read_text(encoding="utf-8"))
        current["title_candidate"] = "人工确认的标题"
        path.write_text(json.dumps(current, ensure_ascii=False), encoding="utf-8")
        return ""

    assert (
        main(
            ["run", BOOK, "1", "--no-skeleton"], store=store, llm=fake, input_fn=confirm
        )
        == 0
    )
    summary = capsys.readouterr().out
    assert "抢在封闸前取回箱里的账簿" in summary
    assert "取到铁链 / 桥板松动 / 浮标被扯低" in summary
    assert "ch01_plan.json" in summary
    assert store.is_plan_human_approved(BOOK, 1)
    assert store.get_latest_plan(BOOK, 1).title_candidate == "人工确认的标题"
    assert store.get_ledger(BOOK, 1).info_gaps[gap.gap_id] == gap
    assert store.get_chapter_artifact(BOOK, 1).audit_issues[0].severity == "warn"
    scene_calls = [call for call in fake.calls if call[-1] == "scene_writing"]
    assert anchor.read_text(encoding="utf-8") in scene_calls[0][1]

    pipeline = ChapterPipeline(store, fake)
    pipeline.plan(BOOK, 2)
    planner_call = [call for call in fake.calls if call[-1] == "story_planning"][-1]
    assert (
        f"<previous_chapter_tail>\n{tail}\n</previous_chapter_tail>" in planner_call[1]
    )
    assert "前段文字" not in planner_call[1]
    pipeline.draft(BOOK, 2, reread=False)
    draft = pipeline.patch_scene(BOOK, 2, 2, "把铜锁藏起来")
    assert draft.version == 2
    assert store.get_scene_draft(BOOK, 2, 3).stale
    assert store.get_latest_working_prose(BOOK, 2) is None
    with pytest.raises(ValueError, match="已失效"):
        pipeline.finalize(BOOK, 2)
    drafts = pipeline.draft(BOOK, 2, reread=False, from_scene_no=3)
    assert drafts[1] == draft and not drafts[2].stale
    assert pipeline.finalize(BOOK, 2).info_gaps[gap.gap_id] == partial.model_copy(
        update={"last_changed_chapter": 2}
    )

    def no_pause(prompt):
        pytest.fail(f"--auto paused: {prompt}")

    assert (
        main(
            ["run", BOOK, "3", "--auto", "--no-skeleton"],
            store=store,
            llm=fake,
            input_fn=no_pause,
        )
        == 0
    )
    assert store.get_ledger(BOOK, 3).info_gaps[gap.gap_id] == resolved.model_copy(
        update={"last_changed_chapter": 3}
    )
    count = len(fake.calls)
    assert pipeline.finalize(BOOK, 3).current_chapter == 3
    assert len(fake.calls) == count
    out = tmp_path / "out"
    assert main(["export", BOOK, str(out)], store=store) == 0
    manuscript = (out / "manuscript.md").read_text(encoding="utf-8")
    assert all(
        prose in manuscript
        for prose in (tail, "锁眼留着盐霜。", "推起闸板的是守门人。")
    )
    export = json.loads((out / "chapter-workspaces.json").read_text(encoding="utf-8"))
    assert [row["chapter_number"] for row in export] == [1, 2, 3]
    assert all(
        row["acceptance"] is None and row["run"]["command"]["chapter_plan_content_hash"]
        for row in export
    )
    assert (out / "chapter-3-candidate.txt").is_file()
    invalid_acceptance = tmp_path / "unverified.json"
    export[0]["acceptance"] = {"status": "COMMITTED", "acceptance_id": "unverified"}
    invalid_acceptance.write_text(json.dumps(export), encoding="utf-8")
    with pytest.raises(ValueError, match="验收证据无法校验"):
        pipeline.export_book(
            BOOK, tmp_path / "rejected", accepted_workspaces=invalid_acceptance
        )
    assert not (tmp_path / "rejected").exists()

    assert main(["rollback", BOOK, "--to-chapter", "1"], store=store) == 0
    assert store.get_ledger(BOOK).info_gaps[gap.gap_id] == gap
    assert store.get_latest_plan(BOOK, 3) is None
    assert store.get_scene_drafts(BOOK, 2) == []
    assert store.get_chapter_artifact(BOOK, 3) is None
    assert not (workspace / BOOK / "ch03_plan.json").exists()
    assert not (workspace / BOOK / "ch03_final.md").exists()
    assert not (workspace / BOOK / "ledger_ch03.json").exists()

    revised_second = "他把空箱拖回渡口。"
    revised_third = "泥里露出一张新货单。"
    beat = plan_for(2).ending_hook_final_beat
    replay = FakeLLMClient(
        responses_by_stage={
            "story_planning": [plan_for(n).model_dump_json() for n in (2, 3)],
            "scene_writing": ["空箱的把手生锈了。", "水褪下去。", beat] * 2,
            "prose_polishing": [revised_second, revised_third],
            "continuity_audit": ['{"issues":[]}'] * 2,
            "delta_extraction": [
                LedgerPatch(chapter_conflict_tags=["重写-2"]).model_dump_json(),
                LedgerPatch(info_gap_updates={gap.gap_id: resolved}).model_dump_json(),
            ],
        }
    )
    assert (
        main(
            ["run", BOOK, "2", "--auto", "--no-skeleton"],
            store=store,
            llm=replay,
            input_fn=no_pause,
        )
        == 0
    )
    assert store.get_ledger(BOOK, 2).info_gaps[gap.gap_id] == gap
    assert (
        main(
            ["run", BOOK, "3", "--auto", "--no-skeleton"],
            store=store,
            llm=replay,
            input_fn=no_pause,
        )
        == 0
    )
    assert store.get_ledger(BOOK, 3).info_gaps[gap.gap_id] == resolved.model_copy(
        update={"last_changed_chapter": 3}
    )
    assert [item.version for item in store.get_scene_drafts(BOOK, 2)] == [1, 1, 1]
    (next_plan,) = [call for call in replay.calls if call[-1] == "story_planning"][1:]
    assert revised_second in next_plan[1] and "锁眼留着盐霜。" not in next_plan[1]
    rebuilt = pipeline.export_book(BOOK, tmp_path / "rebuilt").read_text(
        encoding="utf-8"
    )
    assert all(prose in rebuilt for prose in (tail, revised_second, revised_third))
    assert "锁眼留着盐霜。" not in rebuilt and "推起闸板的是守门人。" not in rebuilt


def test_legacy_brief_and_parser(tmp_path):
    store = InMemoryStoryStore(tmp_path / "workspace")
    brief = tmp_path / "brief.json"
    brief.write_text(
        json.dumps(
            {
                "idea": "找回货单",
                "constraints": ["夜里封桥"],
                "source_boundaries": ["仅本书素材"],
            }
        ),
        encoding="utf-8",
    )
    style = tmp_path / "anchor.md"
    style.write_text("门边挂了一只旧灯笼。", encoding="utf-8")
    ledger = ChapterPipeline(store, FakeLLMClient()).init_book(BOOK, brief, style)
    assert (ledger.current_chapter, ledger.volume_arc_goal) == (0, "找回货单")
    assert ledger.world_rules_summary == "夜里封桥\n仅本书素材"
    options = make_parser().parse_args(
        ["patch-scene", BOOK, "2", "3", "--cascade", "--instruction", "保留钩子"]
    )
    assert (
        options.chapter_no,
        options.scene_no,
        options.cascade,
        options.instruction,
    ) == (2, 3, True, "保留钩子")
    assert not make_parser().parse_args(["run", BOOK, "2"]).auto


def test_cli_explains_missing_database(monkeypatch, capsys):
    monkeypatch.delenv("NOVEL_FORGE_DATABASE_URL", raising=False)
    assert main(["export", BOOK, "out"]) == 1
    error = capsys.readouterr().err
    assert "NOVEL_FORGE_DATABASE_URL" in error and "compose.postgres-test.yml" in error


def test_cli_prose_transport_uses_json_envelope_without_changing_prose():
    fake = FakeLLMClient(['{"prose":"船靠岸了。\\n"}'])
    response = _JsonTransportClient(fake).complete(
        "写作",
        "前文",
        temperature=0.45,
        stage="scene_writing",
    )
    assert response.text == "船靠岸了。\n"
    assert fake.calls[0][3] is True
    assert '"prose"' in fake.calls[0][0]


def test_cli_refuses_real_dispatch_without_an_authority_binder(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.delenv("NOVEL_FORGE_V2_REQUEST_BINDER", raising=False)
    monkeypatch.setenv("NOVEL_FORGE_ENVIRONMENT", "production")
    store = InMemoryStoryStore(tmp_path / "workspace")
    assert main(["plan", BOOK, "1"], store=store) == 1
    assert "NOVEL_FORGE_V2_REQUEST_BINDER" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (
            ["init", BOOK, "brief.md", "--style-anchor", "style.md"],
            {"brief_path": Path("brief.md"), "style_anchor": Path("style.md")},
        ),
        (["plan", BOOK, "1"], {"chapter_no": 1}),
        (
            ["draft", BOOK, "2", "--from-scene", "3", "--auto"],
            {"chapter_no": 2, "from_scene": 3, "auto": True},
        ),
        (
            ["patch-scene", BOOK, "2", "3", "--cascade"],
            {"scene_no": 3, "cascade": True},
        ),
        (["finalize", BOOK, "2"], {"chapter_no": 2}),
        (["run", BOOK, "3", "--auto"], {"chapter_no": 3, "auto": True}),
        (["rollback", BOOK, "--to-chapter", "1"], {"to_chapter": 1}),
        (
            ["export", BOOK, "out", "--accepted-workspaces", "accepted.json"],
            {"out_dir": Path("out"), "accepted_workspaces": Path("accepted.json")},
        ),
    ],
)
def test_parser_commands(arguments, expected):
    args = make_parser().parse_args(["--workspace", "library", *arguments])
    assert (args.command, args.book_id, args.workspace) == (
        arguments[0],
        BOOK,
        Path("library"),
    )
    assert {key: getattr(args, key) for key in expected} == expected


def test_cli_dispatches_local_provider_by_stage_without_binder(monkeypatch):
    from novel_forge.v2 import cli

    monkeypatch.delenv("NOVEL_FORGE_V2_REQUEST_BINDER", raising=False)
    monkeypatch.setenv("NOVEL_FORGE_ENVIRONMENT", "development")
    monkeypatch.setenv("NOVEL_FORGE_PLANNING_PROVIDER", "deepseek")
    monkeypatch.setenv("NOVEL_FORGE_MODEL_PROVIDER", "openai")
    builds = []
    calls = []

    def build_local_provider(provider):
        builds.append(provider)
        return provider

    class Adapter:
        def __init__(self, provider, *, store):
            self.provider = provider

        def complete(self, system, user, *, temperature, json_mode, stage):
            calls.append((self.provider, temperature, json_mode, stage))
            return LLMResponse("原样正文", "test", 1, 1, 2)

    monkeypatch.setattr(cli, "build_local_provider", build_local_provider)
    monkeypatch.setattr(cli, "ExistingProviderLLMAdapter", Adapter)
    client = _StageProviderClient(InMemoryStoryStore())
    client.complete(
        "规划", "前文", temperature=0.45, json_mode=True, stage="story_planning"
    )
    result = client.complete("写作", "前文", temperature=0.85, stage="scene_writing")
    client.complete("精修", "前文", temperature=0.35, stage="prose_polishing")
    assert result.text == "原样正文"
    assert calls == [
        ("deepseek", 0.45, True, "story_planning"),
        ("openai", 0.85, False, "scene_writing"),
        ("openai", 0.35, False, "prose_polishing"),
    ]
    assert builds == ["deepseek", "openai"]
