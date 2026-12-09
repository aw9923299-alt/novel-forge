import json
from pathlib import Path

import pytest

from novel_forge.v2.llm_port import (
    FakeLLMClient,
    ProviderOutputTruncated,
    _active_trace,
)
from novel_forge.v2.prompts import DEFAULT_PROMPTS as V2_PROMPTS
from novel_forge.v2.storage import InMemoryStoryStore
from novel_forge.vnext import (
    BackPatchEngine,
    DirectorState,
    InMemoryVNextStore,
    WorldReplayEngine,
)
from novel_forge.vnext.rendering import VolumeRenderer
from novel_forge.vnext.prompting import DEFAULT_PROMPTS as VNEXT_PROMPTS


def _render(tmp_path, blueprint, ast, base, fake):
    for chapter in ast.chapters:
        chapter.lifecycle = "LOCKED_IR"
        count = 4 if chapter.chapter_no == 2 else 3
        chapter.scenes.extend(
            chapter.scenes[0].model_copy(update={"scene_no": number})
            for number in range(2, count + 1)
        )
    store, story = InMemoryVNextStore(), InMemoryStoryStore(tmp_path)
    fake.bound_store = story
    store.save_volume_compilation(
        ast, WorldReplayEngine.replay_volume(base, ast, blueprint)
    )
    director = DirectorState(book_id=ast.book_id, volume_no=1)
    renderer = VolumeRenderer(store, story, fake, blueprint, tmp_path)
    return renderer.render(ast, base, director, None, None, True), story


def test_chapter_two_writer_blinds_authority_and_paraphrases_but_auditor_retains_them(
    tmp_path,
    tide_blueprint,
    slice2_volume,
):
    truth = tide_blueprint.ground_truths[0]
    truth.truth_id = "TRUTH-02"
    truth.reveal_window_start = truth.reveal_window_end = 6
    truth.truth = "陆清河早年签发的废炉核销印与周烈私吞精矿用的火漆暗记同源。"
    ast, base = slice2_volume(2)
    base.props["PROP-SEAL"].condition = "完好，印文与周烈火漆暗记同源"
    chapter = ast.chapters[1]
    chapter.goal = "交丹取回木牌。周烈的火漆与核销印纹路相似。"
    chapter.ending_hook = "印纹跟周烈的火漆一个路数，这账不干净。"
    chapter.scenes[0].turn = "沈砚接过核销单，认出印纹与周烈火漆同源。"
    chapter.scenes[0].key_dialogue_beats = ["纹同火漆。", "先合上账册。"]
    chapter.scenes[0].physical_blocking = "他把铜尺压到账页上。"
    lines = [
        "渔人垂钓。",
        "盐车过桥。",
        "门口积雨。",
        "有人递上木牌。",
        "指尖沾着砂粒。",
        "掌心贴上炉壁。",
        "灯芯在风中摇晃。",
    ]

    class StoreBoundClient(FakeLLMClient):
        def complete(self, system, user, **options):
            assert _active_trace.get().store is self.bound_store
            return super().complete(system, user, **options)

    client = StoreBoundClient(
        responses_by_stage={
            "scene_writing": lines,
            "prose_polishing": lines,
            "continuity_audit": ['{"issues":[]}', '{"issues":[]}'],
        }
    )
    rendered, _ = _render(tmp_path, tide_blueprint, ast, base, client)
    assert rendered.rendered_chapters == [1, 2]
    prompts = [call[1] for call in client.calls if call[-1] == "scene_writing"][-4:]
    for prompt in prompts:
        assert all(
            secret not in prompt
            for secret in [
                "TRUTH-02",
                truth.truth,
                "纹同火漆",
                "火漆一个路数",
                "印纹与周烈火漆同源",
            ]
        )
    assert "把铜尺压到账页上" in prompts[0]
    auditor_prompt = [
        call[1] for call in client.calls if call[-1] == "continuity_audit"
    ][-1]
    assert truth.truth in auditor_prompt and "TRUTH-02" in auditor_prompt


@pytest.mark.parametrize("include_scene4_issue", [True, False])
def test_scene_three_repair_is_scene_fours_new_handoff(
    tmp_path,
    tide_blueprint,
    slice2_volume,
    include_scene4_issue,
):
    ast, base = slice2_volume(2)
    issue3 = {
        "severity": "critical_continuity",
        "category": "视角越界",
        "scene_no": 3,
        "excerpt": "他说：“两处印记出自同一枚铜印。”",
        "suggestion": "删掉判断。只记印记边沿的缺口。",
    }
    issue4 = {
        "severity": "critical_continuity",
        "category": "视角越界",
        "scene_no": 4,
        "excerpt": "两处印记出自同一枚铜印。",
        "suggestion": "将原结论改成待查记号。",
    }
    lines = [
        "芦苇折向岸边。",
        "渔舟越过堤口。",
        "麻绳横在窗前。",
        "账房点灯。",
        "铜尺搁在案头。",
        "他说：“两处印记出自同一枚铜印。”",
        "两处印记出自同一枚铜印。他合起册页。",
    ]
    replacement3 = "印记边沿有个缺口。他在新笺上留了一笔。"
    replacement4 = "他把新笺夹进册页。"
    initial = [issue4, issue3] if include_scene4_issue else [issue3]
    fake = FakeLLMClient(
        responses_by_stage={
            "scene_writing": lines,
            "scene_patching": [replacement3, replacement4],
            "prose_polishing": [*lines, replacement3, replacement4],
            "continuity_audit": [
                '{"issues":[]}',
                json.dumps({"issues": initial}, ensure_ascii=False),
                '{"issues":[]}',
            ],
        }
    )
    rendered, story = _render(tmp_path, tide_blueprint, ast, base, fake)
    assert rendered.volume_ast.chapters[1].lifecycle == "RENDERED_PROSE"
    third, fourth = [call[1] for call in fake.calls if call[-1] == "scene_patching"]
    assert "以下原句存在硬伤" in third and issue3["excerpt"] in third
    assert "只记印记边沿的缺口" in third
    assert replacement3 in fourth
    assert [draft.version for draft in story.get_scene_drafts(ast.book_id, 2)] == [
        1,
        1,
        2,
        2,
    ]


def test_duplicate_latent_clue_creates_safe_new_plant_and_keeps_payoff_link(
    tide_blueprint,
    slice2_volume,
    make_patch,
    make_event,
):
    initial = make_event(
        "PLANT_LATENT_CLUE", {"clue_id": "seeded", "surface_desc": "旧裂纹"}
    )
    ast, base = slice2_volume(3, events={1: [initial]})
    patch = make_patch(
        "patch-cal04",
        origin=3,
        target=1,
        tier="T1_LATENT_ENTITY",
        setup_ids=["seeded"],
        events=[
            make_event(
                "PLANT_LATENT_CLUE",
                {"clue_id": "seeded", "surface_desc": "裂纹中有新灰"},
            )
        ],
    )
    compiled, report = BackPatchEngine(WorldReplayEngine()).apply_directives(
        ast, base, [patch], tide_blueprint
    )
    assert report.applied_count == 1 and report.final_replay_report.is_clean
    final = report.final_replay_report.final_state
    assert final.latent_clues["seeded"].surface_desc == "旧裂纹"
    assert final.latent_clues["seeded~2"].surface_desc == "裂纹中有新灰"
    assert compiled.foreshadowing_edges[0].setup_ids == ["seeded", "seeded~2"]
    installed = next(
        e for e in compiled.chapters[0].ordered_events() if e.origin == "BACK_PATCH"
    )
    assert "seeded" not in installed.entity_refs and "seeded~2" in installed.entity_refs


def test_pass4_auditor_uses_vnext_rubric_on_initial_and_retry_calls(
    tmp_path,
    tide_blueprint,
    slice2_volume,
):
    ast, base = slice2_volume(1)
    original_path = Path(V2_PROMPTS) / "auditor_system.md"
    original = original_path.read_bytes()
    rubric = (VNEXT_PROMPTS / "auditor_system.md").read_text(encoding="utf-8").strip()
    lines = ["渡船靠岸。", "老渔人收起钓线。", "窗格投下窄影。"]

    class TruncateOnce(FakeLLMClient):
        truncated = False

        def complete(self, system, user, *, temperature, json_mode=False, stage=""):
            if stage == "continuity_audit" and not self.truncated:
                self.truncated = True
                self.calls.append((system, user, temperature, json_mode, stage))
                raise ProviderOutputTruncated()
            return super().complete(
                system,
                user,
                temperature=temperature,
                json_mode=json_mode,
                stage=stage,
            )

    fake = TruncateOnce(
        responses_by_stage={
            "scene_writing": lines,
            "prose_polishing": lines,
            "continuity_audit": ['{"issues":[]}'],
        }
    )
    rendered, _ = _render(tmp_path, tide_blueprint, ast, base, fake)
    assert rendered.rendered_chapters == [1]
    initial, retry = [call for call in fake.calls if call[-1] == "continuity_audit"]
    assert all(
        call[0].startswith(rubric) and "### 场景 3" in call[1]
        for call in (initial, retry)
    )
    assert "上次输出未完成" in retry[0]
    assert original_path.read_bytes() == original


def test_pass4_repairs_three_reported_scenes_in_order_and_reaudits(
    tmp_path,
    tide_blueprint,
    slice2_volume,
):
    ast, base = slice2_volume(2)
    opening = ["渡船停在水边。", "石阶有薄霜。", "仓门合上。", "铜尺横在窗前。"]
    faulty = ["折角页朝外。", "旁人暗自盘算。", "抽错了沾墨的那页。"]
    replacements = [
        "折角压回册内。",
        "他看见对面的人叩了两下案面。",
        "编号栏洇墨的页被平码在桌角。",
    ]
    initial = [
        {
            "severity": "critical_continuity",
            "category": category,
            "scene_no": n,
            "excerpt": excerpt,
            "suggestion": guidance,
        }
        for n, excerpt, category, guidance in zip(
            (2, 3, 4),
            faulty,
            ("收官未兑现", "pov_boundary", "收官未兑现"),
            ("把折角页翻回原处。", "只写可见的手势。", "把编号栏洇墨页放在桌角。"),
            strict=True,
        )
    ]
    initial.reverse()
    lines = opening + faulty
    fake = FakeLLMClient(
        responses_by_stage={
            "scene_writing": lines,
            "prose_polishing": lines + replacements,
            "scene_patching": replacements,
            "continuity_audit": [
                '{"issues":[]}',
                json.dumps({"issues": initial}, ensure_ascii=False),
                '{"issues":[]}',
            ],
        }
    )
    rendered, story = _render(tmp_path, tide_blueprint, ast, base, fake)
    repairs = [call[1] for call in fake.calls if call[-1] == "scene_patching"]
    assert len(repairs) == 3
    for i, (prompt, excerpt) in enumerate(zip(repairs, faulty, strict=True)):
        assert "以下原句存在硬伤" in prompt and excerpt in prompt
        if i:
            assert replacements[i - 1] in prompt
    assert [draft.version for draft in story.get_scene_drafts(ast.book_id, 2)] == [
        1,
        2,
        2,
        2,
    ]
    assert rendered.volume_ast.chapters[1].lifecycle == "RENDERED_PROSE"
    recheck = [call[1] for call in fake.calls if call[-1] == "continuity_audit"][-1]
    assert all(prose in recheck for prose in replacements)


def test_pass4_does_not_commit_when_audit_is_unavailable(
    tmp_path, tide_blueprint, slice2_volume
):
    ast, base = slice2_volume(1)
    lines = ["渡船靠岸。", "老渔人收起钓线。", "窗格投下窄影。"]
    fake = FakeLLMClient(
        responses_by_stage={
            "scene_writing": lines,
            "prose_polishing": lines,
            "continuity_audit": ['{"issues":[{"severity":"invalid"}]}'],
        }
    )
    with pytest.raises(ValueError, match="正文终检不可用"):
        _render(tmp_path, tide_blueprint, ast, base, fake)
