import json

import pytest

from novel_forge.v2.llm_port import FakeLLMClient
from novel_forge.v2.storage import InMemoryStoryStore
from novel_forge.vnext import (
    BackPatchEngine,
    ChapterBeatSpec,
    ChapterCompilationError,
    DaemonArbitrator,
    DaemonProfile,
    DaemonRuntime,
    DirectorState,
    FogOfWarProjector,
    ForeshadowingCompiler,
    InMemoryVNextStore,
    VolumeCompiler,
    VolumeDiagnosticScanner,
    VolumeRoadmap,
    WorldReplayEngine,
    export_director_review,
)
from novel_forge.vnext.rendering import VolumeRenderer


@pytest.mark.parametrize("repeat_rejection", [False, True])
def test_targeted_scene_repair_commits_prior_chapters_and_skips_completed(
    tmp_path,
    slice2_volume,
    tide_blueprint,
    make_patch,
    repeat_rejection,
):
    ast, base = slice2_volume(2)
    for chapter in ast.chapters:
        chapter.lifecycle = "LOCKED_IR"
        chapter.scenes.extend(
            chapter.scenes[0].model_copy(update={"scene_no": n}) for n in (2, 3)
        )
    secret = "暗纹证明陆清河是内应"
    chapter = ast.chapters[1]
    chapter.scenes[1].back_patch_directives = [
        make_patch("receipt", target=1, origin=2).model_copy(
            update={
                "insertion_instruction": "案角贴着一片凉灰。",
                "must_not_reveal": secret,
            }
        )
    ]
    issue = json.dumps(
        {
            "issues": [
                {
                    "severity": "critical_continuity",
                    "category": "提前剧透",
                    "scene_no": 2,
                    "excerpt": secret,
                    "suggestion": f"禁泄：{secret}。仅保留残片。",
                }
            ]
        },
        ensure_ascii=False,
    )
    clean = '{"issues":[]}'
    fake = FakeLLMClient(
        responses_by_stage={
            "scene_writing": [
                "潮水推开芦苇。",
                "账房熄了油灯。",
                "渔舟出了湾。",
                "铜秤压着红绳。",
                "沈砚捡起一块灰片。",
                "石阶浸了雨。",
            ],
            "scene_patching": ["沈砚拨掉灰片上的砂粒。", "沈砚把灰片搁回案上。"],
            "continuity_audit": [
                clean,
                issue,
                *([issue, issue] if repeat_rejection else [clean]),
            ],
            "prose_polishing": [
                "岸边的芦苇伏倒。",
                "账房灯芯暗下去。",
                "一只舟划出海湾。",
                "秤盘下伸出半寸红绳。",
                "他抹去灰片上的砂粒。",
                "雨点敲在石阶上。",
                "他抹去灰片上的砂粒，把碎砂扫到案边。",
                "灰片被他搁回案沿。",
            ],
        }
    )
    store, story = InMemoryVNextStore(), InMemoryStoryStore(tmp_path)
    store.save_volume_compilation(
        ast, WorldReplayEngine.replay_volume(base, ast, tide_blueprint)
    )
    director = DirectorState(book_id=ast.book_id, volume_no=1)
    renderer = VolumeRenderer(store, story, fake, tide_blueprint, tmp_path)
    if repeat_rejection:
        with pytest.raises(ValueError, match="第 2 章正文定向重写后复审未通过"):
            renderer.render(ast, base, director, None, None, True)
    else:
        result = renderer.render(ast, base, director, None, None, True)
        assert result.rendered_chapters == [1, 2]
    head = store.get_volume_ast(ast.book_id, 1)
    assert head.chapters[0].lifecycle == "RENDERED_PROSE"
    assert head.chapters[1].lifecycle == (
        "LOCKED_IR" if repeat_rejection else "RENDERED_PROSE"
    )
    assert (
        store.get_volume_ast(ast.book_id, 1, ast.ast_revision + 1).chapters[1].lifecycle
        == "LOCKED_IR"
    )
    assert story.get_chapter_artifact(ast.book_id, 1).status == "committed"
    patches = [call for call in fake.calls if call[-1] == "scene_patching"]
    assert len(patches) == (2 if repeat_rejection else 1)
    assert all("删除这一场" in patch[1] and secret not in patch[1] for patch in patches)
    assert [draft.version for draft in story.get_scene_drafts(ast.book_id, 2)] == [
        1,
        3 if repeat_rejection else 2,
        1,
    ]
    assert len([call for call in fake.calls if call[-1] == "continuity_audit"]) == (
        4 if repeat_rejection else 3
    )
    before = len(fake.calls)
    assert (
        renderer.render(head, base, director, [1], None, True).rendered_chapters == []
    )
    assert len(fake.calls) == before
    pairs = (tmp_path / ast.book_id / "training_pairs.jsonl").read_text(
        encoding="utf-8"
    )
    assert len(pairs.splitlines()) == (3 if repeat_rejection else 6)


def test_daemon_retries_with_field_path_and_admits_flat_payload(
    slice2_volume,
    tide_blueprint,
):
    ast, world = slice2_volume(6)
    world.as_of_chapter = 3
    world.resources["CHAR-03"] = {"炭": 5}
    profile = DaemonProfile(daemon_id="rival", actor_id="CHAR-03")
    flat = {
        "event_id": "CH4-E02",
        "chapter_no": 4,
        "seq_in_chapter": 1,
        "origin": "OFF_SCREEN_DAEMON",
        "op": "MUTATE_RESOURCE",
        "owner_id": "CHAR-03",
        "resource_key": "炭",
        "delta": -1,
    }
    reply = {
        "type": "json_object",
        "execute_at_chapter": 4,
        "visibility": "COVERT_OFFSCREEN",
        "rationale": "催缴配额",
        "observable_tell": "炭筐被搬空一角。",
    }
    fake = FakeLLMClient(
        responses_by_stage={
            "vnext_daemon": [
                json.dumps(
                    {
                        **reply,
                        "planned_events": [
                            {
                                key: value
                                for key, value in flat.items()
                                if key != "seq_in_chapter"
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                json.dumps({**reply, "planned_events": [flat]}, ensure_ascii=False),
            ]
        }
    )
    store = InMemoryVNextStore()
    store.save_volume_compilation(ast)
    director = DirectorState(book_id=ast.book_id, volume_no=1)
    turns = DaemonRuntime(
        fake, FogOfWarProjector(), DaemonArbitrator(), store
    ).tick_after_chapter(ast, 3, world, director, [profile], tide_blueprint)
    assert [turn.decision.status for turn in turns] == [
        "REJECTED_INVALID",
        "ACCEPTED_OFFSCREEN",
    ]
    assert "planned_events.0.seq_in_chapter: Field required" in fake.calls[1][1]
    assert "controlled_resource_balances" in fake.calls[0][1]
    assert all(truth not in fake.calls[1][1] for truth in world.facts.values())
    assert director.pending_daemon_moves[0].planned_events[0].payload == {
        "owner_id": "CHAR-03",
        "resource_key": "炭",
        "delta": -1,
    }


def test_review_uses_canonical_motion_dialogue_and_exit(tmp_path, slice2_volume):
    ast, _ = slice2_volume(2)
    scene = ast.chapters[0].scenes[0]
    scene.physical_blocking = "杂役把铜尺伸到炉边。"
    scene.key_dialogue_beats = ["先停火。", "看铜尺。"]
    scene.exit_physical_state = "铜尺留在炉边。"
    path = export_director_review(ast, tmp_path)
    section = path.read_text(encoding="utf-8").split("## 5.", 1)[1]
    assert "动线 杂役把铜尺伸到炉边。" in section
    assert "对白 先停火。 / 看铜尺。" in section
    assert "退场 铜尺留在炉边。" in section


def test_pass1_rejects_missing_scene_motion(tmp_path, tide_blueprint, slice2_volume):
    ast, base = slice2_volume(1)
    chapter = ast.chapters[0]
    template = chapter.scenes[0]
    chapter.scenes = [
        template.model_copy(
            update={
                "scene_no": number,
                "physical_blocking": "" if number == 2 else "拨正铜尺。",
                "exit_physical_state": "铜尺留在案上。",
                "key_dialogue_beats": ["停火。", "看尺。"],
            }
        )
        for number in range(1, 4)
    ]
    roadmap = VolumeRoadmap(
        volume_no=1,
        chapter_start=1,
        chapter_end=1,
        strategy_label="查验",
        chapters=[
            ChapterBeatSpec(
                chapter_no=1,
                working_title="查验",
                chapter_mode="setup",
                core_conflict="失火",
                payoff_tier="micro_win",
                key_turn="验账",
            )
        ],
    )
    fake = FakeLLMClient(
        responses_by_stage={"vnext_pass1_chapter_ir": [chapter.model_dump_json()]}
    )
    compiler = VolumeCompiler(
        InMemoryVNextStore(),
        InMemoryStoryStore(tmp_path),
        fake,
        tide_blueprint,
        tmp_path,
        daemons=[],
    )
    with pytest.raises(
        ChapterCompilationError, match=r"scenes\[1\].*physical_blocking"
    ):
        compiler.run_pass1_forward_ir(1, roadmap, base, max_chapter_retries=0)


def test_volume_end_longline_exemption_and_same_chapter_patch_retry(
    slice2_volume,
    make_event,
    make_patch,
):
    final_plant = make_event(
        "PLANT_LATENT_CLUE",
        {
            "clue_id": "last-mark",
            "surface_desc": "木牌边缘有铜屑",
        },
        chapter=6,
    )
    ast, base = slice2_volume(6, events={6: [final_plant]})
    ast.chapters[-1].setup_ids_planted = ["last-hook"]
    ast.chapters[4].setup_ids_planted = ["earlier-hook"]
    assert [
        item.entity_id
        for item in VolumeDiagnosticScanner.scan(ast, base).items
        if item.code == "ORPHAN_SETUP"
    ] == ["earlier-hook"]
    invalid = make_patch("bad", origin=5, target=5)
    fake = FakeLLMClient(
        responses_by_stage={
            "vnext_back_patch": [
                json.dumps({"directives": [invalid.model_dump(mode="json")]}),
                '{"directives":[]}',
            ]
        }
    )
    result = ForeshadowingCompiler(
        fake, BackPatchEngine(WorldReplayEngine())
    ).compile_pass2(ast, base)
    assert [receipt.validation for receipt in result.call_receipts] == [
        "INVALID",
        "VALID",
    ]
    assert "target_chapter 必须严格小于 origin_chapter" in fake.calls[1][1]
    assert not result.batch_reports
