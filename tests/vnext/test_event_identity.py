import json

from novel_forge.v2.llm_port import FakeLLMClient
from novel_forge.v2.storage import InMemoryStoryStore
from novel_forge.vnext import (
    BackPatchEngine,
    ChapterBeatSpec,
    DaemonProfile,
    InMemoryVNextStore,
    VolumeCompiler,
    VolumeRoadmap,
    WorldReplayEngine,
)


def _compile(tmp_path, blueprint, ast, base, *, daemons=(), moves=()):
    for chapter in ast.chapters:
        scene = chapter.scenes[0]
        scene.physical_blocking = "把账本推到秤旁。"
        scene.exit_physical_state = "账本留在案上。"
        scene.key_dialogue_beats = ["先称。", "记在这里。"]
        chapter.scenes.extend(
            scene.model_copy(update={"scene_no": number, "events": []})
            for number in (2, 3)
        )
    roadmap = VolumeRoadmap(
        volume_no=1,
        chapter_start=1,
        chapter_end=ast.chapter_end,
        strategy_label="查验",
        chapters=[
            ChapterBeatSpec(
                chapter_no=chapter.chapter_no,
                working_title=chapter.title,
                chapter_mode="escalation",
                core_conflict="结算",
                payoff_tier="micro_win",
                key_turn="查账",
            )
            for chapter in ast.chapters
        ],
    )
    fake = FakeLLMClient(
        responses_by_stage={
            "vnext_pass1_chapter_ir": [
                chapter.model_dump_json() for chapter in ast.chapters
            ],
            "vnext_daemon": list(moves),
        }
    )
    store = InMemoryVNextStore()
    compiler = VolumeCompiler(
        store,
        InMemoryStoryStore(),
        fake,
        blueprint,
        tmp_path,
        daemons=list(daemons),
    )
    result, _, _ = compiler.run_pass1_forward_ir(1, roadmap, base)
    assert (
        len([call for call in fake.calls if call[-1] == "vnext_pass1_chapter_ir"])
        == ast.chapter_end
    )
    assert store.get_volume_replay_report(ast.book_id, 1, 1).is_clean
    return result, store


def test_two_daemons_copy_template_and_both_events_reach_chapter_four(
    tmp_path,
    tide_blueprint,
    slice2_volume,
    make_event,
):
    ast, base = slice2_volume(4)
    base.actors["CHAR-02"] = base.actors["CHAR-03"].model_copy(
        update={"actor_id": "CHAR-02", "name": "矿吏"}
    )
    host_id = "dm:daemon%3ACHAR-02:ch3_to_4:a1:1"
    ast.chapters[3].events = [
        make_event(
            "ADVANCE_CLOCK", {"elapsed_days_delta": 1}, event_id=host_id, chapter=4
        )
    ]
    profiles = [
        DaemonProfile(daemon_id=f"daemon:{actor}", actor_id=actor)
        for actor in ("CHAR-02", "CHAR-03")
    ]
    moves = [
        json.dumps(
            {
                "execute_at_chapter": 4,
                "visibility": "COVERT_OFFSCREEN",
                "rationale": "留下痕迹",
                "observable_tell": "台面有灰。",
                "planned_events": [
                    make_event(
                        "PLANT_LATENT_CLUE",
                        {"clue_id": f"clue-{index}", "surface_desc": "台面有灰"},
                        event_id="turn-4-a",
                        chapter=4,
                        origin="OFF_SCREEN_DAEMON",
                    ).model_dump(mode="json")
                ],
            },
            ensure_ascii=False,
        )
        for index in (1, 2)
    ]
    result, store = _compile(
        tmp_path, tide_blueprint, ast, base, daemons=profiles, moves=moves
    )
    offscreen = result.chapters[3].offscreen_events
    assert [event.event_id for event in offscreen] == [
        host_id,
        "dm:daemon%3ACHAR-03:ch3_to_4:a1:1",
    ]
    assert result.chapters[3].events[0].event_id == f"{host_id}~2"
    turns = store.list_daemon_turns(ast.book_id, 1, 1)
    assert [turn.decision.status for turn in turns] == ["ACCEPTED_OFFSCREEN"] * 2
    assert [turn.planned_events[0].event_id for turn in turns] == [
        event.event_id for event in offscreen
    ]


def test_later_chapter_and_separate_scenes_can_reuse_event_id_without_retry(
    tmp_path,
    tide_blueprint,
    slice2_volume,
    make_event,
):
    ast, base = slice2_volume(2)
    for number in (1, 2):
        ast.chapters[number - 1].scenes[0].events = [
            make_event(
                "ADVANCE_CLOCK",
                {"elapsed_days_delta": 1},
                event_id="repeat",
                operation_id=f"travel-{number}-first",
                chapter=number,
                seq=1,
            )
        ]
    ast.chapters[1].events = [
        make_event(
            "ADVANCE_CLOCK",
            {"elapsed_days_delta": 1},
            event_id="repeat",
            operation_id="travel-2-second",
            chapter=2,
            seq=2,
        )
    ]
    result, store = _compile(tmp_path, tide_blueprint, ast, base)
    assert [
        event.event_id for c in result.chapters for event in c.ordered_events()
    ] == [
        "repeat",
        "repeat~2",
        "repeat~3",
    ]
    replay = store.get_volume_replay_report(ast.book_id, 1, 1)
    assert replay.final_state.clock.elapsed_days == base.clock.elapsed_days + 3


def test_t1_claims_fresh_event_ids_and_keeps_timeline_and_directive_aligned(
    slice2_volume,
    make_patch,
    make_event,
):
    ast, base = slice2_volume(
        3,
        events={
            3: [
                make_event(
                    "ADVANCE_CLOCK",
                    {"elapsed_days_delta": 1},
                    event_id="plant",
                    chapter=3,
                ),
            ]
        },
    )
    directive = make_patch(
        "seed",
        target=1,
        origin=3,
        tier="T1_LATENT_ENTITY",
        events=[
            make_event(
                "PLANT_LATENT_CLUE",
                {"clue_id": f"trace-{n}", "surface_desc": "灰线"},
                event_id="plant",
                seq=n,
            )
            for n in (1, 2)
        ],
    )
    updated, report = BackPatchEngine(WorldReplayEngine()).apply_directives(
        ast, base, [directive]
    )
    assert report.applied_count == 1 and report.final_replay_report.is_clean
    scene = updated.chapters[0].scenes[0]
    assert [event.event_id for event in scene.events] == ["plant~2", "plant~3"]
    assert [
        event.event_id for event in scene.back_patch_directives[0].emitted_events
    ] == ["plant~2", "plant~3"]
    assert updated.chapters[2].ordered_events()[0].event_id == "plant"
    assert [event.event_id for event in directive.emitted_events] == ["plant", "plant"]
