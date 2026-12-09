from pathlib import Path

import pytest

from novel_forge.vnext import (
    ActorState,
    ChapterIR,
    LatentClue,
    PropRecord,
    SceneIR,
    VolumeAST,
    WorldEngine,
    WorldReplayEngine,
    WorldState,
    bootstrap_world_from_blueprint,
    epistemic_key,
)
from novel_forge.vnext.world_engine import elaborate_chapter_ir


@pytest.mark.parametrize(
    ("fact_id", "stance", "content", "expected"),
    [
        ("GT-01", "TRUE_KNOWN", "同义转述", []),
        ("GT-01", "TRUE_KNOWN", "", []),
        ("unregistered", "TRUE_KNOWN", "转述", ["INVALID_EVENT_PAYLOAD"]),
        ("GT-01", "MISLED", " ", ["INVALID_EVENT_PAYLOAD"]),
        ("GT-01", "SUSPECTED", "", ["INVALID_EVENT_PAYLOAD"]),
    ],
)
def test_true_known_uses_registered_authority(
    tide_blueprint, make_event, fact_id, stance, content, expected
):
    state = bootstrap_world_from_blueprint(tide_blueprint)
    state.revealed_truths["GT-01"] = 1
    event = make_event(
        "SET_BELIEF",
        {
            "holder_id": "CHAR-01",
            "fact_id": fact_id,
            "stance": stance,
            "believed_content": content,
        },
    )
    assert [item.code for item in WorldEngine.apply_event(state, event)] == expected
    if expected:
        assert not state.epistemic_edges
    else:
        edge = state.epistemic_edges[epistemic_key("CHAR-01", fact_id)]
        assert edge.believed_content == (content or state.facts[fact_id])


def _replay(world, chapter):
    return WorldReplayEngine.replay_volume(
        world,
        VolumeAST(
            book_id=world.book_id,
            volume_no=1,
            base_world_chapter=world.as_of_chapter,
            chapters=[chapter],
        ),
    )


@pytest.mark.parametrize(
    ("source", "cast", "expected"),
    [
        ("CHAR-01", ["CHAR-01", "CHAR-03"], []),
        ("CHAR-03", ["CHAR-01", "CHAR-03"], ["PROP_OWNERSHIP_CONFLICT"]),
        ("CHAR-01", ["CHAR-01"], ["PROP_OWNERSHIP_CONFLICT"]),
    ],
)
def test_cast_entry_sync_preserves_ownership_and_presence(
    tide_blueprint, make_event, source, cast, expected
):
    world = bootstrap_world_from_blueprint(tide_blueprint)
    world.actors["CHAR-03"].location = "潮仓" if len(cast) == 2 else "同一地点"
    event = make_event(
        "TRANSFER_PROP",
        {"prop_id": "PROP-SEAL", "from_holder_id": source, "to_holder_id": "CHAR-03"},
    )
    chapter = ChapterIR(
        chapter_no=1,
        scenes=[
            SceneIR(
                scene_no=1,
                cast_ids=cast,
                pov_char_id="CHAR-01",
                location="同一地点",
                events=[event],
            ),
        ],
    )
    result = _replay(world, chapter)
    assert [item.code for item in result.violations] == expected
    assert result.final_state.props["PROP-SEAL"].holder_id == (
        "CHAR-01" if expected else "CHAR-03"
    )
    assert result.final_state.actors["CHAR-01"].location == "同一地点"


def test_calibrated_chapter_five_elaboration_replays_without_violations():
    fixture = Path(__file__).with_name("fixtures") / "chi_sha_cal01_chapter05.json"
    chapter = ChapterIR.model_validate_json(fixture.read_text(encoding="utf-8"))
    world = WorldState(
        book_id="calibration-archive",
        as_of_chapter=4,
        actors={
            "CHAR-01": ActorState(
                actor_id="CHAR-01", name="炉工", location="值房", region="灰炉坊"
            ),
            "CHAR-02": ActorState(
                actor_id="CHAR-02", name="矿吏", location="收货棚", region="灰炉坊"
            ),
        },
        props={
            prop: PropRecord(prop_id=prop, name=name, holder_id=holder, region="灰炉坊")
            for prop, name, holder in [
                ("PROP-01", "火尺", "CHAR-01"),
                ("PROP-02", "账册", "CHAR-01"),
                ("PROP-03", "木牌", "CHAR-02"),
            ]
        },
        resources={"CHAR-01": {"灵石": 40}},
        facts={"TRUTH-03": "矿吏少报了实重。"},
        latent_clues={
            "CLUE-CH04-02": LatentClue(
                clue_id="CLUE-CH04-02",
                surface_desc="漆灰",
                fact_id="TRUTH-03",
            )
        },
    )
    unchanged = chapter.model_dump_json()
    assert not _replay(world, chapter).is_clean
    expanded = elaborate_chapter_ir(chapter, world)
    assert chapter.model_dump_json() == unchanged
    assert elaborate_chapter_ir(expanded, world) == expanded
    generated = [
        event for event in expanded.ordered_events() if event.op == "ADVANCE_CLOCK"
    ]
    assert [
        (event.scene_no, event.payload["elapsed_days_delta"]) for event in generated
    ] == [(1, 1), (3, 1)]
    report = _replay(world, expanded)
    assert report.is_clean and report.violations == []
    state = report.final_state
    assert state.clock.elapsed_days == 2
    assert state.props["PROP-02"].holder_id == "CHAR-02"
    assert state.props["PROP-03"].location == "称重棚火盆"
    assert (
        state.epistemic_edges[epistemic_key("CHAR-01", "TRUTH-03")].believed_content
        == "旧称上的短斤记录对上了。"
    )


def test_elaboration_preserves_existing_clock_and_in_scene_teleport(
    tide_blueprint, make_event
):
    world = bootstrap_world_from_blueprint(tide_blueprint)
    world.actors["CHAR-01"].region = "北港"
    chapter = ChapterIR(
        chapter_no=1,
        scenes=[
            SceneIR(
                scene_no=1,
                cast_ids=["CHAR-01"],
                pov_char_id="CHAR-01",
                region="南港",
                location="南港仓",
                events=[
                    make_event("ADVANCE_CLOCK", {"elapsed_days_delta": 2}),
                    make_event(
                        "MOVE_ACTOR",
                        {"location": "东港仓"},
                        actor_id="CHAR-01",
                        region="东港",
                        seq=1,
                    ),
                ],
            ),
        ],
    )
    assert elaborate_chapter_ir(chapter, world) == chapter
    for candidate in (chapter, elaborate_chapter_ir(chapter, world)):
        replay = _replay(world, candidate)
        assert [item.code for item in replay.violations] == ["SPATIAL_TELEPORT"]
        assert replay.final_state.clock.elapsed_days == world.clock.elapsed_days + 2
        assert replay.final_state.actors["CHAR-01"].region == "南港"
