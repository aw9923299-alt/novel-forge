import json

import pytest

from novel_forge.vnext import ChapterIR, VolumeAST, WorldReplayEngine
from novel_forge.vnext.prompting import parse_output, validation_detail
from novel_forge.vnext.volume_compiler import _GeneratedChapter


def _mirrored_output(make_event):
    event = make_event(
        "ADVANCE_CLOCK", {"elapsed_days_delta": 1}, event_id="calibration-clock"
    ).model_dump(mode="json")
    return {
        "chapter_no": 1,
        "events": [event],
        "scenes": [
            {
                "scene_no": 1,
                "pov_char_id": "CHAR-01",
                "cast_ids": ["CHAR-01"],
                "events": [event],
            }
        ],
    }


def test_identical_scoped_event_mirror_is_executed_once(slice2_volume, make_event):
    ast, base = slice2_volume(1)
    payload = _mirrored_output(make_event)
    with pytest.raises(ValueError, match="event sequence must be unique"):
        parse_output(json.dumps(payload), ChapterIR)
    chapter = parse_output(json.dumps(payload), _GeneratedChapter)
    assert not chapter.events
    assert [event.scene_no for event in chapter.ordered_events()] == [1]
    ast = VolumeAST(book_id=ast.book_id, volume_no=1, chapters=[chapter])
    replay = WorldReplayEngine.replay_volume(base, ast)
    assert replay.is_clean
    assert replay.final_state.clock.elapsed_days == base.clock.elapsed_days + 1


def test_conflicting_event_mirrors_keep_the_exact_validation_feedback(make_event):
    payload = _mirrored_output(make_event)
    payload["events"] = [{**payload["events"][0], "payload": {"elapsed_days_delta": 2}}]
    with pytest.raises(ValueError) as failure:
        parse_output(json.dumps(payload), _GeneratedChapter)
    assert (
        "calibration-clock conflicts between chapter and scene events"
        in validation_detail(failure.value)
    )


@pytest.mark.parametrize("placement", ["scene", "chapter"])
def test_flattened_operation_payload_preserves_values_and_replay_guards(
    slice2_volume, make_event, placement
):
    ast, base = slice2_volume(1)
    event = make_event(
        "MUTATE_RESOURCE",
        {"owner_id": "CHAR-01", "resource_key": "salt", "delta": -99},
        event_id="flat-resource",
    ).model_dump(mode="json")
    event.update(event.pop("payload"))
    data = {
        "chapter_no": 1,
        "scenes": [{"scene_no": 1, "pov_char_id": "CHAR-01", "cast_ids": ["CHAR-01"]}],
    }
    parent = data["scenes"][0] if placement == "scene" else data
    parent["events"] = [event]
    chapter = parse_output(json.dumps(data), _GeneratedChapter)
    (normalized,) = chapter.ordered_events()
    assert normalized.payload == {
        "owner_id": "CHAR-01",
        "resource_key": "salt",
        "delta": -99,
    }
    replay = WorldReplayEngine.replay_volume(
        base, VolumeAST(book_id=ast.book_id, volume_no=1, chapters=[chapter])
    )
    assert [violation.code for violation in replay.violations] == [
        "INSUFFICIENT_RESOURCE"
    ]
    assert replay.final_state.resources == base.resources


def test_flattened_payload_with_unrecognized_fields_is_rejected(make_event):
    payload = _mirrored_output(make_event)
    event = payload["scenes"][0]["events"][0]
    event.update(event.pop("payload"))
    event["invented_field"] = "unchecked"
    with pytest.raises(ValueError, match="invented_field"):
        parse_output(json.dumps(payload), _GeneratedChapter)
