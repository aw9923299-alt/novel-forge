import json
from pathlib import Path

import pytest

from novel_forge.vnext.models import WorldEvent
from novel_forge.vnext.prompting import parse_output
from novel_forge.vnext.volume_compiler import _attach_offscreen, _GeneratedChapter


@pytest.fixture
def original_reply():
    return (Path(__file__).parent / "fixtures" / "pass1_ch05_012.json").read_text(
        encoding="utf-8"
    )


@pytest.fixture
def admitted_event(original_reply):
    (echo,) = json.loads(original_reply)["events"]
    return WorldEvent.model_validate(echo).model_copy(
        update={"event_id": "dm:daemon-char-03:ch4_to_5:a1:1", "seq_in_chapter": 0}
    )


def _admit(reply, due_events):
    return _attach_offscreen(
        parse_output(reply, _GeneratedChapter, context={"due_events": due_events}),
        due_events,
    )


def test_pass1_drops_an_exact_echo_from_the_original_chapter_five_reply(
    original_reply, admitted_event
):
    chapter = _admit(original_reply, [admitted_event])
    assert chapter.chapter_no == 5
    assert chapter.events == []
    assert chapter.offscreen_events == [admitted_event]
    assert (
        sum(event.origin == "OFF_SCREEN_DAEMON" for event in chapter.ordered_events())
        == 1
    )
    assert all(
        [event.event_id for event in scene.events]
        == [event["event_id"] for event in source["events"]]
        for scene, source in zip(
            chapter.scenes, json.loads(original_reply)["scenes"], strict=True
        )
    )


def test_pass1_drops_an_exact_echo_before_checking_timeline_order(
    original_reply, admitted_event
):
    reply = json.loads(original_reply)
    (echo,) = reply.pop("events")
    echo["seq_in_chapter"] = reply["scenes"][0]["events"][0]["seq_in_chapter"]
    reply["offscreen_events"] = [echo]

    chapter = _admit(json.dumps(reply), [admitted_event])
    assert chapter.offscreen_events == [admitted_event]
    assert chapter.scenes[0].events[0].seq_in_chapter == 1


@pytest.mark.parametrize(
    "change",
    [
        {"actor_id": "CHAR-02"},
        {"region": "外门灰炉坊"},
        {"scene_no": 1},
        {"preconditions": ["actor:CHAR-03.status==ALIVE"]},
        {"entity_refs": ["PROP-01"]},
        {"payload": {"clue_id": "unapproved-clue", "surface_desc": "柜门留痕"}},
    ],
)
def test_pass1_rejects_rewritten_offscreen_events(
    original_reply, admitted_event, change
):
    reply = json.loads(original_reply)
    reply["events"][0].update(event_id=admitted_event.event_id, **change)

    with pytest.raises(ValueError, match="does not match an admitted daemon event"):
        _admit(json.dumps(reply), [admitted_event])


def test_reworded_daemon_tell_keeps_only_the_host_event(original_reply, admitted_event):
    reply = json.loads(original_reply)
    reply["events"][0]["observable_tell"] = "柜门上留着血迹"
    chapter = _admit(json.dumps(reply), [admitted_event])
    assert chapter.offscreen_events == [admitted_event]
    assert chapter.events == []
    assert "柜门上留着血迹" not in [
        event.observable_tell for event in chapter.ordered_events()
    ]


def test_pass1_rejects_an_unscheduled_event(original_reply):
    with pytest.raises(ValueError, match="does not match an admitted daemon event"):
        _admit(original_reply, [])


def test_pass1_rejects_relabelling_an_admitted_event_as_on_screen(
    original_reply, admitted_event
):
    reply = json.loads(original_reply)
    reply["events"][0].update(event_id=admitted_event.event_id, origin="ON_SCREEN")

    with pytest.raises(ValueError, match="cannot emit admitted off-screen"):
        _admit(json.dumps(reply), [admitted_event])
