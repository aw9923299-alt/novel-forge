import json

import pytest

from novel_forge.v2.llm_port import FakeLLMClient
from novel_forge.v2.storage import InMemoryStoryStore
from novel_forge.vnext import DirectorState, InMemoryVNextStore, WorldReplayEngine
from novel_forge.vnext.lowering import (
    chapter_ir_to_v2_plan_and_skeleton,
    world_state_to_v2_ledger,
)
from novel_forge.vnext.models import ActorState
from novel_forge.vnext.rendering import VolumeRenderer
from novel_forge.vnext.volume_diagnostics import VolumeDiagnosticScanner


def _render(tmp_path, blueprint, ast, base, fake):
    for chapter in ast.chapters:
        chapter.lifecycle = "LOCKED_IR"
        chapter.scenes.extend(
            chapter.scenes[0].model_copy(update={"scene_no": n, "events": []})
            for n in range(2, 4)
            if n > len(chapter.scenes)
        )
    store, story = InMemoryVNextStore(), InMemoryStoryStore(tmp_path)
    store.save_volume_compilation(
        ast, WorldReplayEngine.replay_volume(base, ast, blueprint)
    )
    director = DirectorState(book_id=ast.book_id, volume_no=1)
    return VolumeRenderer(store, story, fake, blueprint, tmp_path).render(
        ast, base, director, None, None, True
    )


@pytest.mark.parametrize("shared_reference", ["cast", "prop", None])
def test_climax_repair_cascades_with_latest_polished_tail(
    tmp_path, tide_blueprint, slice2_volume, make_event, shared_reference
):
    ast, base = slice2_volume(6)
    chapter = ast.chapters[-1]
    chapter.chapter_mode = "volume_climax"
    common = chapter.scenes[0]
    chapter.scenes = [
        common.model_copy(update={"scene_no": number, "events": []})
        for number in range(1, 5)
    ]
    if shared_reference != "cast":
        base.actors["CHAR-02"] = ActorState(actor_id="CHAR-02", name="周烈")
        chapter.scenes[3].cast_ids = ["CHAR-02"]
        chapter.scenes[3].pov_char_id = "CHAR-02"
    if shared_reference == "prop":
        for number in (3, 4):
            chapter.scenes[number - 1].events = [
                make_event(
                    "ADVANCE_CLOCK",
                    {"elapsed_days_delta": 1},
                    chapter=6,
                    scene_no=number,
                    seq=number,
                    entity_refs=["PROP-04"],
                )
            ]
    # The IR settles the judgement. The fake prose below still defers it and needs repair.
    chapter.scenes[2].events.insert(
        0,
        make_event(
            "MUTATE_RESOURCE",
            {"owner_id": "CHAR-01", "resource_key": "salt", "delta": 1},
            chapter=6,
            scene_no=3,
            seq=2,
            event_id="award",
        ),
    )
    before = ["灰炉灭了火。"] * 15 + [
        "执事上堂。",
        "证物放在案前。",
        "案情后议。",
        "屏风后传来脚步。",
    ]
    repaired = ["印盒扣留堂上，裁决立刻生效。", "来人越过屏风。"]
    polished_third = "执事亲手把印盒扣在匣里。沈砚接过已经盖章的新凭据。"
    issue = {
        "severity": "critical_continuity",
        "category": "收官未兑现",
        "scene_no": 3,
        "excerpt": "案情后议。",
        "suggestion": "当场裁决手续并把印盒留在堂上。",
    }
    client = FakeLLMClient(
        responses_by_stage={
            "scene_writing": before,
            "scene_patching": repaired,
            "prose_polishing": [*before, polished_third, repaired[1]],
            "continuity_audit": [
                *['{"issues":[]}'] * 5,
                json.dumps({"issues": [issue]}, ensure_ascii=False),
                '{"issues":[]}',
            ],
        }
    )
    result = _render(tmp_path, tide_blueprint, ast, base, client)
    assert result.volume_ast.chapters[-1].lifecycle == "RENDERED_PROSE"
    prompts = [user for _, user, *_, stage in client.calls if stage == "scene_patching"]
    assert len(prompts) == (1 if shared_reference is None else 2)
    assert "案情后议。" in prompts[0]
    if shared_reference is not None:
        assert polished_third in prompts[1]
        assert "严禁重复前场已完成的交接/裁决动作" in prompts[1]
        assert "严禁违背前场刚确立的物件留存去向与人物退场位置" in prompts[1]


def test_writer_anchors_each_characters_entry_status(
    tmp_path, tide_blueprint, slice2_volume, make_event
):
    injury = make_event(
        "ACTOR_STATUS",
        {"actor_id": "CHAR-03", "status": "INJURED"},
        actor_id="CHAR-03",
    )
    ast, base = slice2_volume(2, events={1: [injury]})
    base.actors["CHAR-03"].name = "老杂役"
    ast.chapters[1].scenes[0].cast_ids = ["CHAR-01"]
    director = DirectorState(book_id=ast.book_id, volume_no=1)
    final = WorldReplayEngine.replay_volume(base, ast, tide_blueprint).final_state
    ledger = world_state_to_v2_ledger(final, director, tide_blueprint)
    assert ledger.characters["CHAR-01"].status == "alive"
    assert ledger.characters["CHAR-03"].status == "injured"
    client = FakeLLMClient(
        responses_by_stage={
            "scene_writing": ["老杂役退到门边。"] * 3 + ["沈砚推开房门。"] * 3,
            "prose_polishing": ["老杂役退到门边。"] * 3 + ["沈砚推开房门。"] * 3,
            "continuity_audit": ['{"issues":[]}', '{"issues":[]}'],
        }
    )
    _render(tmp_path, tide_blueprint, ast, base, client)
    _, prompt, *_ = [call for call in client.calls if call[-1] == "scene_writing"][3]
    assert f'"CHAR-01": "{base.actors["CHAR-01"].name}：ALIVE，当前无新伤病"' in prompt
    assert '"CHAR-03": "老杂役：INJURED，伤病只归该角色' in prompt


@pytest.mark.parametrize("mode", ["volume_climax", "finale", "setup", "escalation"])
def test_unsettled_climax_diagnostic_and_lowering(mode, slice2_volume, make_event):
    ast, base = slice2_volume(1)
    chapter = ast.chapters[0]
    chapter.chapter_mode = mode
    closure = mode in {"volume_climax", "finale"}
    report = VolumeDiagnosticScanner.scan(ast, base)
    assert [
        item.severity for item in report.items if item.code == "UNSETTLED_CLIMAX"
    ] == (["HIGH"] if closure else [])
    plan, skeleton = chapter_ir_to_v2_plan_and_skeleton(chapter)
    assert ("【卷末终局结算要求：" in plan.core_conflict) is closure
    assert ("【卷末终局结算要求：" in skeleton.scenes[0].physical_blocking) is closure

    chapter.events = [
        make_event(
            "MUTATE_RESOURCE",
            {"owner_id": "CHAR-01", "resource_key": "盐引", "delta": 1},
        )
    ]
    assert "UNSETTLED_CLIMAX" not in {
        item.code for item in VolumeDiagnosticScanner.scan(ast, base).items
    }
    chapter.events = []
    chapter.payoff_ids_resolved = ["CLUE-01"]
    assert "UNSETTLED_CLIMAX" not in {
        item.code for item in VolumeDiagnosticScanner.scan(ast, base).items
    }
