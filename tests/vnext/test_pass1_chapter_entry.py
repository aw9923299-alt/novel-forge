import json
from pathlib import Path

import pytest

from novel_forge.v2.llm_port import FakeLLMClient
from novel_forge.v2.storage import InMemoryStoryStore
from novel_forge.vnext import (
    ChapterBeatSpec,
    ChapterCompilationError,
    DirectorState,
    InMemoryVNextStore,
    VolumeCompiler,
    VolumeRoadmap,
    WorldState,
)
from novel_forge.vnext.models import DaemonMoveProposal


@pytest.fixture
def chapter_five(tide_blueprint, make_event):
    original = (
        Path(__file__).parent / "fixtures" / "pass1_ch05_live02_012.json"
    ).read_text(encoding="utf-8")
    primary_site = "灰炉坊渣堆旁存柜前"
    region = "外门灰炉坊"
    world = WorldState.model_validate(
        {
            "book_id": tide_blueprint.book_id,
            "as_of_chapter": 4,
            "actors": {
                actor_id: {"actor_id": actor_id, "name": actor_id, "location": location, "region": region}
                for actor_id, location in (
                    ("CHAR-01", primary_site), ("CHAR-02", primary_site), ("CHAR-03", "灰炉坊账房内")
                )
            },
            "props": {
                "PROP-02": {
                    "prop_id": "PROP-02", "name": "旧炉灰账册", "holder_id": "CHAR-03", "region": region
                },
                "PROP-03": {
                    "prop_id": "PROP-03", "name": "旧称重木牌", "holder_id": "CHAR-02", "region": region
                },
            },
            "resources": {"CHAR-01": {"下品灵石": 55}},
            "facts": {"TRUTH-01": "旧档核实结果"},
            "latent_clues": {
                "LAB-V32-CLAY-NOTCH": {
                    "clue_id": "LAB-V32-CLAY-NOTCH", "surface_desc": "炉壁旧缺口", "planted_chapter": 1
                }
            },
        }
    )
    event = make_event(
        "PLANT_LATENT_CLUE",
        {"clue_id": "CHAR-02-C05-WEIGH-SCRAPE", "surface_desc": "旧称重栏的刮痕"},
        chapter=5,
        origin="OFF_SCREEN_DAEMON",
        observable_tell="账册夹页有刮痕",
    )
    director = DirectorState(
        book_id=world.book_id,
        volume_no=1,
        pending_daemon_moves=[
            DaemonMoveProposal(
                turn_id="turn-4",
                daemon_id="daemon:CHAR-02",
                triggered_at_chapter=4,
                trigger_reason="EVENT_INTERRUPT",
                fog_of_war_sha256="f" * 64,
                visibility="COVERT_OFFSCREEN",
                execute_at_chapter=5,
                arbitration_status="ACCEPTED",
                planned_events=[event],
            )
        ],
    )
    roadmap = VolumeRoadmap(
        volume_no=1,
        chapter_start=5,
        chapter_end=5,
        strategy_label="检验交接",
        chapters=[
            ChapterBeatSpec(
                chapter_no=5,
                working_title="证物",
                chapter_mode=json.loads(original)["chapter_mode"],
                core_conflict="留住旧账",
                payoff_tier="micro_win",
                key_turn="找到实物痕迹",
            )
        ],
    )
    return original, world, director, roadmap


def test_retained_reply_still_rejects_both_duplicate_clues_and_illegal_handoffs(
    chapter_five, tide_blueprint, tmp_path
):
    original, world, director, roadmap = chapter_five
    fake = FakeLLMClient(responses_by_stage={"vnext_pass1_chapter_ir": [original]})
    store = InMemoryVNextStore()
    compiler = VolumeCompiler(
        store, InMemoryStoryStore(), fake, tide_blueprint, tmp_path
    )

    with pytest.raises(ChapterCompilationError) as raised:
        compiler.run_pass1_forward_ir(1, roadmap, world, director, max_chapter_retries=0)

    error = str(raised.value)
    assert error.count("DUPLICATE_CLUE") == 2
    assert "clue LAB-V32-CLAY-NOTCH already exists" in error
    assert "clue CHAR-02-C05-WEIGH-SCRAPE already exists" in error
    assert error.count("PROP_OWNERSHIP_CONFLICT") == 2
    assert "actual source at this event: from_holder_id=" in error
    assert all(point in error for point in ("灰炉坊渣堆旁存柜前炉火中", "七号残炉旁"))
    assert store.get_volume_ast(world.book_id, 1) is None


def test_pass1_projects_chapter_entry_and_accepts_only_a_corrected_retry(
    chapter_five, tide_blueprint, tmp_path
):
    original, world, director, roadmap = chapter_five
    corrected = json.loads(original)
    first, _, last = corrected["scenes"]
    first["events"] = [
        event for event in first["events"]
        if event["event_id"] not in {"EV-CH5-S1-SCRAPE-SEEN", "EV-CH5-S1-SEIZE-LEDGER"}
    ]
    first["physical_blocking"] = "陆清河仍持旧炉灰账册。沈砚看到旧刮痕，当场从炉火中拾起木牌。"
    last["physical_blocking"] = "沈砚携木牌到七号残炉旁，指给同伴看炉壁旧缺口。"
    pickup = next(event for event in last["events"] if event["event_id"] == "EV-CH5-S3-EVIDENCE-KEPT")
    first["events"].append({**pickup, "scene_no": 1, "seq_in_chapter": 4})
    last["events"] = [
        event for event in last["events"]
        if event["event_id"] not in {"EV-CH5-S3-EVIDENCE-KEPT", "EV-CH5-S3-FURNACE-COLLAPSE"}
    ]
    fake = FakeLLMClient(responses_by_stage={
        "vnext_pass1_chapter_ir": [original, json.dumps(corrected, ensure_ascii=False)]
    })
    compiler = VolumeCompiler(
        InMemoryVNextStore(), InMemoryStoryStore(), fake, tide_blueprint, tmp_path
    )

    ast, final, _ = compiler.run_pass1_forward_ir(1, roadmap, world, director)

    assert len(fake.calls) == 2
    initial_prompt, retry_prompt = [call[1] for call in fake.calls]
    context, _ = json.JSONDecoder().raw_decode(initial_prompt[initial_prompt.index("{"):])
    assert context["existing_clue_ids"] == ["CHAR-02-C05-WEIGH-SCRAPE", "LAB-V32-CLAY-NOTCH"]
    ledger = context["world"]["props"]
    assert ledger["PROP-02"]["transfer_source"] == {"from_holder_id": "CHAR-03"}
    assert ledger["PROP-02"]["effective_location"] == "灰炉坊账房内"
    assert ledger["PROP-03"]["effective_location"] == "灰炉坊渣堆旁存柜前"
    assert "EV-CH5-S1-SEIZE-LEDGER" in retry_prompt and "七号残炉旁" in retry_prompt
    assert [event.op for event in ast.chapters[0].ordered_events()].count("PLANT_LATENT_CLUE") == 1
    assert "CHAR-02-C05-WEIGH-SCRAPE" not in world.latent_clues
    assert final.latent_clues["LAB-V32-CLAY-NOTCH"].planted_chapter == 1
    assert final.props["PROP-02"].holder_id == "CHAR-03"
    assert final.props["PROP-03"].holder_id == "CHAR-01"
