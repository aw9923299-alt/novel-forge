import json

import pytest

from novel_forge.v2.llm_port import FakeLLMClient
from novel_forge.vnext import (
    BackPatchEngine,
    EpistemicEdge,
    LLMChapterReconciler,
    WorldReplayEngine,
    bootstrap_director_from_blueprint,
    chapter_ir_to_v2_plan_and_skeleton,
    epistemic_key,
    world_state_to_v2_ledger,
)


@pytest.mark.parametrize("downstream", [[3, 4], [3, 4, 5]])
def test_t2_reconciler_fixes_two_chapters_and_never_dispatches_for_three(
    downstream, slice2_volume, make_event, make_patch
):
    original = make_event(
        "TRANSFER_PROP",
        {
            "prop_id": "PROP-SEAL",
            "from_holder_id": "CHAR-01",
            "to_holder_id": "CHAR-03",
        },
        chapter=2,
        event_id="transfer-seal",
    )
    events = {2: [original]}
    for number in downstream:
        events[number] = [
            make_event(
                "ADVANCE_CLOCK",
                {"elapsed_days_delta": 1},
                chapter=number,
                preconditions=["prop:PROP-SEAL.holder==CHAR-03"],
            )
        ]
    ast, base = slice2_volume(6, events=events)
    replacement = original.model_copy(
        update={
            "payload": {
                "prop_id": "PROP-SEAL",
                "from_holder_id": "CHAR-01",
                "to_holder_id": "CHAR-01",
            }
        }
    )
    patch = make_patch(
        "cause", target=2, origin=6, tier="T2_CAUSAL_REWIRE", events=[replacement]
    )
    fixed = []
    for number in downstream[:2]:
        chapter = ast.chapters[number - 1].model_copy(deep=True)
        chapter.scenes[0].events[0].preconditions = ["prop:PROP-SEAL.holder==CHAR-01"]
        fixed.append(chapter.model_dump(mode="json"))
    fake = FakeLLMClient(
        responses_by_stage={"vnext_reconcile": ["{}", json.dumps({"chapters": fixed})]}
    )
    updated, report = BackPatchEngine(WorldReplayEngine()).apply_directives(
        ast,
        base,
        [patch],
        reconciler=LLMChapterReconciler(fake),
    )
    assert report.final_replay_report.is_clean
    if len(downstream) == 3:
        assert report.results[0].status == "REJECTED_BLAST_RADIUS"
        assert updated == ast and not fake.calls
    else:
        assert report.results[0].status == "APPLIED"
        assert report.results[0].affected_chapters == [3, 4]
        assert len(fake.calls) == 2 and fake.calls[0][2:] == (
            0.25,
            True,
            "vnext_reconcile",
        )
        assert "PRECONDITION_FAILED" in fake.calls[0][1]
        assert "adjacent_boundaries" in fake.calls[0][1]


def test_lowering_keeps_pov_and_blocking_without_spoiler_text(
    slice2_volume,
    tide_blueprint,
    make_patch,
):
    ast, world = slice2_volume(4)
    chapter = ast.chapters[0]
    scene = chapter.scenes[0]
    scene.physical_blocking = "陈潮把钥匙压在绳结下"
    scene.entry_physical_state = "钥匙还在兜里"
    scene.exit_physical_state = "钥匙已经藏好"
    patch = make_patch("seed").model_copy(
        update={
            "insertion_instruction": "绳结后留一粒红砂",
            "must_not_reveal": ["红砂指向密门", "真相牌文"],
        }
    )
    scene.back_patch_directives = [patch]
    plan, skeleton = chapter_ir_to_v2_plan_and_skeleton(chapter)
    lunar = skeleton.scenes[0]
    assert plan.scenes[0].pov_char_id == lunar.pov_char_id == "CHAR-01"
    assert (lunar.entry_physical_state, lunar.exit_physical_state) == (
        "钥匙还在兜里",
        "钥匙已经藏好",
    )
    for piece in (
        "绳结下",
        "绳结后留一粒红砂",
        "【静默闲笔",
    ):
        assert piece in lunar.physical_blocking
    assert "红砂指向密门" not in skeleton.model_dump_json()
    assert "真相牌文" not in skeleton.model_dump_json()
    world.epistemic_edges[epistemic_key("CHAR-03", "GT-01")] = EpistemicEdge(
        holder_id="CHAR-03",
        fact_id="GT-01",
        stance="MISLED",
        believed_content="假消息",
        source_chapter=0,
    )
    world.epistemic_edges[epistemic_key("CHAR-01", "GT-01")] = EpistemicEdge(
        holder_id="CHAR-01",
        fact_id="GT-01",
        stance="TRUE_KNOWN",
        believed_content=world.facts["GT-01"],
        source_chapter=0,
    )
    ledger = world_state_to_v2_ledger(
        world, bootstrap_director_from_blueprint(tide_blueprint, 1), tide_blueprint
    )
    assert (
        ledger.props["PROP-SEAL"].holder_id == "CHAR-01"
        and ledger.props["PROP-SEAL"].location is None
    )
    assert ledger.info_gaps["GT-01"].holders == ["CHAR-01"]
    assert ledger.info_gaps["GT-01"].misled_targets == {"CHAR-03": "假消息"}
    assert (
        ledger.genre_facets.payoff_bank
        and ledger.genre_facets.progression["CHAR-01"].numeric_resources["salt"] == 4.5
    )
