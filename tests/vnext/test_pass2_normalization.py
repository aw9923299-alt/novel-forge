import json

import pytest
from pydantic import ValidationError

from novel_forge.v2.llm_port import FakeLLMClient
from novel_forge.vnext import (
    BackPatchEngine,
    ForeshadowingCompiler,
    InMemoryVNextStore,
    WorldReplayEngine,
)
from novel_forge.vnext.volume_diagnostics import _parse_directives


@pytest.mark.parametrize("nested_setup_ids", [True, False])
def test_provider_single_plant_is_bound_as_t1_after_lifting_setup_ids(
    slice2_volume,
    make_event,
    make_patch,
    nested_setup_ids,
):
    ast, base = slice2_volume(3)
    ast.chapters[0].setup_ids_planted = ["old"]
    event = make_event(
        "PLANT_LATENT_CLUE",
        {"clue_id": "new", "surface_desc": "缺口沾盐"},
        origin="BACK_PATCH",
        chapter=3,
    )
    patch = make_patch("cal05", origin=3, target=1, setup_ids=["old"], events=[event])
    wire = patch.model_dump(mode="json")
    wire["emitted_events"] = wire.pop("proposed_events")
    if nested_setup_ids:
        wire["emitted_events"][0]["setup_ids"] = [" old ", "older"]
    fake = FakeLLMClient(
        responses_by_stage={"vnext_back_patch": [json.dumps({"directives": [wire]})]}
    )
    store = InMemoryVNextStore()
    store.save_volume_compilation(ast)
    result = ForeshadowingCompiler(
        fake, BackPatchEngine(WorldReplayEngine(), store)
    ).compile_pass2(ast, base)
    [batch] = result.batch_reports
    [attempt] = batch.results
    assert attempt.status == "APPLIED" and attempt.tier == "T1_LATENT_ENTITY"
    assert len(fake.calls) == 1 and batch.final_replay_report.is_clean
    [scene] = result.volume_ast.chapters[0].scenes
    [planted] = scene.events
    assert (planted.chapter_no, planted.scene_no) == (1, 1)
    stored = store.list_volume_back_patches(
        ast.book_id, 1, result.volume_ast.ast_revision
    )[0]
    assert stored.tier == "T1_LATENT_ENTITY"
    assert stored.setup_ids == (["old", "older"] if nested_setup_ids else ["old"])
    assert patch.tier == "T0_INERT" and patch.emitted_events[0].chapter_no == 3


@pytest.mark.parametrize(
    "bad_shape",
    ["non_plant", "multiple_events", "wrong_origin", "broken_payload", "core_prop"],
)
def test_normalization_does_not_accept_illegal_t0_combinations(
    slice2_volume,
    make_event,
    make_patch,
    bad_shape,
):
    ast, base = slice2_volume(3)
    clue = make_event(
        "PLANT_LATENT_CLUE",
        {"clue_id": "new", "surface_desc": "盐纹"},
        origin="BACK_PATCH",
    )
    alternatives = {
        "non_plant": [
            make_event("ADVANCE_CLOCK", {"elapsed_days_delta": 1}, origin="BACK_PATCH")
        ],
        "multiple_events": [
            clue,
            clue.model_copy(update={"event_id": "extra", "seq_in_chapter": 1}),
        ],
        "wrong_origin": [clue.model_copy(update={"origin": "OFF_SCREEN_DAEMON"})],
        "broken_payload": [clue.model_copy(update={"payload": {"clue_id": "new"}})],
        "core_prop": [
            make_event(
                "PLANT_LATENT_PROP",
                {"prop_id": "PROP-SEAL", "name": "替身", "location": "码头"},
                origin="BACK_PATCH",
            )
        ],
    }
    patch = make_patch("illegal", origin=3, target=1, events=alternatives[bad_shape])
    before = ast.model_dump_json()
    revised, report = BackPatchEngine(WorldReplayEngine()).apply_directives(
        ast, base, [patch]
    )
    assert report.applied_count == 0 and report.results[0].status == "REJECTED_CONFLICT"
    assert revised.model_dump_json() == before


def test_malformed_nested_setup_ids_still_fail_schema_validation(
    make_event, make_patch
):
    patch = make_patch(
        "bad",
        origin=3,
        target=1,
        events=[
            make_event(
                "PLANT_LATENT_CLUE",
                {"clue_id": "new", "surface_desc": "盐纹"},
                origin="BACK_PATCH",
            )
        ],
    ).model_dump(mode="json")
    patch["proposed_events"][0]["setup_ids"] = {"id": "not-a-list"}
    with pytest.raises(ValidationError, match="setup_ids"):
        _parse_directives(json.dumps({"directives": [patch]}))
