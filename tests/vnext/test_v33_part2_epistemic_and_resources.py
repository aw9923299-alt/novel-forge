from decimal import Decimal

import pytest

from novel_forge.vnext import (
    ActorState,
    ChapterIR,
    FogOfWarProjector,
    SceneIR,
    VolumeAST,
    WorldEngine,
    WorldReplayEngine,
    WorldState,
    bootstrap_world_from_blueprint,
    epistemic_key,
)


def codes(world, event):
    return [issue.code for issue in WorldEngine.apply_event(world, event)]


def test_resource_effect_identity_decimal_and_units_survive_serialization(
    tide_blueprint, make_event
):
    world = bootstrap_world_from_blueprint(tide_blueprint)
    world.resources["CHAR-01"]["salt"] = 0.3
    world.resource_units["salt"] = "斤"

    def spend(seq, amount, unit="斤", operation="purchase", effect="debit", **kwargs):
        return make_event(
            "MUTATE_RESOURCE",
            {
                "owner_id": "CHAR-01",
                "resource_key": "salt",
                "delta": amount,
                "unit": unit,
            },
            seq=seq,
            operation_id=operation,
            effect_id=effect,
            **kwargs,
        )

    first = spend(0, -0.1)
    assert codes(world, first) == []
    again = spend(1, -0.1, observable_tell="账面出现红线")
    assert codes(world, again) == []
    assert codes(world, spend(2, -0.2)) == ["OPERATION_CONFLICT"]
    assert codes(world, spend(3, -0.2, operation="second", unit="贯")) == [
        "RESOURCE_UNIT_MISMATCH"
    ]
    world = WorldState.model_validate_json(world.model_dump_json())
    assert codes(world, spend(4, -0.2, operation="second")) == []
    assert world.resources["CHAR-01"]["salt"] == 0
    assert codes(world, spend(5, -1, operation="third")) == ["INSUFFICIENT_RESOURCE"]
    assert (
        codes(world, spend(6, "0.1234567890123456789012345678901234", effect="credit"))
        == []
    )
    assert Decimal(str(world.resources["CHAR-01"]["salt"])) == Decimal(
        "0.1234567890123456789012345678901234"
    )


def test_true_knowledge_needs_reachable_committed_evidence(tide_blueprint, make_event):
    world = bootstrap_world_from_blueprint(tide_blueprint)

    def claim(field=None, ref=None, **extra):
        payload = {
            "holder_id": "CHAR-01",
            "fact_id": "GT-01",
            "stance": "TRUE_KNOWN",
            "believed_content": "我记得盐井藏了旧册",
            **extra,
        }
        if field:
            payload[field] = ref
        return make_event("SET_BELIEF", payload, seq=9)

    assert codes(world, claim()) == ["UNSUPPORTED_EPISTEMIC_LEAP"]
    assert codes(world, claim("evidence_event_id", "not-yet")) == [
        "UNSUPPORTED_EPISTEMIC_LEAP"
    ]
    plant = make_event(
        "PLANT_LATENT_CLUE",
        {
            "clue_id": "notch",
            "surface_desc": "潮纹",
            "fact_id": "GT-01",
            "holder_id": "CHAR-03",
        },
        visibility_scope="PRIVATE",
        actor_id="CHAR-03",
    )
    assert not codes(world, plant)
    assert codes(world, claim("evidence_clue_id", "notch")) == [
        "UNSUPPORTED_EPISTEMIC_LEAP"
    ]
    assert codes(world, claim("evidence_event_id", plant.event_id)) == [
        "UNSUPPORTED_EPISTEMIC_LEAP"
    ]
    own = make_event(
        "PLANT_LATENT_CLUE",
        {
            "clue_id": "rubbing",
            "surface_desc": "拓片",
            "fact_id": "GT-01",
            "holder_id": "CHAR-01",
        },
        seq=1,
    )
    assert not codes(world, own)
    assert not codes(
        world,
        claim("evidence_clue_id", "rubbing", acquisition_channel="CLUE_INSPECTED"),
    )
    edge = world.epistemic_edges[epistemic_key("CHAR-01", "GT-01")]
    assert (
        edge.believed_content == "我记得盐井藏了旧册" and edge.evidence_ref == "rubbing"
    )
    assert edge.acquisition_channel == "CLUE_INSPECTED"


def test_scene_witness_and_told_by_a_known_source(tide_blueprint, make_event):
    base = bootstrap_world_from_blueprint(tide_blueprint)
    seed = make_event(
        "PLANT_LATENT_CLUE",
        {"clue_id": "seal", "fact_id": "GT-01", "surface_desc": "铜印留痕"},
    )
    learner = make_event(
        "SET_BELIEF",
        {
            "holder_id": "CHAR-01",
            "fact_id": "GT-01",
            "stance": "TRUE_KNOWN",
            "acquisition_channel": "WITNESSED",
        },
        seq=1,
    )
    told = make_event(
        "SET_BELIEF",
        {
            "holder_id": "CHAR-03",
            "fact_id": "GT-01",
            "stance": "TRUE_KNOWN",
            "acquisition_channel": "TOLD_BY_ACTOR",
            "source_actor_id": "CHAR-01",
        },
        seq=2,
    )
    scene = SceneIR(
        scene_no=1,
        cast_ids=["CHAR-01", "CHAR-03"],
        pov_char_id="CHAR-01",
        events=[seed, learner, told],
    )
    report = WorldReplayEngine.replay_volume(
        base,
        VolumeAST(
            book_id=base.book_id,
            volume_no=1,
            chapters=[ChapterIR(chapter_no=1, scenes=[scene])],
        ),
    )
    assert report.is_clean, report.violations
    edge = report.final_state.epistemic_edges[epistemic_key("CHAR-03", "GT-01")]
    assert (
        edge.believed_content == base.facts["GT-01"]
        and edge.acquisition_channel == "TOLD_BY_ACTOR"
    )


@pytest.mark.parametrize(
    "holder,ok",
    [
        ("", True),
        ("location:", False),
        ("ghost", False),
        ("prop:missing", False),
        ("corpse:CHAR-01", False),
        ("location:港口", True),
        ("prop:PROP-SEAL", True),
        ("CHAR-01", True),
        ("corpse:dead", True),
        ("dead", False),
    ],
)
def test_clue_holder_contract(tide_blueprint, make_event, holder, ok):
    world = bootstrap_world_from_blueprint(tide_blueprint)
    world.actors["dead"] = ActorState(actor_id="dead", name="旧客", status="DEAD")
    plant = make_event(
        "PLANT_LATENT_CLUE",
        {"clue_id": "paper", "surface_desc": "纸", "holder_id": holder},
    )
    assert codes(world, plant) == ([] if ok else ["INVALID_CLUE_HOLDER"])


def test_scope_needs_authorization_beyond_an_entity_reference(
    tide_blueprint, make_event
):
    world = bootstrap_world_from_blueprint(tide_blueprint)
    world.as_of_chapter = 1
    world.actors["CHAR-03"].region = "北港"

    def note(scope, **extra):
        return make_event(
            "PLANT_LATENT_CLUE",
            {"clue_id": "loose", "surface_desc": "昨夜换账"},
            actor_id="CHAR-01",
            region="南港",
            entity_refs=["CHAR-03", "PROP-SEAL"],
            observable_tell="主角把账换了地方",
            visibility_scope=scope,
            **extra,
        )

    def tells(event):
        view = FogOfWarProjector.project_view(world, "CHAR-03", [event], {"PROP-SEAL"})
        return [v.observable_tell for v in view.observations]

    assert not tells(note("PARTICIPANTS_ONLY"))
    assert not tells(note("PRIVATE"))
    assert not tells(note("LOCATION_WITNESSES"))
    assert tells(note("PRIVATE", observer_ids=["CHAR-03"])) == ["主角把账换了地方"]
    assert tells(note("PUBLIC")) == ["主角把账换了地方"]
    world.actors["CHAR-03"].region = "南港"
    assert tells(note("LOCATION_WITNESSES")) == ["主角把账换了地方"]
    assert not tells(note("PARTICIPANTS_ONLY"))


def test_exact_decimal_ingestion_and_v2_lowering(tide_blueprint):
    from novel_forge.vnext import (
        bootstrap_director_from_blueprint,
        world_state_to_v2_ledger,
    )

    raw = bootstrap_world_from_blueprint(tide_blueprint).model_dump(mode="json")
    exact = Decimal("0.123456789012345678901234567890123")
    raw["resources"] = {"CHAR-01": {"fine": exact}}
    world = WorldState.model_validate(raw)
    reread = WorldState.model_validate_json(world.model_dump_json())
    assert Decimal(str(reread.resources["CHAR-01"]["fine"])) == exact
    director = bootstrap_director_from_blueprint(tide_blueprint, 1)
    with pytest.raises(ValueError, match="V2 cannot represent exact"):
        world_state_to_v2_ledger(reread, director, tide_blueprint)
    reread.resources["CHAR-01"]["fine"] = Decimal("0.1")
    ledger = world_state_to_v2_ledger(reread, director, tide_blueprint)
    assert ledger.genre_facets.progression["CHAR-01"].numeric_resources["fine"] == 0.1


def test_bank_transfer_two_legs_and_observation_are_stable_across_volumes(
    tide_blueprint, make_event
):
    state = bootstrap_world_from_blueprint(tide_blueprint)

    def mutation(seq, delta, who, effect, **kwargs):
        return make_event(
            "MUTATE_RESOURCE",
            {"owner_id": who, "resource_key": "salt", "delta": delta},
            seq=seq,
            operation_id="transfer",
            effect_id=effect,
            **kwargs,
        )

    debit = mutation(0, -1, "CHAR-01", "out")
    credit = mutation(1, 1, "CHAR-03", "in")
    observe = mutation(2, -1, "CHAR-01", "copy", references_operation_id="transfer")
    first = VolumeAST(
        book_id=state.book_id,
        volume_no=1,
        chapters=[ChapterIR(chapter_no=1, events=[debit, credit, observe])],
    )
    one = WorldReplayEngine.replay_volume(state, first)
    assert one.is_clean and one.final_state.resources == {
        "CHAR-01": {"salt": 3.5},
        "CHAR-03": {"salt": 1},
    }
    base = WorldState.model_validate_json(one.final_state.model_dump_json())
    echoed = debit.model_copy(
        update={"chapter_no": 2, "event_id": "renamed", "observable_tell": "账页加墨"}
    )
    second = VolumeAST(
        book_id=state.book_id,
        volume_no=2,
        base_world_chapter=1,
        chapters=[ChapterIR(chapter_no=2, events=[echoed])],
    )
    two = WorldReplayEngine.replay_volume(base, second)
    assert two.is_clean and two.final_state.resources == base.resources
    unknown = make_event(
        "MUTATE_RESOURCE",
        {"owner_id": "CHAR-03", "resource_key": "rare", "delta": -1},
        seq=4,
    )
    assert codes(base, unknown) == ["INSUFFICIENT_RESOURCE"]


def test_legacy_daemon_echo_and_forged_second_effect(make_event):
    from novel_forge.vnext.volume_compiler import (
        _drop_offscreen_echoes,
        _attach_offscreen,
    )

    scheduled = make_event(
        "MUTATE_RESOURCE",
        {"owner_id": "CHAR-01", "resource_key": "salt", "delta": -1},
        operation_id="invoice",
        effect_id="debit",
        origin="OFF_SCREEN_DAEMON",
        observable_tell="门口贴出告示",
    )
    old = scheduled.model_dump(mode="json", exclude={"operation_id", "effect_id"})
    old.update(event_id="relabel", observable_tell="门上新贴了纸条")
    assert not _drop_offscreen_echoes([old], [scheduled])
    scene_copy = scheduled.model_copy(
        update={
            "origin": "ON_SCREEN",
            "scene_no": 1,
            "event_id": "relabel",
            "effect_id": "forged",
            "observable_tell": "纸条沾了雨水",
        }
    )
    ir = ChapterIR(
        chapter_no=1,
        scenes=[
            SceneIR(scene_no=s, events=[scene_copy] if s == 1 else [])
            for s in (1, 2, 3)
        ],
    )
    with pytest.raises(ValueError, match="admitted off-screen"):
        _attach_offscreen(ir, [scheduled])


def test_region_monitoring_is_distinct_from_entity_tracking_and_legacy_public(
    tide_blueprint, make_event
):
    world = bootstrap_world_from_blueprint(tide_blueprint)
    world.as_of_chapter = 2
    event = make_event(
        "PLANT_LATENT_CLUE",
        {"clue_id": "fold", "surface_desc": "折痕", "public": True},
        region="secret-lab",
        actor_id="CHAR-01",
        visibility_scope="LOCATION_WITNESSES",
        observable_tell="门上挂绳",
    )
    # Explicit scope beats the legacy flag even after JSONB roundtrip.
    event = type(event).model_validate_json(event.model_dump_json())
    assert not FogOfWarProjector.project_view(
        world, "CHAR-03", [event], {"secret-lab"}
    ).observations
    observed = FogOfWarProjector.project_view(
        world, "CHAR-03", [event], watched_regions={"secret-lab"}
    )
    assert observed.observations[0].observable_tell == "门上挂绳"
    public = make_event(
        "SET_BELIEF",
        {
            "holder_id": "CHAR-01",
            "fact_id": "GT-03",
            "stance": "MISLED",
            "believed_content": "暗号",
        },
        visibility_scope="PUBLIC",
        observable_tell="贴出告示",
    )
    observed = FogOfWarProjector.project_view(world, "CHAR-03", [public])
    assert (
        "贴出告示" in observed.model_dump_json()
        and "暗号" not in observed.model_dump_json()
    )


def test_untold_distant_source_and_private_actor_are_not_evidence(
    tide_blueprint, make_event
):
    world = bootstrap_world_from_blueprint(tide_blueprint)
    from novel_forge.vnext import EpistemicEdge

    world.epistemic_edges[epistemic_key("CHAR-01", "GT-01")] = EpistemicEdge(
        holder_id="CHAR-01",
        fact_id="GT-01",
        stance="TRUE_KNOWN",
        believed_content="已知",
        source_chapter=0,
    )
    claim = make_event(
        "SET_BELIEF",
        {
            "holder_id": "CHAR-03",
            "fact_id": "GT-01",
            "stance": "TRUE_KNOWN",
            "acquisition_channel": "TOLD_BY_ACTOR",
            "source_actor_id": "CHAR-01",
        },
    )
    assert codes(world, claim) == ["UNSUPPORTED_EPISTEMIC_LEAP"]
    assert (
        "GT-01"
        not in FogOfWarProjector.project_view(
            world, "CHAR-03", [claim]
        ).model_dump_json()
    )


def test_invalid_clue_holder_rejected_by_patch_and_daemon(
    tide_blueprint, slice2_volume, make_patch, make_event
):
    from novel_forge.vnext import BackPatchEngine, DaemonArbitrator, DaemonMoveProposal

    ast, base = slice2_volume(3)
    event = make_event(
        "PLANT_LATENT_CLUE",
        {"clue_id": "absent-holder", "surface_desc": "折痕", "holder_id": "missing"},
    )
    patch = make_patch(
        "patch-missing-holder",
        target=1,
        origin=3,
        tier="T1_LATENT_ENTITY",
        events=[event],
    )
    unchanged, report = BackPatchEngine(WorldReplayEngine()).apply_directives(
        ast, base, [patch], tide_blueprint
    )
    assert unchanged == ast and report.applied_count == 0
    assert [item.code for item in report.results[0].violations_introduced] == [
        "INVALID_CLUE_HOLDER"
    ]
    move = DaemonMoveProposal(
        turn_id="turn",
        daemon_id="rival",
        triggered_at_chapter=1,
        trigger_reason="PERIODIC_TICK",
        fog_of_war_sha256="fixture",
        execute_at_chapter=2,
        visibility="COVERT_OFFSCREEN",
        proposed_events=[event],
        observable_tell="纸上留下折痕",
    )
    decision = DaemonArbitrator.arbitrate(move, base, tide_blueprint, 1, 3)
    assert not decision.accepted and "INVALID_CLUE_HOLDER" in decision.reason
