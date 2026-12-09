import os

import pytest

from novel_forge.vnext import (
    ChapterIR,
    ImmutableChapterError,
    PropRecord,
    SceneIR,
    VolumeAST,
    WorldEngine,
    WorldReplayEngine,
    WorldState,
    assert_chapter_mutable,
    bootstrap_director_from_blueprint,
    bootstrap_world_from_blueprint,
    epistemic_key,
)


def test_readonly_tide_blueprint_bridge(tide_blueprint):
    original = tide_blueprint.model_dump_json()
    world = bootstrap_world_from_blueprint(tide_blueprint)
    director = bootstrap_director_from_blueprint(tide_blueprint, volume_no=1)
    assert world.as_of_chapter == 0
    assert world.book_id == tide_blueprint.book_id
    assert set(world.actors) == {"CHAR-01", "CHAR-03"}
    assert world.actors["CHAR-01"].location == "洗盐码头"
    assert world.props["PROP-SEAL"].holder_id == "CHAR-01"
    assert world.props["PROP-SEAL"].condition == "缺东北角"
    assert world.facts == {
        truth.truth_id: truth.truth for truth in tide_blueprint.ground_truths
    }
    assert not world.epistemic_edges and not world.revealed_truths
    assert world.resources == {"CHAR-01": {"salt": 4.5}}
    assert world.progression["CHAR-01"].abilities_or_cards == ["听潮"]
    assert world.relations == {"CHAR-01->盐帮": "欠债"}
    assert (
        world.clock.model_dump()
        == tide_blueprint.initial_genre_facets.world_clock.model_dump()
    )
    assert world.factions["盐帮"].power_summary == "三艘盐舢板"
    assert director.payoff_bank["payoff-1"].setup_description == "铜印缺口"
    assert (
        "payoff_bank" not in world.model_dump() and "facts" not in director.model_dump()
    )
    world.progression["CHAR-01"].abilities_or_cards.append("新技")
    assert tide_blueprint.model_dump_json() == original


def test_25_chapters_100_scenes_400_events(tide_blueprint, make_event):
    base = bootstrap_world_from_blueprint(tide_blueprint)
    from novel_forge.vnext import EpistemicEdge

    base.epistemic_edges[epistemic_key("CHAR-01", "GT-01")] = EpistemicEdge(
        holder_id="CHAR-01",
        fact_id="GT-01",
        stance="TRUE_KNOWN",
        believed_content=base.facts["GT-01"],
        source_chapter=0,
    )
    chapters = []
    for number in range(1, 26):
        region = "北港" if number % 2 else "南港"
        holder, receiver = (
            ("CHAR-01", "CHAR-03") if number % 2 else ("CHAR-03", "CHAR-01")
        )
        operations = [
            ("ADVANCE_CLOCK", {"elapsed_days_delta": 1}),
            (
                "MOVE_ACTOR",
                {"actor_id": "CHAR-01", "location": region, "region": region},
            ),
            (
                "MOVE_ACTOR",
                {"actor_id": "CHAR-03", "location": region, "region": region},
            ),
            (
                "TRANSFER_PROP",
                {
                    "prop_id": "PROP-SEAL",
                    "from_holder_id": holder,
                    "to_holder_id": receiver,
                },
            ),
            *[
                (
                    "MUTATE_RESOURCE",
                    {"owner_id": "CHAR-01", "resource_key": "salt", "delta": delta},
                )
                for delta in (1, -0.5, 2, -0.5)
            ],
            (
                "SET_BELIEF",
                {"holder_id": "CHAR-01", "fact_id": "GT-01", "stance": "TRUE_KNOWN"},
            ),
            (
                "SET_BELIEF",
                {
                    "holder_id": "CHAR-03",
                    "fact_id": "GT-01",
                    "stance": "MISLED",
                    "believed_content": "潮册在北堤",
                },
            ),
            (
                "CHANGE_RELATION",
                {"source_id": "CHAR-01", "target_id": "盐帮", "stance": "敌对"},
            ),
            ("ACTOR_STATUS", {"actor_id": "CHAR-03", "status": "INJURED"}),
            (
                "PLANT_LATENT_CLUE",
                {
                    "clue_id": f"clue-{number}",
                    "surface_desc": "新盐渍",
                    "fact_id": "GT-01",
                },
            ),
            ("ACTOR_STATUS", {"actor_id": "CHAR-03", "status": "ALIVE"}),
            ("ADVANCE_CLOCK", {"elapsed_days_delta": 1}),
            (
                "MUTATE_RESOURCE",
                {"owner_id": "CHAR-01", "resource_key": "salt", "delta": 0},
            ),
        ]
        if number == 25:
            operations[-1] = (
                "RESOLVE_TRUTH",
                {"truth_id": "GT-01", "clue_id": "clue-25"},
            )
        events = [
            make_event(op, payload, chapter=number, seq=index, region=region)
            for index, (op, payload) in enumerate(operations)
        ]
        chapters.append(
            ChapterIR(
                chapter_no=number,
                scenes=[
                    SceneIR(
                        scene_no=n + 1,
                        cast_ids=["CHAR-01", "CHAR-03"],
                        pov_char_id="CHAR-01",
                        events=events[n * 4 : (n + 1) * 4],
                    )
                    for n in range(4)
                ],
            )
        )
    ast = VolumeAST(
        book_id=base.book_id, volume_no=1, chapters=list(reversed(chapters))
    )
    report = WorldReplayEngine.replay_volume(base, ast, tide_blueprint)
    print(f"25 chapters / 100 scenes / 400 events: {report.elapsed_ms:.3f} ms")
    assert report.elapsed_ms < (
        200.0 if os.getenv("VNEXT_RELAX_REPLAY_BENCHMARK") == "1" else 50.0
    )
    assert report.is_clean, report.violations
    assert len(report.chapter_snapshots_meta) == 25
    assert (
        sum(meta.event_count for meta in report.chapter_snapshots_meta.values()) == 400
    )
    assert report.final_state.clock.elapsed_days == 53
    assert report.final_state.props["PROP-SEAL"].holder_id == "CHAR-03"
    assert report.final_state.resources["CHAR-01"]["salt"] == 54.5
    assert report.final_state.revealed_truths == {"GT-01": 25}
    assert report.final_state.latent_clues["clue-25"].resolved_chapter == 25
    assert base.as_of_chapter == 0 and not base.latent_clues
    assert (
        WorldState.model_validate_json(report.final_state.model_dump_json())
        == report.final_state
    )
    again = WorldReplayEngine.replay_volume(base, ast, tide_blueprint)
    assert again.model_dump(exclude={"elapsed_ms"}) == report.model_dump(
        exclude={"elapsed_ms"}
    )


def test_four_precondition_forms_and_atomic_rejection(tide_blueprint, make_event):
    state = bootstrap_world_from_blueprint(tide_blueprint)
    state.revealed_truths["GT-01"] = 1
    belief = make_event(
        "SET_BELIEF",
        {"holder_id": "CHAR-01", "fact_id": "GT-01", "stance": "TRUE_KNOWN"},
    )
    assert WorldEngine.apply_event(state, belief) == []
    assert (
        state.epistemic_edges[epistemic_key("CHAR-01", "GT-01")].stance == "TRUE_KNOWN"
    )
    event = make_event(
        "MUTATE_RESOURCE",
        {"owner_id": "CHAR-01", "resource_key": "salt", "delta": -1},
        event_id="salt-spend",
        preconditions=[
            "prop:PROP-SEAL.holder==CHAR-01",
            "actor:CHAR-01.status==ALIVE",
            "fact:GT-01.known_by:CHAR-01",
            "resource:CHAR-01.salt>=4.5",
        ],
    )
    assert event.entity_refs == ["CHAR-01", "GT-01", "PROP-SEAL"]
    assert WorldEngine.apply_event(state, event) == []
    before = state.model_copy(deep=True)
    broken = event.model_copy(
        update={
            "event_id": "different-spend",
            "preconditions": [
                "prop:PROP-SEAL.holder==CHAR-03",
                "actor:CHAR-01.status==DEAD",
                "fact:GT-01.known_by:CHAR-03",
                "resource:CHAR-01.salt>=4.5",
                "resource:CHAR-01.salt>=NaN",
                "invalid assertion",
            ],
        }
    )
    assert [v.code for v in WorldEngine.apply_event(state, broken)] == [
        "PRECONDITION_FAILED"
    ] * 6
    assert state == before


@pytest.mark.parametrize(
    ("op", "payload", "options", "code"),
    [
        (
            "TRANSFER_PROP",
            {
                "prop_id": "PROP-SEAL",
                "from_holder_id": "CHAR-03",
                "to_holder_id": "CHAR-01",
            },
            {},
            "PROP_OWNERSHIP_CONFLICT",
        ),
        (
            "TRANSFER_PROP",
            {
                "prop_id": "PROP-SEAL",
                "from_holder_id": "CHAR-01",
                "to_holder_id": "CHAR-03",
                "to_location": "码头",
            },
            {},
            "PROP_OWNERSHIP_CONFLICT",
        ),
        (
            "TRANSFER_PROP",
            {
                "prop_id": "PROP-SEAL",
                "from_holder_id": "CHAR-01",
                "to_location": "远处",
            },
            {},
            "PROP_OWNERSHIP_CONFLICT",
        ),
        (
            "MUTATE_RESOURCE",
            {"owner_id": "CHAR-01", "resource_key": "salt", "delta": -5},
            {},
            "INSUFFICIENT_RESOURCE",
        ),
        ("RESOLVE_TRUTH", {"truth_id": "GT-01"}, {}, "EARLY_TRUTH_LEAK"),
        (
            "ADVANCE_CLOCK",
            {"elapsed_days_delta": 1},
            {"origin": "OFF_SCREEN_DAEMON", "observable_tell": "  "},
            "MISSING_OFFSCREEN_TELL",
        ),
        (
            "MUTATE_RESOURCE",
            {"owner_id": "CHAR-01", "resource_key": "salt", "delta": True},
            {},
            "INVALID_EVENT_PAYLOAD",
        ),
    ],
)
def test_event_guard_rejects_without_partial_mutation(
    tide_blueprint, make_event, op, payload, options, code
):
    state = bootstrap_world_from_blueprint(tide_blueprint)
    before = state.model_copy(deep=True)
    event = make_event(op, payload, **options)
    violations = WorldEngine.apply_event(state, event, {"GT-01": (5, 20, True)})
    assert [(violation.code, violation.event_id) for violation in violations] == [
        (code, event.event_id)
    ]
    assert state == before


def test_dead_actor_and_non_cast_pov(tide_blueprint, make_event):
    base = bootstrap_world_from_blueprint(tide_blueprint)
    ast = VolumeAST(
        book_id=base.book_id,
        volume_no=1,
        chapters=[
            ChapterIR(
                chapter_no=1,
                events=[
                    make_event("ACTOR_STATUS", {"status": "DEAD"}, actor_id="CHAR-03"),
                    make_event(
                        "ADVANCE_CLOCK",
                        {"elapsed_days_delta": 1},
                        actor_id="CHAR-03",
                        seq=1,
                    ),
                ],
                scenes=[
                    SceneIR(
                        scene_no=1,
                        pov_char_id="CHAR-03",
                        cast_ids=["CHAR-03"],
                        events=[
                            make_event(
                                "ADVANCE_CLOCK", {"elapsed_days_delta": 1}, seq=2
                            ),
                        ],
                    ),
                    SceneIR(scene_no=2, pov_char_id="CHAR-01", cast_ids=[]),
                ],
            )
        ],
    )
    report = WorldReplayEngine.replay_volume(base, ast)
    assert [(v.code, v.scene_no) for v in report.violations] == [
        ("DEAD_ACTOR_ACTIVE", None),
        ("INVALID_POV", 1),
        ("DEAD_ACTOR_ACTIVE", 1),
        ("INVALID_POV", 2),
    ]
    assert report.final_state.clock == base.clock


@pytest.mark.parametrize(
    ("with_clock", "enforce", "expected"),
    [
        (False, True, ["SPATIAL_TELEPORT"]),
        (True, True, []),
        (False, False, []),
    ],
)
def test_cross_region_requires_an_intervening_clock(
    tide_blueprint, make_event, with_clock, enforce, expected
):
    base = bootstrap_world_from_blueprint(tide_blueprint)
    events = [
        make_event(
            "MOVE_ACTOR", {"location": "北港"}, actor_id="CHAR-01", region="北港"
        ),
        make_event(
            "MOVE_ACTOR", {"location": "南港"}, actor_id="CHAR-01", region="南港", seq=2
        ),
    ]
    if with_clock:
        events.append(make_event("ADVANCE_CLOCK", {"elapsed_days_delta": 1}, seq=1))
    ast = VolumeAST(
        book_id=base.book_id,
        volume_no=1,
        chapters=[ChapterIR(chapter_no=1, events=events)],
    )
    report = WorldReplayEngine.replay_volume(base, ast, enforce_spatial_clock=enforce)
    assert [v.code for v in report.violations] == expected
    location = "北港" if expected else "南港"
    assert report.final_state.actors["CHAR-01"].location == location
    assert report.final_state.props["PROP-SEAL"].region == location


@pytest.mark.parametrize("forbidden", [True, False])
def test_blueprint_reveal_window_controls_early_reveal(
    tide_blueprint, make_event, forbidden
):
    tide_blueprint.ground_truths[0].early_leak_forbidden = forbidden
    base = bootstrap_world_from_blueprint(tide_blueprint)
    events = [make_event("RESOLVE_TRUTH", {"truth_id": "GT-01"})]
    ast = VolumeAST(
        book_id=base.book_id,
        volume_no=1,
        chapters=[ChapterIR(chapter_no=1, events=events)],
    )
    report = WorldReplayEngine.replay_volume(base, ast, tide_blueprint)
    assert report.is_clean is not forbidden
    assert [violation.code for violation in report.violations] == (
        ["EARLY_TRUTH_LEAK"] if forbidden else []
    )
    assert report.final_state.revealed_truths == ({} if forbidden else {"GT-01": 1})


def test_spatial_evidence_survives_a_serialized_volume_boundary(
    tide_blueprint, make_event
):
    base = bootstrap_world_from_blueprint(tide_blueprint)
    first = VolumeAST(
        book_id=base.book_id,
        volume_no=1,
        chapters=[
            ChapterIR(
                chapter_no=1,
                events=[
                    make_event(
                        "MOVE_ACTOR",
                        {"location": "北港"},
                        actor_id="CHAR-01",
                        region="北港",
                    ),
                    make_event("ADVANCE_CLOCK", {"elapsed_days_delta": 1}, seq=1),
                ],
            )
        ],
    )
    checkpoint = WorldReplayEngine.replay_volume(base, first).final_state
    checkpoint = WorldState.model_validate_json(checkpoint.model_dump_json())
    assert (
        checkpoint.actor_region_visits["CHAR-01"].elapsed_days
        < checkpoint.clock.elapsed_days
    )
    move = make_event(
        "MOVE_ACTOR",
        {"location": "南港"},
        actor_id="CHAR-01",
        region="南港",
        chapter=2,
        seq=1,
    )
    second = VolumeAST(
        book_id=base.book_id,
        volume_no=2,
        base_world_chapter=1,
        chapters=[ChapterIR(chapter_no=2, events=[move])],
    )
    assert WorldReplayEngine.replay_volume(checkpoint, second).is_clean
    local_activity = make_event(
        "MUTATE_RESOURCE",
        {"owner_id": "CHAR-01", "resource_key": "salt", "delta": 1},
        actor_id="CHAR-01",
        chapter=2,
    )
    assert WorldEngine.apply_event(checkpoint, local_activity) == []
    move_with_bad_precondition = move.model_copy(
        update={
            "preconditions": ["prop:PROP-SEAL.holder==CHAR-03"],
        }
    )
    violations = WorldEngine.apply_event(checkpoint, move_with_bad_precondition)
    assert [item.code for item in violations] == [
        "PRECONDITION_FAILED",
        "SPATIAL_TELEPORT",
    ]
    assert checkpoint.actors["CHAR-01"].region == "北港"


def test_frozen_chapter_and_malformed_ir(make_event):
    with pytest.raises(ImmutableChapterError):
        assert_chapter_mutable(ChapterIR(chapter_no=1, lifecycle="PUBLISHED_FROZEN"))
    assert_chapter_mutable(ChapterIR(chapter_no=1, lifecycle="LOCKED_IR"))
    with pytest.raises(ValueError, match="exactly one"):
        PropRecord(prop_id="missing", name="残印")
    with pytest.raises(ValueError, match="exactly one"):
        PropRecord(prop_id="split", name="残印", holder_id="a", location="码头")
    event = make_event("ADVANCE_CLOCK", {"elapsed_days_delta": 1})
    with pytest.raises(ValueError, match="event chapter"):
        ChapterIR(chapter_no=2, events=[event])
    with pytest.raises(ValueError, match="event sequence"):
        ChapterIR(chapter_no=1, events=[event, event])
