"""Lock-time diagnostics, pre-audit identity and daemon settlement regression coverage."""

import pytest


def test_preflight_blocks_only_target_static_highs(slice2_volume):
    from novel_forge.vnext import director_gate
    from novel_forge.vnext.storage import InMemoryVNextStore

    ast, base = slice2_volume(2)
    ast.chapters[1].chapter_mode = "finale"
    store = InMemoryVNextStore()
    good = director_gate.lock_chapters(ast, base, store, chapter_nos=[1])
    with pytest.raises(ValueError, match="UNSETTLED_CLIMAX"):
        director_gate.lock_chapters(good.volume_ast, base, store, chapter_nos=[2])
    assert store.get_volume_ast(ast.book_id, 1) == good.volume_ast


def test_travel_cost_checks_explicit_and_generated_days_and_local_movement(
    tide_blueprint, make_event
):
    from novel_forge.vnext import (
        ChapterIR,
        SceneIR,
        VolumeAST,
        WorldReplayEngine,
        bootstrap_world_from_blueprint,
    )
    from novel_forge.vnext.world_engine import elaborate_chapter_ir

    base = bootstrap_world_from_blueprint(tide_blueprint)
    actor_id = "CHAR-01"
    base.actors[actor_id].region = "北港"
    base.region_travel_days = {"北港->南港": 2}
    scene = SceneIR(
        scene_no=1,
        pov_char_id=actor_id,
        cast_ids=[actor_id],
        region="南港",
        location="新渡口",
    )

    def replay(chapter):
        return WorldReplayEngine.replay_volume(
            base, VolumeAST(book_id=base.book_id, volume_no=1, chapters=[chapter])
        )

    automatic = ChapterIR(chapter_no=1, scenes=[scene])
    assert not replay(automatic).is_clean
    expanded = elaborate_chapter_ir(automatic, base)
    proof = replay(expanded)
    assert (
        proof.is_clean
        and proof.final_state.clock.elapsed_days == base.clock.elapsed_days + 2
    )
    (record,) = proof.auto_travel_records
    assert (record.chapter_no, record.scene_no, record.elapsed_days_delta) == (1, 1, 2)
    assert (
        record.origin_regions == {actor_id: "北港"}
        and record.destination_region == "南港"
    )
    for place in ("scene", "chapter"):
        too_short = automatic.model_copy(deep=True)
        clock = make_event("ADVANCE_CLOCK", {"elapsed_days_delta": 1})
        (too_short.events if place == "chapter" else too_short.scenes[0].events).append(
            clock
        )
        verified = replay(elaborate_chapter_ir(too_short, base))
        assert [issue.code for issue in verified.violations] == [
            "SPATIAL_TRAVEL_COST_VIOLATION"
        ]
        assert verified.final_state.actors[actor_id].region == "北港"
    # A caller-provided ID that merely starts like a generated clock is still explicit.
    bogus = automatic.model_copy(deep=True)
    bogus.events.append(
        make_event(
            "ADVANCE_CLOCK", {"elapsed_days_delta": 1}, event_id="ir-travel:manual"
        )
    )
    assert not replay(elaborate_chapter_ir(bogus, base)).is_clean

    enough = automatic.model_copy(deep=True)
    enough.scenes[0].events = [
        make_event("ADVANCE_CLOCK", {"elapsed_days_delta": 1}, scene_no=1, seq=index)
        for index in (0, 1)
    ]
    combined = replay(elaborate_chapter_ir(enough, base))
    assert combined.is_clean and combined.final_state.actors[actor_id].region == "南港"
    assert not combined.auto_travel_records
    local = ChapterIR(
        chapter_no=1, scenes=[scene.model_copy(update={"region": "北港"})]
    )
    result = replay(elaborate_chapter_ir(local, base))
    assert (
        result.is_clean
        and result.final_state.clock == base.clock
        and not result.auto_travel_records
    )


def _daemon_proposal(
    make_event,
    *,
    mode="SELF",
    actor="CHAR-03",
    executor=None,
    visibility="COVERT_OFFSCREEN",
    op="PLANT_LATENT_CLUE",
    payload=None,
):
    from novel_forge.vnext.models import DaemonMoveProposal

    return DaemonMoveProposal(
        turn_id="rival:1:1",
        daemon_id="rival",
        initiator_id=actor,
        triggered_at_chapter=1,
        trigger_reason="PERIODIC_TICK",
        fog_of_war_sha256="fixture",
        operation_id="dm:rival:1:1",
        execution_mode=mode,
        executor_id=executor,
        execute_at_chapter=2,
        arbitration_status="ACCEPTED",
        visibility=visibility,
        observable_tell="门旁出现刻痕",
        planned_events=[
            make_event(
                op,
                payload or {"clue_id": "clue-future", "surface_desc": "门旁刻痕"},
                chapter=2,
            )
        ],
    )


def test_due_daemon_executor_modes_and_atomic_recheck(
    slice2_volume, tide_blueprint, make_event
):
    from novel_forge.vnext.daemon_runtime import (
        prepare_due_moves,
        select_triggered_daemons,
    )
    from novel_forge.vnext import DaemonProfile

    ast, world = slice2_volume(3)
    world.as_of_chapter = 1
    for status in ("DEAD", "CAPTURED"):
        world.actors["CHAR-03"].status = status
        unavailable = DaemonProfile(
            daemon_id="rival", actor_id="CHAR-03", trigger_interval_chapters=1
        )
        assert not select_triggered_daemons(
            1, ast.chapters[0], world, [unavailable], {}
        )
        for mode, executor, expected in (
            ("SELF", None, False),
            ("DELEGATED_AGENT", "CHAR-01", True),
            ("PRE_DEPLOYED_TRAP", None, True),
        ):
            move = _daemon_proposal(make_event, mode=mode, executor=executor)
            accepted, cancelled = prepare_due_moves(
                [move], world, tide_blueprint, 2, 3, []
            )
            assert bool(accepted) is expected
            assert bool(cancelled) is (not expected)
            if cancelled:
                assert move.status == "CANCELLED" and move.terminal_reason
        assert "clue-future" not in world.latent_clues
    world.actors["CHAR-01"].status = "CAPTURED"
    move = _daemon_proposal(make_event, mode="DELEGATED_AGENT", executor="CHAR-01")
    accepted, _ = prepare_due_moves([move], world, tide_blueprint, 2, 3, [])
    assert not accepted and move.status == "CANCELLED"
    world.actors["CHAR-03"].status = "ALIVE"
    move = _daemon_proposal(
        make_event,
        op="MUTATE_RESOURCE",
        payload={"owner_id": "CHAR-03", "resource_key": "salt", "delta": -3},
    )
    accepted, _ = prepare_due_moves([move], world, tide_blueprint, 2, 3, [])
    assert not accepted and "RESOURCE" in move.terminal_reason
    move = _daemon_proposal(
        make_event,
        op="TRANSFER_PROP",
        payload={
            "prop_id": "PROP-SEAL",
            "from_holder_id": "CHAR-03",
            "to_holder_id": "CHAR-01",
        },
    )
    accepted, _ = prepare_due_moves([move], world, tide_blueprint, 2, 3, [])
    assert not accepted and "PROP" in move.terminal_reason


@pytest.mark.parametrize(
    "operation,rejection",
    [("TRANSFER_PROP", "REJECTED_CONFLICT"), ("MUTATE_RESOURCE", "REJECTED_RESOURCE")],
)
def test_daemons_share_current_and_future_reservations_without_mutating_world(
    slice2_volume, tide_blueprint, make_event, operation, rejection
):
    import json
    from novel_forge.v2.llm_port import FakeLLMClient
    from novel_forge.vnext import (
        DaemonRuntime,
        DaemonArbitrator,
        DaemonProfile,
        DirectorState,
        FogOfWarProjector,
        InMemoryVNextStore,
    )

    ast, state = slice2_volume(5)
    state.as_of_chapter = 1
    from decimal import Decimal

    state.resources["盐帮"] = {"salt": Decimal("0.300000000000000000000000000000003")}
    for actor in state.actors.values():
        actor.faction_id = "盐帮"
    state.props["PROP-SEAL"].holder_id = None
    state.props["PROP-SEAL"].location = state.actors["CHAR-03"].location
    expected = state.model_dump()
    event = make_event(
        operation,
        {"prop_id": "PROP-SEAL", "from_location": "洗盐码头", "to_holder_id": "CHAR-03"}
        if operation == "TRANSFER_PROP"
        else {
            "owner_id": "盐帮",
            "resource_key": "salt",
            "delta": "-0.200000000000000000000000000000001",
        },
    )
    payload = json.dumps(
        {
            "execute_at_chapter": 4,
            "visibility": "COVERT_OFFSCREEN",
            "observable_tell": "门印更换",
            "rationale": "检查",
            "planned_events": [event.model_dump(mode="json")],
        }
    )
    store = InMemoryVNextStore()
    store.save_volume_compilation(ast)
    other_plan = json.loads(payload)
    if operation == "TRANSFER_PROP":
        other_plan["planned_events"][0]["payload"]["to_holder_id"] = "CHAR-01"
    retry = json.dumps(other_plan)
    runtime = DaemonRuntime(
        FakeLLMClient(
            responses_by_stage={"vnext_daemon": [payload, retry, retry, retry]}
        ),
        FogOfWarProjector(),
        DaemonArbitrator(),
        store,
    )
    director = DirectorState(book_id=ast.book_id, volume_no=1)
    profiles = [
        DaemonProfile(daemon_id=k, actor_id=actor, trigger_interval_chapters=1)
        for k, actor in (("B", "CHAR-01"), ("A", "CHAR-03"))
    ]
    records = runtime.tick_after_chapter(
        ast, 1, state, director, profiles, tide_blueprint, max_retries=0
    )
    assert [(r.proposal.daemon_id, r.decision.status) for r in records] == [
        ("A", "ACCEPTED_OFFSCREEN"),
        ("B", rejection),
    ]
    assert state.model_dump() == expected
    state.as_of_chapter = 2
    other = runtime.tick_after_chapter(
        ast, 2, state, director, [profiles[0]], tide_blueprint, max_retries=0
    )
    assert other[0].decision.status == rejection
    director.pending_daemon_moves[0].status = "CANCELLED"
    state.as_of_chapter = 3
    assert runtime.tick_after_chapter(
        ast, 3, state, director, [profiles[0]], tide_blueprint, max_retries=0
    )[0].decision.accepted


def test_collision_cannot_be_omitted_or_bound_to_unrelated_event(
    slice2_volume, make_event
):
    from novel_forge.vnext.models import CollisionOutcome
    from novel_forge.vnext.daemon_runtime import collision_violations

    ast, _ = slice2_volume(2)
    ch = ast.chapters[-1]
    move = _daemon_proposal(
        make_event,
        visibility="OVERT_PRESSURE",
        op="MUTATE_RESOURCE",
        payload={"owner_id": "CHAR-03", "resource_key": "salt", "delta": -1},
    )
    move.collision_id = "collision:test"
    assert collision_violations(ch, [move])[0].code == "UNRESOLVED_DAEMON_COLLISION"
    ch.resolved_collisions = [
        CollisionOutcome(
            collision_id="collision:test",
            status="EXECUTED",
            scene_nos=[1],
            realization_event_ids=["absent"],
        )
    ]
    assert collision_violations(ch, [move])
    ch.scenes[0].events = [
        make_event(
            "ADVANCE_CLOCK",
            {"elapsed_days_delta": 1},
            chapter=2,
            scene_no=1,
            event_id="irrelevant",
        )
    ]
    ch.resolved_collisions[0].realization_event_ids = ["irrelevant"]
    assert collision_violations(ch, [move])
    ch.resolved_collisions[0].realization_event_ids = []
    assert not collision_violations(ch, [move])
    ch.resolved_collisions = [
        CollisionOutcome(collision_id="collision:test", status="CANCELLED", reason="")
    ]
    assert collision_violations(ch, [move])


@pytest.mark.parametrize(
    "field",
    [
        "goal",
        "obstacle",
        "turn",
        "physical_blocking",
        "entry_physical_state",
        "exit_physical_state",
        "key_dialogue_beats",
        "insertion_instruction",
    ],
)
def test_preflight_truth_scans_dramatized_fields_not_forbidden_notes(
    slice2_volume, tide_blueprint, make_patch, field
):
    from novel_forge.vnext.preflight import run_prelock_preflight

    ast, base = slice2_volume(2)
    scene = ast.chapters[0].scenes[0]
    secret = tide_blueprint.ground_truths[0].truth
    patch = make_patch("silent", target=1, origin=2)
    patch.must_not_reveal = secret
    scene.back_patch_directives = [patch]
    assert run_prelock_preflight(ast, base, tide_blueprint, [1]).status == "PASS"
    if field == "insertion_instruction":
        patch.insertion_instruction = f"直接揭露：{secret}。"
    else:
        setattr(scene, field, [secret] if field == "key_dialogue_beats" else secret)
    result = run_prelock_preflight(ast, base, tide_blueprint, [1])
    assert result.status == "BLOCKED"
    assert any(issue.chapter_no == 1 and issue.scene_no == 1 for issue in result.issues)


def test_preflight_checks_custody_actions_but_allows_dialogue_and_current_holder(
    slice2_volume, tide_blueprint, make_event
):
    from novel_forge.vnext.preflight import run_prelock_preflight

    ast, base = slice2_volume(2)
    first = ast.chapters[0].scenes[0]
    first.events.append(
        make_event(
            "TRANSFER_PROP",
            {
                "prop_id": "PROP-SEAL",
                "from_holder_id": "CHAR-01",
                "to_holder_id": "CHAR-03",
            },
            chapter=1,
            scene_no=1,
        )
    )
    second = ast.chapters[1].scenes[0]
    second.key_dialogue_beats = ["陈潮仍随身带着残缺铜印。"]
    second.physical_blocking = "魏岬将残缺铜印收入袖中。"
    assert run_prelock_preflight(ast, base, tide_blueprint, [2]).status == "PASS"
    second.exit_physical_state = "陈潮把残缺铜印收回袖中。"
    report = run_prelock_preflight(ast, base, tide_blueprint, [2])
    assert ("PREFLIGHT_PROP_STATE_MISMATCH", 2, 1) in [
        (i.code, i.chapter_no, i.scene_no) for i in report.issues
    ]


@pytest.mark.parametrize(
    "backend", ["memory", pytest.param("postgres", marks=pytest.mark.postgres)]
)
def test_preflight_checkpoint_isolated_from_final_audit(backend, request):
    from novel_forge.vnext.checkpoints import RunCheckpoint
    from novel_forge.vnext.storage import InMemoryVNextStore, PostgresVNextStore
    from uuid import uuid4

    store = (
        InMemoryVNextStore()
        if backend == "memory"
        else PostgresVNextStore(request.getfixturevalue("postgres_dsn"))
    )
    store.ensure_schema()
    book = f"preflight-{uuid4().hex}"
    params = dict(
        run_key="r",
        book_id=book,
        volume_no=1,
        unit_id="1",
        input_digest="1" * 64,
        base_commit_digest="2" * 64,
        effective_blueprint_digest="3" * 64,
        stage_version="1",
    )
    early = RunCheckpoint(phase="pass3_preflight", **params)
    late = RunCheckpoint(phase="pass4_audit", **params)
    for cp in (early, late):
        store.save_checkpoint(cp)
        assert store.get_checkpoint(book, 1, cp.phase, "1") == cp
    assert store.list_checkpoints(book, 1, "pass3_preflight") == [early]
    assert store.list_checkpoints(book, 1, "pass4_audit") == [late]
    assert {cp.phase for cp in store.list_checkpoints(book, 1)} == {
        early.phase,
        late.phase,
    }
    store.invalidate_checkpoints(book, 1, "pass4_audit")
    assert store.get_checkpoint(book, 1, early.phase, "1") == early
    assert store.get_checkpoint(book, 1, late.phase, "1").status == "STALE"


@pytest.mark.postgres
def test_postgres_volume_roundtrips_operations_reservations_and_collision_outcomes(
    postgres_dsn, tmp_path, tide_blueprint, make_event
):
    from decimal import Decimal
    import json
    from uuid import uuid4

    from novel_forge.v2.llm_port import FakeLLMClient
    from novel_forge.v2.storage import PostgresStoryStore
    from novel_forge.vnext import (
        DaemonProfile,
        PostgresVNextStore,
        VolumeCompiler,
        WorldReplayEngine,
        bootstrap_world_from_blueprint,
        lock_chapters,
    )
    from novel_forge.vnext.models import CollisionOutcome
    from test_v33_volume_context_and_frontier import chapter, road

    book = tide_blueprint.book_id = f"v33-safety-{uuid4().hex}"
    tide_blueprint.volumes[0].chapter_end = 3
    base = bootstrap_world_from_blueprint(tide_blueprint)
    exact = "0.123456789012345678901234567890123"
    base.resources["CHAR-01"].update(salt=Decimal("0.3"), trace_mineral=Decimal(exact))
    base.resource_units["salt"] = "袋"
    store = PostgresVNextStore(postgres_dsn)
    story = PostgresStoryStore(postgres_dsn, tmp_path, role="test")
    store.ensure_schema()
    story.ensure_schema()

    def debit(number, delta, op_id, **fields):
        return make_event(
            "MUTATE_RESOURCE",
            {
                "owner_id": "CHAR-01",
                "resource_key": "salt",
                "delta": delta,
                "unit": "袋",
            },
            chapter=number,
            operation_id=op_id,
            effect_id="debit" if op_id else None,
            visibility_scope="PRIVATE",
            **fields,
        )

    begin = debit(
        1,
        -0.1,
        "market:one",
        event_id="deliver",
        entity_refs=["bell"],
        observer_ids=["CHAR-03"],
    )
    executed_id = "dm:B:ch1_to_2:a1"
    payment = debit(2, -0.2, None, event_id="deliver", actor_id="CHAR-01")
    arrest = make_event(
        "ACTOR_STATUS", {"status": "CAPTURED"}, actor_id="CHAR-03", chapter=2, seq=1
    )
    second = chapter(2, [payment, arrest])
    second.resolved_collisions = [
        CollisionOutcome(
            collision_id="collision:" + executed_id,
            status="EXECUTED",
            scene_nos=[1],
            realization_event_ids=["deliver"],
            reason="当场交清尾款",
        )
    ]
    plans = [
        {
            "execute_at_chapter": 3,
            "visibility": "DIRECT_COLLISION",
            "rationale": "封闭码头",
            "planned_events": [
                make_event(
                    "PLANT_LATENT_CLUE",
                    {"clue_id": "longline:gate", "surface_desc": "封条"},
                    chapter=3,
                ).model_dump(mode="json")
            ],
        },
        {
            "execute_at_chapter": 2,
            "visibility": "OVERT_PRESSURE",
            "rationale": "收取尾款",
            "planned_events": [payment.model_dump(mode="json")],
        },
    ]
    fake = FakeLLMClient(
        responses_by_stage={
            "vnext_pass1_chapter_ir": [
                chapter(1, [begin]).model_dump_json(),
                second.model_dump_json(),
                chapter(3).model_dump_json(),
            ],
            "vnext_daemon": [json.dumps(p, ensure_ascii=False) for p in plans],
        }
    )
    profiles = [
        DaemonProfile(
            daemon_id=key,
            actor_id=actor,
            watched_entities=["bell"],
            trigger_interval_chapters=10,
        )
        for key, actor in [("A", "CHAR-03"), ("B", "CHAR-01")]
    ]
    compiler = VolumeCompiler(
        store, story, fake, tide_blueprint, tmp_path, daemons=profiles
    )
    ast, final, _ = compiler.run_pass1_forward_ir(1, road(1, 1, 3), base)
    assert final.resources["CHAR-01"]["salt"] == 0
    reread = PostgresVNextStore(postgres_dsn)
    fetched = reread.get_volume_ast(book, 1)
    assert fetched == ast
    evidence = reread.get_volume_replay_report(book, 1, ast.ast_revision)
    assert evidence.final_state == final
    assert (executed_id, executed_id + ":1") in evidence.final_state.executed_operations
    assert Decimal(
        str(evidence.final_state.resources["CHAR-01"]["trace_mineral"])
    ) == Decimal(exact)
    settlements = [
        item
        for group in fetched.roadmap["daemon_settlements"].values()
        for item in group
    ]
    assert {item["status"] for item in settlements} == {"CANCELLED", "EXECUTED"}
    assert next(item for item in settlements if item["status"] == "CANCELLED")[
        "terminal_reason"
    ]
    turns = reread.list_daemon_turns(book, 1, ast.ast_revision)
    assert {(turn.daemon_id, turn.status) for turn in turns} == {
        ("A", "CANCELLED"),
        ("B", "EXECUTED"),
    }
    assert fetched.chapters[1].resolved_collisions[0].realization_event_ids == [
        "deliver~2"
    ]
    (indexed,) = reread.query_events_by_entities(
        book,
        ["bell"],
        [],
        2,
        None,
        scope="selected_revision",
        selected_revision=(1, ast.ast_revision),
    )
    assert (
        indexed.operation_id,
        indexed.effect_id,
        indexed.visibility_scope,
        indexed.observer_ids,
    ) == ("market:one", "debit", "PRIVATE", ["CHAR-03"])
    replay = WorldReplayEngine.replay_volume(base, fetched, tide_blueprint)
    assert replay.is_clean and replay.final_state == final
    assert lock_chapters(
        fetched, base, reread, blueprint=tide_blueprint
    ).locked_chapters == [1, 2, 3]


def test_pre_audit_cache_binds_chapter_and_unknown_blocks_lock(
    slice2_volume, tide_blueprint
):
    from novel_forge.v2.storage import InMemoryStoryStore
    from novel_forge.v2.llm_port import FakeLLMClient
    from novel_forge.vnext.director_gate import lock_chapters
    from novel_forge.vnext.preflight import (
        PreflightRejectedError,
        run_prelock_preflight,
    )
    from novel_forge.vnext.storage import InMemoryVNextStore

    ast, base = slice2_volume(3)
    store, story = InMemoryVNextStore(), InMemoryStoryStore()
    llm = FakeLLMClient(
        responses_by_stage={"continuity_audit": ['{"issues":[]}', '{"issues":[]}']}
    )
    options = dict(store=store, story_store=story, llm=llm, pre_audit=True)
    result = run_prelock_preflight(ast, base, tide_blueprint, [2], **options)
    assert (
        result.status == "PASS" and not result.cached_chapters and len(llm.calls) == 1
    )
    assert run_prelock_preflight(
        ast, base, tide_blueprint, [2], **options
    ).cached_chapters == [2]
    assert len(llm.calls) == 1
    old = ast.chapters[1].scenes[0].goal
    ast.chapters[1].scenes[0].goal = "新的目标"
    assert not run_prelock_preflight(
        ast, base, tide_blueprint, [2], **options
    ).cached_chapters
    assert len(llm.calls) == 2
    ast.chapters[1].scenes[0].goal = old
    assert run_prelock_preflight(
        ast, base, tide_blueprint, [2], **options
    ).cached_chapters == [2]
    unavailable = FakeLLMClient(responses_by_stage={"continuity_audit": ["bad json"]})
    with pytest.raises(PreflightRejectedError) as rejected:
        lock_chapters(
            ast,
            base,
            store,
            chapter_nos=[1],
            blueprint=tide_blueprint,
            pre_audit=True,
            story_store=story,
            llm=unavailable,
        )
    assert rejected.value.preflight_report.status == "UNKNOWN"
    assert store.get_volume_ast(ast.book_id, 1) is None


def test_preflight_records_dead_cast_and_adjacent_unmodeled_seizure(
    slice2_volume, tide_blueprint
):
    from novel_forge.vnext.preflight import run_prelock_preflight

    ast, base = slice2_volume(2)
    ast.chapters[0].scenes[0].exit_physical_state = "残缺铜印已交给魏岬扣留。"
    next_scene = ast.chapters[1].scenes[0]
    next_scene.physical_blocking = "陈潮把残缺铜印收入袖中。"
    next_scene.key_dialogue_beats = ["残缺铜印留在魏岬处。"]
    found = run_prelock_preflight(ast, base, tide_blueprint, [2])
    assert any(i.code == "PREFLIGHT_PROP_STATE_MISMATCH" for i in found.issues)
    next_scene.physical_blocking = "陈潮摊开双手。"
    assert run_prelock_preflight(ast, base, tide_blueprint, [2]).status == "PASS"
    base.actors["CHAR-01"].status = "DEAD"
    assert any(
        i.code == "DEAD_ACTOR_ACTIVE"
        for i in run_prelock_preflight(ast, base, tide_blueprint, [2]).issues
    )


def test_old_locked_ir_is_checked_before_first_writer_call(
    tmp_path, slice2_volume, tide_blueprint
):
    from novel_forge.v2.llm_port import FakeLLMClient
    from novel_forge.v2.storage import InMemoryStoryStore
    from novel_forge.vnext.blueprint_bridge import bootstrap_director_from_blueprint
    from novel_forge.vnext.preflight import PreflightRejectedError
    from novel_forge.vnext.rendering import VolumeRenderer
    from novel_forge.vnext.storage import InMemoryVNextStore

    ast, base = slice2_volume(1)
    ast.chapters[0].lifecycle = "LOCKED_IR"
    ast.chapters[0].scenes[0].turn = tide_blueprint.ground_truths[0].truth
    store, llm = InMemoryVNextStore(), FakeLLMClient([])
    store.save_volume_compilation(ast)
    renderer = VolumeRenderer(
        store, InMemoryStoryStore(), llm, tide_blueprint, tmp_path
    )
    with pytest.raises(PreflightRejectedError, match="PREFLIGHT_EARLY_TRUTH_LEAK"):
        renderer.render(ast, base, bootstrap_director_from_blueprint(tide_blueprint, 1))
    assert not llm.calls


def test_cached_semantic_failure_is_unknown_and_pre_audit_is_opt_in(
    slice2_volume, tide_blueprint, monkeypatch
):
    from novel_forge.v2.llm_port import FakeLLMClient
    from novel_forge.v2.storage import InMemoryStoryStore
    from novel_forge.vnext.cli import make_parser
    from novel_forge.vnext.preflight import run_prelock_preflight
    from novel_forge.vnext.storage import InMemoryVNextStore

    ast, base = slice2_volume(1)
    node = make_parser()
    assert not node.parse_args(["lock", "book", "--volume", "1"]).pre_audit
    assert node.parse_args(["lock", "book", "--volume", "1", "--pre-audit"]).pre_audit
    store = InMemoryVNextStore()
    llm = FakeLLMClient(['{"issues":[]}'])
    opts = dict(store=store, story_store=InMemoryStoryStore(), llm=llm)
    assert (
        run_prelock_preflight(ast, base, tide_blueprint, [1], **opts).status == "PASS"
    )
    assert not llm.calls
    opts["pre_audit"] = True
    assert (
        run_prelock_preflight(ast, base, tide_blueprint, [1], **opts).status == "PASS"
    )
    (cp,) = store.list_checkpoints(ast.book_id, 1, "pass3_preflight")
    monkeypatch.setattr(
        store,
        "get_checkpoint",
        lambda *_: cp.model_copy(update={"output_digest": "f" * 64}),
    )
    assert (
        run_prelock_preflight(ast, base, tide_blueprint, [1], **opts).status
        == "UNKNOWN"
    )
    assert len(llm.calls) == 1


def test_daemon_cannot_spend_another_actors_balance(
    slice2_volume, tide_blueprint, make_event
):
    import json
    from novel_forge.v2.llm_port import FakeLLMClient
    from novel_forge.vnext import (
        DaemonArbitrator,
        DaemonProfile,
        DaemonRuntime,
        DirectorState,
        FogOfWarProjector,
        InMemoryVNextStore,
    )

    ast, state = slice2_volume(3)
    state.as_of_chapter = 1
    state.resources["CHAR-01"] = {"salt": 9}
    event = make_event(
        "MUTATE_RESOURCE", {"owner_id": "CHAR-01", "resource_key": "salt", "delta": -1}
    )
    response = json.dumps(
        {
            "execute_at_chapter": 2,
            "visibility": "OVERT_PRESSURE",
            "rationale": "扣款",
            "planned_events": [event.model_dump()],
        }
    )
    store = InMemoryVNextStore()
    store.save_volume_compilation(ast)
    runtime = DaemonRuntime(
        FakeLLMClient(responses_by_stage={"vnext_daemon": [response]}),
        FogOfWarProjector(),
        DaemonArbitrator(),
        store,
    )
    director = DirectorState(book_id=ast.book_id, volume_no=1)
    (record,) = runtime.tick_after_chapter(
        ast,
        1,
        state,
        director,
        [
            DaemonProfile(
                daemon_id="rival", actor_id="CHAR-03", trigger_interval_chapters=1
            )
        ],
        tide_blueprint,
        max_retries=0,
    )
    assert record.decision.status == "REJECTED_RESOURCE"
    assert not director.pending_daemon_moves and state.resources["CHAR-01"]["salt"] == 9


@pytest.mark.parametrize("provided", ["missing", "changed", "matching"])
def test_compiled_preflight_requires_bound_effective_blueprint(
    slice2_volume, tide_blueprint, provided
):
    from novel_forge.vnext import canonical_sha256, InMemoryVNextStore
    from novel_forge.vnext.director_gate import lock_chapters
    from novel_forge.vnext.preflight import PreflightRejectedError

    ast, world = slice2_volume(1)
    ast.roadmap["effective_blueprint_digest"] = canonical_sha256(
        tide_blueprint.model_dump(mode="json")
    )
    bp = tide_blueprint.model_copy(deep=True)
    if provided == "missing":
        bp = None
    elif provided == "changed":
        bp.ground_truths[0].reveal_window_start = 1
    store = InMemoryVNextStore()
    if provided == "matching":
        store.save_volume_compilation(ast)
        assert lock_chapters(ast, world, store, blueprint=bp).locked_chapters == [1]
    else:
        with pytest.raises(
            PreflightRejectedError, match="PREFLIGHT_BLUEPRINT_MISMATCH"
        ):
            lock_chapters(ast, world, store, blueprint=bp)
        assert store.get_volume_ast(ast.book_id, 1) is None


@pytest.mark.parametrize(
    "backend", ["memory", pytest.param("postgres", marks=pytest.mark.postgres)]
)
def test_pre_audit_concurrent_calls_share_one_attempt_and_cache_unknown(
    slice2_volume, tide_blueprint, request, backend, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from uuid import uuid4

    from novel_forge.v2.llm_port import FakeLLMClient
    from novel_forge.v2.storage import InMemoryStoryStore
    from novel_forge.vnext.preflight import run_prelock_preflight
    from novel_forge.vnext.rendering import _Pass4Auditor
    from novel_forge.vnext.storage import InMemoryVNextStore, PostgresVNextStore

    ast, world = slice2_volume(1)
    ast.book_id = world.book_id = tide_blueprint.book_id = "preflight-" + uuid4().hex
    if backend == "postgres":
        dsn = request.getfixturevalue("postgres_dsn")
        main, other = PostgresVNextStore(dsn), PostgresVNextStore(dsn)
        main.ensure_schema()
    else:
        main = other = InMemoryVNextStore()
    entered, release = Event(), Event()
    calls = []

    def audit(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
            raise TimeoutError("provider timeout")
        return []

    monkeypatch.setattr(_Pass4Auditor, "audit", audit)

    def check(store):
        return run_prelock_preflight(
            ast,
            world,
            tide_blueprint,
            [1],
            pre_audit=True,
            store=store,
            story_store=InMemoryStoryStore(),
            llm=FakeLLMClient([]),
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(check, main)
        try:
            assert entered.wait(3)
            assert pool.submit(check, other).result(timeout=2).status == "UNKNOWN"
        finally:
            release.set()
        assert first.result().status == "UNKNOWN"
    assert check(other).status == "UNKNOWN"
    assert len(calls) == 1
    other.invalidate_checkpoints(ast.book_id, 1, "pass3_preflight")
    assert check(other).status == "PASS"
    assert check(main).cached_chapters == [1]
    assert len(calls) == 2
