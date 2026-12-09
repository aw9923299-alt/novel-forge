import json
from uuid import uuid4

import pytest

from novel_forge.v2.llm_port import FakeLLMClient, _model_override
from novel_forge.vnext import (
    DaemonArbitrator,
    DaemonMoveProposal,
    DaemonProfile,
    DaemonRuntime,
    DirectorState,
    EpistemicEdge,
    FogOfWarProjector,
    InMemoryVNextStore,
    PostgresVNextStore,
    derive_default_daemons,
    epistemic_key,
    select_triggered_daemons,
)


def test_daemon_defaults_and_dual_trigger_skip_dead(
    tide_blueprint, slice2_volume, make_event
):
    (profile,) = derive_default_daemons(tide_blueprint)
    assert profile.actor_id == "CHAR-03" and profile.trigger_interval_chapters == 3
    assert "洗盐码头" in profile.watched_entities
    ast, state = slice2_volume(5)
    profile.watched_entities = ["PROP-SEAL"]
    assert select_triggered_daemons(2, ast.chapters[1], state, [profile], {}) == []
    assert select_triggered_daemons(3, ast.chapters[2], state, [profile], {}) == [
        (profile, "PERIODIC_TICK")
    ]
    ch2 = ast.chapters[1]
    ch2.events = [
        make_event(
            "ADVANCE_CLOCK",
            {"elapsed_days_delta": 1},
            chapter=2,
            entity_refs=["PROP-SEAL"],
        )
    ]
    assert select_triggered_daemons(2, ch2, state, [profile], {}) == [
        (profile, "EVENT_INTERRUPT")
    ]
    state.actors["CHAR-03"].status = "DEAD"
    assert not select_triggered_daemons(2, ch2, state, [profile], {})
    assert not select_triggered_daemons(3, ast.chapters[2], state, [profile], {})


def test_slice3_models_route_with_daemon_specific_precedence(monkeypatch):
    keys = (
        "NOVEL_FORGE_VNEXT_DAEMON_MODEL",
        "NOVEL_FORGE_VNEXT_DIRECTOR_MODEL",
        "NOVEL_FORGE_V2_PLANNER_MODEL",
        "NOVEL_FORGE_V2_DEFAULT_MODEL",
    )
    for key, value in zip(
        keys, ["daemon", "director", "planner", "default"], strict=True
    ):
        monkeypatch.setenv(key, value)
    stages = ("vnext_pass0_branch", "vnext_pass0_select", "vnext_pass1_chapter_ir")
    assert all(_model_override(stage) == "director" for stage in stages)
    for key, value in zip(
        keys, ["daemon", "director", "planner", "default"], strict=True
    ):
        assert _model_override("vnext_daemon") == value
        monkeypatch.delenv(key)


@pytest.mark.parametrize(
    "backend", ["memory", pytest.param("postgres", marks=pytest.mark.postgres)]
)
def test_scope_retries_and_persists_every_daemon_turn(
    backend, request, tide_blueprint, slice2_volume, make_event
):
    ast, state = slice2_volume(5, book_id=f"daemon-{uuid4().hex}")
    tide_blueprint.book_id = ast.book_id
    state.as_of_chapter = 3
    state.epistemic_edges[epistemic_key("CHAR-03", "GT-01")] = EpistemicEdge(
        holder_id="CHAR-03",
        fact_id="GT-01",
        stance="MISLED",
        believed_content="盐船昨夜已经空载",
        source_chapter=2,
    )
    state.resources["CHAR-03"] = {"salt": 2}
    daemon = DaemonProfile(
        daemon_id="rival", actor_id="CHAR-03", objective=state.facts["GT-03"]
    )
    replies = []
    for delta in (-5, -1):
        event = make_event(
            "MUTATE_RESOURCE",
            {"owner_id": "CHAR-03", "resource_key": "salt", "delta": delta},
            chapter=4,
        )
        replies.append(
            json.dumps(
                {
                    "execute_at_chapter": 4,
                    "visibility": "DIRECT_COLLISION",
                    "rationale": "封住北面路口",
                    "planned_events": [event.model_dump(mode="json")],
                },
                ensure_ascii=False,
            )
        )
    llm = FakeLLMClient(responses_by_stage={"vnext_daemon": replies})
    store = (
        InMemoryVNextStore()
        if backend == "memory"
        else PostgresVNextStore(request.getfixturevalue("postgres_dsn"))
    )
    store.ensure_schema()
    store.save_volume_compilation(ast)
    director = DirectorState(book_id=ast.book_id, volume_no=1)
    runtime = DaemonRuntime(llm, FogOfWarProjector(), DaemonArbitrator(), store)
    turns = runtime.tick_after_chapter(
        ast, 3, state, director, [daemon], tide_blueprint
    )
    assert [turn.decision.status for turn in turns] == [
        "REJECTED_RESOURCE",
        "ACCEPTED_COLLISION",
    ]
    assert (
        turns[0].fog_of_war_sha256 == turns[1].fog_of_war_sha256
        and len(turns[0].fog_of_war_sha256) == 64
    )
    assert [turn.attempt_no for turn in turns] == [1, 2]
    for system, user, temperature, mode, stage in llm.calls:
        assert "盐船昨夜已经空载" in user
        assert all(text not in (system + user) for text in state.facts.values())
        assert (temperature, mode, stage) == (0.5, True, "vnext_daemon")
    assert "INSUFFICIENT_RESOURCE" in llm.calls[1][1]
    assert store.list_daemon_turns(ast.book_id, 1, 1) == [
        turn.proposal for turn in turns
    ]
    assert director.pending_daemon_moves == [turns[1].proposal] and state.resources[
        "CHAR-03"
    ] == {"salt": 2}
    assert runtime.tick_after_chapter(ast, 3, state, director, [daemon]) == []


def test_arbitrator_rejects_unobservable_hit_and_premature_disclosure(
    tide_blueprint, slice2_volume, make_event
):
    ast, world = slice2_volume(6)
    prefix = dict(
        turn_id="turn",
        daemon_id="daemon",
        triggered_at_chapter=1,
        trigger_reason="PERIODIC_TICK",
        fog_of_war_sha256="a" * 64,
    )
    for visibility, event, reason in (
        (
            "COVERT_OFFSCREEN",
            make_event("ADVANCE_CLOCK", {"elapsed_days_delta": 1}, chapter=2),
            "物理痕迹",
        ),
        (
            "DIRECT_COLLISION",
            make_event(
                "ACTOR_STATUS", {"actor_id": "CHAR-01", "status": "DEAD"}, chapter=2
            ),
            "核心角色",
        ),
        (
            "DIRECT_COLLISION",
            make_event("RESOLVE_TRUTH", {"truth_id": "GT-03"}, chapter=2),
            "EARLY_TRUTH_LEAK",
        ),
    ):
        move = DaemonMoveProposal(
            **prefix,
            execute_at_chapter=2,
            visibility=visibility,
            planned_events=[event],
        )
        decision = DaemonArbitrator.arbitrate(
            move, world, tide_blueprint, 1, ast.chapter_end
        )
        assert decision.status == "REJECTED_GUARDRAIL" and reason in decision.reason
