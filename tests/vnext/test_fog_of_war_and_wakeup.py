import pytest

from novel_forge.vnext import (
    ActorState,
    ChapterIR,
    FactionRecord,
    FogOfWarProjector,
    GraphWakeupEngine,
    InMemoryVNextStore,
    PropRecord,
    VolumeAST,
    WorldEngine,
    WorldReplayEngine,
    WorldState,
    bootstrap_world_from_blueprint,
    canonical_sha256,
)


def test_fog_excludes_objective_truth_and_private_knowledge(tide_blueprint, make_event):
    state = bootstrap_world_from_blueprint(tide_blueprint)
    state.actors["CHAR-03"].faction_id = "盐帮"
    state.actors["CHAR-01"].location = "主角专用密仓"
    state.as_of_chapter = 4
    false_report = "潮册已送进北堤盐栈"
    misled_truth, hidden_truth = state.facts["GT-01"], state.facts["GT-03"]
    chapter = 4
    mislead = make_event(
        "SET_BELIEF",
        {
            "holder_id": "CHAR-03",
            "fact_id": "GT-01",
            "stance": "MISLED",
            "believed_content": false_report,
        },
        chapter=chapter,
        actor_id="CHAR-01",
    )
    secret = make_event(
        "SET_BELIEF",
        {
            "holder_id": "CHAR-01",
            "fact_id": "GT-03",
            "stance": "TRUE_KNOWN",
            "public": True,
        },
        chapter=chapter,
        seq=1,
    )
    assert WorldEngine.apply_event(state, mislead) == []
    prior = make_event(
        "PLANT_LATENT_CLUE",
        {
            "clue_id": "secret-rubbing",
            "fact_id": "GT-03",
            "surface_desc": "拓痕",
            "holder_id": "CHAR-01",
        },
        chapter=chapter - 1,
        seq=0,
    )
    assert not WorldEngine.apply_event(state, prior)
    secret.payload["evidence_clue_id"] = "secret-rubbing"
    assert WorldEngine.apply_event(state, secret) == []
    private_report = "舵手以为旧册已经冲走"
    private_belief = make_event(
        "SET_BELIEF",
        {
            "holder_id": "CHAR-01",
            "fact_id": "GT-01",
            "stance": "SUSPECTED",
            "believed_content": private_report,
            "public": True,
        },
        chapter=chapter,
        seq=5,
        entity_refs=["ash"],
        observable_tell=private_report,
    )
    assert WorldEngine.apply_event(state, private_belief) == []
    state.revealed_truths["GT-01"] = chapter
    watched = make_event(
        "PLANT_LATENT_CLUE",
        {"clue_id": "ash", "surface_desc": hidden_truth},
        chapter=chapter,
        seq=2,
        observable_tell="门槛残留灰盐",
        observer_ids=["CHAR-03"],
        origin="OFF_SCREEN_DAEMON",
    )
    leaked = make_event(
        "PLANT_LATENT_CLUE",
        {"clue_id": "ash", "surface_desc": hidden_truth},
        chapter=chapter,
        seq=3,
        observable_tell=f"侦得：{misled_truth}",
        origin="OFF_SCREEN_DAEMON",
    )
    public = make_event(
        "CHANGE_RELATION",
        {
            "source_id": "CHAR-01",
            "target_id": "盐帮",
            "stance": hidden_truth,
            "public": True,
        },
        chapter=chapter,
        seq=4,
        observable_tell="盐帮收回航旗",
        visibility_scope="PUBLIC",
    )
    later = make_event(
        "ADVANCE_CLOCK",
        {"elapsed_days_delta": 1, "public": True},
        chapter=5,
        observable_tell="未来不能出现",
    )
    events = [mislead, secret, watched, leaked, public, later, private_belief]
    view = FogOfWarProjector.project_view(state, "CHAR-03", events, {"ash"})
    dump = view.model_dump_json()
    assert false_report in dump and "门槛残留灰盐" in dump and "盐帮收回航旗" in dump
    for secret_text in (
        misled_truth,
        hidden_truth,
        "GT-03",
        "主角专用密仓",
        "未来不能出现",
        private_report,
        "三艘盐舢板",
    ):
        assert secret_text not in dump
    assert view.actor.actor_id == "CHAR-03"
    assert view.public_faction.faction_id == "盐帮"
    assert view.controlled_props == {} and view.controlled_resources == {}
    assert [(edge.holder_id, edge.fact_id, edge.stance) for edge in view.beliefs] == [
        ("CHAR-03", "GT-01", "MISLED")
    ]
    assert [item.op for item in view.observations] == [None, "CHANGE_RELATION"]
    assert view.fog_of_war_sha256 == canonical_sha256(
        view.model_dump(mode="json", exclude={"fog_of_war_sha256"})
    )
    assert view == FogOfWarProjector.project_view(
        state, "CHAR-03", list(reversed(events)), {"ash"}
    )
    view.actor.location = "已修改投影"
    assert state.actors["CHAR-03"].location != view.actor.location


@pytest.mark.parametrize("anchor", ["region", "faction"])
def test_100_chapters_wakes_char_old_and_seal_without_naming_them(make_event, anchor):
    book = "century"
    region = "北境港口"
    base = WorldState(
        book_id=book,
        actors={
            "CHAR-OLD": ActorState(
                actor_id="CHAR-OLD", name="老盐商", region=region, faction_id="盐帮"
            ),
            "CHAR-01": ActorState(actor_id="CHAR-01", name="陈潮"),
            "RIVAL": ActorState(actor_id="RIVAL", name="旧债主", region="西堤"),
            "THIRD": ActorState(actor_id="THIRD", name="债主的仇家", region="东岛"),
        },
        props={
            "PROP-SEAL": PropRecord(
                prop_id="PROP-SEAL", name="残缺铜印", holder_id="CHAR-OLD"
            )
        },
        factions={
            "盐帮": FactionRecord(
                faction_id="盐帮", name="盐帮", region=region, last_active_chapter=84
            )
        },
        relations={"CHAR-OLD->RIVAL": "欠债", "RIVAL->THIRD": "敌对"},
    )
    chapters = [
        ChapterIR(
            chapter_no=chapter,
            events=[
                make_event("ADVANCE_CLOCK", {"elapsed_days_delta": 1}, chapter=chapter),
            ],
        )
        for chapter in range(1, 101)
    ]
    chapters[2] = ChapterIR(
        chapter_no=3,
        events=[
            make_event(
                "MUTATE_RESOURCE",
                {"owner_id": "CHAR-OLD", "resource_key": "salt", "delta": 2},
                chapter=3,
                actor_id="CHAR-OLD",
                entity_refs=["PROP-SEAL"],
            ),
            make_event(
                "PLANT_LATENT_CLUE",
                {"clue_id": "CLUE-ASH", "surface_desc": "斜格盐纹"},
                chapter=3,
                seq=1,
                entity_refs=["CHAR-OLD"],
            ),
        ],
    )
    chapters[84] = ChapterIR(
        chapter_no=85,
        events=[
            make_event(
                "MOVE_ACTOR",
                {"location": region},
                chapter=85,
                actor_id="CHAR-01",
                region=region,
            ),
        ],
    )
    for committed in chapters[:84]:
        committed.lifecycle = "RENDERED_PROSE"
    ast = VolumeAST(book_id=book, volume_no=1, chapters=chapters)
    store = InMemoryVNextStore()
    store.save_volume_compilation(ast)
    prefix = VolumeAST(book_id=book, volume_no=1, chapters=chapters[:84])
    state = WorldReplayEngine.replay_volume(base, prefix).final_state
    assert (
        state.as_of_chapter == 84 and state.actors["CHAR-OLD"].last_active_chapter == 3
    )
    anchors = (
        {"active_regions": [region]}
        if anchor == "region"
        else {"active_faction_ids": ["盐帮"]}
    )
    result = GraphWakeupEngine(store).wakeup(
        85, state, active_actor_ids=["CHAR-01"], **anchors
    )
    ranked = [candidate.entity_id for candidate in result]
    print(f"100 chapters / anchor={anchor} / wakeup={ranked}")
    assert ranked[0] == "CLUE-ASH"
    assert "THIRD" not in ranked and "CHAR-01" not in ranked
    assert {"CHAR-OLD", "PROP-SEAL", "RIVAL"} <= set(ranked)
    assert len(result) <= 5
    by_id = {candidate.entity_id: candidate for candidate in result}
    assert len(by_id["CHAR-OLD"].path) == 2
    assert by_id["PROP-SEAL"].path[-2:] == ["CHAR-OLD", "PROP-SEAL"]
    assert by_id["PROP-SEAL"].last_exit_state["holder_id"] == "CHAR-OLD"
    assert [event.chapter_no for event in by_id["PROP-SEAL"].recent_events] == [3]
    assert all(
        candidate.wakeup_reason and len(candidate.recent_events) <= 2
        for candidate in result
    )
    assert GraphWakeupEngine(store, top_k=2).wakeup(85, state, **anchors) == result[:2]
