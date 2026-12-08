"""COMPATIBILITY: Lowering projects compiled facts into the existing V2 writer contracts."""

from collections import defaultdict

from novel_forge.v2.models import (
    BookBlueprint,
    ChapterPlan,
    ChapterSkeleton,
    CharacterState,
    FactionState,
    GenreFacets,
    InformationGap,
    OpenHook,
    PayoffDebt,
    ProgressionEntry,
    PropState,
    SceneCard,
    SceneSkeleton,
    StateLedger,
    WorldClock,
)

from .models import ChapterIR, DirectorState, SceneIR, WorldState

_MODES = {"setup", "escalation", "reversal", "volume_climax", "finale"}


def world_state_to_v2_ledger(
    world_state: WorldState, director_state: DirectorState, blueprint: BookBlueprint
) -> StateLedger:
    if (
        world_state.book_id != director_state.book_id
        or blueprint.book_id != world_state.book_id
    ):
        raise ValueError("world, director and blueprint belong to different books")
    rules = "\n".join(
        f"{rule.rule}（代价：{rule.cost}，例外：{rule.exception}）"
        for rule in blueprint.world_rules
    )
    living = {character.char_id: character for character in blueprint.characters}
    relationships = defaultdict(dict)
    for pair, stance in world_state.relations.items():
        source, separator, target = pair.partition("->")
        if separator:
            relationships[source][target] = stance
    characters = {
        key: CharacterState(
            char_id=key,
            name=actor.name,
            status=actor.status.lower(),
            location=actor.location,
            current_goal=living[key].desire if key in living else "",
            resources=sorted(
                resource
                for resource, balance in world_state.resources.get(key, {}).items()
                if balance > 0
            ),
            relationships=relationships[key],
            last_seen_chapter=actor.last_active_chapter,
        )
        for key, actor in world_state.actors.items()
    }
    epistemic = defaultdict(list)
    for edge in world_state.epistemic_edges.values():
        epistemic[edge.fact_id].append(edge)
    gaps = {}
    for key, truth in sorted(world_state.facts.items()):
        edges = sorted(epistemic.get(key, []), key=lambda item: item.holder_id)
        known = [edge.holder_id for edge in edges if edge.stance == "TRUE_KNOWN"]
        misled = {
            edge.holder_id: edge.believed_content
            for edge in edges
            if edge.stance == "MISLED"
        }
        age = [edge.source_chapter for edge in edges]
        gaps[key] = InformationGap(
            gap_id=key,
            fact_truth=truth,
            holders=known,
            misled_targets=misled,
            stakes="",
            status="resolved"
            if key in world_state.revealed_truths
            else ("partially_exposed" if known else "active"),
            introduced_chapter=min(age, default=0),
            last_changed_chapter=max(age, default=None),
        )
    facets = GenreFacets(
        world_clock=WorldClock.model_validate(world_state.clock.model_dump()),
        progression={
            key: ProgressionEntry(
                entity_id=key,
                numeric_resources=world_state.resources.get(key, {}),
                **(
                    world_state.progression[key].model_dump()
                    if key in world_state.progression
                    else {}
                ),
            )
            for key in sorted(
                world_state.resources.keys() | world_state.progression.keys()
            )
        },
        factions={
            key: FactionState(
                **item.model_dump(exclude={"last_active_chapter"}),
                last_seen_chapter=item.last_active_chapter,
            )
            for key, item in world_state.factions.items()
        },
        payoff_bank={
            key: PayoffDebt.model_validate(debt.model_dump())
            for key, debt in director_state.payoff_bank.items()
        },
    )
    goal = next(
        (
            volume.volume_goal
            for volume in blueprint.volumes
            if volume.volume_no == director_state.volume_no
        ),
        "",
    )
    return StateLedger(
        book_id=world_state.book_id,
        current_chapter=world_state.as_of_chapter,
        world_rules_summary=rules[:1500],
        volume_arc_goal=goal,
        characters=characters,
        info_gaps=gaps,
        props={
            key: PropState.model_validate(
                prop.model_dump(
                    include={
                        "prop_id",
                        "name",
                        "holder_id",
                        "location",
                        "condition",
                        "last_changed_chapter",
                    }
                )
            )
            for key, prop in world_state.props.items()
        },
        open_hooks={
            key: OpenHook(
                hook_id=key,
                description=clue.surface_desc,
                urgency="long_term" if key.startswith("longline:") else "arc",
                status="open" if clue.resolved_chapter is None else "paid_off",
                introduced_chapter=clue.planted_chapter,
                last_changed_chapter=clue.resolved_chapter,
            )
            for key, clue in world_state.latent_clues.items()
        },
        genre_facets=facets,
        tactics_history={
            key: tags
            for key, tags in director_state.tactics_history.items()
            if key <= world_state.as_of_chapter
        },
    )


def _blocking(scene: SceneIR, dialogue: list[str]) -> str:
    parts = [scene.physical_blocking or scene.turn or scene.goal or scene.location]
    if len(dialogue) > 4:
        parts.append("其余对白锚点：" + " / ".join(dialogue[4:]))
    for patch in scene.back_patch_directives:
        if patch.status == "REJECTED":
            continue
        secret = (
            patch.must_not_reveal
            if isinstance(patch.must_not_reveal, str)
            else "、".join(patch.must_not_reveal)
        )
        parts.append(patch.insertion_instruction or patch.rationale)
        parts.append(
            f"【静默伏笔：自然融入动作与环境，严禁点破或剧透：{secret or '伏笔的真实用途'}】"
        )
    return "\n".join(part for part in parts if part)


def chapter_ir_to_v2_plan_and_skeleton(
    chapter_ir: ChapterIR,
) -> tuple[ChapterPlan, ChapterSkeleton]:
    plan_scenes = []
    skeleton_scenes = []
    mode = chapter_ir.chapter_mode or "escalation"
    if mode not in _MODES:
        raise ValueError(f"cannot lower chapter mode {mode!r} to V2")
    for scene in chapter_ir.scenes:
        exit_state = scene.exit_physical_state or scene.exit_state
        dialogue = scene.key_dialogue_beats or scene.key_dialogue
        blocking = _blocking(scene, dialogue)
        if scene.scene_no == 1 and chapter_ir.offscreen_events:
            tells = dict.fromkeys(
                event.observable_tell.strip()
                for event in chapter_ir.offscreen_events
                if event.observable_tell.strip()
            )
            if tells:
                blocking += "\n离屏后果只写可感痕迹：" + "；".join(tells)
        beats = (
            dialogue
            + ["保留必要对白，不补写未设定的信息。", "以角色当前动作承接对白。"]
        )[: max(2, min(4, len(dialogue)))]
        plan_scenes.append(
            SceneCard(
                scene_no=scene.scene_no,
                location=scene.location or scene.region,
                cast_ids=scene.cast_ids,
                goal=scene.goal,
                obstacle=scene.obstacle,
                turn=scene.turn,
                concrete_details=scene.concrete_details,
                exit_state=exit_state,
                pov_char_id=scene.pov_char_id,
            )
        )
        skeleton_scenes.append(
            SceneSkeleton(
                scene_no=scene.scene_no,
                location=scene.location or scene.region,
                cast_ids=scene.cast_ids,
                entry_physical_state=scene.entry_physical_state,
                physical_blocking=blocking,
                key_dialogue_beats=beats,
                exit_physical_state=exit_state,
                pov_char_id=scene.pov_char_id,
            )
        )
    plan = ChapterPlan(
        chapter_no=chapter_ir.chapter_no,
        title_candidate=chapter_ir.title,
        inherited_consequence=chapter_ir.scenes[0].entry_physical_state
        if chapter_ir.scenes
        else "",
        core_conflict=chapter_ir.goal,
        conflict_tags=chapter_ir.tactics_tags,
        scenes=plan_scenes,
        planned_deltas=[],
        ending_hook_type={
            "volume_climax": "volume_closure",
            "finale": "series_finale",
        }.get(mode, "vnext_open"),
        ending_hook_final_beat=chapter_ir.ending_hook,
        chapter_mode=mode,
        mandatory_payoffs=chapter_ir.payoff_ids_resolved,
        tactics_used=chapter_ir.tactics_tags,
    )
    return plan, ChapterSkeleton(
        chapter_no=chapter_ir.chapter_no, scenes=skeleton_scenes
    )
