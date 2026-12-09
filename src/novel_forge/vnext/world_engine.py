"""INVARIANT: An event mutates the objective state only after its guards pass."""

import re
from collections.abc import Callable, Sequence
from decimal import Decimal, InvalidOperation
from time import perf_counter
from typing import TYPE_CHECKING

from .blueprint_bridge import (
    blueprint_truth_windows,
    bootstrap_world_from_blueprint as bootstrap_world_from_blueprint,
)
from .epistemic_guard import (
    can_observe,
    event_is_public,
    effect_digest,
    knowledge_evidence,
    record_evidence,
    valid_clue_holder,
)
from .models import (
    ActorRegionVisit,
    ActorState,
    AutoTravelRecord,
    ChapterIR,
    ChapterSnapshotMeta,
    EpistemicEdge,
    FogOfWarView,
    LatentClue,
    PropRecord,
    ReplayReport,
    ReplayViolation,
    SceneIR,
    VisibleEvent,
    VisibleFaction,
    VolumeAST,
    WorldEvent,
    WorldState,
    canonical_sha256,
    compact_balance,
    add_resource_amounts,
    epistemic_key,
    parse_precondition,
)

if TYPE_CHECKING:
    from novel_forge.v2.models import BookBlueprint


class ImmutableChapterError(ValueError):
    pass


def assert_chapter_mutable(chapter: ChapterIR) -> None:
    if chapter.lifecycle == "PUBLISHED_FROZEN":
        raise ImmutableChapterError(f"chapter {chapter.chapter_no} is PUBLISHED_FROZEN")


class _RejectedEvent(ValueError):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


def _violation(event: WorldEvent, code: str, detail: str) -> ReplayViolation:
    return ReplayViolation(
        chapter_no=event.chapter_no,
        scene_no=event.scene_no,
        event_id=event.event_id,
        code=code,
        detail=detail,
    )


def _precondition_holds(state: WorldState, assertion: str) -> bool:
    parsed = parse_precondition(assertion)
    if parsed is None:
        return False
    kind, operands = parsed
    entity, value = operands[:2]
    if kind == "prop":
        prop = state.props.get(entity)
        return prop is not None and prop.holder_id == value
    if kind == "actor":
        actor = state.actors.get(entity)
        return actor is not None and actor.status == value
    if kind == "fact":
        try:
            edge = state.epistemic_edges.get(epistemic_key(value, entity))
        except ValueError:
            return False
        return edge is not None and edge.stance == "TRUE_KNOWN"
    try:
        threshold = Decimal(operands[2])
        balance = state.resources.get(entity, {}).get(value, 0)
        return threshold.is_finite() and Decimal(str(balance)) >= threshold
    except InvalidOperation:
        return False


def _text(event: WorldEvent, key: str, *, default: str | None = None) -> str:
    value = event.payload.get(key, default)
    if not isinstance(value, str) or (default is None and not value.strip()):
        raise ValueError(f"{event.op} requires a nonempty {key}")
    return value


def _living_actor(state: WorldState, actor_id: str) -> ActorState:
    actor = state.actors.get(actor_id)
    if actor is None:
        raise _RejectedEvent("UNKNOWN_ACTOR", f"unknown actor {actor_id}")
    if actor.status == "DEAD":
        raise _RejectedEvent("DEAD_ACTOR_ACTIVE", f"dead actor {actor_id}")
    return actor


def _moving_actor(event: WorldEvent) -> str:
    if event.actor_id is not None and "actor_id" not in event.payload:
        return event.actor_id
    return _text(event, "actor_id")


def _move_region(event: WorldEvent) -> str:
    region = _text(event, "region", default=event.region).strip()
    if event.region and region != event.region:
        raise ValueError("MOVE_ACTOR event region differs from its destination")
    return region


def _move_actor(state: WorldState, event: WorldEvent) -> None:
    actor = _living_actor(state, _moving_actor(event))
    location = _text(event, "location")
    region = _move_region(event) or actor.region
    _set_actor_position(state, actor, location, region, event.chapter_no)


def _set_actor_position(
    state: WorldState, actor: ActorState, location: str, region: str, chapter_no: int
) -> None:
    actor.location = location
    actor.last_active_chapter = max(actor.last_active_chapter, chapter_no)
    actor.region = region
    for prop in state.props.values():
        if prop.holder_id == actor.actor_id and prop.region != region:
            prop.region = region
            prop.last_changed_chapter = max(prop.last_changed_chapter, chapter_no)


def _scene_contains_point(scene: SceneIR, location: str) -> bool:
    if not scene.location or not location.startswith(scene.location):
        return False
    point = location[len(scene.location) :].lstrip("/·").strip()
    return bool(point) and any(
        point in description
        for description in (
            scene.entry_physical_state,
            scene.physical_blocking,
            scene.exit_physical_state,
            *scene.concrete_details,
        )
    )


def _transfer_prop(state: WorldState, event: WorldEvent, scene: SceneIR | None) -> None:
    prop_id = _text(event, "prop_id")
    prop = state.props.get(prop_id)
    source = event.payload.get("from_holder_id"), event.payload.get("from_location")
    target = event.payload.get("to_holder_id"), event.payload.get("to_location")
    if prop is None:
        raise _RejectedEvent("PROP_OWNERSHIP_CONFLICT", f"unknown prop {prop_id}")
    if (prop.holder_id, prop.location) != source:
        actual_source = (
            f"from_holder_id={prop.holder_id!r}"
            if prop.holder_id is not None
            else f"from_location={prop.location!r}"
        )
        raise _RejectedEvent(
            "PROP_OWNERSHIP_CONFLICT",
            f"source does not hold {prop_id}; actual source at this event: {actual_source}",
        )
    if sum(part is not None for part in target) != 1 or not all(
        part is None or isinstance(part, str) and part.strip() for part in target
    ):
        raise _RejectedEvent(
            "PROP_OWNERSHIP_CONFLICT", f"{prop_id} needs one destination"
        )
    from_actor = state.actors.get(prop.holder_id) if prop.holder_id else None
    to_holder, to_location = target
    if to_holder is not None and to_holder not in state.actors:
        raise _RejectedEvent(
            "PROP_OWNERSHIP_CONFLICT", f"unknown recipient for {prop_id}"
        )
    to_actor = _living_actor(state, to_holder) if to_holder is not None else None
    if (
        from_actor
        and to_actor
        and scene is not None
        and (
            from_actor.actor_id not in scene.cast_ids
            or to_actor.actor_id not in scene.cast_ids
        )
    ):
        scene_location = scene.location if scene is not None else None
        raise _RejectedEvent(
            "PROP_OWNERSHIP_CONFLICT",
            f"{prop_id} handoff participants {from_actor.actor_id!r} and {to_actor.actor_id!r}"
            f" must both be in the cast at {scene_location!r}",
        )
    source_location = from_actor.location if from_actor else prop.location
    target_location = to_actor.location if to_actor else to_location
    regions = {
        region
        for region in (
            from_actor.region if from_actor else prop.region,
            to_actor.region if to_actor else "",
            event.region,
        )
        if region
    }
    different_locations = (
        source_location and target_location and source_location != target_location
    )
    if (
        different_locations
        and scene is not None
        and (from_actor is None) != (to_actor is None)
    ):
        actor = from_actor or to_actor
        actor_location, point_location = (
            (source_location, target_location)
            if from_actor
            else (target_location, source_location)
        )
        # WHY: A named point within the declared scene is part of the same physical site.
        if actor.actor_id in scene.cast_ids and actor_location == scene.location:
            different_locations = not _scene_contains_point(scene, point_location)
    if len(regions) > 1 or different_locations:
        scene_location = scene.location if scene is not None else None
        raise _RejectedEvent(
            "PROP_OWNERSHIP_CONFLICT",
            f"{prop_id} transfer is not co-located; source location={source_location!r}, "
            f"destination location={target_location!r}, scene location={scene_location!r}, "
            f"regions={sorted(regions)!r}",
        )
    state.props[prop_id] = PropRecord(
        prop_id=prop_id,
        name=prop.name,
        condition=prop.condition,
        is_latent=prop.is_latent,
        holder_id=to_holder,
        location=to_location,
        region=next(iter(regions), prop.region),
        last_changed_chapter=max(prop.last_changed_chapter, event.chapter_no),
    )


def _mutate_resource(state: WorldState, event: WorldEvent) -> None:
    owner = _text(event, "owner_id")
    key = _text(event, "resource_key")
    raw = event.payload.get("delta")
    if type(raw) not in (int, float, str):
        raise ValueError("resource delta must be a finite decimal")
    try:
        delta = Decimal(str(raw))
    except InvalidOperation as error:
        raise ValueError("resource delta must be a finite decimal") from error
    if not delta.is_finite():
        raise ValueError("resource delta must be a finite decimal")
    unit = event.payload.get("unit", state.resource_units.get(key, ""))
    if not isinstance(unit, str) or unit != unit.strip():
        raise ValueError("resource unit must be a normalized name")
    declared = state.resource_units.get(key)
    if declared is None and any(key in values for values in state.resources.values()):
        declared = ""
    if declared is not None and unit != declared:
        raise _RejectedEvent(
            "RESOURCE_UNIT_MISMATCH", f"{key} uses {declared!r}, not {unit!r}"
        )
    previous = Decimal(str(state.resources.get(owner, {}).get(key, 0)))
    balance = add_resource_amounts(previous, delta)
    if balance < 0:
        raise _RejectedEvent(
            "INSUFFICIENT_RESOURCE", f"{owner}.{key} would become {balance}"
        )
    stored = compact_balance(balance)
    state.resources.setdefault(owner, {})[key] = (
        balance if isinstance(stored, str) else stored
    )
    if unit and declared is None:
        state.resource_units[key] = unit


def _set_belief(state: WorldState, event: WorldEvent, scene: SceneIR | None) -> None:
    holder = _text(event, "holder_id")
    fact_id = _text(event, "fact_id")
    _living_actor(state, holder)
    if fact_id not in state.facts:
        raise ValueError(f"unknown fact {fact_id}")
    stance = _text(event, "stance")
    channel, ref = None, None
    if stance == "TRUE_KNOWN":
        support = knowledge_evidence(state, event, scene, holder, fact_id)
        if support is None:
            raise _RejectedEvent(
                "UNSUPPORTED_EPISTEMIC_LEAP",
                f"{holder} lacks accessible evidence for {fact_id}",
            )
        channel, ref = support
        text = (
            _text(event, "believed_content", default="").strip() or state.facts[fact_id]
        )
    else:
        text = _text(event, "believed_content", default="")
        if stance in {"MISLED", "SUSPECTED"} and not text.strip():
            raise ValueError(f"{stance} requires believed_content")
    key = epistemic_key(holder, fact_id)
    state.epistemic_edges[key] = EpistemicEdge(
        holder_id=holder,
        fact_id=fact_id,
        stance=stance,
        believed_content=text,
        evidence_ref=ref,
        acquisition_channel=channel,
        source_chapter=event.chapter_no,
        confidence=event.payload.get("confidence", 1.0),
    )


def _change_relation(state: WorldState, event: WorldEvent) -> None:
    source = _text(event, "source_id")
    target = _text(event, "target_id")
    stance = _text(event, "stance")
    if "->" in source or "->" in target:
        raise ValueError("relation participants cannot contain '->'")
    state.relations[f"{source}->{target}"] = stance


def _advance_clock(state: WorldState, event: WorldEvent) -> None:
    days = event.payload.get("elapsed_days_delta", 0)
    date = _text(event, "current_date", default=state.clock.current_date)
    if type(days) is not int or days < 1:
        raise ValueError("ADVANCE_CLOCK requires a positive integer elapsed_days_delta")
    state.clock.elapsed_days += days
    state.clock.current_date = date


def _plant_clue(state: WorldState, event: WorldEvent) -> None:
    clue_id = _text(event, "clue_id")
    if clue_id != clue_id.strip():
        raise ValueError("clue_id cannot contain surrounding whitespace")
    if clue_id in state.latent_clues:
        raise _RejectedEvent("DUPLICATE_CLUE", f"clue {clue_id} already exists")
    fact_id = event.payload.get("fact_id")
    if fact_id is not None and _text(event, "fact_id") not in state.facts:
        raise _RejectedEvent("UNKNOWN_TRUTH", f"unknown fact {fact_id}")
    holder = event.payload.get("holder_id")
    if isinstance(holder, str) and not holder.strip():
        holder = None
    if not valid_clue_holder(state, holder):
        raise _RejectedEvent(
            "INVALID_CLUE_HOLDER",
            "clue holder must be a living actor or a valid location/prop/corpse anchor",
        )
    state.latent_clues[clue_id] = LatentClue(
        clue_id=clue_id,
        surface_desc=_text(event, "surface_desc"),
        location=_text(event, "location", default=""),
        holder_id=holder,
        region=event.region,
        fact_id=fact_id,
        planted_chapter=event.chapter_no,
    )


def _plant_prop(state: WorldState, event: WorldEvent) -> None:
    prop_id = _text(event, "prop_id")
    if prop_id != prop_id.strip():
        raise ValueError("prop_id cannot contain surrounding whitespace")
    if event.origin != "BACK_PATCH":
        raise _RejectedEvent(
            "INVALID_EVENT_ORIGIN", "latent props require a back patch"
        )
    if prop_id in state.props or prop_id in state.latent_clues:
        raise _RejectedEvent("DUPLICATE_PROP", f"entity {prop_id} already exists")
    holder_id = event.payload.get("holder_id")
    holder = (
        _living_actor(state, _text(event, "holder_id"))
        if holder_id is not None
        else None
    )
    if holder and holder.region and event.region and holder.region != event.region:
        raise _RejectedEvent(
            "PROP_OWNERSHIP_CONFLICT", f"holder of {prop_id} is in a different region"
        )
    state.props[prop_id] = PropRecord(
        prop_id=prop_id,
        name=_text(event, "name"),
        holder_id=holder_id,
        location=event.payload.get("location"),
        region=event.region or (holder.region if holder is not None else ""),
        condition=_text(event, "condition", default="完好"),
        is_latent=True,
        last_changed_chapter=event.chapter_no,
    )


def _actor_status(state: WorldState, event: WorldEvent) -> None:
    actor = _living_actor(state, _moving_actor(event))
    status = _text(event, "status")
    if status not in {"ALIVE", "INJURED", "CAPTURED", "DEAD"}:
        raise ValueError(f"invalid actor status {status}")
    actor.status = status
    actor.last_active_chapter = max(actor.last_active_chapter, event.chapter_no)


def _resolve_truth(
    state: WorldState, event: WorldEvent, windows: dict[str, tuple[int, int, bool]]
) -> None:
    truth_id = _text(event, "truth_id")
    if truth_id not in state.facts:
        raise _RejectedEvent("UNKNOWN_TRUTH", f"unknown truth {truth_id}")
    window = windows.get(truth_id)
    if window and window[2] and event.chapter_no < window[0]:
        raise _RejectedEvent(
            "EARLY_TRUTH_LEAK",
            f"{truth_id} cannot be revealed before chapter {window[0]}",
        )
    clue_id = event.payload.get("clue_id")
    clue = None
    if clue_id is not None:
        clue = state.latent_clues.get(_text(event, "clue_id"))
        if clue is None or clue.fact_id not in (None, truth_id):
            raise _RejectedEvent(
                "CLUE_TRUTH_MISMATCH", f"{clue_id} does not support {truth_id}"
            )
    state.revealed_truths.setdefault(truth_id, event.chapter_no)
    if clue is not None and clue.resolved_chapter is None:
        clue.resolved_chapter = event.chapter_no


_OPERATIONS: dict[str, Callable[[WorldState, WorldEvent], None]] = {
    "MOVE_ACTOR": _move_actor,
    "MUTATE_RESOURCE": _mutate_resource,
    "CHANGE_RELATION": _change_relation,
    "ADVANCE_CLOCK": _advance_clock,
    "PLANT_LATENT_CLUE": _plant_clue,
    "PLANT_LATENT_PROP": _plant_prop,
    "ACTOR_STATUS": _actor_status,
}


class WorldEngine:
    @staticmethod
    def apply_event(
        state: WorldState,
        event: WorldEvent,
        truth_windows: dict[str, tuple[int, int, bool]] | None = None,
    ) -> list[ReplayViolation]:
        return WorldEngine._apply_event(state, event, truth_windows or {})

    @staticmethod
    def _apply_event(
        state: WorldState,
        event: WorldEvent,
        truth_windows: dict[str, tuple[int, int, bool]],
        enforce_spatial_clock: bool = True,
        scene: SceneIR | None = None,
    ) -> list[ReplayViolation]:
        operation = event.operation_key()
        digest = effect_digest(event)
        if reference := event.references_operation_id:
            prior = {
                value
                for (operation_id, _), value in state.executed_operations.items()
                if operation_id == reference
            }
            if prior and (not event.payload or digest in prior):
                return []
            return [
                _violation(
                    event,
                    "OPERATION_CONFLICT",
                    f"no matching observed effect in {reference}",
                )
            ]
        if previous := state.executed_operations.get(operation):
            if previous == digest:
                return []
            return [
                _violation(
                    event,
                    "OPERATION_CONFLICT",
                    f"{operation} has a different recorded effect",
                )
            ]
        violations = [
            _violation(event, "PRECONDITION_FAILED", assertion)
            for assertion in event.preconditions
            if not _precondition_holds(state, assertion)
        ]
        if event.origin == "OFF_SCREEN_DAEMON" and not event.observable_tell.strip():
            violations.append(
                _violation(
                    event,
                    "MISSING_OFFSCREEN_TELL",
                    "off-screen event has no physical tell",
                )
            )
        days = state.clock.elapsed_days
        try:
            actor = (
                _living_actor(state, event.actor_id)
                if event.actor_id is not None
                else None
            )
            regions = _event_regions(state, event)
            if enforce_spatial_clock:
                violations.extend(_spatial_violations(state, event, regions))
            if violations:
                return violations
            if event.op == "RESOLVE_TRUTH":
                _resolve_truth(state, event, truth_windows)
            elif event.op == "SET_BELIEF":
                _set_belief(state, event, scene)
            elif event.op == "TRANSFER_PROP":
                _transfer_prop(state, event, scene)
            else:
                _OPERATIONS[event.op](state, event)
        except _RejectedEvent as error:
            return [*violations, _violation(event, error.code, str(error))]
        except (ValueError, OverflowError) as error:
            return [*violations, _violation(event, "INVALID_EVENT_PAYLOAD", str(error))]
        state.executed_operations[operation] = digest
        record_evidence(state, event, scene)
        if event.op == "ADVANCE_CLOCK":
            # WHY: A later volume must see travel time elapsed since a seeded position.
            for key, actor_state in state.actors.items():
                if actor_state.region and key not in state.actor_region_visits:
                    state.actor_region_visits[key] = ActorRegionVisit(
                        region=actor_state.region, elapsed_days=days
                    )
        for key, region in regions.items():
            if key in state.actors:
                state.actor_region_visits[key] = ActorRegionVisit(
                    region=region, elapsed_days=days
                )
        if actor is not None:
            actor.last_active_chapter = max(actor.last_active_chapter, event.chapter_no)
        for faction_id in event.entity_refs:
            if faction_id in state.factions:
                faction = state.factions[faction_id]
                faction.last_active_chapter = max(
                    faction.last_active_chapter, event.chapter_no
                )
        return []


def _scene_errors(
    state: WorldState, chapter_no: int, scene: SceneIR
) -> list[ReplayViolation]:
    errors = []
    pov = state.actors.get(scene.pov_char_id) if scene.pov_char_id else None
    if pov is None or scene.pov_char_id not in scene.cast_ids or pov.status == "DEAD":
        errors.append(("INVALID_POV", "POV must name a living cast member"))
    for actor_id in sorted(
        set(scene.cast_ids) | ({scene.pov_char_id} if scene.pov_char_id else set())
    ):
        actor = state.actors.get(actor_id)
        if actor is None:
            errors.append(("UNKNOWN_ACTOR", f"unknown actor {actor_id}"))
        elif actor.status == "DEAD":
            errors.append(
                ("DEAD_ACTOR_ACTIVE", f"dead actor {actor_id} appears in the scene")
            )
    return [
        ReplayViolation(
            chapter_no=chapter_no, scene_no=scene.scene_no, code=code, detail=detail
        )
        for code, detail in errors
    ]


def _travel_shortfall(
    state: WorldState, actor_id: str, destination: str
) -> tuple[str, int]:
    visit = state.actor_region_visits.get(actor_id)
    origin = visit.region if visit else state.actors[actor_id].region
    if not origin or origin == destination:
        return origin, 0
    elapsed = state.clock.elapsed_days - visit.elapsed_days if visit else 0
    minimum = state.region_travel_days.get(f"{origin}->{destination}", 1)
    return origin, max(0, minimum - elapsed)


def _generated_travel_clock(event: WorldEvent) -> bool:
    if (
        event.op != "ADVANCE_CLOCK"
        or event.origin != "ON_SCREEN"
        or event.scene_no is None
    ):
        return False
    identity = rf"ir-travel:{event.chapter_no}:{event.scene_no}(?::auto)*"
    return re.fullmatch(identity, event.event_id) is not None


def _travel_violation_code(state: WorldState, origin: str, destination: str) -> str:
    if state.region_travel_days.get(f"{origin}->{destination}", 1) > 1:
        return "SPATIAL_TRAVEL_COST_VIOLATION"
    return "SPATIAL_TELEPORT"


def _sync_scene_entry(state: WorldState, chapter_no: int, scene: SceneIR) -> None:
    for actor_id in sorted(set(scene.cast_ids)):
        actor = state.actors[actor_id]
        if scene.region or scene.location:
            region = scene.region or actor.region
            _set_actor_position(
                state,
                actor,
                scene.location or (actor.location if region == actor.region else ""),
                region,
                chapter_no,
            )
        else:
            actor.last_active_chapter = max(actor.last_active_chapter, chapter_no)
        if scene.region:
            state.actor_region_visits[actor_id] = ActorRegionVisit(
                region=scene.region, elapsed_days=state.clock.elapsed_days
            )


def _event_regions(state: WorldState, event: WorldEvent) -> dict[str, str]:
    regions = {}
    if event.actor_id is not None:
        actor = state.actors[event.actor_id]
        if region := event.region or actor.region:
            regions[actor.actor_id] = region
    if event.op == "MOVE_ACTOR":
        actor = _living_actor(state, _moving_actor(event))
        if region := _move_region(event) or actor.region:
            regions[actor.actor_id] = region
    return regions


def _spatial_violations(
    state: WorldState, event: WorldEvent, regions: dict[str, str]
) -> list[ReplayViolation]:
    violations = []
    for actor_id, region in regions.items():
        origin, shortfall = _travel_shortfall(state, actor_id, region)
        if shortfall:
            code = _travel_violation_code(state, origin, region)
            violations.append(
                _violation(
                    event,
                    code,
                    f"{actor_id}: {origin} -> {region}, short {shortfall} day(s)",
                )
            )
    return violations


class WorldReplayEngine(WorldEngine):
    @classmethod
    def _replay_chapter(
        cls,
        state: WorldState,
        chapter: ChapterIR,
        windows: dict[str, tuple[int, int, bool]],
        enforce_spatial_clock: bool,
        travel_insertions: list[tuple[int, WorldEvent]] | None = None,
        scene_entries: dict[int, WorldState] | None = None,
        auto_travel_records: list[AutoTravelRecord] | None = None,
    ) -> list[ReplayViolation]:
        chapter_no = chapter.chapter_no
        events = chapter.ordered_events()
        scenes = iter(sorted(chapter.scenes, key=lambda scene: scene.scene_no))
        next_scene = next(scenes, None)
        scene_by_number = {scene.scene_no: scene for scene in chapter.scenes}
        bad_scenes: set[int] = set()
        violations = []

        explicit_clock = any(
            event.op == "ADVANCE_CLOCK" and not _generated_travel_clock(event)
            for event in events
        )
        consumed_clocks = set()

        def enter(scene: SceneIR, index: int) -> None:
            if scene_entries is not None:
                scene_entries[scene.scene_no] = state.model_copy(deep=True)
            issues = _scene_errors(state, chapter_no, scene)
            origins = {
                actor: origin
                for actor in scene.cast_ids
                if actor in state.actors and scene.region
                if (origin := _travel_shortfall(state, actor, scene.region)[0])
                and origin != scene.region
            }
            generated_clock = None
            auto_days = 0
            clock = None
            # Consecutive leading advances jointly pay for entry; later events cannot pay retroactively.
            for position in range(index, len(events)):
                leading = events[position]
                if leading.scene_no != scene.scene_no or leading.op != "ADVANCE_CLOCK":
                    break
                consumed_clocks.add(position)
                if not issues:
                    before = state.clock.elapsed_days
                    issues = cls._apply_event(
                        state, leading, windows, enforce_spatial_clock
                    )
                    if _generated_travel_clock(leading):
                        generated_clock = leading
                        auto_days += state.clock.elapsed_days - before
                clock = leading
            if not issues and enforce_spatial_clock and origins:
                remaining = {
                    actor: _travel_shortfall(state, actor, scene.region)[1]
                    for actor in origins
                }
                shortfall = max(remaining.values())
                if (
                    shortfall
                    and not explicit_clock
                    and clock is None
                    and travel_insertions is not None
                ):
                    event_id = f"ir-travel:{chapter_no}:{scene.scene_no}"
                    existing = {event.event_id for event in events}
                    while event_id in existing:
                        event_id += ":auto"
                    clock = WorldEvent(
                        event_id=event_id,
                        chapter_no=chapter_no,
                        scene_no=scene.scene_no,
                        seq_in_chapter=0,
                        origin="ON_SCREEN",
                        op="ADVANCE_CLOCK",
                        payload={
                            "elapsed_days_delta": shortfall,
                            "current_date": f"行程{shortfall}日后",
                        },
                    )
                    travel_insertions.append((index, clock))
                    issues = cls._apply_event(state, clock, windows)
                    generated_clock, auto_days = clock, shortfall
                elif shortfall:
                    for actor, missing in remaining.items():
                        if missing:
                            origin = origins[actor]
                            code = _travel_violation_code(state, origin, scene.region)
                            issues.append(
                                ReplayViolation(
                                    chapter_no=chapter_no,
                                    scene_no=scene.scene_no,
                                    code=code,
                                    detail=f"{actor}: {origin} -> {scene.region}, short {missing} day(s)",
                                )
                            )
                if (
                    not issues
                    and auto_travel_records is not None
                    and generated_clock is not None
                    and auto_days
                ):
                    auto_travel_records.append(
                        AutoTravelRecord(
                            chapter_no=chapter_no,
                            scene_no=scene.scene_no,
                            event_id=generated_clock.event_id,
                            origin_regions=origins,
                            destination_region=scene.region,
                            elapsed_days_delta=auto_days,
                        )
                    )
            if issues:
                bad_scenes.add(scene.scene_no)
                violations.extend(issues)
            else:
                _sync_scene_entry(state, chapter_no, scene)

        for index, event in enumerate(events):
            while next_scene is not None and (
                event.scene_no is not None and next_scene.scene_no <= event.scene_no
            ):
                enter(next_scene, index)
                next_scene = next(scenes, None)
            if index not in consumed_clocks and event.scene_no not in bad_scenes:
                violations.extend(
                    cls._apply_event(
                        state,
                        event,
                        windows,
                        enforce_spatial_clock,
                        scene_by_number.get(event.scene_no),
                    )
                )
        while next_scene is not None:
            enter(next_scene, len(events))
            next_scene = next(scenes, None)
        state.as_of_chapter = chapter_no
        return violations

    @classmethod
    def replay_volume(
        cls,
        base_state: WorldState,
        volume_ast: VolumeAST,
        blueprint: "BookBlueprint | None" = None,
        enforce_spatial_clock: bool = True,
    ) -> ReplayReport:
        started = perf_counter()
        if base_state.book_id != volume_ast.book_id or (
            blueprint is not None and blueprint.book_id != base_state.book_id
        ):
            raise ValueError("world, volume and blueprint must identify the same book")
        if base_state.as_of_chapter != volume_ast.base_world_chapter:
            raise ValueError("volume base does not match world chapter")
        state = base_state.model_copy(deep=True)
        windows = blueprint_truth_windows(blueprint) if blueprint is not None else {}
        violations = []
        snapshots = {}
        auto_travel_records = []
        for chapter in sorted(
            volume_ast.chapters, key=lambda chapter: chapter.chapter_no
        ):
            issues = cls._replay_chapter(
                state,
                chapter,
                windows,
                enforce_spatial_clock,
                auto_travel_records=auto_travel_records,
            )
            violations.extend(issues)
            snapshots[chapter.chapter_no] = ChapterSnapshotMeta(
                elapsed_days=state.clock.elapsed_days,
                event_count=len(chapter.ordered_events()),
                violation_count=len(issues),
                world_sha256=canonical_sha256(state.model_dump(mode="json")),
            )
        report = ReplayReport(
            auto_travel_records=auto_travel_records,
            final_state=state,
            violations=violations,
            is_clean=not violations,
            elapsed_ms=0,
            chapter_snapshots_meta=snapshots,
            ast_sha256=volume_ast.replay_input_sha256(),
            base_world_sha256=canonical_sha256(base_state.model_dump(mode="json")),
            blueprint_sha256=canonical_sha256(blueprint.model_dump(mode="json"))
            if blueprint is not None
            else None,
        )
        report.elapsed_ms = (perf_counter() - started) * 1000
        return report


def elaborate_chapter_ir(
    chapter: ChapterIR, world: WorldState, blueprint: "BookBlueprint | None" = None
) -> ChapterIR:
    assert_chapter_mutable(chapter)
    insertions: list[tuple[int, WorldEvent]] = []
    windows = blueprint_truth_windows(blueprint) if blueprint is not None else {}
    WorldReplayEngine._replay_chapter(
        world.model_copy(deep=True), chapter, windows, True, insertions
    )
    if not insertions:
        return chapter

    ordered = [(event, False) for event in chapter.ordered_events()]
    for offset, (index, event) in enumerate(insertions):
        ordered.insert(index + offset, (event, True))
    updated = {}
    generated: dict[int, WorldEvent] = {}
    for seq, (original, is_generated) in enumerate(ordered):
        event = original.model_copy(update={"seq_in_chapter": seq})
        if is_generated:
            generated[event.scene_no] = event
        else:
            updated[original.seq_in_chapter] = event
    changed = chapter.model_copy(deep=True)
    changed.events = [updated[event.seq_in_chapter] for event in chapter.events]
    changed.offscreen_events = [
        updated[event.seq_in_chapter] for event in chapter.offscreen_events
    ]
    for scene in changed.scenes:
        scene.events = [updated[event.seq_in_chapter] for event in scene.events]
        if clock := generated.get(scene.scene_no):
            scene.events.insert(0, clock)
    return changed


class FogOfWarProjector:
    @staticmethod
    def project_view(
        state: WorldState,
        actor_id: str,
        recent_events: Sequence[WorldEvent],
        watched_entities: set[str] | None = None,
        *,
        watched_regions: set[str] | None = None,
    ) -> FogOfWarView:
        actor = state.actors[actor_id]
        own_edges = sorted(
            (
                edge
                for edge in state.epistemic_edges.values()
                if edge.holder_id == actor_id
            ),
            key=lambda edge: edge.fact_id,
        )
        misled_facts = {edge.fact_id for edge in own_edges if edge.stance == "MISLED"}
        own_beliefs = {
            edge.believed_content for edge in own_edges if edge.stance != "IGNORANT"
        }
        protected = {
            text
            for fact_id, text in state.facts.items()
            if text
            and (
                state.revealed_truths.get(fact_id, state.as_of_chapter + 1)
                > state.as_of_chapter
                or fact_id in misled_facts
            )
        }
        protected.update(
            edge.believed_content
            for edge in state.epistemic_edges.values()
            if edge.holder_id != actor_id
            and edge.believed_content
            and edge.believed_content not in own_beliefs
            and (
                edge.stance != "TRUE_KNOWN"
                or state.revealed_truths.get(edge.fact_id, state.as_of_chapter + 1)
                > state.as_of_chapter
            )
        )
        monitored = watched_regions or set()
        observations = []
        for event in sorted(
            recent_events,
            key=lambda event: (event.chapter_no, event.seq_in_chapter, event.event_id),
        ):
            if event.chapter_no > state.as_of_chapter:
                continue
            public = event_is_public(event)
            if event.op == "RESOLVE_TRUTH":
                truth_id = event.payload.get("truth_id")
                public = (
                    public
                    and isinstance(truth_id, str)
                    and 0
                    < state.revealed_truths.get(truth_id, 0)
                    <= state.as_of_chapter
                )
            if not can_observe(state, actor_id, event, watched_regions=monitored):
                continue
            tell = event.observable_tell
            if not public and not tell.strip():
                continue
            tell = _safe_text(tell, protected)
            if public or tell.strip():
                observations.append(
                    VisibleEvent(
                        chapter_no=event.chapter_no,
                        scene_no=event.scene_no,
                        seq_in_chapter=event.seq_in_chapter,
                        op=event.op if public else None,
                        observable_tell=tell,
                    )
                )
        props = {
            key: _safe_fields(
                prop, protected, ("name", "location", "region", "condition")
            )
            for key, prop in sorted(state.props.items())
            if prop.holder_id == actor_id
        }
        public_faction = (
            state.factions.get(actor.faction_id) if actor.faction_id else None
        )
        view = FogOfWarView(
            book_id=state.book_id,
            as_of_chapter=state.as_of_chapter,
            actor=_safe_fields(actor, protected, ("name", "location", "region")),
            controlled_props=props,
            controlled_resources={
                key: value
                for key, value in sorted(state.resources.get(actor_id, {}).items())
                if _safe_text(key, protected) == key
            },
            public_faction=VisibleFaction(
                faction_id=public_faction.faction_id,
                name=_safe_text(public_faction.name, protected),
                region=_safe_text(public_faction.region, protected),
                stance_to_protagonist=_safe_text(
                    public_faction.stance_to_protagonist, protected
                ),
            )
            if public_faction is not None
            else None,
            observations=observations,
            beliefs=[
                _safe_fields(edge, protected, ("believed_content",))
                for edge in own_edges
                if edge.stance != "IGNORANT"
            ],
            fog_of_war_sha256="",
        )
        view.fog_of_war_sha256 = canonical_sha256(
            view.model_dump(mode="json", exclude={"fog_of_war_sha256"})
        )
        return view


def _safe_text(value: str, protected: set[str]) -> str:
    return "" if any(text in value for text in protected) else value


def _safe_fields(record, protected: set[str], fields: tuple[str, ...]):
    update = {
        field: _safe_text(value, protected)
        for field in fields
        if isinstance(value := getattr(record, field), str)
    }
    return record.model_copy(update=update)
