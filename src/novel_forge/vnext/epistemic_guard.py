"""Physical access and evidence rules shared by replay and actor projections."""

from decimal import Decimal, InvalidOperation

from .models import (
    EVENT_PAYLOAD_FIELDS,
    SceneIR,
    WorldEvent,
    WorldState,
    canonical_sha256,
    epistemic_key,
)

_ENTITY_FIELDS = {
    "MOVE_ACTOR": ("actor_id",),
    "TRANSFER_PROP": ("prop_id", "from_holder_id", "to_holder_id"),
    "MUTATE_RESOURCE": ("owner_id",),
    "SET_BELIEF": ("holder_id", "source_actor_id", "fact_id", "evidence_clue_id"),
    "CHANGE_RELATION": ("source_id", "target_id"),
    "PLANT_LATENT_CLUE": ("clue_id", "fact_id", "holder_id"),
    "PLANT_LATENT_PROP": ("prop_id", "holder_id"),
    "ACTOR_STATUS": ("actor_id",),
    "RESOLVE_TRUTH": ("truth_id", "clue_id"),
}
_PARTICIPANTS = {
    "actor_id",
    "source_actor_id",
    "holder_id",
    "from_holder_id",
    "to_holder_id",
    "owner_id",
    "source_id",
    "target_id",
}


def event_entity_fields(event: WorldEvent) -> dict[str, str]:
    result = {"actor_id": event.actor_id} if event.actor_id else {}
    for key in _ENTITY_FIELDS.get(event.op, ()):
        if isinstance(value := event.payload.get(key), str):
            result[key] = value
    return result


def effect_digest(event: WorldEvent) -> str:
    payload = {
        key: event.payload[key]
        for key in EVENT_PAYLOAD_FIELDS[event.op]
        if key in event.payload
    }
    if event.op == "MOVE_ACTOR":
        payload.setdefault("region", event.region)
    elif event.op in {"TRANSFER_PROP", "PLANT_LATENT_PROP", "PLANT_LATENT_CLUE"}:
        payload["region"] = event.region
    if event.op in {"MOVE_ACTOR", "ACTOR_STATUS"} and event.actor_id:
        payload.setdefault("actor_id", event.actor_id)
    if event.op == "MUTATE_RESOURCE" and (delta := payload.get("delta")) is not None:
        try:
            amount = Decimal(str(delta))
            if amount.is_finite():
                # Decimal equality treats 0.10 and 0.1 as the same business amount.
                sign, digits, exponent = amount.as_tuple()
                digits = list(digits)
                while digits and digits[-1] == 0:
                    digits.pop()
                    exponent += 1
                payload["delta"] = [sign, digits, exponent] if digits else [0, [], 0]
        except InvalidOperation:
            pass
    return canonical_sha256({"op": event.op, "payload": payload})


def event_is_public(event: WorldEvent) -> bool:
    return event.visibility_scope == "PUBLIC"


def can_observe(
    state: WorldState,
    actor_id: str,
    event: WorldEvent,
    *,
    watched_regions=(),
    scene: SceneIR | None = None,
) -> bool:
    if actor_id in event.observer_ids:
        return True
    fields = event_entity_fields(event)
    if any(fields.get(key) == actor_id for key in _PARTICIPANTS):
        return True
    if event_is_public(event):
        return True
    if event.op == "SET_BELIEF":
        return False
    if event.visibility_scope != "LOCATION_WITNESSES":
        return False
    if scene and actor_id in scene.cast_ids:
        return True
    actor = state.actors.get(actor_id)
    if actor is None:
        return False
    place = event.payload.get("location") or (scene.location if scene else "")
    region = event.region or (scene.region if scene else "")
    if (
        place
        and place == actor.location
        and (not region or not actor.region or region == actor.region)
    ):
        return True
    faction = state.factions.get(actor.faction_id)
    return bool(
        region
        and (
            region == actor.region
            or region in watched_regions
            or faction
            and region == faction.region
        )
    )


def valid_clue_holder(state: WorldState, holder) -> bool:
    if holder is None:
        return True
    if not isinstance(holder, str) or not holder.strip():
        return False
    kind, sep, identity = holder.partition(":")
    if sep and kind in {"location", "prop", "corpse"}:
        if not identity.strip() or identity != identity.strip():
            return False
        if kind == "prop":
            return identity in state.props
        if kind == "corpse":
            return identity in state.actors and state.actors[identity].status == "DEAD"
        return True
    actor = state.actors.get(holder)
    return actor is not None and actor.status != "DEAD"


def _clue_accessible(state, actor, clue):
    if clue.holder_id == actor.actor_id:
        return True
    holder = clue.holder_id or ""
    if holder.startswith("prop:"):
        prop = state.props.get(holder[5:])
        return bool(
            prop
            and (
                prop.holder_id == actor.actor_id
                or prop.location
                and prop.location == actor.location
                and (not prop.region or not actor.region or prop.region == actor.region)
            )
        )
    if holder.startswith("corpse:"):
        corpse = state.actors.get(holder[7:])
        return bool(
            corpse
            and corpse.status == "DEAD"
            and corpse.location
            and corpse.location == actor.location
            and (not corpse.region or not actor.region or corpse.region == actor.region)
        )
    place = holder[9:] if holder.startswith("location:") else clue.location
    return bool(
        place
        and (not holder or holder.startswith("location:"))
        and actor.location == place
        and (not clue.region or not actor.region or clue.region == actor.region)
    )


def record_evidence(state: WorldState, event: WorldEvent, scene: SceneIR | None):
    if event.op in {"SET_BELIEF", "RESOLVE_TRUTH"}:
        return
    fields = event_entity_fields(event)
    fact = event.payload.get("fact_id")
    clues = {
        ref
        for ref in (fields.get("clue_id"), fields.get("prop_id"))
        if ref in state.latent_clues
    }
    for key in event.entity_refs:
        if key in state.latent_clues:
            clues.add(key)
    facts = {state.latent_clues[key].fact_id for key in clues}
    if isinstance(fact, str) and fact in state.facts:
        facts.add(fact)
    facts.discard(None)
    if not facts:
        return
    state.evidence_events[event.event_id] = {
        "facts": sorted(facts),
        "chapter": event.chapter_no,
        "scene": event.scene_no,
        "sequence": event.seq_in_chapter,
        "witnesses": sorted(
            actor
            for actor in state.actors
            if can_observe(state, actor, event, scene=scene)
        ),
    }


def knowledge_evidence(
    state: WorldState, event: WorldEvent, scene: SceneIR | None, holder: str, fact: str
):
    channel = event.payload.get("acquisition_channel")
    clue_id = event.payload.get("evidence_clue_id")
    event_id = event.payload.get("evidence_event_id")
    source = event.payload.get("source_actor_id")
    actor = state.actors[holder]
    if channel is not None and not isinstance(channel, str):
        return None
    if channel not in {
        None,
        "WITNESSED",
        "CLUE_INSPECTED",
        "TOLD_BY_ACTOR",
        "PUBLIC_REVEAL",
        "INITIAL_BASELINE",
    }:
        return None
    if clue_id is not None:
        clue = state.latent_clues.get(clue_id) if isinstance(clue_id, str) else None
        if (
            channel in {None, "CLUE_INSPECTED"}
            and clue
            and clue.fact_id == fact
            and clue.planted_chapter <= event.chapter_no
            and _clue_accessible(state, actor, clue)
        ):
            return "CLUE_INSPECTED", clue_id
        return None
    if event_id is not None:
        evidence = (
            state.evidence_events.get(event_id) if isinstance(event_id, str) else None
        )
        if (
            channel in {None, "WITNESSED"}
            and evidence
            and evidence["chapter"] <= event.chapter_no
            and fact in evidence["facts"]
            and holder in evidence["witnesses"]
        ):
            return "WITNESSED", event_id
        return None
    if channel == "TOLD_BY_ACTOR" or source is not None:
        if (
            not isinstance(source, str)
            or source == holder
            or source not in state.actors
        ):
            return None
        edge = state.epistemic_edges.get(epistemic_key(source, fact))
        if (
            channel in {None, "TOLD_BY_ACTOR"}
            and scene
            and {holder, source} <= set(scene.cast_ids)
            and (
                not actor.location
                or not state.actors[source].location
                or actor.location == state.actors[source].location
            )
            and (
                not actor.region
                or not state.actors[source].region
                or actor.region == state.actors[source].region
            )
            and state.actors[source].status != "DEAD"
            and edge
            and edge.stance == "TRUE_KNOWN"
        ):
            return "TOLD_BY_ACTOR", source
        return None
    if (
        channel in {None, "PUBLIC_REVEAL"}
        and 0 < state.revealed_truths.get(fact, 0) <= event.chapter_no
    ):
        return "PUBLIC_REVEAL", fact
    current = state.epistemic_edges.get(epistemic_key(holder, fact))
    if (
        channel in {None, "INITIAL_BASELINE"}
        and current
        and current.stance == "TRUE_KNOWN"
        and (
            current.source_chapter == 0
            or current.acquisition_channel == "INITIAL_BASELINE"
        )
    ):
        return "INITIAL_BASELINE", fact
    if channel in {None, "WITNESSED"} and scene and holder in scene.cast_ids:
        matches = [
            (row["sequence"], identity)
            for identity, row in state.evidence_events.items()
            if (row["chapter"], row["scene"]) == (event.chapter_no, scene.scene_no)
            and fact in row["facts"]
            and holder in row["witnesses"]
        ]
        if matches:
            return "WITNESSED", max(matches)[1]
    return None
