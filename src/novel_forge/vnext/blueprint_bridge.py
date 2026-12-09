"""COMPATIBILITY: V2 blueprints supply read-only inputs to the V-Next states."""

from collections import Counter
from typing import TYPE_CHECKING

from .models import (
    ActorState,
    DirectorState,
    FactionRecord,
    PayoffDebtRecord,
    ProgressionState,
    PropRecord,
    WorldClockState,
    WorldState,
)

if TYPE_CHECKING:
    from novel_forge.v2.models import BookBlueprint


def blueprint_truth_windows(
    blueprint: "BookBlueprint",
) -> dict[str, tuple[int, int, bool]]:
    return {
        truth.truth_id: (
            truth.reveal_window_start,
            truth.reveal_window_end,
            truth.early_leak_forbidden,
        )
        for truth in blueprint.ground_truths
    }


def bootstrap_world_from_blueprint(blueprint: "BookBlueprint") -> WorldState:
    facets = blueprint.initial_genre_facets
    numeric_owners = (
        {
            entry.entity_id
            for entry in facets.progression.values()
            if "numeric_resources" in entry.model_fields_set
        }
        if facets is not None
        else set()
    )
    actors = {}
    resources = {}
    relations = {}
    for character in blueprint.characters:
        if character.char_id in actors:
            raise ValueError(f"duplicate blueprint actor: {character.char_id}")
        actors[character.char_id] = ActorState(
            actor_id=character.char_id,
            name=character.name,
            location=character.initial_location,
        )
        if character.char_id not in numeric_owners and character.initial_resources:
            resources[character.char_id] = dict(Counter(character.initial_resources))
        relations.update(
            {
                f"{character.char_id}->{target}": stance
                for target, stance in character.initial_relationships.items()
            }
        )
    progression = {}
    factions = {}
    clock = WorldClockState()
    if facets is not None:
        if facets.world_clock is not None:
            clock = WorldClockState.model_validate(facets.world_clock.model_dump())
        for entry in facets.progression.values():
            if entry.entity_id in progression:
                raise ValueError(f"duplicate blueprint progression: {entry.entity_id}")
            progression[entry.entity_id] = ProgressionState(
                realm_or_rank=entry.realm_or_rank,
                abilities_or_cards=list(entry.abilities_or_cards),
            )
            if entry.numeric_resources:
                resources.setdefault(entry.entity_id, {}).update(
                    entry.numeric_resources
                )
        for faction in facets.factions.values():
            if faction.faction_id in factions:
                raise ValueError(f"duplicate blueprint faction: {faction.faction_id}")
            values = faction.model_dump(exclude={"last_seen_chapter"})
            factions[faction.faction_id] = FactionRecord(
                **values, last_active_chapter=faction.last_seen_chapter
            )
    props = {
        prop.prop_id: PropRecord.model_validate(prop.model_dump())
        for prop in blueprint.key_props
    }
    facts = {truth.truth_id: truth.truth for truth in blueprint.ground_truths}
    if len(props) != len(blueprint.key_props) or len(facts) != len(
        blueprint.ground_truths
    ):
        raise ValueError("duplicate blueprint prop or truth")
    return WorldState(
        book_id=blueprint.book_id,
        actors=actors,
        props=props,
        resources=resources,
        relations=relations,
        clock=clock,
        factions=factions,
        progression=progression,
        facts=facts,
    )


def bootstrap_director_from_blueprint(
    blueprint: "BookBlueprint", volume_no: int
) -> DirectorState:
    facets = blueprint.initial_genre_facets
    return DirectorState(
        book_id=blueprint.book_id,
        volume_no=volume_no,
        payoff_bank={
            key: PayoffDebtRecord.model_validate(debt.model_dump())
            for key, debt in facets.payoff_bank.items()
        }
        if facets is not None
        else {},
    )
