from __future__ import annotations

import re
from collections.abc import Iterable
from typing import TYPE_CHECKING

from .models import ChapterPlan, EntityType, NarrativeArcSegment, SceneCard, StateLedger

if TYPE_CHECKING:
    from .storage import StoryStore

DORMANT_THRESHOLD = 5
COLD_MEMORY_HEADING = "【沉睡实体冷记忆调档】"


def mentions_entity(text: str, entity_id: str, name: str) -> bool:
    return bool(
        (
            entity_id
            and re.search(
                rf"(?<![A-Za-z0-9_-]){re.escape(entity_id)}(?![A-Za-z0-9_-])", text
            )
        )
        or (name and name in text)
    )


def scene_entity_text(scene: SceneCard) -> list[str]:
    return [
        scene.location,
        scene.goal,
        scene.obstacle,
        scene.turn,
        scene.exit_state,
        *scene.concrete_details,
    ]


def plan_entity_text(plan: ChapterPlan) -> list[str]:
    return [
        plan.title_candidate,
        plan.core_conflict,
        plan.inherited_consequence,
        plan.ending_hook_final_beat,
        *plan.mandatory_payoffs,
        *(delta.target_id for delta in plan.planned_deltas),
        *(text for scene in plan.scenes for text in scene_entity_text(scene)),
    ]


def arc_entity_text(arcs: Iterable[NarrativeArcSegment]) -> Iterable[str]:
    for arc in arcs:
        yield arc.name
        yield arc.goal
        yield arc.arc_cadence
        yield from arc.mandatory_payoffs


def recall_entity_memory(
    store: StoryStore,
    ledger: StateLedger,
    chapter_no: int,
    *,
    references: Iterable[str],
    cast_ids: Iterable[str] = (),
    hot_character_ids: set[str] | None = None,
    dormant_threshold: int = DORMANT_THRESHOLD,
) -> dict[str, object]:
    text = "\n".join(references)
    cast = set(cast_ids)
    candidates: list[tuple[EntityType, str, str, int, bool]] = [
        (
            "character",
            key,
            char.name,
            char.last_seen_chapter,
            hot_character_ids is not None and key not in hot_character_ids,
        )
        for key, char in ledger.characters.items()
    ]
    candidates.extend(
        ("prop", key, prop.name, prop.last_changed_chapter, False)
        for key, prop in ledger.props.items()
    )
    candidates.extend(
        ("faction", key, faction.name, faction.last_seen_chapter, False)
        for key, faction in ledger.genre_facets.factions.items()
    )
    recalled = []
    for kind, key, name, last_seen, trimmed in sorted(candidates):
        if chapter_no - last_seen <= dormant_threshold and not trimmed:
            continue
        if not (
            (kind == "character" and key in cast) or mentions_entity(text, key, name)
        ):
            continue
        history = store.query_entity_history(
            ledger.book_id, kind, key, limit=3, before_chapter=chapter_no
        )
        if history:
            recalled.append(
                {
                    "entity": f"{name}({key})",
                    "entity_type": kind,
                    "最后退场状态": history[0].state_snapshot,
                    "关键变更": [
                        {
                            "chapter_no": event.chapter_no,
                            "summary": event.summary,
                            **(
                                {"原文": event.prose_excerpt}
                                if event.prose_excerpt
                                else {}
                            ),
                        }
                        for event in history
                    ],
                }
            )
    return {COLD_MEMORY_HEADING: recalled} if recalled else {}
