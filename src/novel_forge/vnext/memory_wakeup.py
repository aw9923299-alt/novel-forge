"""CONSTRAINT: Wakeup follows at most two edges and caps evidence per candidate."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from re import search
from typing import TYPE_CHECKING

from .models import EntityKind, WakeupCandidate, WakeupEventSummary, WorldState

if TYPE_CHECKING:
    from .storage import VNextStore

_OPEN_RELATION_MARKERS = (
    "仇",
    "敌",
    "债",
    "欠",
    "通缉",
    "hostile",
    "enemy",
    "rival",
    "debt",
    "owes",
)


@dataclass(frozen=True)
class _Link:
    score: int
    reason: str
    path: tuple[str, ...]


def _unsettled(stance: str) -> bool:
    stance = stance.strip().lower()
    return (
        not any(token in stance for token in ("已还", "结清", "和解"))
        and not search(r"\b(settled|resolved|repaid)\b", stance)
        and any(marker in stance for marker in _OPEN_RELATION_MARKERS)
    )


class GraphWakeupEngine:
    def __init__(
        self, store: "VNextStore", *, dormant_threshold: int = 5, top_k: int = 5
    ) -> None:
        if dormant_threshold < 0 or top_k < 0:
            raise ValueError("dormant_threshold and top_k must be nonnegative")
        self._store = store
        self._dormant_threshold = dormant_threshold
        self._top_k = top_k

    def wakeup(
        self,
        current_chapter: int,
        state: WorldState,
        *,
        active_regions: Iterable[str] = (),
        active_actor_ids: Iterable[str] = (),
        active_prop_ids: Iterable[str] = (),
        active_faction_ids: Iterable[str] = (),
        scope: str = "committed_frontier",
    ) -> list[WakeupCandidate]:
        if current_chapter < 1 or state.as_of_chapter >= current_chapter:
            raise ValueError(
                "wakeup requires a world snapshot from before the target chapter"
            )
        regions = set(active_regions) - {""}
        actors, props, factions = (
            set(active_actor_ids),
            set(active_prop_ids),
            set(active_faction_ids),
        )
        active = actors | props | factions
        dormant = {}
        links: dict[str, _Link] = {}
        relations = defaultdict(set)
        for pair, stance in state.relations.items():
            source, separator, target = pair.partition("->")
            if separator and _unsettled(stance):
                relations[source].add(target)
                relations[target].add(source)

        def link(
            entity_id: str, score: int, reason: str, path: tuple[str, ...]
        ) -> None:
            if entity_id not in dormant:
                return
            if dormant[entity_id][0] == "clue":
                score = 4
            previous = links.get(entity_id)
            if previous is None or (-score, len(path), path, reason) < (
                -previous.score,
                len(previous.path),
                previous.path,
                previous.reason,
            ):
                links[entity_id] = _Link(score, reason, path)

        collections: tuple[tuple[EntityKind, dict, str], ...] = (
            ("actor", state.actors, "last_active_chapter"),
            ("prop", state.props, "last_changed_chapter"),
            ("faction", state.factions, "last_active_chapter"),
            ("clue", state.latent_clues, "planted_chapter"),
        )
        for kind, records, chapter_field in collections:
            for entity_id, record in records.items():
                chapter = getattr(record, chapter_field)
                if (
                    entity_id not in active
                    and current_chapter - chapter > self._dormant_threshold
                    and (kind != "clue" or record.resolved_chapter is None)
                ):
                    dormant[entity_id] = kind, record, chapter
        if not dormant or not self._top_k or not (active or regions):
            return []

        held = defaultdict(set)
        for key, record in [*state.props.items(), *state.latent_clues.items()]:
            if record.holder_id:
                held[record.holder_id].add(key)
                held[key].add(record.holder_id)
        for entity_id, (kind, record, _) in dormant.items():
            if record.region and record.region in regions:
                link(
                    entity_id,
                    2,
                    f"同地域沉睡实体，{record.region}",
                    (record.region, entity_id),
                )
            if kind == "actor" and record.faction_id in factions:
                link(
                    entity_id,
                    3,
                    f"属于活跃势力 {record.faction_id}",
                    (record.faction_id, entity_id),
                )
        for anchor in sorted(active):
            for entity_id in held[anchor] | relations[anchor]:
                link(
                    entity_id,
                    3,
                    f"与 {anchor} 有持有关系或未结关系",
                    (anchor, entity_id),
                )

        for event in self._store.query_events_by_entities(
            state.book_id, active, regions, current_chapter, None, scope=scope
        ):
            anchors = active.intersection(event.entity_refs)
            for entity_id in event.entity_refs:
                if anchors:
                    anchor = min(anchors)
                    link(
                        entity_id,
                        3,
                        f"与 {anchor} 共享第 {event.chapter_no} 章事件",
                        (anchor, entity_id),
                    )
                elif event.region in regions:
                    link(
                        entity_id,
                        2,
                        f"第 {event.chapter_no} 章曾在 {event.region} 出场",
                        (event.region, entity_id),
                    )

        first_hop = dict(links)
        for via, first in first_hop.items():
            for entity_id in relations[via] | held[via]:
                if entity_id not in first_hop:
                    link(
                        entity_id,
                        1,
                        f"经 {via} 的未结关系或持有物扩展",
                        (*first.path, entity_id),
                    )
        for event in self._store.query_events_by_entities(
            state.book_id, first_hop.keys(), (), current_chapter, None, scope=scope
        ):
            via_ids = first_hop.keys() & set(event.entity_refs)
            for entity_id in event.entity_refs:
                if entity_id in first_hop or entity_id not in dormant:
                    continue
                kind = dormant[entity_id][0]
                for via in via_ids:
                    if kind == "clue" or dormant[via][0] == "clue":
                        link(
                            entity_id,
                            1,
                            f"经 {via} 关联第 {event.chapter_no} 章未解线索",
                            (*first_hop[via].path, entity_id),
                        )

        ranked = sorted(
            links, key=lambda key: (-links[key].score, -dormant[key][2], key)
        )
        result = []
        for entity_id in ranked[: self._top_k]:
            kind, record, chapter = dormant[entity_id]
            cause = links[entity_id]
            result.append(
                WakeupCandidate(
                    entity_id=entity_id,
                    entity_type=kind,
                    last_active_chapter=chapter,
                    wakeup_reason=cause.reason,
                    path=list(cause.path),
                    last_exit_state=record.model_dump(mode="json"),
                    recent_events=[
                        WakeupEventSummary(
                            event_id=event.event_id,
                            chapter_no=event.chapter_no,
                            scene_no=event.scene_no,
                            op=event.op,
                            region=event.region,
                        )
                        for event in self._store.query_events_by_entities(
                            state.book_id,
                            {entity_id},
                            (),
                            current_chapter,
                            2,
                            scope=scope,
                        )
                    ],
                )
            )
        return result
