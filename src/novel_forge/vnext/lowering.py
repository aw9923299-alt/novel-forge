"""COMPATIBILITY: Lowering projects compiled facts into the existing V2 writer contracts."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import TYPE_CHECKING
import re

from pydantic import BaseModel

from novel_forge.v2.models import (
    CLOSURE_MODES,
    BookBlueprint,
    ChapterPlan,
    ChapterSkeleton,
    CharacterState,
    EntityEventRecord,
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

from .models import (
    ChapterIR,
    DirectorState,
    SceneIR,
    WorldEvent,
    WorldState,
    compact_balance,
)

if TYPE_CHECKING:
    from .volume_context import VolumeContext

_MODES = {"setup", "escalation", "reversal", "volume_climax", "finale"}

_CLIMAX_SETTLEMENT = (
    "【卷末终局结算要求：必须当场落实本卷核心裁决与主角实质收益/反派实质代价，"
    "不可只判择日再审或暂留候话；章末可留下一卷长线钩子】"
)
_ACTOR_STATUS = {
    "alive": "ALIVE，当前无新伤病",
    "injured": "INJURED，伤病只归该角色，部位与程度沿用已确认事实",
    "captured": "CAPTURED，被俘状态只归该角色",
    "dead": "DEAD，已死亡，禁止实际出场",
    "missing": "MISSING，行踪不明",
}


def actor_status_anchors(ledger: StateLedger, cast_ids: list[str]) -> dict[str, str]:
    cast = set(cast_ids)
    return {
        char_id: f"{character.name}：{_ACTOR_STATUS[character.status]}"
        for char_id, character in sorted(ledger.characters.items())
        if char_id in cast or character.status != "alive"
    }


_ASSERTION = re.compile(
    r"同源|纹同|火漆同|一个路数|一样|相似|同一(?:处|枚|套|纹)|对(?:上|得上|得起)"
    r"|黑账|私吞|默许|坐实|合谋|勾结|串通|内应|主谋|不干净|实为|才是|原来是"
    r"|same (?:source|mark)|conspir|secretly",
    re.IGNORECASE,
)
_TEXT_BOUNDARY = re.compile(r"(?<=[。！？；\n])|(?<=\.)\s+")
_NOISY_PAIR = re.compile(r"[他的她它与和其在将一是就已曾都也了的过]")


class WriterTruthMask:
    def __init__(self, blueprint: BookBlueprint, chapter: ChapterIR):
        self.locked_ids = {
            truth.truth_id
            for truth in blueprint.ground_truths
            if truth.early_leak_forbidden
            and chapter.chapter_no < truth.reveal_window_start
        }
        descriptions = {
            truth.truth
            for truth in blueprint.ground_truths
            if truth.truth_id in self.locked_ids and truth.truth.strip()
        }
        for scene in chapter.scenes:
            for patch in scene.back_patch_directives:
                secrets = patch.must_not_reveal
                descriptions.update(
                    text.strip()
                    for text in ([secrets] if isinstance(secrets, str) else secrets)
                    if text.strip()
                )
        self.literals = sorted(
            self.locked_ids | descriptions, key=lambda text: (-len(text), text)
        )
        self.terms = {
            text[start : start + 2]
            for text in descriptions
            for start in range(len(text) - 1)
            if text[start : start + 2].isalpha()
            and not _NOISY_PAIR.search(text[start : start + 2])
        }
        self.phrases = {
            text[start : start + 8]
            for text in descriptions
            for start in range(len(text) - 7)
            if text[start : start + 8].isalpha()
        }

    def redact_literals(self, text: str) -> str:
        for literal in self.literals:
            text = text.replace(literal, "〔略〕")
        return text

    def hides(self, text: str) -> bool:
        return (
            any(literal in text for literal in self.literals)
            or any(
                text[index : index + 8] in self.phrases
                for index in range(len(text) - 7)
            )
            or bool(
                _ASSERTION.search(text)
                and any(
                    text[index : index + 2] in self.terms
                    for index in range(len(text) - 1)
                )
            )
        )

    def text(self, text: str) -> str:
        if not self.literals or not text:
            return text
        parts = []
        for part in _TEXT_BOUNDARY.split(text):
            if self.hides(part):
                parts.append(
                    "只保留眼前可见的细节。\n"
                    if part.endswith("\n")
                    else "只保留眼前可见的细节。"
                )
            else:
                parts.append(part)
        return "".join(parts)

    def tree(self, value):
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.tree(item) for item in value]
        if isinstance(value, dict):
            return {key: self.tree(item) for key, item in value.items()}
        return value

    def model[T: BaseModel](self, value: T) -> T:
        if not self.literals:
            return value.model_copy(deep=True)
        return type(value).model_validate(self.tree(value.model_dump(mode="python")))

    def blueprint(self, source: BookBlueprint) -> BookBlueprint:
        admitted = [
            truth
            for truth in source.ground_truths
            if truth.truth_id not in self.locked_ids
        ]
        return self.model(source.model_copy(update={"ground_truths": admitted}))

    def ledger(self, source: StateLedger) -> StateLedger:
        gaps = {
            key: gap
            for key, gap in source.info_gaps.items()
            if gap.gap_id not in self.locked_ids
        }
        return self.model(source.model_copy(update={"info_gaps": gaps}))


def world_state_to_v2_ledger(
    world_state: WorldState | VolumeContext,
    director_state: DirectorState | None = None,
    blueprint: BookBlueprint | None = None,
    *,
    blueprint_sha256: str | None = None,
) -> StateLedger:
    if not isinstance(world_state, WorldState):
        if (
            director_state is not None
            or blueprint is not None
            or blueprint_sha256 is not None
        ):
            raise ValueError("volume context supplies every ledger projection input")
        context = world_state
        world_state = context.base_world
        director_state = context.director_state
        blueprint = context.effective_blueprint
        blueprint_sha256 = context.frozen_blueprint_digest
    if director_state is None or blueprint is None:
        raise ValueError("world projection needs its director and effective blueprint")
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
                if Decimal(str(balance)) > 0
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
    resources = {}
    for owner, balances in world_state.resources.items():
        values = {
            key: compact_balance(Decimal(str(amount)))
            for key, amount in balances.items()
        }
        if any(isinstance(value, str) for value in values.values()):
            raise ValueError(f"V2 cannot represent exact resource balance for {owner}")
        resources[owner] = values
    facets = GenreFacets(
        world_clock=WorldClock.model_validate(world_state.clock.model_dump()),
        progression={
            key: ProgressionEntry(
                entity_id=key,
                numeric_resources=resources.get(key, {}),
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
            if volume.chapter_start
            <= max(1, world_state.as_of_chapter)
            <= volume.chapter_end
        ),
        "",
    )
    return StateLedger(
        book_id=world_state.book_id,
        current_chapter=world_state.as_of_chapter,
        blueprint_sha256=blueprint_sha256,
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
        if patch.status == "REJECTED" or not patch.insertion_instruction.strip():
            continue
        parts.append(patch.insertion_instruction)
        parts.append(
            "【静默闲笔：仅客观描摹上述物件、痕迹或动作细节，严禁角色在此处联想、比对、推断其背后来源或归属】"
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
        if mode in CLOSURE_MODES and scene is chapter_ir.scenes[-1]:
            blocking += "\n" + _CLIMAX_SETTLEMENT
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
        core_conflict=(
            f"{chapter_ir.goal}\n{_CLIMAX_SETTLEMENT}"
            if mode in CLOSURE_MODES
            else chapter_ir.goal
        ),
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


def derive_v2_entity_events(
    chapter_ir: ChapterIR,
    world_events: list[WorldEvent],
    chapter_prose_summary: str,
    *,
    world_state: WorldState | None = None,
) -> list[EntityEventRecord]:
    """Index accepted changes without asking a model to infer narrative facts."""
    kinds = {}
    names = {}
    snapshots = {}
    if world_state is not None:
        for kind, table in (
            ("character", world_state.actors),
            ("prop", world_state.props),
            ("faction", world_state.factions),
            ("clue", world_state.latent_clues),
        ):
            for key, item in table.items():
                kinds[key] = kind
                names[key] = getattr(item, "name", getattr(item, "surface_desc", key))
                snapshots[key] = item.model_dump(mode="json")
    mentioned = {key for scene in chapter_ir.scenes for key in scene.cast_ids}
    for key in mentioned:
        kinds.setdefault(key, "character")
    evidence = defaultdict(list)
    fields = {
        "actor_id": "character",
        "from_holder_id": "character",
        "to_holder_id": "character",
        "holder_id": "character",
        "prop_id": "prop",
        "faction_id": "faction",
        "clue_id": "clue",
    }
    for event in sorted(world_events, key=lambda item: item.seq_in_chapter):
        if event.chapter_no != chapter_ir.chapter_no:
            raise ValueError("entity evidence belongs to a different chapter")
        for field, kind in fields.items():
            value = event.payload.get(field)
            if isinstance(value, str):
                kinds.setdefault(value, kind)
        if event.actor_id:
            kinds.setdefault(event.actor_id, "character")
        for key in event.entity_refs:
            if key in kinds:
                mentioned.add(key)
                evidence[key].append(event.op)
    result = []
    for key in sorted(mentioned):
        kind = kinds[key]
        # The V2 contract provides three kinds. Reserve a distinct ID for clue rows.
        identity = f"clue:{key}" if kind == "clue" else key
        if kind == "clue":
            while world_state and identity in world_state.props:
                identity = "clue:" + identity
        ops = list(dict.fromkeys(evidence[key]))
        result.append(
            EntityEventRecord(
                entity_type="prop" if kind == "clue" else kind,
                entity_id=identity,
                entity_name=names.get(key, key),
                chapter_no=chapter_ir.chapter_no,
                summary=("、".join(ops) or "角色出场")[:120],
                prose_excerpt=chapter_prose_summary[:300],
                state_snapshot={
                    **snapshots.get(key, {}),
                    "entity_kind": kind,
                    "source_id": key,
                },
            )
        )
    return result
