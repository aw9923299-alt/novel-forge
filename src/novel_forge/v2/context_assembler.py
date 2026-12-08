import re
from dataclasses import dataclass
from pathlib import Path

from .blueprint import merge_volume_arc_freezes
from .entity_memory import (
    DORMANT_THRESHOLD,
    arc_entity_text,
    mentions_entity,
    plan_entity_text,
    recall_entity_memory,
    scene_entity_text,
)
from .models import (
    CLOSURE_MODES,
    BookBlueprint,
    ChapterMode,
    ChapterPlan,
    CharacterState,
    DynamicBanlist,
    InformationGap,
    OpenHook,
    SceneCard,
    StateDelta,
    StateLedger,
    StoryTruth,
    VolumeBlueprint,
)
from .pacing import arc_emotions, arcs_for_chapter
from .prompts import DEFAULT_CONFIG
from .storage import StoryStore
from .tic_guard import DynamicTicGuard

_HOOK_ORDER = {"immediate": 0, "arc": 1, "long_term": 2}
_STYLE_ANCHOR = DEFAULT_CONFIG / "style_anchor.md"


def frozen_blueprint_for_ledger(
    store: StoryStore, ledger: StateLedger
) -> BookBlueprint | None:
    record = (
        store.get_latest_frozen_blueprint(
            ledger.book_id, blueprint_sha256=ledger.blueprint_sha256
        )
        if ledger.blueprint_sha256 is not None
        else store.get_latest_frozen_blueprint(ledger.book_id)
    )
    if record is not None:
        blueprint, manifest = record
        return merge_volume_arc_freezes(
            blueprint,
            store.get_volume_arc_freezes(ledger.book_id),
            manifest.blueprint_sha256,
        )
    if ledger.blueprint_sha256 is not None:
        raise LookupError(f"找不到账本绑定的冻结蓝图 {ledger.blueprint_sha256}。")
    return None


def prop_ownership(
    ledger: StateLedger,
    *,
    chapter_no: int | None = None,
    references: str = "",
    dormant_threshold: int = DORMANT_THRESHOLD,
) -> dict[str, object]:
    props = {
        key: prop
        for key, prop in ledger.props.items()
        if chapter_no is None
        or chapter_no - prop.last_changed_chapter <= dormant_threshold
        or mentions_entity(references, key, prop.name)
    }
    if not props:
        return {}
    return {
        "【关键道具唯一归属表】": {
            key: {
                "name": prop.name,
                **(
                    {"holder_id": prop.holder_id}
                    if prop.holder_id
                    else {"location": prop.location}
                ),
                "condition": prop.condition,
            }
            for key, prop in sorted(props.items())
        }
    }


def _unrevealed_truths(blueprint: BookBlueprint, chapter_no: int) -> list[StoryTruth]:
    return [
        truth
        for truth in blueprint.ground_truths
        if truth.early_leak_forbidden and chapter_no < truth.reveal_window_start
    ]


def extract_tail_prose(prose: str, max_chars: int = 1500) -> str:
    if max_chars < 0:
        raise ValueError("max_chars must be >= 0")
    if max_chars == 0:
        return ""
    start = max(0, len(prose) - max_chars)
    if start == 0 or prose[start - 1] == "\n":
        return prose[start:]
    line_break = prose.find("\n", start)
    if line_break != -1 and line_break + 1 < len(prose):
        return prose[line_break + 1 :]
    return prose[start:]


def _last_two_paragraphs(prose: str) -> str:
    paragraphs = [
        paragraph
        for paragraph in re.split(r"\n[^\S\n]*\n+", "\n".join(prose.splitlines()))
        if paragraph.strip()
    ]
    if len(paragraphs) == 1:
        paragraphs = [line for line in paragraphs[0].splitlines() if line.strip()]
    return "\n\n".join(paragraphs[-2:])


@dataclass(frozen=True, slots=True)
class PlanningContext:
    book_id: str
    chapter_no: int
    ledger: StateLedger
    previous_chapter_tail: str
    active_characters: list[CharacterState]
    active_info_gaps: list[InformationGap]
    open_hooks: list[OpenHook]
    recent_deltas: list[StateDelta]
    recent_delta_chapters: list[int]
    blueprint_slice: dict[str, object] | None = None

    expected_chapter_mode: ChapterMode = "escalation"
    expected_payoffs: tuple[str, ...] = ()
    previous_committed_prose: str = ""
    current_volume: VolumeBlueprint | None = None
    continuity_slice: dict[str, object] | None = None

    @property
    def volume_arc_goal(self) -> str:
        if self.current_volume is not None:
            return self.current_volume.volume_goal
        return self.ledger.volume_arc_goal


@dataclass(frozen=True, slots=True)
class SceneContext:
    book_id: str
    chapter_no: int
    scene_no: int
    scene: SceneCard
    active_characters: list[CharacterState]
    active_info_gaps: list[InformationGap]
    prev_scene_prose: str
    physical_scene_anchor: str
    next_scene_head: str
    style_anchor: str
    blueprint_slice: dict[str, object] | None = None
    prop_table: dict[str, object] | None = None
    continuity_slice: dict[str, object] | None = None
    dynamic_banlist: DynamicBanlist | None = None


class ContextAssembler:
    def __init__(
        self,
        store: StoryStore,
        style_anchor_path: Path | None = None,
        *,
        dormant_threshold: int = DORMANT_THRESHOLD,
    ) -> None:
        self._store = store
        self._dormant_threshold = dormant_threshold
        self._style_anchor_path = (
            style_anchor_path if style_anchor_path is not None else _STYLE_ANCHOR
        )

    def _chapter_ledger(self, book_id: str, chapter_no: int) -> StateLedger:
        if chapter_no < 1:
            raise ValueError("chapter_no must be >= 1")
        latest = self._store.get_ledger(book_id)
        if latest is not None:
            if latest.current_chapter < chapter_no:
                return latest
            for previous in range(chapter_no - 1, -1, -1):
                ledger = self._store.get_ledger(book_id, previous)
                if ledger is not None:
                    return ledger
        raise LookupError(
            f"No ledger snapshot before chapter {chapter_no} for {book_id!r}"
        )

    @staticmethod
    def _active_info_gaps(ledger: StateLedger) -> list[InformationGap]:
        return sorted(
            (gap for gap in ledger.info_gaps.values() if gap.status != "resolved"),
            key=lambda gap: (gap.introduced_chapter, gap.gap_id),
        )

    def build_planning_context(
        self, book_id: str, chapter_no: int, plan: ChapterPlan | None = None
    ) -> PlanningContext:
        ledger = self._chapter_ledger(book_id, chapter_no)
        plan = plan or self._store.get_latest_plan(book_id, chapter_no)
        if plan is not None and plan.chapter_no != chapter_no:
            raise ValueError("Context chapter does not match the plan")
        previous = (
            self._store.get_latest_working_prose(book_id, chapter_no - 1)
            if chapter_no > 1
            else None
        )
        active_characters = sorted(
            (
                char
                for char in ledger.characters.values()
                if chapter_no - char.last_seen_chapter <= self._dormant_threshold
            ),
            key=lambda character: (-character.last_seen_chapter, character.char_id),
        )[:12]
        open_hooks = sorted(
            (hook for hook in ledger.open_hooks.values() if hook.status == "open"),
            key=lambda hook: (
                _HOOK_ORDER[hook.urgency],
                hook.introduced_chapter,
                hook.hook_id,
            ),
        )
        deltas: list[StateDelta] = []
        delta_chapters: list[int] = []
        previous_committed_prose = ""
        for previous_chapter in range(max(1, chapter_no - 3), chapter_no):
            artifact = self._store.get_chapter_artifact(book_id, previous_chapter)
            if artifact is None:
                continue
            if previous_chapter == chapter_no - 1 and artifact.status == "committed":
                previous_committed_prose = artifact.polished_prose or ""
            if artifact.committed_deltas:
                deltas.extend(artifact.committed_deltas)
                delta_chapters.append(previous_chapter)
        gaps = self._active_info_gaps(ledger)
        blueprint = frozen_blueprint_for_ledger(self._store, ledger)
        blueprint_slice = None
        volume = None
        mode: ChapterMode = "escalation"
        payoffs: list[str] = []
        references = plan_entity_text(plan) if plan is not None else []
        cast = (
            {key for scene in plan.scenes for key in scene.cast_ids} if plan else set()
        )
        if blueprint is not None:
            forbidden = _unrevealed_truths(blueprint, chapter_no)
            gaps = self._visible_gaps(gaps, forbidden)
            active_ids = {char.char_id for char in active_characters}
            volume = next(
                (
                    item
                    for item in blueprint.volumes
                    if item.chapter_start <= chapter_no <= item.chapter_end
                ),
                None,
            )
            arcs = arcs_for_chapter(blueprint, chapter_no)
            references.extend(arc_entity_text(arcs))
            mode = next(
                (arc.chapter_mode for arc in arcs if arc.chapter_mode), "escalation"
            )
            if volume is not None and chapter_no == volume.chapter_end:
                mode = (
                    "finale"
                    if chapter_no == max(v.chapter_end for v in blueprint.volumes)
                    else "volume_climax"
                )
            payoffs = [payoff for arc in arcs for payoff in arc.mandatory_payoffs]
            if mode in CLOSURE_MODES:
                payoffs.extend(arc.goal for arc in arcs)
                resolved = {
                    *(
                        gap.gap_id
                        for gap in ledger.info_gaps.values()
                        if gap.status == "resolved"
                    ),
                    *(
                        truth_id
                        for entry in ledger.archived_chronicle
                        for truth_id in entry.resolved_truth_ids
                    ),
                }
                payoffs.extend(
                    f"清算真相 {truth.truth_id}：{truth.truth}"
                    for truth in blueprint.ground_truths
                    if truth.truth_id not in resolved
                    and truth.reveal_window_start <= chapter_no
                    and (mode == "finale" or chapter_no <= truth.reveal_window_end)
                )
            blueprint_slice = {
                "theme": blueprint.theme.model_dump(mode="json"),
                "arcs": [arc.model_dump(mode="json") for arc in arcs],
                "reveal_allowed": [
                    truth.model_dump(mode="json")
                    for truth in blueprint.ground_truths
                    if truth.reveal_window_start
                    <= chapter_no
                    <= truth.reveal_window_end
                ],
                "early_leak_forbidden": [
                    truth.model_dump(mode="json") for truth in forbidden
                ],
                "character_arcs": {
                    char.char_id: char.model_dump(
                        include={"desire", "need", "false_belief"}
                    )
                    for char in blueprint.characters
                    if char.char_id in active_ids
                },
                "pacing_guidance": ledger.pacing_history[-1].pacing_guidance
                if ledger.pacing_history
                else [],
            }
        hot_ids = {char.char_id for char in active_characters}
        return PlanningContext(
            book_id=book_id,
            chapter_no=chapter_no,
            ledger=ledger,
            previous_chapter_tail=extract_tail_prose(previous or ""),
            active_characters=active_characters,
            active_info_gaps=gaps,
            open_hooks=open_hooks,
            recent_deltas=deltas,
            recent_delta_chapters=delta_chapters,
            blueprint_slice=blueprint_slice,
            current_volume=volume,
            expected_chapter_mode=mode,
            previous_committed_prose=previous_committed_prose,
            expected_payoffs=tuple(
                dict.fromkeys(payoff.strip() for payoff in payoffs if payoff.strip())
            ),
            continuity_slice={
                **prop_ownership(
                    ledger,
                    chapter_no=chapter_no,
                    references="\n".join(references),
                    dormant_threshold=self._dormant_threshold,
                ),
                **self._genre_slice(ledger, chapter_no, hot_ids | cast, references),
                **recall_entity_memory(
                    self._store,
                    ledger,
                    chapter_no,
                    references=references,
                    cast_ids=cast,
                    hot_character_ids=hot_ids,
                    dormant_threshold=self._dormant_threshold,
                ),
            },
        )

    @staticmethod
    def _visible_gaps(
        gaps: list[InformationGap], forbidden: list[StoryTruth]
    ) -> list[InformationGap]:
        forbidden_ids = {truth.truth_id for truth in forbidden}
        forbidden_text = {truth.truth for truth in forbidden}
        return [
            gap
            for gap in gaps
            if gap.gap_id not in forbidden_ids and gap.fact_truth not in forbidden_text
        ]

    def build_auditor_slice(
        self, ledger: StateLedger, chapter_no: int, plan: ChapterPlan | None = None
    ) -> dict[str, object] | None:
        constraints = prop_ownership(ledger)
        blueprint = frozen_blueprint_for_ledger(self._store, ledger)
        if blueprint is not None:
            constraints.update(
                {
                    "world_rules": [
                        rule.model_dump(mode="json") for rule in blueprint.world_rules
                    ],
                    "early_leak_forbidden": [
                        truth.model_dump(mode="json")
                        for truth in _unrevealed_truths(blueprint, chapter_no)
                    ],
                }
            )
        if plan is not None:
            if plan.chapter_mode in CLOSURE_MODES:
                constraints["收官必兑现清单"] = plan.mandatory_payoffs
            locks = {
                scene.scene_no: self._pov_slice(
                    ledger, scene, self._scene_gaps(ledger, scene)
                )
                for scene in plan.scenes
                if scene.pov_char_id is not None
            }
            if locks:
                constraints["分场视角约束"] = locks
        return constraints or None

    def _genre_slice(
        self,
        ledger: StateLedger,
        chapter_no: int,
        cast: set[str],
        references: list[str],
    ) -> dict[str, object]:
        facets = ledger.genre_facets
        text = "\n".join(references)
        genre: dict[str, object] = {}
        if facets.world_clock is not None:
            genre["world_clock"] = facets.world_clock.model_dump(
                mode="json", exclude_defaults=True
            )
        progression = {
            key: entry.model_dump(mode="json", exclude_defaults=True)
            for key, entry in facets.progression.items()
            if key in cast
            or mentions_entity(
                text,
                key,
                ledger.characters[key].name if key in ledger.characters else "",
            )
        }
        factions = {
            key: faction.model_dump(mode="json", exclude_defaults=True)
            for key, faction in facets.factions.items()
            if chapter_no - faction.last_seen_chapter <= self._dormant_threshold
            or mentions_entity(text, key, faction.name)
        }
        debts = {
            key: debt.model_dump(
                mode="json",
                include={"setup_description", "tier", "status", "buildup_chapters"},
            )
            for key, debt in facets.payoff_bank.items()
            if debt.status in {"planted", "building"}
        }
        for key, value in (
            ("progression", progression),
            ("factions", factions),
            ("payoff_bank", debts),
        ):
            if value:
                genre[key] = value
        return {"genre_facets": genre} if genre else {}

    @staticmethod
    def _scene_gaps(ledger: StateLedger, scene: SceneCard) -> list[InformationGap]:
        cast = set(scene.cast_ids)
        return sorted(
            (
                gap
                for gap in ledger.info_gaps.values()
                if (scene.pov_char_id is not None or gap.status != "resolved")
                and (
                    cast.intersection(gap.holders)
                    or cast.intersection(gap.misled_targets)
                )
            ),
            key=lambda gap: (gap.introduced_chapter, gap.gap_id),
        )

    @staticmethod
    def _pov_slice(
        ledger: StateLedger,
        scene: SceneCard,
        gaps: list[InformationGap],
    ) -> dict[str, object]:
        pov = scene.pov_char_id
        if pov is None:
            return {}
        character = ledger.characters.get(pov)
        if character is None or character.status == "dead" or pov not in scene.cast_ids:
            raise ValueError(f"第 {scene.scene_no} 场 pov_char_id 无效：{pov}")
        known = {}
        unknown = {}
        for gap in gaps:
            if pov in gap.holders and pov not in gap.misled_targets:
                known[gap.gap_id] = gap.fact_truth
            else:
                unknown[gap.gap_id] = {
                    "真相": gap.fact_truth,
                    **(
                        {"POV 误信": gap.misled_targets[pov]}
                        if pov in gap.misled_targets
                        else {}
                    ),
                }
        return {
            f"【本场视角锁：{character.name}({pov})】": {
                "POV 已知事实": known,
                "POV 未知/被蒙蔽真相（严禁在视角内心理描写或叙述中泄露）": unknown,
            }
        }

    def _scene_constraints(
        self,
        ledger: StateLedger,
        chapter_no: int,
        scene: SceneCard,
        gaps: list[InformationGap],
    ) -> dict[str, object]:
        references = scene_entity_text(scene)
        return {
            **self._pov_slice(ledger, scene, gaps),
            **self._genre_slice(ledger, chapter_no, set(scene.cast_ids), references),
            **recall_entity_memory(
                self._store,
                ledger,
                chapter_no,
                references=references,
                cast_ids=scene.cast_ids,
                dormant_threshold=self._dormant_threshold,
            ),
        }

    def build_skeleton_context(
        self, book_id: str, chapter_no: int, plan: ChapterPlan
    ) -> dict[int, dict[str, object]]:
        if chapter_no != plan.chapter_no:
            raise ValueError("Context chapter does not match the plan")
        ledger = self._chapter_ledger(book_id, chapter_no)
        blueprint = frozen_blueprint_for_ledger(self._store, ledger)
        forbidden = _unrevealed_truths(blueprint, chapter_no) if blueprint else []
        locked = any(scene.pov_char_id is not None for scene in plan.scenes)
        result = {}
        for scene in plan.scenes:
            gaps = self._visible_gaps(self._scene_gaps(ledger, scene), forbidden)
            constraints = self._scene_constraints(ledger, chapter_no, scene, gaps)
            if locked and scene.pov_char_id is None and gaps:
                constraints["active_info_gaps"] = [
                    gap.model_dump(mode="json") for gap in gaps
                ]
            if constraints:
                result[scene.scene_no] = constraints
        return result

    def build_dynamic_banlist(
        self,
        book_id: str,
        chapter_no: int,
        *,
        ledger: StateLedger | None = None,
        blueprint: BookBlueprint | None = None,
    ) -> DynamicBanlist:
        prose = self._store.list_recent_final_prose(book_id, chapter_no)
        if not prose:
            return DynamicBanlist()
        if ledger is None:
            try:
                ledger = self._chapter_ledger(book_id, chapter_no)
            except LookupError:
                return DynamicBanlist()
            blueprint = frozen_blueprint_for_ledger(self._store, ledger)
        return DynamicTicGuard.build_banlist(prose, ledger, blueprint)

    def build_scene_context(
        self,
        book_id: str,
        chapter_no: int,
        plan: ChapterPlan,
        scene_no: int,
        prev_scene_prose: str,
        next_scene_head: str,
    ) -> SceneContext:
        if plan.chapter_no != chapter_no:
            raise ValueError(
                f"plan.chapter_no={plan.chapter_no} does not match chapter_no={chapter_no}"
            )
        matching_scenes = [scene for scene in plan.scenes if scene.scene_no == scene_no]
        if len(matching_scenes) != 1:
            raise ValueError(
                f"scene_no={scene_no} must identify exactly one scene in chapter {chapter_no}"
            )
        scene = matching_scenes[0]
        ledger = self._chapter_ledger(book_id, chapter_no)
        cast_ids = dict.fromkeys(scene.cast_ids)
        characters = [
            ledger.characters[char_id]
            for char_id in cast_ids
            if char_id in ledger.characters
        ]
        gaps = self._scene_gaps(ledger, scene)
        blueprint = frozen_blueprint_for_ledger(self._store, ledger)
        blueprint_slice = None
        if blueprint is not None:
            gaps = self._visible_gaps(gaps, _unrevealed_truths(blueprint, chapter_no))
            blueprint_slice = {
                "voice_anchors": {
                    char.char_id: char.voice_anchors
                    for char in blueprint.characters
                    if char.char_id in cast_ids
                },
                "arc_emotions": arc_emotions(blueprint, chapter_no),
            }
        return SceneContext(
            book_id=book_id,
            chapter_no=chapter_no,
            scene_no=scene_no,
            scene=scene,
            active_characters=characters,
            active_info_gaps=gaps if scene.pov_char_id is None else [],
            prev_scene_prose=prev_scene_prose,
            physical_scene_anchor=(
                _last_two_paragraphs(prev_scene_prose) if scene_no > 1 else ""
            ),
            next_scene_head=next_scene_head,
            style_anchor=self._style_anchor_path.read_text(encoding="utf-8-sig"),
            blueprint_slice=blueprint_slice,
            prop_table=prop_ownership(
                ledger,
                chapter_no=chapter_no,
                references="\n".join(scene_entity_text(scene)),
                dormant_threshold=self._dormant_threshold,
            )
            or None,
            continuity_slice=self._scene_constraints(ledger, chapter_no, scene, gaps),
            dynamic_banlist=self.build_dynamic_banlist(
                book_id, chapter_no, ledger=ledger, blueprint=blueprint
            ),
        )
