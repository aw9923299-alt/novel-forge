"""INVARIANT: Failed patch sandboxes cannot modify the current compilation."""

import re
from collections import Counter
from collections.abc import Iterable
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

from .models import (
    BackPatchAttemptResult,
    BackPatchBatchReport,
    BackPatchDirective,
    BackPatchForeshadowingEdge,
    BackPatchStatus,
    ChapterIR,
    ForeshadowingEdge,
    PayoffBinding,
    ReplayReport,
    ReplayViolation,
    SceneIR,
    VolumeAST,
    WorldEvent,
    WorldState,
    claim_unique_id,
)
from .storage import RevisionConflictError, VNextStore
from .world_engine import (
    ImmutableChapterError,
    WorldReplayEngine,
    assert_chapter_mutable,
)

if TYPE_CHECKING:
    from novel_forge.v2.models import BookBlueprint

EDITABLE_LIFECYCLES = frozenset({"DRAFT_IR", "PATCHED_IR"})
_PLANT_OPS = {"PLANT_LATENT_CLUE": "clue_id", "PLANT_LATENT_PROP": "prop_id"}


class ChapterReconciler(Protocol):
    def reconcile_chapters(
        self,
        volume_ast: VolumeAST,
        affected_chapters: list[int],
        violations: list[ReplayViolation],
        base_state: WorldState,
        blueprint: "BookBlueprint | None" = None,
    ) -> dict[int, ChapterIR]: ...


def assert_chapter_editable(chapter: ChapterIR) -> None:
    assert_chapter_mutable(chapter)
    if chapter.lifecycle not in EDITABLE_LIFECYCLES:
        raise ImmutableChapterError(
            f"chapter {chapter.chapter_no} is {chapter.lifecycle}"
        )


def _chapter_directives(chapter: ChapterIR) -> Iterable[BackPatchDirective]:
    return (
        directive
        for scene in chapter.scenes
        for directive in scene.back_patch_directives
    )


def _patch_ids(ast: VolumeAST) -> set[str]:
    return {
        directive.patch_id
        for chapter in ast.chapters
        for directive in _chapter_directives(chapter)
    } | {
        edge.patch_id
        for edge in ast.foreshadowing_edges
        if isinstance(edge, BackPatchForeshadowingEdge)
    }


def _new_violations(before: ReplayReport, after: ReplayReport) -> list[ReplayViolation]:
    existing = Counter(item.model_dump_json() for item in before.violations)
    added = []
    for item in after.violations:
        key = item.model_dump_json()
        if existing[key]:
            existing[key] -= 1
        else:
            added.append(item)
    return added


def _result(
    directive: BackPatchDirective,
    status: BackPatchStatus,
    *,
    affected: list[int] | None = None,
    violations: list[ReplayViolation] | None = None,
    suggestion: str = "",
) -> BackPatchAttemptResult:
    return BackPatchAttemptResult(
        patch_id=directive.patch_id,
        origin_chapter=directive.origin_chapter,
        target_chapter=directive.target_chapter,
        target_scene_no=directive.target_scene_no,
        tier=directive.tier,
        status=status,
        affected_chapters=affected or [],
        violations_introduced=violations or [],
        downgrade_suggestion=suggestion,
    )


def prepare_chapter_edit(previous: ChapterIR, replacement: ChapterIR) -> ChapterIR:
    assert_chapter_editable(previous)
    if previous.chapter_no != replacement.chapter_no:
        raise ValueError("replacement chapter identity differs")
    before = {
        scene.scene_no: scene.back_patch_directives
        for scene in previous.scenes
        if scene.back_patch_directives
    }
    after = {
        scene.scene_no: scene.back_patch_directives
        for scene in replacement.scenes
        if scene.back_patch_directives
    }
    if before != after:
        raise ValueError("chapter edit would rewrite recorded back patch directives")
    return ChapterIR.model_validate(
        {
            **replacement.model_dump(),
            "lifecycle": "PATCHED_IR",
            "ir_revision": previous.ir_revision + 1,
        }
    )


def _merge_scene_events(
    chapter: ChapterIR, scene: SceneIR, directive: BackPatchDirective
) -> None:
    proposals = directive.emitted_events
    if not proposals:
        return
    original = chapter.ordered_events()
    existing = {event.event_id: event for event in original}
    drafted = {}
    for event in proposals:
        if event.event_id in drafted:
            raise ValueError("patch repeats an event identity")
        current = existing.get(event.event_id)
        if current and (
            directive.tier != "T2_CAUSAL_REWIRE" or current.scene_no != scene.scene_no
        ):
            raise ValueError(
                "patch would replace an event outside its permitted target"
            )
        drafted[event.event_id] = WorldEvent.model_validate(
            {
                **event.model_dump(),
                "origin": "BACK_PATCH",
                "chapter_no": chapter.chapter_no,
                "scene_no": scene.scene_no,
            }
        )

    added = [item for key, item in drafted.items() if key not in existing]
    replacements = {
        key: item.model_copy(update={"seq_in_chapter": existing[key].seq_in_chapter})
        for key, item in drafted.items()
        if key in existing
    }
    if added:
        last = max(
            (i for i, event in enumerate(original) if event.scene_no == scene.scene_no),
            default=-1,
        )
        insert_at = (
            last + 1
            if last >= 0
            else next(
                (
                    i
                    for i, event in enumerate(original)
                    if event.scene_no is not None and event.scene_no > scene.scene_no
                ),
                len(original),
            )
        )
        timeline = [*original[:insert_at], *added, *original[insert_at:]]
        replacements.update(
            {
                event.event_id: drafted.get(event.event_id, event).model_copy(
                    update={"seq_in_chapter": index}
                )
                for index, event in enumerate(timeline)
            }
        )
    chapter.offscreen_events = [
        replacements.get(event.event_id, event) for event in chapter.offscreen_events
    ]
    chapter.events = [
        replacements.get(event.event_id, event) for event in chapter.events
    ]
    for item in chapter.scenes:
        item.events = [replacements.get(event.event_id, event) for event in item.events]
    scene.events.extend(replacements[item.event_id] for item in added)


def _prepare_latent_plants(
    ast: VolumeAST, state: WorldState, patch: BackPatchDirective
) -> BackPatchDirective | None:
    props, clues = set(state.props), set(state.latent_clues)
    for chapter in ast.chapters:
        for event in chapter.ordered_events():
            if key := _PLANT_OPS.get(event.op):
                identity = event.payload.get(key)
                if isinstance(identity, str):
                    (props if key == "prop_id" else clues).add(identity)
    occupied = props | clues
    plants = []
    for event in patch.emitted_events:
        key = _PLANT_OPS.get(event.op)
        identity = event.payload.get(key) if key else None
        if (
            not isinstance(identity, str)
            or not identity
            or identity != identity.strip()
        ):
            return None
        if identity in props or (key == "prop_id" and identity in occupied):
            return None
        planted = claim_unique_id(identity, occupied)
        if key == "prop_id":
            props.add(planted)
        if planted != identity:
            # INVARIANT: Existing clues and setup links retain their identities.
            event = WorldEvent.model_validate(
                {
                    **event.model_dump(),
                    "payload": {**event.payload, key: planted},
                    "entity_refs": [
                        ref for ref in event.entity_refs if ref != identity
                    ],
                }
            )
        plants.append(event)
    return patch.model_copy(update={"proposed_events": plants}) if plants else None


def _promote_single_plant(patch: BackPatchDirective) -> BackPatchDirective:
    if patch.tier == "T0_INERT" and len(patch.emitted_events) == 1:
        (event,) = patch.emitted_events
        if event.origin == "BACK_PATCH" and event.op in _PLANT_OPS:
            return patch.model_copy(update={"tier": "T1_LATENT_ENTITY"})
    return patch


def chapter_clue_placements(chapter: ChapterIR) -> dict[str, int | None]:
    placements = dict.fromkeys(chapter.setup_ids_planted)
    for event in chapter.ordered_events():
        identity = event.payload.get("clue_id")
        if event.op == "PLANT_LATENT_CLUE" and isinstance(identity, str) and identity:
            placements[identity] = event.scene_no
    return placements


def _imports_origin_scene(
    directive: BackPatchDirective, target: ChapterIR, origin: ChapterIR
) -> bool:
    instruction = directive.insertion_instruction
    if any(
        int(number) > target.chapter_no
        for number in re.findall(r"第\s*([0-9]+)\s*章", instruction)
    ):
        return True
    normalize = re.compile(r"[\W_]+").sub
    text = normalize("", instruction)
    if len(text) < 18:
        return False
    target_scene = next(
        scene for scene in target.scenes if scene.scene_no == directive.target_scene_no
    )
    same_scene = normalize(
        "",
        "\n".join(
            (
                target_scene.goal,
                target_scene.turn,
                target_scene.physical_blocking,
                *target_scene.key_dialogue_beats,
            )
        ),
    )
    # WHY: Reject copied later beats while allowing recurring actions already present at the target.
    for scene in origin.scenes:
        for later in (
            scene.goal,
            scene.turn,
            scene.physical_blocking,
            *scene.key_dialogue_beats,
        ):
            match = SequenceMatcher(
                None, text, normalize("", later), autojunk=False
            ).find_longest_match()
            if (
                match.size >= 18
                and text[match.a : match.a + match.size] not in same_scene
            ):
                return True
    return False


class BackPatchEngine:
    def __init__(
        self, replay_engine: WorldReplayEngine, store: VNextStore | None = None
    ):
        self.replay_engine = replay_engine
        self.store = store

    def apply_directives(
        self,
        volume_ast: VolumeAST,
        base_state: WorldState,
        directives: Iterable[BackPatchDirective],
        blueprint: "BookBlueprint | None" = None,
        reconciler: ChapterReconciler | None = None,
        max_patches_per_chapter: int = 2,
        max_t2_blast_radius: int = 2,
    ) -> tuple[VolumeAST, BackPatchBatchReport]:
        if max_patches_per_chapter < 0 or max_t2_blast_radius < 0:
            raise ValueError("patch quota and blast radius must be nonnegative")
        directives = [_promote_single_plant(item) for item in directives]
        ast = volume_ast
        initial_replay = self.replay_engine.replay_volume(base_state, ast, blueprint)
        replay = initial_replay
        prior_ids = self._audit_ids(ast)
        seen = _patch_ids(ast) | prior_ids
        results = []
        for directive in directives:
            status = self._preflight(ast, directive, seen, max_patches_per_chapter)
            seen.add(directive.patch_id)
            if status is not None:
                results.append(_result(directive, status))
                continue
            if directive.tier == "T1_LATENT_ENTITY":
                prepared = _prepare_latent_plants(ast, base_state, directive)
                if prepared is None:
                    results.append(_result(directive, "REJECTED_CONFLICT"))
                    continue
                directive = prepared
            ast, replay, result = self._attempt(
                ast,
                base_state,
                replay,
                directive,
                blueprint,
                reconciler,
                max_t2_blast_radius,
            )
            results.append(result)
        applied = sum(item.status == "APPLIED" for item in results)
        if applied:
            ast.ast_revision += 1
            replay = self.replay_engine.replay_volume(base_state, ast, blueprint)
        if self.store is not None and results:
            self._persist(
                volume_ast, initial_replay, ast, replay, directives, results, prior_ids
            )
        return ast, BackPatchBatchReport(
            initial_ast_revision=volume_ast.ast_revision,
            final_ast_revision=ast.ast_revision,
            applied_count=applied,
            rejected_count=len(results) - applied,
            results=results,
            final_replay_report=replay,
        )

    def apply_payoff_bindings(
        self,
        ast: VolumeAST,
        base_state: WorldState,
        bindings: Iterable[PayoffBinding],
        blueprint: "BookBlueprint | None" = None,
    ) -> tuple[VolumeAST, list[PayoffBinding], list[str]]:
        sources = {
            key: clue.planted_chapter
            for key, clue in base_state.latent_clues.items()
            if clue.planted_chapter > 0
        }
        existing = {
            key: clue.resolved_chapter
            for key, clue in base_state.latent_clues.items()
            if clue.resolved_chapter is not None
        }
        for chapter in ast.chapters:
            for clue_id in chapter_clue_placements(chapter):
                sources.setdefault(clue_id, chapter.chapter_no)
            for clue_id in chapter.payoff_ids_resolved:
                existing.setdefault(clue_id, chapter.chapter_no)

        trial = ast.model_copy(deep=True)
        targets = {chapter.chapter_no: chapter for chapter in trial.chapters}
        revised = set()
        applied, warnings = [], []
        for binding in bindings:
            identity, number = binding.clue_id, binding.resolve_chapter
            source, target = sources.get(identity), targets.get(number)
            if (
                source is None
                or not source < number <= ast.chapter_end
                or target is None
            ):
                warnings.append(
                    f"回收绑定 {identity} → 第 {number} 章无效：需要已埋设线索和后续卷内章节。"
                )
                continue
            if target.lifecycle not in EDITABLE_LIFECYCLES:
                warnings.append(
                    f"回收绑定 {identity} → 第 {number} 章无效：目标章不可变。"
                )
                continue
            if identity in existing:
                if existing[identity] != number:
                    warnings.append(
                        f"回收绑定 {identity} → 第 {number} 章无效：线索已有回收章。"
                    )
                continue
            target.payoff_ids_resolved.append(identity)
            edge = ForeshadowingEdge(
                source_chapter=source, target_chapter=number, clue_id=identity
            )
            if edge not in trial.foreshadowing_edges:
                trial.foreshadowing_edges.append(edge)
            revised.add(number)
            existing[identity] = number
            applied.append(binding)
        if not applied:
            return ast, [], warnings

        for number in revised:
            targets[number].lifecycle = "PATCHED_IR"
            targets[number].ir_revision += 1
        trial.ast_revision += 1
        initial = self.replay_engine.replay_volume(base_state, ast, blueprint)
        replay = self.replay_engine.replay_volume(base_state, trial, blueprint)
        if _new_violations(initial, replay):
            return ast, [], [*warnings, "前向回收绑定引入了重放违规。"]
        if self.store is not None:
            with self.store.compilation_transaction(ast):
                if (
                    self.store.get_volume_ast(
                        ast.book_id, ast.volume_no, ast.ast_revision
                    )
                    is None
                ):
                    self.store.save_volume_compilation(ast, initial)
                self.store.save_volume_compilation(trial, replay)
        return trial, applied, warnings

    @staticmethod
    def _preflight(ast, directive, seen, quota) -> BackPatchStatus | None:
        if (
            not ast.chapter_start
            <= directive.target_chapter
            < directive.origin_chapter
            <= ast.chapter_end
        ):
            return "REJECTED_INVALID_TARGET"
        chapter = next(
            (
                item
                for item in ast.chapters
                if item.chapter_no == directive.target_chapter
            ),
            None,
        )
        if chapter is None or not any(
            scene.scene_no == directive.target_scene_no for scene in chapter.scenes
        ):
            return "REJECTED_INVALID_TARGET"
        if chapter.lifecycle not in EDITABLE_LIFECYCLES:
            return "REJECTED_IMMUTABLE"
        if directive.patch_id in seen:
            return "REJECTED_CONFLICT"
        if sum(1 for _ in _chapter_directives(chapter)) >= quota:
            return "REJECTED_QUOTA"
        origin = next(
            (
                item
                for item in ast.chapters
                if item.chapter_no == directive.origin_chapter
            ),
            None,
        )
        if origin is None or _imports_origin_scene(directive, chapter, origin):
            return "REJECTED_INVALID_TARGET"
        if directive.tier == "T0_INERT":
            return "REJECTED_CONFLICT" if directive.emitted_events else None
        return None if directive.emitted_events else "REJECTED_CONFLICT"

    @staticmethod
    def _sandbox(ast: VolumeAST, directive: BackPatchDirective) -> VolumeAST:
        trial = ast.model_copy(deep=True)
        if directive.tier == "T1_LATENT_ENTITY":
            occupied = {
                event.event_id
                for item in ast.chapters
                for event in item.ordered_events()
            }
            directive = directive.model_copy(
                update={
                    "proposed_events": [
                        event.model_copy(
                            update={
                                "event_id": claim_unique_id(event.event_id, occupied)
                            }
                        )
                        for event in directive.emitted_events
                    ]
                }
            )
        chapter = next(
            item
            for item in trial.chapters
            if item.chapter_no == directive.target_chapter
        )
        scene = next(
            item
            for item in chapter.scenes
            if item.scene_no == directive.target_scene_no
        )
        _merge_scene_events(chapter, scene, directive)
        scene.back_patch_directives.append(
            BackPatchDirective.model_validate(
                {
                    **directive.model_dump(exclude={"attempt", "attempt_id"}),
                    "status": "APPLIED",
                }
            )
        )
        chapter.lifecycle = "PATCHED_IR"
        chapter.ir_revision += 1
        setups = set(directive.setup_ids)
        for event in directive.emitted_events:
            key = _PLANT_OPS.get(event.op)
            if (
                key
                and isinstance(identity := event.payload.get(key), str)
                and identity.strip()
            ):
                setups.add(identity)
        chapter.setup_ids_planted = sorted(set(chapter.setup_ids_planted) | setups)
        trial.foreshadowing_edges.append(
            BackPatchForeshadowingEdge(
                patch_id=directive.patch_id,
                target_chapter=directive.target_chapter,
                origin_chapter=directive.origin_chapter,
                setup_ids=sorted(setups),
            )
        )
        return VolumeAST.model_validate(trial.model_dump())

    def _attempt(self, ast, base, before, patch, blueprint, reconciler, limit):
        try:
            trial = self._sandbox(ast, patch)
        except ValueError:
            return ast, before, _result(patch, "REJECTED_CONFLICT")
        replay = self.replay_engine.replay_volume(base, trial, blueprint)
        new = _new_violations(before, replay)
        affected = sorted(
            {item.chapter_no for item in new if item.chapter_no > patch.target_chapter}
        )
        if not new:
            return trial, replay, _result(patch, "APPLIED")
        if patch.tier != "T2_CAUSAL_REWIRE" or any(
            item.chapter_no <= patch.target_chapter for item in new
        ):
            return (
                ast,
                before,
                _result(patch, "REJECTED_CONFLICT", affected=affected, violations=new),
            )
        if len(affected) > limit:
            return (
                ast,
                before,
                _result(
                    patch,
                    "REJECTED_BLAST_RADIUS",
                    affected=affected,
                    violations=new,
                    suggestion=f"爆炸半径过大（波及 {len(affected)} 章），建议在第 {patch.origin_chapter - 1} 章补写前戏铺垫。",
                ),
            )
        if any(
            chapter.lifecycle not in EDITABLE_LIFECYCLES
            for chapter in trial.chapters
            if chapter.chapter_no in affected
        ):
            return (
                ast,
                before,
                _result(patch, "REJECTED_IMMUTABLE", affected=affected, violations=new),
            )
        if reconciler is None:
            return (
                ast,
                before,
                _result(
                    patch,
                    "DOWNGRADED",
                    affected=affected,
                    violations=new,
                    suggestion="局部重合成不可用，建议改为静默闲笔或潜伏实体。",
                ),
            )
        try:
            repairs = reconciler.reconcile_chapters(
                trial.model_copy(deep=True),
                list(affected),
                [item.model_copy(deep=True) for item in new],
                base.model_copy(deep=True),
                blueprint.model_copy(deep=True) if blueprint is not None else None,
            )
            if (
                not isinstance(repairs, dict)
                or not repairs
                or not set(repairs) <= set(affected)
            ):
                raise ValueError("reconciler returned chapters outside its sandbox")
            trial.chapters = [
                prepare_chapter_edit(chapter, repairs[chapter.chapter_no])
                if chapter.chapter_no in repairs
                else chapter
                for chapter in trial.chapters
            ]
            trial = VolumeAST.model_validate(trial.model_dump())
            retry = self.replay_engine.replay_volume(base, trial, blueprint)
        except Exception:
            return (
                ast,
                before,
                _result(
                    patch,
                    "REJECTED_RECONCILE_FAILED",
                    affected=affected,
                    violations=new,
                ),
            )
        remaining = _new_violations(before, retry)
        if remaining:
            return (
                ast,
                before,
                _result(
                    patch,
                    "REJECTED_RECONCILE_FAILED",
                    affected=affected,
                    violations=remaining,
                ),
            )
        return (
            trial,
            retry,
            _result(patch, "APPLIED", affected=affected, violations=new),
        )

    def _audit_ids(self, ast: VolumeAST) -> set[str]:
        if self.store is None:
            return set()
        return {
            audit.patch_id
            for audit in self.store.list_volume_back_patches(
                ast.book_id, ast.volume_no, ast.ast_revision
            )
        }

    def _persist(
        self,
        initial: VolumeAST,
        initial_replay: ReplayReport,
        final: VolumeAST,
        replay: ReplayReport,
        directives: list[BackPatchDirective],
        results: list[BackPatchAttemptResult],
        prior_ids: set[str],
    ) -> None:
        store = self.store
        assert store is not None
        with store.compilation_transaction(initial):
            requested = {directive.patch_id for directive in directives}
            if requested & (self._audit_ids(initial) - prior_ids):
                raise RevisionConflictError(
                    "another batch attempted a requested patch ID"
                )
            if (
                store.get_volume_ast(
                    initial.book_id, initial.volume_no, initial.ast_revision
                )
                is None
            ):
                store.save_volume_compilation(initial, initial_replay)
            if final.ast_revision != initial.ast_revision:
                store.save_volume_compilation(final, replay)
            for directive, attempt in zip(directives, results, strict=True):
                audit = directive.model_copy(
                    deep=True,
                    update={
                        "status": "APPLIED"
                        if attempt.status == "APPLIED"
                        else "REJECTED",
                        "attempt": attempt,
                        "attempt_id": uuid4().hex,
                    },
                )
                store.save_back_patch(
                    final.book_id, final.volume_no, final.ast_revision, audit
                )
