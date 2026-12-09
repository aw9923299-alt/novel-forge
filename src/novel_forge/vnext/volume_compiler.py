"""INVARIANT: Volume compilation admits objective events through deterministic replay."""

from collections.abc import Iterable
from copy import copy
from itertools import groupby
from pathlib import Path

from pydantic import ValidationInfo, model_validator

from novel_forge.v2.llm_port import LLMClient, llm_trace_context
from novel_forge.v2.models import BookBlueprint
from novel_forge.v2.storage import StoryStore

from .back_patcher import BackPatchEngine
from .checkpoints import RunCheckpoint, stage_route
from .volume_context import VolumeContext, build_volume_context
from .blueprint_bridge import (
    bootstrap_director_from_blueprint,
    blueprint_truth_windows,
)
from .daemon_runtime import (
    DaemonArbitrator,
    DaemonRuntime,
    append_host_cancellations,
    collision_violations,
    prepare_due_moves,
    record_settlements,
    derive_default_daemons,
    normalized_daemon_events,
    select_triggered_daemons,
)
from .director_gate import export_director_review
from .lab_bridge import LabAdvisoryContext, render_pass0_advisory, render_pass1_advisory
from .epistemic_guard import effect_digest
from .lowering import chapter_ir_to_v2_plan_and_skeleton
from .memory_wakeup import GraphWakeupEngine
from .models import (
    ChapterIR,
    Contract,
    DaemonProfile,
    DaemonTurnRecord,
    DirectorState,
    ReplayReport,
    VolumeAST,
    VolumeRoadmap,
    WorldEvent,
    WorldState,
    canonical_sha256,
    claim_unique_id,
)
from .prompting import (
    DEFAULT_PROMPTS,
    normalize_event_payload,
    parse_output,
    render_prompt,
    validation_detail,
)
from .reconciler import LLMChapterReconciler
from .rendering import VolumeRenderer
from .storage import InMemoryVNextStore, RevisionConflictError, VNextStore
from .volume_diagnostics import (
    ForeshadowingCompiler,
    Pass2CompilationResult,
    VolumeDiagnosticScanner,
)
from .world_engine import FogOfWarProjector, WorldReplayEngine, elaborate_chapter_ir


class VolumeCompileSummary(Contract):
    volume_ast: VolumeAST
    world_state: WorldState
    director_state: DirectorState
    roadmap: VolumeRoadmap
    replay_report: ReplayReport
    pass2: Pass2CompilationResult | None = None
    review_path: Path


class ChapterCompilationError(ValueError):
    pass


class _Selection(Contract):
    selected_index: int
    reason: str


def _offscreen_signature(event: WorldEvent) -> str:
    # INVARIANT: The host allocates ID and order. All other fields must match.
    return canonical_sha256(
        event.model_dump(mode="json", exclude={"event_id", "seq_in_chapter"})
    )


def _drop_offscreen_echoes(events: list, due_events: list[WorldEvent]) -> list:
    admitted = {event.event_id: _offscreen_signature(event) for event in due_events}
    signatures = tuple(admitted.values())
    retained = []
    for raw in events:
        if not isinstance(raw, dict) or raw.get("origin") != "OFF_SCREEN_DAEMON":
            retained.append(raw)
            continue
        event = WorldEvent.model_validate(normalize_event_payload(raw))
        signature = _offscreen_signature(event)
        if event.event_id in admitted:
            matches = signature == admitted[event.event_id]
        else:
            matches = signatures.count(signature) == 1
        if not matches and event.operation_id is None and event.effect_id is None:
            # A legacy model can repeat the proposed operation without its host-assigned IDs.
            omit = {
                "event_id",
                "seq_in_chapter",
                "operation_id",
                "effect_id",
                "observable_tell",
            }
            business = event.model_dump(mode="json", exclude=omit)
            pool = (
                [due for due in due_events if due.event_id == event.event_id]
                if event.event_id in admitted
                else due_events
            )
            matches = (
                sum(
                    due.model_dump(mode="json", exclude=omit) == business
                    for due in pool
                )
                == 1
            )
        if not matches and event.operation_id is not None:
            matches = any(
                event.operation_key() == due.operation_key()
                and effect_digest(event) == effect_digest(due)
                for due in due_events
            )
        if not matches:
            raise ValueError(
                f"off-screen event {event.event_id} does not match an admitted daemon event; "
                "omit off-screen events from generated chapter output"
            )
    return retained


class _GeneratedChapter(ChapterIR):
    @model_validator(mode="before")
    @classmethod
    def _normalize_event_output(cls, value, info: ValidationInfo):
        if not isinstance(value, dict):
            return value
        scenes = value.get("scenes")
        if not isinstance(scenes, list):
            return value
        scoped = {}
        normalized_scenes = []
        for scene in scenes:
            if (
                not isinstance(scene, dict)
                or type(scene.get("scene_no")) is not int
                or not isinstance(events := scene.get("events"), list)
            ):
                normalized_scenes.append(scene)
                continue
            normalized = [normalize_event_payload(item) for item in events]
            normalized_scenes.append({**scene, "events": normalized})
            for item in normalized:
                event = WorldEvent.model_validate(item)
                scope = scene["scene_no"]
                if event.scene_no not in (None, scope):
                    continue
                if event.seq_in_chapter in scoped:
                    raise ValueError(
                        f"event sequence {event.seq_in_chapter} repeats inside scene events"
                    )
                scoped[event.seq_in_chapter] = event.model_copy(
                    update={"scene_no": scope}
                )
        value = {**value, "scenes": normalized_scenes}
        due_events = (info.context or {}).get("due_events", [])
        for field in ("events", "offscreen_events"):
            if isinstance(events := value.get(field), list):
                value[field] = _drop_offscreen_echoes(events, due_events)
        flat = value.get("events")
        if not isinstance(flat, list):
            return value
        retained = []
        for raw in flat:
            item = normalize_event_payload(raw)
            event = WorldEvent.model_validate(item)
            mirror = scoped.get(event.seq_in_chapter)
            if mirror is None or mirror.event_id != event.event_id:
                retained.append(item)
            elif (
                event.scene_no not in (None, mirror.scene_no)
                or event.model_copy(update={"scene_no": mirror.scene_no}) != mirror
            ):
                raise ValueError(
                    f"event {event.event_id} conflicts between chapter and scene events"
                )
        return {**value, "events": retained}


class _TracedPort:
    def __init__(
        self,
        llm: LLMClient,
        store: StoryStore,
        book_id: str,
        chapter_no: int,
        context: dict,
    ):
        self.llm, self.store, self.book_id, self.chapter_no = (
            llm,
            store,
            book_id,
            chapter_no,
        )
        self.provider = getattr(llm, "provider", "llm_port")
        self.context = context

    def complete(self, system, user, *, temperature, json_mode=False, stage=""):
        metadata = {**self.context, "output_contract": stage}
        with llm_trace_context(
            self.store, self.book_id, self.chapter_no, metadata=metadata
        ) as trace:
            return trace.complete(
                self.llm,
                system,
                user,
                temperature=temperature,
                json_mode=json_mode,
                stage=stage,
            )


class _VolumeHistory:
    def __init__(self, store: VNextStore, base_chapter: int):
        self.store = store
        self.base_chapter = base_chapter
        self.events: list[WorldEvent] = []

    def query_events_by_entities(
        self,
        book_id,
        entity_ids,
        regions,
        before_chapter,
        limit,
        *,
        scope="committed_frontier",
    ):
        entities, regions = set(entity_ids), set(regions)
        previous = self.store.query_events_by_entities(
            book_id,
            entities,
            regions,
            min(before_chapter, self.base_chapter + 1),
            limit,
            scope=scope,
        )
        if scope != "working_prefix":
            return previous
        scoped = [
            event
            for event in self.events
            if event.chapter_no < before_chapter
            and (event.region in regions or entities.intersection(event.entity_refs))
        ]
        return sorted(
            [*previous, *scoped],
            key=lambda event: (event.chapter_no, event.seq_in_chapter, event.event_id),
            reverse=True,
        )[:limit]


def _no_forbidden_truths(text: str, blueprint: BookBlueprint, chapter_no: int) -> bool:
    return not any(
        truth.truth
        and truth.truth in text
        and truth.early_leak_forbidden
        and chapter_no < truth.reveal_window_start
        for truth in blueprint.ground_truths
    )


def _attach_offscreen(chapter: ChapterIR, due_events: list[WorldEvent]) -> ChapterIR:
    if chapter.offscreen_events:
        raise ValueError("only admitted daemon moves can supply offscreen_events")
    admitted_signatures = {_offscreen_signature(event) for event in due_events}
    due_effects = [(due.operation_key(), effect_digest(due)) for due in due_events]
    for event in chapter.ordered_events():
        if event.origin != "ON_SCREEN" or event.references_operation_id:
            continue
        for key, digest in due_effects:
            same_operation = event.operation_id is None or event.operation_id == key[0]
            if same_operation and effect_digest(event) == digest:
                raise ValueError(
                    "chapter generation cannot emit admitted off-screen effects; use references_operation_id"
                )
    if any(
        event.origin != "ON_SCREEN"
        or (
            admitted_signatures
            and _offscreen_signature(
                event.model_copy(update={"origin": "OFF_SCREEN_DAEMON"})
            )
            in admitted_signatures
        )
        for event in chapter.ordered_events()
    ):
        raise ValueError(
            "chapter generation cannot emit admitted off-screen or back patch events"
        )
    if len(chapter.scenes) not in (3, 4) or [
        scene.scene_no for scene in chapter.scenes
    ] != list(range(1, len(chapter.scenes) + 1)):
        raise ValueError("a renderable chapter needs 3–4 consecutive scenes")
    if due_events:
        ordinal = {
            event.seq_in_chapter: seq
            for seq, event in enumerate(chapter.ordered_events(), len(due_events))
        }
        chapter.offscreen_events = [
            event.model_copy(update={"seq_in_chapter": seq})
            for seq, event in enumerate(due_events)
        ]
        chapter.events = [
            event.model_copy(update={"seq_in_chapter": ordinal[event.seq_in_chapter]})
            for event in chapter.events
        ]
        for scene in chapter.scenes:
            scene.events = [
                event.model_copy(
                    update={"seq_in_chapter": ordinal[event.seq_in_chapter]}
                )
                for event in scene.events
            ]
    return ChapterIR.model_validate(chapter.model_dump())


def _claim_chapter_event_ids(chapter: ChapterIR, occupied: set[str]) -> ChapterIR:
    by_sequence = {}
    local_ids: dict[str, list[WorldEvent]] = {}
    for event in chapter.ordered_events():
        new_id = claim_unique_id(event.event_id, occupied)
        updated = {"event_id": new_id}
        evidence = event.payload.get("evidence_event_id")
        if isinstance(evidence, str) and evidence in local_ids:
            witnesses = local_ids[evidence]
            if len(witnesses) != 1:
                raise ValueError(f"ambiguous local evidence_event_id: {evidence}")
            updated["payload"] = {
                **event.payload,
                "evidence_event_id": witnesses[0].event_id,
            }
        if new_id != event.event_id:
            operation, effect = event.operation_key()
            updated.update(operation_id=operation, effect_id=effect)
        claimed = event.model_copy(update=updated)
        by_sequence[event.seq_in_chapter] = claimed
        local_ids.setdefault(event.event_id, []).append(claimed)
    for outcome in chapter.resolved_collisions:
        for index, original in enumerate(outcome.realization_event_ids):
            matches = [
                e.event_id
                for e in local_ids.get(original, ())
                if e.scene_no in outcome.scene_nos
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"ambiguous or missing collision realization_event_id: {original}"
                )
            outcome.realization_event_ids[index] = matches[0]
    chapter.offscreen_events = [
        by_sequence[event.seq_in_chapter] for event in chapter.offscreen_events
    ]
    chapter.events = [by_sequence[event.seq_in_chapter] for event in chapter.events]
    for scene in chapter.scenes:
        scene.events = [by_sequence[event.seq_in_chapter] for event in scene.events]
    return chapter


class VolumeCompiler:
    def __init__(
        self,
        vnext_store: VNextStore,
        v2_store: StoryStore,
        llm_port: LLMClient,
        blueprint: BookBlueprint,
        workspace_dir: Path,
        prompts_dir: Path | None = None,
        daemons: Iterable[DaemonProfile] | None = None,
        *,
        dormant_threshold: int = 5,
        lab_advisory: LabAdvisoryContext | None = None,
    ) -> None:
        self.vnext_store, self.v2_store, self.llm_port = vnext_store, v2_store, llm_port
        self._context: VolumeContext | None = None
        self.blueprint = blueprint.model_copy(deep=True)
        self.workspace_dir = Path(workspace_dir)
        if (
            not self.blueprint.book_id.strip()
            or self.blueprint.book_id in {".", ".."}
            or any(char in self.blueprint.book_id for char in "/\\:\x00")
            or self.blueprint.book_id.rstrip(" .") != self.blueprint.book_id
        ):
            raise ValueError("book ID must be a workspace directory name")
        self.prompts_dir = (
            Path(prompts_dir) if prompts_dir is not None else DEFAULT_PROMPTS
        )
        self.daemons = (
            list(daemons)
            if daemons is not None
            else derive_default_daemons(self.blueprint)
        )
        if len({daemon.daemon_id for daemon in self.daemons}) != len(self.daemons):
            raise ValueError("daemon profiles must have unique identities")
        self.dormant_threshold = dormant_threshold
        self.lab_advisory = (
            lab_advisory.model_copy(deep=True) if lab_advisory is not None else None
        )
        self.replayer = WorldReplayEngine()
        self.blueprint_sha256 = canonical_sha256(self.blueprint.model_dump(mode="json"))
        self._renderer = VolumeRenderer(
            vnext_store, v2_store, llm_port, self.blueprint, self.workspace_dir
        )

    def _for_volume(self, volume_no: int):
        context = build_volume_context(
            self.blueprint.book_id,
            volume_no,
            self.vnext_store,
            self.v2_store,
            self.blueprint,
        )
        bound = copy(self)
        bound._context = context
        bound.blueprint = context.effective_blueprint
        bound.blueprint_sha256 = context.effective_blueprint_digest
        bound._renderer = VolumeRenderer(
            self.vnext_store,
            self.v2_store,
            self.llm_port,
            bound.blueprint,
            self.workspace_dir,
        )
        return bound

    def _checkpoint(self, volume_no, phase, unit_id, base, inputs, stages):
        version = "v3.3.2" if phase == "pass1" else "v3.3.1"
        stage_contracts = {}
        for prompt_name, stage_name in stages:
            stage_contracts[stage_name] = {
                "route": stage_route(self.llm_port, stage_name),
                "files": [
                    (self.prompts_dir / f"{prompt_name}_{role}.md").read_text(
                        encoding="utf-8"
                    )
                    for role in ("system", "user")
                ],
            }
        if phase == "pass1":
            stage_contracts["events"] = (
                self.prompts_dir / "world_event_contract.md"
            ).read_text(encoding="utf-8")
        parent = (
            self._context.parent_volume_commit_digest
            if self._context
            else canonical_sha256(base.model_dump(mode="json"))
        )
        digest = canonical_sha256(
            {
                "inputs": inputs,
                "contracts": stage_contracts,
                "version": version,
                "base_commit_digest": parent,
                "effective_blueprint_digest": self.blueprint_sha256,
            }
        )
        return RunCheckpoint(
            run_key=f"{base.book_id}:{volume_no}:{phase}:{unit_id}",
            book_id=base.book_id,
            volume_no=volume_no,
            phase=phase,
            unit_id=unit_id,
            input_digest=digest,
            base_commit_digest=parent,
            effective_blueprint_digest=self.blueprint_sha256,
            stage_version=version,
        )

    def _cached(self, expected, resume):
        if not resume:
            return None
        found = self.vnext_store.get_checkpoint(
            expected.book_id, expected.volume_no, expected.phase, expected.unit_id
        )
        if (
            found is None
            or found.status != "COMPLETED"
            or any(
                getattr(expected, key) != getattr(found, key)
                for key in (
                    "input_digest",
                    "base_commit_digest",
                    "effective_blueprint_digest",
                    "stage_version",
                )
            )
        ):
            return None
        data = found.bounded_payload_json
        if canonical_sha256(data) != found.output_digest:
            raise ValueError("checkpoint payload digest mismatch")
        return data

    def _save_result(self, receipt, payload):
        self.vnext_store.save_checkpoint(
            receipt.model_copy(
                update={
                    "status": "COMPLETED",
                    "bounded_payload_json": payload,
                    "output_digest": canonical_sha256(payload),
                }
            )
        )

    def _port(self, chapter_no: int, volume_no: int, **evidence) -> _TracedPort:
        return _TracedPort(
            self.llm_port,
            self.v2_store,
            self.blueprint.book_id,
            chapter_no,
            {
                "volume_no": volume_no,
                "vnext_blueprint_sha256": self.blueprint_sha256,
                **evidence,
            },
        )

    def run_pass0_lookahead(
        self,
        volume_no: int,
        chapter_start: int,
        chapter_end: int,
        base_state: WorldState,
        branches: int = 3,
        *,
        lab_advisory: LabAdvisoryContext | None = None,
    ) -> VolumeRoadmap:
        self._check_base(base_state, chapter_start)
        if chapter_end < chapter_start:
            raise ValueError("invalid compilation chapter span")
        port = self._port(
            chapter_start,
            volume_no,
            base_world_sha256=canonical_sha256(base_state.model_dump(mode="json")),
        )
        blueprint = self.blueprint.model_dump(mode="json", exclude={"ground_truths"})
        envelope = {
            "volume_no": volume_no,
            "chapter_start": chapter_start,
            "chapter_end": chapter_end,
            "blueprint": blueprint,
            "truth_windows": blueprint_truth_windows(self.blueprint),
            "state": self._state_summary(base_state, chapter_start),
        }
        advisory = lab_advisory or self.lab_advisory
        guidance = render_pass0_advisory(advisory) if advisory is not None else ""
        directions = ("因果与代价", "期待兑现与反转", "关系与信息差")
        candidates = []
        for index in range(max(branches, 1)):
            system, user = render_prompt(
                self.prompts_dir,
                "pass0_branch",
                {
                    **envelope,
                    "branch": index,
                    "strategy": directions[index % len(directions)],
                },
                lab_advisory=guidance,
            )
            response = port.complete(
                system,
                user,
                temperature=0.6,
                json_mode=True,
                stage="vnext_pass0_branch",
            )
            try:
                candidate = parse_output(response.text, VolumeRoadmap)
            except (ValueError, RecursionError):
                continue
            if (
                candidate.volume_no,
                candidate.chapter_start,
                candidate.chapter_end,
            ) != (volume_no, chapter_start, chapter_end):
                continue
            if any(
                sum(1 for _ in stretch) >= 4
                for _, stretch in groupby(
                    beat.chapter_mode for beat in candidate.chapters
                )
            ):
                continue
            if any(
                not _no_forbidden_truths(
                    beat.model_dump_json(), self.blueprint, beat.chapter_no
                )
                for beat in candidate.chapters
            ):
                continue
            candidates.append(candidate)
        if not candidates:
            raise ValueError("Pass 0 produced no valid roadmap candidates")
        if branches <= 1:
            return candidates[0]
        system, user = render_prompt(
            self.prompts_dir,
            "pass0_select",
            {
                "candidates": [
                    candidate.model_dump(mode="json") for candidate in candidates
                ],
                "truth_windows": envelope["truth_windows"],
            },
            lab_advisory=guidance,
        )
        response = port.complete(
            system, user, temperature=0.25, json_mode=True, stage="vnext_pass0_select"
        )
        selection = parse_output(response.text, _Selection)
        if not 0 <= selection.selected_index < len(candidates):
            raise ValueError("Pass 0 selector chose an invalid candidate index")
        chosen = candidates[selection.selected_index]
        if not _no_forbidden_truths(selection.reason, self.blueprint, chapter_start):
            raise ValueError("Pass 0 selection reason violates a disclosure window")
        return chosen.model_copy(update={"selection_rationale": selection.reason})

    def _check_base(self, base: WorldState, chapter_start: int) -> None:
        if (
            base.book_id != self.blueprint.book_id
            or base.as_of_chapter + 1 != chapter_start
        ):
            raise ValueError(
                "base world must immediately precede the volume and match the blueprint"
            )

    def _state_summary(self, state: WorldState, chapter_no: int) -> dict:
        view = state.model_dump(
            mode="json",
            exclude={
                "facts",
                "epistemic_edges",
                "actor_region_visits",
                "executed_operations",
                "evidence_events",
            },
        )
        view["facts"] = {
            key: text
            for key, text in state.facts.items()
            if key in state.revealed_truths and state.revealed_truths[key] < chapter_no
        }
        view["epistemic_edges"] = [
            edge.model_dump(mode="json", exclude={"believed_content"})
            for edge in state.epistemic_edges.values()
        ]
        return view

    def _chapter_entry_summary(self, state: WorldState, chapter_no: int) -> dict:
        view = self._state_summary(state, chapter_no)
        for prop_id, prop in state.props.items():
            holder = state.actors.get(prop.holder_id)
            view["props"][prop_id].update(
                transfer_source=(
                    {"from_holder_id": prop.holder_id}
                    if prop.holder_id is not None
                    else {"from_location": prop.location}
                ),
                effective_location=holder.location
                if holder is not None
                else prop.location,
                effective_region=holder.region if holder is not None else prop.region,
            )
        return view

    def run_pass1_forward_ir(
        self,
        volume_no: int,
        roadmap: VolumeRoadmap,
        base_state: WorldState,
        director_state: DirectorState | None = None,
        max_chapter_retries: int = 2,
        *,
        lab_advisory: LabAdvisoryContext | None = None,
        resume: bool = False,
    ) -> tuple[VolumeAST, WorldState, DirectorState]:
        self._check_base(base_state, roadmap.chapter_start)
        if roadmap.volume_no != volume_no or max_chapter_retries < 0:
            raise ValueError("Pass 1 volume or retry policy is invalid")
        director = (
            director_state.model_copy(deep=True)
            if director_state is not None
            else bootstrap_director_from_blueprint(self.blueprint, volume_no)
        )
        if (director.book_id, director.volume_no) != (base_state.book_id, volume_no):
            raise ValueError("director state does not match the compilation")
        promoted = self.vnext_store.get_volume_ast(base_state.book_id, volume_no, 1)
        if promoted is not None and not resume:
            raise RevisionConflictError("this volume already has a compilation")
        pending_audit = InMemoryVNextStore()
        ast = VolumeAST(
            book_id=base_state.book_id,
            volume_no=volume_no,
            base_world_chapter=base_state.as_of_chapter,
            status="COMPILING",
            roadmap={
                "roadmap": roadmap.model_dump(mode="json"),
                "base_world": base_state.model_dump(mode="json"),
                "blueprint_sha256": self.blueprint_sha256,
                "effective_blueprint_digest": self.blueprint_sha256,
                "parent_volume_commit_digest": self._context.parent_volume_commit_digest
                if self._context
                else canonical_sha256(base_state.model_dump(mode="json")),
                "entity_index_watermark": self._context.entity_index_watermark
                if self._context
                else 0,
            },
        )
        advisory = lab_advisory or self.lab_advisory
        guidance = render_pass1_advisory(advisory) if advisory is not None else ""
        if advisory is not None:
            ast.roadmap["lab_advisory"] = advisory.audit_summary()
        pending_audit.save_volume_compilation(ast)
        history = _VolumeHistory(self.vnext_store, base_state.as_of_chapter)
        wakeup = GraphWakeupEngine(history, dormant_threshold=self.dormant_threshold)
        world = base_state
        turns: list[DaemonTurnRecord] = []
        for beat in roadmap.chapters:
            upcoming = [
                proposal
                for proposal in director.pending_daemon_moves
                if proposal.execute_at_chapter == beat.chapter_no
            ]
            port = self._port(
                beat.chapter_no,
                volume_no,
                input_world_sha256=canonical_sha256(world.model_dump(mode="json")),
            )
            upcoming, cancelled = prepare_due_moves(
                upcoming,
                world,
                self.blueprint,
                beat.chapter_no,
                roadmap.chapter_end,
                self.daemons,
            )
            chapter_inputs, due_events = self._chapter_inputs(
                ast, world, beat, upcoming, wakeup
            )
            receipt = self._checkpoint(
                volume_no,
                "pass1",
                str(beat.chapter_no),
                base_state,
                {
                    "context": chapter_inputs,
                    "entry": canonical_sha256(world.model_dump(mode="json")),
                    "director": director.model_dump(mode="json"),
                    "daemon_profiles": [
                        p.model_dump(mode="json") for p in self.daemons
                    ],
                    "horizon": roadmap.chapter_end,
                    "past_events": [
                        canonical_sha256(ch.model_dump(mode="json"))
                        for ch in ast.chapters
                    ],
                    "advisory": guidance,
                    "retries": max_chapter_retries,
                },
                [
                    ("pass1_chapter_ir", "vnext_pass1_chapter_ir"),
                    ("daemon_move", "vnext_daemon"),
                ],
            )
            cached = self._cached(receipt, resume)
            if cached is not None:
                chapter = ChapterIR.model_validate(cached["chapter"])
                if (
                    chapter.chapter_no != beat.chapter_no
                    or chapter.lifecycle != "DRAFT_IR"
                ):
                    raise ValueError("checkpoint chapter identity mismatch")
                if violations := collision_violations(chapter, upcoming, cancelled):
                    raise ValueError(
                        f"checkpoint collision settlement mismatch: {violations}"
                    )
                trial = VolumeAST.model_validate(
                    {**ast.model_dump(), "chapters": [*ast.chapters, chapter]}
                )
                proof = self.replayer.replay_volume(base_state, trial, self.blueprint)
                if (
                    not proof.is_clean
                    or proof.chapter_snapshots_meta[chapter.chapter_no].world_sha256
                    != cached["exit_world_sha256"]
                ):
                    raise ValueError("checkpoint prefix replay proof mismatch")
                next_world = proof.final_state
            else:
                if promoted is not None:
                    raise RevisionConflictError(
                        "promoted Pass 1 input differs from the verified checkpoint"
                    )
                self.vnext_store.save_checkpoint(receipt)
                chapter, next_world = self._compile_chapter(
                    ast,
                    base_state,
                    world,
                    beat,
                    chapter_inputs,
                    due_events,
                    port,
                    max_chapter_retries,
                    lab_advisory=guidance,
                    due_moves=upcoming,
                    host_cancelled=cancelled,
                )
            record_settlements(ast, chapter, upcoming, cancelled)
            ast.chapters.append(chapter)
            world = next_world
            history.events.extend(chapter.ordered_events())
            director.tactics_history[beat.chapter_no] = list(chapter.tactics_tags)
            director.pending_daemon_moves = [
                proposal
                for proposal in director.pending_daemon_moves
                if proposal.execute_at_chapter is not None
                and proposal.execute_at_chapter > beat.chapter_no
            ]
            turn_start = len(turns)
            if cached is not None:
                restored = [
                    DaemonTurnRecord.model_validate(row) for row in cached["turns"]
                ]
                expected_triggers = (
                    dict(
                        (p.daemon_id, why)
                        for p, why in select_triggered_daemons(
                            beat.chapter_no,
                            chapter,
                            world,
                            self.daemons,
                            director.last_triggered_chapter,
                        )
                    )
                    if beat.chapter_no < roadmap.chapter_end
                    else {}
                )
                if {record.proposal.daemon_id for record in restored} != set(
                    expected_triggers
                ):
                    raise ValueError(
                        "checkpoint daemon trigger set differs from the replayed world"
                    )
                for record in restored:
                    proposal = record.proposal
                    if (
                        proposal.trigger_reason != expected_triggers[proposal.daemon_id]
                        or proposal.triggered_at_chapter != beat.chapter_no
                        or proposal.decision != record.decision
                    ):
                        raise ValueError(
                            "checkpoint daemon turn does not bind to this chapter"
                        )
                    director.last_triggered_chapter[proposal.daemon_id] = (
                        beat.chapter_no
                    )
                    if record.decision.accepted:
                        director.pending_daemon_moves.append(proposal)
                if (
                    canonical_sha256(director.model_dump(mode="json"))
                    != cached["director_sha256"]
                ):
                    raise ValueError(
                        "checkpoint director state disagrees with its accepted turns"
                    )
                turns.extend(restored)
            elif self.daemons and beat.chapter_no < roadmap.chapter_end:
                # WHY: The daemon needs the real horizon while the replay prefix still ends here.
                horizon = ast.model_copy(
                    update={
                        "chapters": [
                            *ast.chapters,
                            ChapterIR(chapter_no=roadmap.chapter_end),
                        ]
                    }
                )
                runtime = DaemonRuntime(
                    port,
                    FogOfWarProjector(),
                    DaemonArbitrator(),
                    pending_audit,
                    self.prompts_dir,
                )
                turns.extend(
                    runtime.tick_after_chapter(
                        horizon,
                        beat.chapter_no,
                        world,
                        director,
                        self.daemons,
                        self.blueprint,
                    )
                )
            if cached is None:
                self._save_result(
                    receipt,
                    {
                        "chapter": chapter.model_dump(mode="json"),
                        "turns": [
                            turn.model_dump(mode="json") for turn in turns[turn_start:]
                        ],
                        "exit_world_sha256": canonical_sha256(
                            world.model_dump(mode="json")
                        ),
                        "director_sha256": canonical_sha256(
                            director.model_dump(mode="json")
                        ),
                    },
                )
        ast.roadmap["director_state"] = director.model_dump(mode="json")
        report = self.replayer.replay_volume(base_state, ast, self.blueprint)
        if not report.is_clean:
            raise ChapterCompilationError(
                "final Pass 1 replay differs from the validated prefix"
            )
        if promoted is not None:
            if promoted != ast:
                raise RevisionConflictError(
                    "promoted Pass 1 differs from its verified prefix"
                )
            return ast, report.final_state, director
        placeholder = ast.model_copy(update={"chapters": []})
        with self.vnext_store.compilation_transaction(placeholder):
            if self.vnext_store.get_volume_ast(ast.book_id, volume_no) is not None:
                raise RevisionConflictError("another compiler committed this volume")
            self.vnext_store.save_volume_compilation(ast, report)
            for turn in turns:
                self.vnext_store.save_daemon_turn(
                    ast.book_id, volume_no, ast.ast_revision, turn.proposal
                )
        return ast, report.final_state, director

    def _chapter_inputs(self, ast, world, beat, upcoming, wakeup):
        number = beat.chapter_no
        anchors = set(beat.target_entities)
        regions = set(beat.active_regions) | {
            world.actors[key].region or world.actors[key].location
            for key in anchors & world.actors.keys()
        }
        candidates = wakeup.wakeup(
            number,
            world,
            active_regions=regions,
            scope="working_prefix",
            active_actor_ids=anchors & world.actors.keys(),
            active_prop_ids=anchors & world.props.keys(),
            active_faction_ids=anchors & world.factions.keys(),
        )
        due_events = [
            event
            for proposal in upcoming
            if proposal.visibility == "COVERT_OFFSCREEN"
            for event in normalized_daemon_events(proposal)
        ]
        truth_windows = blueprint_truth_windows(self.blueprint)
        # INVARIANT: Admitted unscoped events run before the first scene. Project
        # their effects on a copy for planning; the authoritative replay still starts at world.
        entry_world = world.model_copy(deep=True) if due_events else world
        for event in due_events:
            if issues := self.replayer.apply_event(entry_world, event, truth_windows):
                raise ChapterCompilationError(
                    f"第 {number} 章的已排期离屏事件未通过重放："
                    f"{[issue.model_dump(mode='json') for issue in issues]}"
                )
        context = {
            "beat": beat.model_dump(mode="json"),
            "effective_blueprint_digest": self.blueprint_sha256,
            "volume_arcs": [
                arc.model_dump(mode="json")
                for arc in self.blueprint.arcs
                if arc.volume_no == ast.volume_no
            ],
            "existing_clue_ids": sorted(
                set(entry_world.latent_clues).union(
                    clue_id
                    for prior in ast.chapters
                    for clue_id in prior.setup_ids_planted
                )
            ),
            "world": self._chapter_entry_summary(entry_world, number),
            "last_actor_region_visits": {
                actor: visit.model_dump(mode="json")
                for actor, visit in sorted(entry_world.actor_region_visits.items())
            },
            "wakeup_candidates": [
                candidate.model_dump(mode="json") for candidate in candidates
            ],
            "offscreen_operation_ids": list(
                dict.fromkeys(
                    event.operation_id or event.event_id for event in due_events
                )
            ),
            "offscreen_events_already_scheduled": [
                event.model_dump(mode="json") for event in due_events
            ],
            "mandatory_observable_tells": list(
                dict.fromkeys(event.observable_tell for event in due_events)
            ),
            "mandatory_collisions": [
                proposal.model_dump(mode="json", exclude={"call_evidence", "decision"})
                for proposal in upcoming
                if proposal.visibility != "COVERT_OFFSCREEN"
            ],
            "truth_windows": truth_windows,
            "allowed_fact_ids": sorted(world.facts),
            "existing_prop_ids": sorted(world.props),
            "feedback": [],
        }
        return context, due_events

    def _compile_chapter(
        self,
        ast,
        base_state,
        world,
        beat,
        context,
        due_events,
        port,
        max_retries,
        *,
        lab_advisory="",
        due_moves=(),
        host_cancelled=(),
    ):
        number = beat.chapter_no
        existing_event_ids = {
            event.event_id for prior in ast.chapters for event in prior.ordered_events()
        }
        for _ in range(max_retries + 1):
            system, user = render_prompt(
                self.prompts_dir,
                "pass1_chapter_ir",
                context,
                events=True,
                lab_advisory=lab_advisory,
            )
            response = port.complete(
                system,
                user,
                temperature=0.4,
                json_mode=True,
                stage="vnext_pass1_chapter_ir",
            )
            try:
                chapter = parse_output(
                    response.text, _GeneratedChapter, context={"due_events": due_events}
                )
                if (
                    chapter.chapter_no != number
                    or chapter.lifecycle != "DRAFT_IR"
                    or chapter.ir_revision != 1
                    or any(scene.back_patch_directives for scene in chapter.scenes)
                ):
                    raise ValueError("章节标识、生命周期或补丁权限不符合本轮生成")
                if chapter.chapter_mode and chapter.chapter_mode != beat.chapter_mode:
                    raise ValueError("chapter_mode 必须与本章路线一致")
                chapter.chapter_mode = beat.chapter_mode
                if not _no_forbidden_truths(
                    chapter.model_dump_json(), self.blueprint, number
                ):
                    raise ValueError("骨架包含禁泄窗内的真相")
                chapter = _attach_offscreen(chapter, due_events)
                for scene in chapter.scenes:
                    missing = [
                        field
                        for field, present in (
                            ("physical_blocking", scene.physical_blocking.strip()),
                            ("exit_physical_state", scene.exit_physical_state.strip()),
                            (
                                "key_dialogue_beats",
                                2 <= len(scene.key_dialogue_beats) <= 4
                                and all(
                                    beat.strip() for beat in scene.key_dialogue_beats
                                ),
                            ),
                        )
                        if not present
                    ]
                    if missing:
                        raise ValueError(
                            f"scenes[{scene.scene_no - 1}] 必须填写 "
                            + "、".join(missing)
                        )
                chapter = elaborate_chapter_ir(chapter, world, self.blueprint)
                append_host_cancellations(chapter, host_cancelled)
                if violations := collision_violations(
                    chapter, due_moves, host_cancelled, bind=True
                ):
                    context["feedback"] = [
                        v.model_dump(mode="json") for v in violations
                    ]
                    continue
                chapter = _claim_chapter_event_ids(chapter, existing_event_ids.copy())
                chapter_ir_to_v2_plan_and_skeleton(chapter)
                trial = VolumeAST.model_validate(
                    {
                        **ast.model_dump(exclude={"chapters"}),
                        "chapters": [
                            item.model_dump() for item in [*ast.chapters, chapter]
                        ],
                    }
                )
            except (ValueError, RecursionError) as error:
                context["feedback"] = [
                    {"code": "INVALID_CHAPTER_IR", "detail": validation_detail(error)}
                ]
                continue
            replay = self.replayer.replay_volume(base_state, trial, self.blueprint)
            if replay.is_clean:
                return chapter, replay.final_state
            context["feedback"] = [
                item.model_dump(mode="json") for item in replay.violations
            ]
        raise ChapterCompilationError(
            f"第 {number} 章未通过重放：{context['feedback']}"
        )

    def base_state_for(self, ast: VolumeAST) -> WorldState:
        bound = self if self._context is not None else self._for_volume(ast.volume_no)
        context = bound._context
        if ast.book_id != context.book_id or ast.volume_no != context.volume_no:
            raise ValueError("compiled volume belongs to a different book or volume")
        if (
            ast.roadmap.get("blueprint_sha256", bound.blueprint_sha256)
            != bound.blueprint_sha256
        ):
            raise ValueError("compiled volume uses a different frozen blueprint")
        if (
            ast.roadmap.get(
                "parent_volume_commit_digest", context.parent_volume_commit_digest
            )
            != context.parent_volume_commit_digest
        ):
            raise ValueError("volume parent commit changed")
        if (
            base := ast.roadmap.get("base_world")
        ) is not None and WorldState.model_validate(base) != context.base_world:
            raise ValueError("compiled base world differs from its verified parent")
        self._check_base(context.base_world, ast.chapter_start)
        return context.base_world

    def compile_volume(
        self,
        volume_no: int,
        chapter_start: int | None = None,
        chapter_end: int | None = None,
        branches: int = 3,
        run_pass2: bool = True,
        review_dir: Path | None = None,
        *,
        lab_advisory: LabAdvisoryContext | None = None,
        resume: bool = False,
    ) -> VolumeCompileSummary:
        if self._context is None:
            return self._for_volume(volume_no).compile_volume(
                volume_no,
                chapter_start,
                chapter_end,
                branches,
                run_pass2,
                review_dir,
                lab_advisory=lab_advisory,
                resume=resume,
            )
        volume = next(
            (item for item in self.blueprint.volumes if item.volume_no == volume_no),
            None,
        )
        if volume is None:
            raise ValueError(f"frozen blueprint has no volume {volume_no}")
        start = volume.chapter_start if chapter_start is None else chapter_start
        end = volume.chapter_end if chapter_end is None else chapter_end
        if not volume.chapter_start <= start <= end <= volume.chapter_end:
            raise ValueError("chapter range lies outside the frozen volume")
        base = self._context.base_world
        self._check_base(base, start)
        advisory = lab_advisory or self.lab_advisory
        if advisory is not None:
            advisory = LabAdvisoryContext.model_validate(advisory.model_dump())
        head = self.vnext_store.get_volume_ast(base.book_id, volume_no)
        if head and not resume:
            raise RevisionConflictError("this volume already has a compilation")
        receipt = self._checkpoint(
            volume_no,
            "pass0",
            "roadmap",
            base,
            {
                "range": [start, end],
                "branches": branches,
                "entry": base.model_dump(mode="json"),
                "lab": render_pass0_advisory(advisory) if advisory else "",
            },
            [
                ("pass0_branch", "vnext_pass0_branch"),
                ("pass0_select", "vnext_pass0_select"),
            ],
        )
        cached = self._cached(receipt, resume)
        if cached is not None:
            roadmap = VolumeRoadmap.model_validate(cached["roadmap"])
        else:
            if head:
                raise RevisionConflictError(
                    "promoted Pass 0 input differs from its checkpoint"
                )
            self.vnext_store.save_checkpoint(receipt)
            roadmap = self.run_pass0_lookahead(
                volume_no, start, end, base, branches, lab_advisory=advisory
            )
            self._save_result(receipt, {"roadmap": roadmap.model_dump(mode="json")})
        ast, _, director = self.run_pass1_forward_ir(
            volume_no,
            roadmap,
            base,
            self._context.director_state,
            lab_advisory=advisory,
            resume=resume,
        )
        if head is not None and head.ast_revision > ast.ast_revision:
            report = self.vnext_store.get_volume_replay_report(
                head.book_id, volume_no, head.ast_revision
            )
            fresh = self.replayer.replay_volume(base, head, self.blueprint)
            if (
                not report
                or not fresh.is_clean
                or report.model_dump(exclude={"elapsed_ms"})
                != fresh.model_dump(exclude={"elapsed_ms"})
            ):
                raise RevisionConflictError(
                    "resumed head lacks a matching replay report"
                )
            ast = head
            if head.status in {"AWAITING_DIRECTOR", "PARTIALLY_LOCKED", "LOCKED"}:
                review = export_director_review(
                    head,
                    review_dir or self.workspace_dir / head.book_id / "director_review",
                    report,
                    VolumeDiagnosticScanner.scan(head, base),
                    store=self.vnext_store,
                )
                return VolumeCompileSummary(
                    volume_ast=head,
                    world_state=report.final_state,
                    director_state=DirectorState.model_validate(
                        head.roadmap["director_state"]
                    ),
                    roadmap=roadmap,
                    replay_report=report,
                    review_path=review,
                )
        pass2 = None
        if run_pass2:
            port = self._port(
                start, volume_no, input_ast_sha256=ast.replay_input_sha256()
            )
            engine = BackPatchEngine(self.replayer, self.vnext_store)
            pass2 = ForeshadowingCompiler(port, engine, self.prompts_dir).compile_pass2(
                ast,
                base,
                self.blueprint,
                reconciler=LLMChapterReconciler(port, self.prompts_dir),
            )
            ast = pass2.volume_ast
        ready = ast.model_copy(deep=True)
        director.tactics_history.update(
            {
                chapter.chapter_no: list(chapter.tactics_tags)
                for chapter in ready.chapters
            }
        )
        ready.roadmap["director_state"] = director.model_dump(mode="json")
        ready.status = "AWAITING_DIRECTOR"
        ready.ast_revision += 1
        report = self.replayer.replay_volume(base, ready, self.blueprint)
        if not report.is_clean:
            raise ChapterCompilationError("Pass 3 cannot export a broken compilation")
        review = export_director_review(
            ready,
            review_dir or self.workspace_dir / ready.book_id / "director_review",
            report,
            VolumeDiagnosticScanner.scan(ready, base),
            store=self.vnext_store,
        )
        with self.vnext_store.compilation_transaction(ast):
            self.vnext_store.save_volume_compilation(ready, report)
        return VolumeCompileSummary(
            volume_ast=ready,
            world_state=report.final_state,
            director_state=director,
            roadmap=roadmap,
            replay_report=report,
            pass2=pass2,
            review_path=review,
        )

    def run_pass4_render(
        self,
        volume_no: int,
        ast_revision: int | None = None,
        chapter_nos: list[int] | None = None,
        style_anchor_path: Path | None = None,
        archive_training_pairs: bool = True,
        *,
        resume: bool = True,
        rebuild_exports: bool = False,
    ):
        if rebuild_exports:
            ast = self.vnext_store.get_volume_ast(
                self.blueprint.book_id, volume_no, ast_revision
            )
            if ast is None:
                raise ValueError(f"volume {volume_no} was not compiled")
            return self._renderer.rebuild_exports(
                ast, chapter_nos, archive_training_pairs
            )
        if self._context is None:
            return self._for_volume(volume_no).run_pass4_render(
                volume_no,
                ast_revision,
                chapter_nos,
                style_anchor_path,
                archive_training_pairs,
                resume=resume,
                rebuild_exports=rebuild_exports,
            )
        ast = self.vnext_store.get_volume_ast(
            self.blueprint.book_id, volume_no, ast_revision
        )
        if ast is None:
            raise ValueError(f"volume {volume_no} was not compiled")
        director = (
            DirectorState.model_validate(ast.roadmap["director_state"])
            if "director_state" in ast.roadmap
            else bootstrap_director_from_blueprint(self.blueprint, volume_no)
        )
        director.tactics_history.update(
            {chapter.chapter_no: list(chapter.tactics_tags) for chapter in ast.chapters}
        )
        return self._renderer.render(
            ast,
            self.base_state_for(ast),
            director,
            chapter_nos,
            style_anchor_path,
            archive_training_pairs,
            resume=resume,
            rebuild_exports=rebuild_exports,
        )

    def export_volume_manuscript(self, volume_no: int, output_dir: Path) -> Path:
        from .training_archive import export_training_pairs_jsonl

        manuscript = self._renderer.export(volume_no, output_dir)
        directory = self.workspace_dir / self.blueprint.book_id
        shards = directory / "training_shards"
        if shards.is_dir():
            export_training_pairs_jsonl(shards, directory / "training_pairs.jsonl")
        return manuscript
