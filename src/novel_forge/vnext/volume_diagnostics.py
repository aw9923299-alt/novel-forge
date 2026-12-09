"""CONSTRAINT: Pass 2 proposes patches and delegates every mutation to the sandbox."""

from collections import defaultdict
from hashlib import sha256
from itertools import groupby
from json import dumps, loads
from pathlib import Path
from string import Template
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from novel_forge.v2.models import CLOSURE_MODES
from pydantic import Field, ValidationError

from .back_patcher import (
    EDITABLE_LIFECYCLES,
    BackPatchEngine,
    ChapterReconciler,
    chapter_clue_placements,
)
from .blueprint_bridge import blueprint_truth_windows
from .prompting import DEFAULT_PROMPTS, event_contract
from .models import (
    BackPatchBatchReport,
    BackPatchDirective,
    BackPatchForeshadowingEdge,
    Contract,
    PayoffBinding,
    VolumeAST,
    WorldEvent,
    WorldState,
    parse_precondition,
)

if TYPE_CHECKING:
    from novel_forge.v2.llm_port import LLMClient
    from novel_forge.v2.models import BookBlueprint

DiagnosticCode = Literal[
    "ORPHAN_SETUP",
    "UNSEEDED_PAYOFF",
    "CLIMAX_DEUS_EX_MACHINA",
    "PACING_FLATLINE",
    "UNSETTLED_CLIMAX",
]
_SETTLEMENT_OPS = {
    "RESOLVE_TRUTH",
    "MUTATE_RESOURCE",
    "ACTOR_STATUS",
    "CHANGE_RELATION",
    "TRANSFER_PROP",
}


class VolumeDiagnosticItem(Contract):
    code: DiagnosticCode
    severity: Literal["HIGH", "WARNING"]
    chapter_no: int
    scene_no: int | None = None
    entity_id: str | None = None
    detail: str
    suggestion: str


class VolumeDiagnosticReport(Contract):
    book_id: str
    volume_no: int
    ast_revision: int
    items: list[VolumeDiagnosticItem]
    is_clean: bool


class Pass2CallReceipt(Contract):
    call_id: str
    round_no: int
    provider: str
    stage: Literal["vnext_back_patch"] = "vnext_back_patch"
    output_contract: Literal["BackPatchDirective.v1"] = "BackPatchDirective.v1"
    ast_sha256: str
    system_sha256: str
    user_sha256: str
    output_sha256: str | None = None
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    validation: Literal["VALID", "INVALID", "PROVIDER_FAILED"]


class Pass2CompilationResult(Contract):
    volume_ast: VolumeAST
    diagnostics: VolumeDiagnosticReport
    batch_reports: list[BackPatchBatchReport] = Field(default_factory=list)
    call_receipts: list[Pass2CallReceipt] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    payoff_bindings_applied: list[PayoffBinding] = Field(default_factory=list)
    rounds_completed: int = 0


def _prop_refs(event: WorldEvent) -> set[str]:
    refs = set()
    if event.op in {"TRANSFER_PROP", "PLANT_LATENT_PROP"}:
        ref = event.payload.get("prop_id")
        if isinstance(ref, str) and ref:
            refs.add(ref)
    for condition in event.preconditions:
        parsed = parse_precondition(condition)
        if parsed is not None and parsed[0] == "prop":
            refs.add(parsed[1][0])
    return refs


class VolumeDiagnosticScanner:
    @staticmethod
    def scan(volume_ast: VolumeAST, base_state: WorldState) -> VolumeDiagnosticReport:
        if (volume_ast.book_id, volume_ast.base_world_chapter) != (
            base_state.book_id,
            base_state.as_of_chapter,
        ):
            raise ValueError("static diagnostics require the volume's base world")
        items = []
        all_setups = defaultdict(list)
        all_payoffs = defaultdict(set)
        edges = defaultdict(set)
        chapter_nos = {chapter.chapter_no for chapter in volume_ast.chapters}
        for edge in volume_ast.foreshadowing_edges:
            if isinstance(edge, BackPatchForeshadowingEdge):
                if edge.origin_chapter in chapter_nos:
                    for identity in edge.setup_ids:
                        edges[edge.target_chapter, identity].add(edge.origin_chapter)
            elif edge.target_chapter in chapter_nos:
                edges[edge.source_chapter, edge.clue_id].add(edge.target_chapter)
        known_clues = set(base_state.latent_clues)
        known_props = set(base_state.props)
        for chapter in volume_ast.chapters:
            number = chapter.chapter_no
            setups = chapter_clue_placements(chapter)
            chapter_props = set()
            noted_props = set()
            events = chapter.ordered_events()
            if (
                chapter.chapter_mode in CLOSURE_MODES
                and not chapter.payoff_ids_resolved
                and not any(event.op in _SETTLEMENT_OPS for event in events)
            ):
                items.append(
                    VolumeDiagnosticItem(
                        code="UNSETTLED_CLIMAX",
                        severity="HIGH",
                        chapter_no=number,
                        detail="终局缺少已回收的伏笔与实质结算事件。",
                        suggestion="让本卷核心裁决当场生效，记录回收 ID 与有实质后果的事件。",
                    )
                )
            for event in events:
                refs = _prop_refs(event)
                if chapter.chapter_mode in CLOSURE_MODES:
                    planted = event.payload.get("prop_id")
                    used = (
                        refs - {planted}
                        if event.op == "PLANT_LATENT_PROP" and isinstance(planted, str)
                        else refs
                    )
                    for prop in sorted(used - known_props - noted_props):
                        noted_props.add(prop)
                        items.append(
                            VolumeDiagnosticItem(
                                code="CLIMAX_DEUS_EX_MACHINA",
                                severity="HIGH",
                                chapter_no=number,
                                scene_no=event.scene_no,
                                entity_id=prop,
                                detail=f"高潮道具 {prop} 缺少前序登场。",
                                suggestion="在更早的可变章铺设道具，或改用已登场道具。",
                            )
                        )
                chapter_props.update(refs)
            for identity in sorted(set(chapter.payoff_ids_resolved)):
                all_payoffs[identity].add(number)
                if identity not in known_clues:
                    items.append(
                        VolumeDiagnosticItem(
                            code="UNSEEDED_PAYOFF",
                            severity="HIGH",
                            chapter_no=number,
                            entity_id=identity,
                            detail=f"第 {number} 章回收 {identity} 缺少前序埋设。",
                            suggestion="用相同 ID 在前一可变章补写可感知的铺垫。",
                        )
                    )
            for identity, scene_no in setups.items():
                all_setups[identity].append((number, scene_no))
            known_props.update(chapter_props)
            known_clues.update(setups)
        for identity, placements in all_setups.items():
            if identity.startswith("longline:"):
                continue
            for number, scene_no in placements:
                if number == volume_ast.chapter_end or any(
                    payoff > number
                    for payoff in all_payoffs[identity] | edges[number, identity]
                ):
                    continue
                items.append(
                    VolumeDiagnosticItem(
                        code="ORPHAN_SETUP",
                        severity="HIGH",
                        chapter_no=number,
                        scene_no=scene_no,
                        entity_id=identity,
                        detail=f"线索 {identity} 在本卷卷末前没有后续回收。",
                        suggestion="用 payoff_bindings 连接到后续可变章。有意跨卷的长线使用 longline: ID。",
                    )
                )
        items.extend(VolumeDiagnosticScanner._pacing(volume_ast))
        items.sort(
            key=lambda item: (
                item.chapter_no,
                item.scene_no or 0,
                item.code,
                item.entity_id or "",
            )
        )
        return VolumeDiagnosticReport(
            book_id=volume_ast.book_id,
            volume_no=volume_ast.volume_no,
            ast_revision=volume_ast.ast_revision,
            items=items,
            is_clean=not items,
        )

    @staticmethod
    def _pacing(ast: VolumeAST) -> list[VolumeDiagnosticItem]:
        items = []
        for (mode, _), run in groupby(
            enumerate(ast.chapters),
            lambda entry: (entry[1].chapter_mode, entry[1].chapter_no - entry[0]),
        ):
            stretch = [chapter.chapter_no for _, chapter in run]
            if mode and len(stretch) >= 4:
                items.append(
                    VolumeDiagnosticItem(
                        code="PACING_FLATLINE",
                        severity="WARNING",
                        chapter_no=stretch[-1],
                        detail=f"第 {stretch[0]}–{stretch[-1]} 章连续使用 {mode}。",
                        suggestion="调整至少一章的叙事功能或冲突强度。",
                    )
                )
        for left, middle, right in zip(
            ast.chapters, ast.chapters[1:], ast.chapters[2:]
        ):
            if (middle.chapter_no, right.chapter_no) != (
                left.chapter_no + 1,
                left.chapter_no + 2,
            ):
                continue
            a, b, c = (set(chapter.tactics_tags) for chapter in (left, middle, right))
            union = a | b | c
            if union and (overlap := len(a & b & c) / len(union)) >= 0.7:
                items.append(
                    VolumeDiagnosticItem(
                        code="PACING_FLATLINE",
                        severity="WARNING",
                        chapter_no=right.chapter_no,
                        detail=f"第 {left.chapter_no}–{right.chapter_no} 章策略标签重合率 {overlap:.0%}。",
                        suggestion="换用不同的决策、揭示或行动策略。",
                    )
                )
        return items


class _DirectiveEnvelope(Contract):
    directives: list[BackPatchDirective]
    payoff_bindings: list[PayoffBinding] = Field(default_factory=list)


class _PatchDirectionError(ValueError):
    pass


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON contains a duplicate key")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError("JSON contains a non-finite number")


def _hoist_setup_ids(directive):
    if not isinstance(directive, dict):
        return directive
    slots = directive.keys() & {"emitted_events", "proposed_events"}
    if len(slots) != 1:
        return directive
    slot = slots.pop()
    events = directive[slot]
    if not isinstance(events, list):
        return directive
    misplaced = [
        item for item in events if isinstance(item, dict) and "setup_ids" in item
    ]
    if not misplaced:
        return directive
    groups = [
        directive.get("setup_ids", []),
        *(item["setup_ids"] for item in misplaced),
    ]
    if any(
        not isinstance(group, list)
        or any(
            not isinstance(identity, str) or not identity.strip() for identity in group
        )
        for group in groups
    ):
        return directive
    return {
        **directive,
        "setup_ids": list(
            dict.fromkeys(identity.strip() for group in groups for identity in group)
        ),
        slot: [
            {key: value for key, value in item.items() if key != "setup_ids"}
            if isinstance(item, dict)
            else item
            for item in events
        ],
    }


def _parse_patch_envelope(text: str) -> _DirectiveEnvelope:
    raw = loads(text, object_pairs_hook=_unique_keys, parse_constant=_invalid_constant)
    if isinstance(raw, dict) and isinstance(raw.get("directives"), list):
        raw["directives"] = [_hoist_setup_ids(item) for item in raw["directives"]]
    envelope = _DirectiveEnvelope.model_validate(raw)
    if any(
        patch.status != "PENDING"
        or patch.attempt is not None
        or patch.attempt_id is not None
        for patch in envelope.directives
    ):
        raise ValueError("directives must be pending proposals without audit fields")
    invalid = [
        f"directives[{index}] ({patch.origin_chapter}->{patch.target_chapter})"
        for index, patch in enumerate(envelope.directives)
        if patch.target_chapter >= patch.origin_chapter
    ]
    if invalid:
        raise _PatchDirectionError(
            "target_chapter 必须严格小于 origin_chapter：" + "、".join(invalid)
        )
    return envelope


def _parse_directives(text: str) -> list[BackPatchDirective]:
    return _parse_patch_envelope(text).directives


def _sha(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


class ForeshadowingCompiler:
    def __init__(
        self,
        llm_port: "LLMClient",
        back_patch_engine: BackPatchEngine,
        prompts_dir: Path = DEFAULT_PROMPTS,
    ) -> None:
        self.llm_port = llm_port
        self.engine = back_patch_engine
        self.prompts_dir = Path(prompts_dir)
        self.scanner = VolumeDiagnosticScanner()

    def compile_pass2(
        self,
        volume_ast: VolumeAST,
        base_state: WorldState,
        blueprint: "BookBlueprint | None" = None,
        max_rounds: int = 2,
        reconciler: ChapterReconciler | None = None,
    ) -> Pass2CompilationResult:
        if max_rounds < 0:
            raise ValueError("max_rounds must be nonnegative")
        ast = volume_ast
        diagnostics = self.scanner.scan(ast, base_state)
        reports, receipts, warnings, bindings_applied = [], [], [], []
        rounds_completed = 0
        retry_available = True
        system, template = None, None
        for round_no in range(1, min(max_rounds, 2) + 1):
            if not any(item.severity == "HIGH" for item in diagnostics.items):
                break
            if system is None:
                system = (self.prompts_dir / "back_patch_system.md").read_text(
                    encoding="utf-8"
                )
                template = Template(
                    (self.prompts_dir / "back_patch_user.md").read_text(
                        encoding="utf-8"
                    )
                )
            user = self._render(template, ast, diagnostics, blueprint)
            user += "\n\n" + event_contract(self.prompts_dir)
            envelope, receipt, error = self._request(ast, round_no, system, user)
            receipts.append(receipt)
            if receipt.validation == "INVALID" and retry_available:
                retry_available = False
                repair = (
                    user
                    + f"\n上一响应未通过 JSON 校验（{error}）。仅重新输出合规 JSON。"
                )
                envelope, receipt, error = self._request(ast, round_no, system, repair)
                receipts.append(receipt)
            if envelope is None:
                warnings.append(f"第 {round_no} 轮跳过补丁：{error}")
                break
            if not (envelope.directives or envelope.payoff_bindings):
                break
            rounds_completed += 1
            applied_count = 0
            if envelope.directives:
                ast, batch = self.engine.apply_directives(
                    ast, base_state, envelope.directives, blueprint, reconciler
                )
                reports.append(batch)
                applied_count = batch.applied_count
            if envelope.payoff_bindings:
                ast, applied, rejected = self.engine.apply_payoff_bindings(
                    ast, base_state, envelope.payoff_bindings, blueprint
                )
                bindings_applied.extend(applied)
                warnings.extend(rejected)
                applied_count += len(applied)
            if not applied_count:
                break
            diagnostics = self.scanner.scan(ast, base_state)
        return Pass2CompilationResult(
            volume_ast=ast,
            diagnostics=diagnostics,
            batch_reports=reports,
            call_receipts=receipts,
            warnings=warnings,
            payoff_bindings_applied=bindings_applied,
            rounds_completed=rounds_completed,
        )

    def _request(self, ast: VolumeAST, round_no: int, system: str, user: str):
        common = dict(
            call_id=uuid4().hex,
            round_no=round_no,
            provider=getattr(self.llm_port, "provider", "unknown"),
            ast_sha256=ast.replay_input_sha256(),
            system_sha256=_sha(system),
            user_sha256=_sha(user),
        )
        try:
            response = self.llm_port.complete(
                system, user, stage="vnext_back_patch", json_mode=True, temperature=0.3
            )
        except RuntimeError as error:
            return (
                None,
                Pass2CallReceipt(**common, validation="PROVIDER_FAILED"),
                type(error).__name__,
            )
        receipt = Pass2CallReceipt(
            **common,
            validation="INVALID",
            output_sha256=_sha(response.text),
            model=response.model,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
        )
        try:
            envelope = _parse_patch_envelope(response.text)
        except ValidationError as error:
            entries = error.errors(
                include_url=False, include_context=False, include_input=False
            )[:3]
            detail = "; ".join(
                f"{'.'.join(map(str, item['loc']))} {item['type']}" for item in entries
            )
            return None, receipt, detail[:240]
        except _PatchDirectionError as error:
            return None, receipt, str(error)[:240]
        except (ValueError, RecursionError):
            return None, receipt, "JSON 结构无效"
        receipt.validation = "VALID"
        return envelope, receipt, ""

    @staticmethod
    def _render(template, ast, diagnostics, blueprint) -> str:
        chapters, quotas, immutable = [], {}, []
        for chapter in ast.chapters:
            editable = chapter.lifecycle in EDITABLE_LIFECYCLES
            if not editable:
                immutable.append(chapter.chapter_no)
            quotas[chapter.chapter_no] = (
                max(
                    0,
                    2
                    - sum(len(scene.back_patch_directives) for scene in chapter.scenes),
                )
                if editable
                else 0
            )
            chapters.append(
                {
                    "chapter": chapter.chapter_no,
                    "title": chapter.title[:100],
                    "goal": chapter.goal[:160],
                    "mode": chapter.chapter_mode,
                    "setups": list(chapter_clue_placements(chapter)),
                    "payoffs": chapter.payoff_ids_resolved,
                    "scenes": [
                        {
                            "scene": scene.scene_no,
                            "location": scene.location[:80],
                            "turn": scene.turn[:120],
                        }
                        for scene in chapter.scenes
                    ],
                }
            )
        values = {
            "chapters": chapters,
            "diagnostics": [
                item.model_dump(exclude_none=True) for item in diagnostics.items
            ],
            "truth_windows": blueprint_truth_windows(blueprint)
            if blueprint is not None
            else {},
            "immutable": immutable,
            "quotas": quotas,
        }
        return template.substitute(
            {
                key: dumps(value, ensure_ascii=False, separators=(",", ":"))
                for key, value in values.items()
            }
        )
