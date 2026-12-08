import json
import logging
from pathlib import Path

from .context_assembler import ContextAssembler
from .dual_editor import ContinuityAuditor
from .llm_port import (
    LLMClient,
    ProviderOutputTruncated,
    json_validation_errors,
    llm_trace_context,
    parse_json_strict,
    text_digest,
)
from .models import AuditIssue, ChapterPlan, ChapterSkeleton
from .prompts import DEFAULT_PROMPTS, render_prompt
from .storage import SceneDraftConflictError, StoryStore, render_skeleton

_LOGGER = logging.getLogger(__name__)


def skeleton_alignment_errors(
    plan: ChapterPlan, skeleton: ChapterSkeleton
) -> list[str]:
    errors = []
    if plan.chapter_no != skeleton.chapter_no:
        errors.append(f"chapter_no：必须是 {plan.chapter_no}。")
    if len(skeleton.scenes) != len(plan.scenes):
        errors.append(f"scenes：必须包含规划中的 {len(plan.scenes)} 场。")
    for index, (scene, card) in enumerate(zip(skeleton.scenes, plan.scenes)):
        for field in ("scene_no", "location"):
            if getattr(scene, field) != getattr(card, field):
                errors.append(f"scenes[{index}].{field}：必须匹配场景规划。")
        if set(scene.cast_ids) != set(card.cast_ids):
            errors.append(f"scenes[{index}].cast_ids：必须匹配场景规划。")
        if scene.pov_char_id is not None and scene.pov_char_id != card.pov_char_id:
            errors.append(f"scenes[{index}].pov_char_id：必须采用场景规划锁定的视角。")
    return errors


class SkeletonBuilder:
    def __init__(
        self,
        store: StoryStore,
        llm: LLMClient,
        assembler: ContextAssembler,
        auditor: ContinuityAuditor,
        prompts_dir: Path = DEFAULT_PROMPTS,
    ) -> None:
        self._store = store
        self._llm = llm
        self._assembler = assembler
        self._auditor = auditor
        self._prompts_dir = prompts_dir

    def _plan(self, book_id: str, chapter_no: int) -> ChapterPlan:
        plan = self._store.get_latest_plan(book_id, chapter_no)
        if plan is None:
            raise LookupError(f"第 {chapter_no} 章缺少规划。")
        return plan

    def _metadata(self, book_id: str, plan: ChapterPlan, schema: str) -> dict:
        return {
            "workspace": str(self._store.workspace_dir)
            if self._store.workspace_dir
            else None,
            "output_schema": "ChapterSkeleton",
            "schema_sha256": text_digest(schema),
            "plan_sha256": text_digest(plan.model_dump_json()),
            "output_ref": f"chapter_skeletons/{book_id}/{plan.chapter_no}",
            "next_step": "scene_writing",
        }

    def build_skeleton(
        self,
        book_id: str,
        chapter_no: int,
        max_retries: int = 2,
    ) -> ChapterSkeleton:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        plan = self._plan(book_id, chapter_no)
        previous = self._store.get_latest_skeleton(book_id, chapter_no)
        context = self._assembler.build_planning_context(book_id, chapter_no)
        constraints = self._assembler.build_auditor_slice(
            context.ledger, chapter_no, plan
        )
        scene_context = self._assembler.build_skeleton_context(
            book_id, chapter_no, plan
        )
        if constraints:
            constraints.pop("分场视角约束", None)
        schema = json.dumps(ChapterSkeleton.model_json_schema(), ensure_ascii=False)
        system, user = render_prompt(
            self._prompts_dir,
            "skeleton",
            chapter_no=chapter_no,
            plan=plan.model_dump_json(),
            ledger=json.dumps(
                {
                    "world_rules_summary": context.ledger.world_rules_summary,
                    "characters": [
                        item.model_dump(mode="json")
                        for item in context.active_characters
                    ],
                    "info_gaps": [
                        item.model_dump(mode="json")
                        for item in context.active_info_gaps
                        if not any(
                            scene.pov_char_id is not None for scene in plan.scenes
                        )
                    ],
                },
                ensure_ascii=False,
            ),
            previous_tail=context.previous_chapter_tail,
            blueprint=json.dumps(
                {
                    **(context.blueprint_slice or {}),
                    **(constraints or {}),
                    **({"分场连续性约束": scene_context} if scene_context else {}),
                },
                ensure_ascii=False,
            ),
            schema=schema,
        )
        stage = "chapter_skeleton"
        errors: list[str] = []
        for attempt in range(1, max_retries + 2):
            request = user
            if errors:
                request += "\n\n请修正以下字段并重新输出完整骨架。\n- " + "\n- ".join(
                    errors
                )
            with llm_trace_context(
                self._store,
                book_id,
                chapter_no,
                metadata={
                    **self._metadata(book_id, plan, schema),
                    "attempt": attempt,
                    "ledger_chapter": context.ledger.current_chapter,
                    "blueprint_sha256": context.ledger.blueprint_sha256,
                    "previous_tail_sha256": text_digest(context.previous_chapter_tail),
                },
            ) as trace:
                try:
                    response = trace.complete(
                        self._llm,
                        system,
                        request,
                        temperature=0.4,
                        json_mode=True,
                        stage=stage,
                    )
                except ProviderOutputTruncated:
                    errors = [
                        "上次触及输出上限（finish_reason=length）。精简动作和对白要点，保留所有场次。"
                    ]
                    trace.record_gate(stage, {"status": "rejected", "errors": errors})
                    continue
                try:
                    skeleton = parse_json_strict(response.text, ChapterSkeleton)
                    errors = skeleton_alignment_errors(plan, skeleton)
                except (ValueError, RecursionError) as error:
                    errors = json_validation_errors(error)
                if errors:
                    trace.record_gate(stage, {"status": "rejected", "errors": errors})
                    continue
                skeleton = skeleton.model_copy(update={"audit_issues": []})
                saved = self._save(
                    book_id, plan, skeleton, previous.version if previous else 0
                )
                trace.record_gate(stage, {"status": "passed", "version": saved.version})
                return saved
        raise ValueError("\n".join(errors))

    def _save(
        self,
        book_id: str,
        plan: ChapterPlan,
        skeleton: ChapterSkeleton,
        expected_version: int,
    ) -> ChapterSkeleton:
        if self._store.get_latest_plan(book_id, plan.chapter_no) != plan:
            raise SceneDraftConflictError("骨架生成所用的章规划已变化。")
        skeleton = skeleton.model_copy(
            update={
                "scenes": [
                    scene.model_copy(update={"pov_char_id": card.pov_char_id})
                    for scene, card in zip(skeleton.scenes, plan.scenes, strict=True)
                ]
            }
        )
        version = self._store.save_skeleton(
            book_id, plan.chapter_no, skeleton, expected_version=expected_version
        )
        return skeleton.model_copy(update={"version": version})

    def audit_and_revise_skeleton(
        self,
        book_id: str,
        chapter_no: int,
        auto_revise: bool = True,
    ) -> tuple[ChapterSkeleton, list[AuditIssue]]:
        plan = self._plan(book_id, chapter_no)
        original = self._store.get_latest_skeleton(book_id, chapter_no)
        if original is None:
            raise LookupError(f"第 {chapter_no} 章缺少骨架。")
        errors = skeleton_alignment_errors(plan, original)
        if errors:
            raise ValueError("\n".join(errors))
        ledger = self._assembler.build_planning_context(book_id, chapter_no).ledger
        issues = self._auditor.audit(
            book_id,
            plan,
            ledger,
            render_skeleton(original),
            skeleton_version=original.version,
        )
        revised = original
        if auto_revise and any(
            issue.severity != "info"
            and issue.category not in {"audit_unavailable", "pov_boundary"}
            for issue in issues
        ):
            stage = "skeleton_revision"
            schema = json.dumps(ChapterSkeleton.model_json_schema(), ensure_ascii=False)
            try:
                system, user = render_prompt(
                    self._prompts_dir,
                    "skeleton_revise",
                    skeleton=original.model_dump_json(exclude={"audit_issues"}),
                    issues=json.dumps(
                        [issue.model_dump(mode="json") for issue in issues],
                        ensure_ascii=False,
                    ),
                    constraints=json.dumps(
                        self._assembler.build_auditor_slice(ledger, chapter_no, plan),
                        ensure_ascii=False,
                    ),
                    schema=schema,
                )
                with llm_trace_context(
                    self._store,
                    book_id,
                    chapter_no,
                    metadata={
                        **self._metadata(book_id, plan, schema),
                        "input_skeleton_version": original.version,
                        "input_skeleton_sha256": text_digest(
                            original.model_dump_json()
                        ),
                        "ledger_chapter": ledger.current_chapter,
                        "blueprint_sha256": ledger.blueprint_sha256,
                    },
                ) as trace:
                    response = trace.complete(
                        self._llm,
                        system,
                        user,
                        temperature=0.25,
                        json_mode=True,
                        stage=stage,
                    )
                    try:
                        candidate = parse_json_strict(response.text, ChapterSkeleton)
                        errors = skeleton_alignment_errors(plan, candidate)
                    except (ValueError, RecursionError) as error:
                        errors = json_validation_errors(error)
                    if errors:
                        trace.record_gate(
                            stage, {"status": "rejected", "errors": errors}
                        )
                        raise ValueError("；".join(errors))
                    trace.record_gate(
                        stage, {"status": "passed", "scope": "skeleton_alignment"}
                    )
                    revised = candidate
            except Exception as error:
                _LOGGER.warning(
                    "Skeleton revision unavailable for %s/%s (%s)",
                    book_id,
                    chapter_no,
                    type(error).__name__,
                )
                issues.append(
                    AuditIssue(
                        severity="warn",
                        category="skeleton_revision_failed",
                        excerpt="",
                        suggestion="一次骨架修订未能取得可用结果，保留原骨架。",
                    )
                )
            issues = [
                finding.model_copy(update={"severity": "warn"})
                if finding.severity == "critical_continuity"
                and finding.category != "pov_boundary"
                else finding
                for finding in issues
            ]

        if revised is original and issues == original.audit_issues:
            return original, issues
        saved = self._save(
            book_id,
            plan,
            revised.model_copy(update={"audit_issues": issues}),
            original.version,
        )
        return saved, issues
