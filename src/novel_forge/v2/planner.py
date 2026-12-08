import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Literal

from pydantic import BaseModel, ValidationError

from .context_assembler import ContextAssembler, PlanningContext, prop_ownership
from .dual_editor import ContinuityAuditor
from .llm_port import (
    LLMClient,
    ProviderOutputTruncated,
    llm_trace_context,
    parse_json_strict,
    text_digest,
)
from .models import ChapterPlan
from .storage import StoryStore
from .validator import PreFlightValidator

_STAGE = "story_planning"


@dataclass(frozen=True, slots=True)
class PlanningAttemptFailure:
    attempt: int
    phase: Literal["json", "preflight"]
    issues: tuple[str, ...]


class PlanningGateError(RuntimeError):
    def __init__(
        self,
        book_id: str,
        chapter_no: int,
        failures: Sequence[PlanningAttemptFailure],
    ) -> None:
        self.book_id = book_id
        self.chapter_no = chapter_no
        self.failures = tuple(failures)
        self.attempts = len(self.failures)
        issues = "；".join(self.failures[-1].issues)
        super().__init__(
            f"第 {chapter_no} 章规划校验失败（共 {self.attempts} 次）：{issues}"
        )


def _model_list(values: Sequence[BaseModel]) -> list[dict]:
    return [item.model_dump(mode="json") for item in values]


def _render_user(template: str, context: PlanningContext, schema: str) -> str:
    ledger = {
        "snapshot_chapter": context.ledger.current_chapter,
        "world_rules_summary": context.ledger.world_rules_summary,
        "active_characters": _model_list(context.active_characters),
        "active_info_gaps": _model_list(context.active_info_gaps),
        "open_hooks": _model_list(context.open_hooks),
        "recent_conflict_tags": context.ledger.recent_conflict_tags,
        "recent_tactics": context.ledger.recent_tactics,
        **(
            prop_ownership(context.ledger)
            if context.continuity_slice is None
            else context.continuity_slice
        ),
    }
    if context.blueprint_slice is not None:
        ledger["frozen_blueprint"] = context.blueprint_slice
        template += (
            "\n\n冻结蓝图划定本章可披露的真相。early_leak_forbidden 内的底牌不得写入"
            "任何下游规划字段，包括对白、场景卡、状态变化或悬念。节奏观测仅供排章参考。"
        )
    elif context.ledger.pacing_history:
        ledger["pacing_guidance"] = context.ledger.pacing_history[-1].pacing_guidance
    volume_reference = context.volume_arc_goal
    if (volume := context.current_volume) is not None:
        volume_reference = (
            "【本卷大局参考（前序章节已演完的转折严禁在本章重演）】\n"
            + json.dumps(
                {
                    "volume_goal": volume.volume_goal,
                    "turning_points": volume.turning_points,
                },
                ensure_ascii=False,
            )
        )
    return Template(template).substitute(
        chapter_no=context.chapter_no,
        volume_arc_goal=volume_reference,
        ledger_json=json.dumps(ledger, ensure_ascii=False, indent=2),
        previous_chapter_tail=context.previous_chapter_tail,
        recent_deltas_json=json.dumps(
            _model_list(context.recent_deltas), ensure_ascii=False, indent=2
        ),
        chapter_plan_schema=schema,
        expected_chapter_mode=context.expected_chapter_mode,
        expected_payoffs=json.dumps(context.expected_payoffs, ensure_ascii=False),
    )


def _json_errors(error: ValueError | RecursionError) -> tuple[str, ...]:
    if isinstance(error, ValidationError):
        return tuple(
            f"{'.'.join(map(str, detail['loc'])) or 'JSON'}：{detail['msg']}"
            for detail in error.errors(include_url=False, include_input=False)
        )
    return (f"JSON：{error}",)


def _retry_prompt(user: str, failures: Sequence[PlanningAttemptFailure]) -> str:
    issues = dict.fromkeys(issue for failure in failures for issue in failure.issues)
    checklist = "\n".join(f"- {issue}" for issue in issues)
    return (
        f"{user}\n\n## 历次规划未通过的校验\n\n{checklist}"
        "\n\n请同时满足上述要求，保留已经修正的部分，并重新输出完整的合法 JSON。\n"
    )


class ConflictPlanner:
    def __init__(
        self,
        store: StoryStore,
        llm: LLMClient,
        assembler: ContextAssembler,
        validator: PreFlightValidator,
        prompts_dir: Path,
    ) -> None:
        self._store = store
        self._llm = llm
        self._assembler = assembler
        self._validator = validator
        self._prompts_dir = prompts_dir
        self._auditor = ContinuityAuditor(store, llm, prompts_dir)

    def _evaluate(
        self,
        text: str,
        context: PlanningContext,
        attempt: int,
    ) -> tuple[ChapterPlan | None, PlanningAttemptFailure | None]:
        try:
            plan = parse_json_strict(text, ChapterPlan)
        except (ValueError, RecursionError) as error:
            return None, PlanningAttemptFailure(attempt, "json", _json_errors(error))
        expected_mode = (
            context.expected_chapter_mode
            if context.blueprint_slice is not None
            else None
        )
        if expected_mode is not None and "chapter_mode" not in plan.model_fields_set:
            plan = plan.model_copy(update={"chapter_mode": expected_mode})
        result = self._validator.validate_plan(
            plan,
            context.ledger,
            expected_mode,
            expected_payoffs=context.expected_payoffs
            if expected_mode is not None
            else None,
        )
        issues = list(result.errors)
        if plan.chapter_no != context.chapter_no:
            issues.append(
                f"chapter_no：目标为 {context.chapter_no}，实际为 {plan.chapter_no}。"
            )
        if not result.passed and not issues:
            issues.append("ChapterPlan：未通过规划前置校验。")
        if not issues:
            issues = self._auditor.plan_replay_errors(
                context.book_id, plan, context.previous_committed_prose
            )
        if issues:
            return None, PlanningAttemptFailure(attempt, "preflight", tuple(issues))
        return plan, None

    def plan_chapter(
        self, book_id: str, chapter_no: int, max_retries: int = 2
    ) -> ChapterPlan:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        context = self._assembler.build_planning_context(book_id, chapter_no)
        system = (self._prompts_dir / "planner_system.md").read_text(
            encoding="utf-8-sig"
        )
        template = (self._prompts_dir / "planner_user.md").read_text(
            encoding="utf-8-sig"
        )
        schema = json.dumps(
            ChapterPlan.model_json_schema(), ensure_ascii=False, indent=2
        )
        base_user = _render_user(template, context, schema)
        failures: list[PlanningAttemptFailure] = []
        workspace_dir = self._store.workspace_dir

        for attempt in range(1, max_retries + 2):
            user = _retry_prompt(base_user, failures) if failures else base_user
            with llm_trace_context(
                self._store,
                book_id,
                chapter_no,
                metadata={
                    "attempt": attempt,
                    "workspace_dir": str(workspace_dir)
                    if workspace_dir is not None
                    else None,
                    "input_artifacts": {
                        "ledger_chapter": context.ledger.current_chapter,
                        "previous_prose_chapter": chapter_no - 1
                        if context.previous_chapter_tail
                        else None,
                        "delta_chapters": context.recent_delta_chapters,
                    },
                    "output_schema": "ChapterPlan",
                    "output_schema_sha256": text_digest(schema),
                    "system_template_sha256": text_digest(system),
                    "user_template_sha256": text_digest(template),
                },
            ) as trace:
                try:
                    response = trace.complete(
                        self._llm,
                        system,
                        user,
                        temperature=0.45,
                        json_mode=True,
                        stage=_STAGE,
                    )
                except ProviderOutputTruncated:
                    plan, failure = (
                        None,
                        PlanningAttemptFailure(
                            attempt,
                            "json",
                            (
                                "上次触及输出上限（finish_reason=length）。缩短场景和状态描述，输出完整 JSON。",
                            ),
                        ),
                    )
                else:
                    plan, failure = self._evaluate(response.text, context, attempt)
                if failure is not None:
                    trace.record_gate(
                        _STAGE,
                        {
                            "status": "rejected",
                            "phase": failure.phase,
                            "issues": list(failure.issues),
                        },
                    )
                    failures.append(failure)
                else:
                    assert plan is not None
                    version = self._store.save_plan(book_id, plan)
                    mirror = (
                        workspace_dir / book_id / f"ch{chapter_no:02d}_plan.json"
                        if workspace_dir is not None
                        else None
                    )
                    trace.record_gate(
                        _STAGE,
                        {
                            "status": "passed",
                            "phase": "preflight",
                            "plan_version": version,
                            "output_location": str(mirror)
                            if mirror is not None
                            else None,
                        },
                    )
                    return plan
        raise PlanningGateError(book_id, chapter_no, failures)
