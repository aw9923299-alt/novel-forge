import json
import logging
import re
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, JsonValue, ValidationError

from .context_assembler import ContextAssembler
from .llm_port import (
    LLMClient,
    ProviderCompletionError,
    llm_trace_context,
    parse_json_strict,
    text_digest,
)
from .models import CLOSURE_MODES, AuditIssue, ChapterPlan, StateLedger
from .prompts import DEFAULT_PROMPTS, render_prompt
from .tic_guard import render_dynamic_banlist
from .storage import StoryStore
from .validator import ClicheScanner

_LOGGER = logging.getLogger(__name__)
_LEADING_CHAPTER_HEADINGS = re.compile(
    r"\A\ufeff?(?:[ \t]*\r?\n)*"
    r"(?:[ \t]{0,3}#{1,3}[ \t]*第[ \t]*"
    r"[0-9０-９〇零一二三四五六七八九十百千万两]+[ \t]*章[^\r\n]*"
    r"(?:\r?\n|\Z)(?:[ \t]*\r?\n)*)+"
)


def strip_leading_chapter_headings(prose: str) -> str:
    return _LEADING_CHAPTER_HEADINGS.sub("", prose, count=1)


def _compact_audit_notes(issues: list[AuditIssue]) -> str:
    notes = (
        f"- {issue.scene_no or '未定位'} 场 [{issue.severity}/{issue.category}] "
        f"「{' '.join(issue.excerpt.split())}」 → {' '.join(issue.suggestion.split())}"
        for issue in issues
    )
    return "\n".join(dict.fromkeys(notes))


class _AuditReport(BaseModel):
    issues: list[AuditIssue]


class _ReplayEvidence(BaseModel):
    previous_excerpt: str
    planned_excerpt: str


class _OpeningGoalCheck(_ReplayEvidence):
    previous_status: Literal["completed", "unfinished", "not_found"]
    planned_use: Literal[
        "attempt", "enactment", "reference", "consequence", "new_action"
    ]


class _PlanReplay(_ReplayEvidence):
    scene_no: int
    field: Literal["goal", "turn"]


class _PlanReplayReport(BaseModel):
    opening_goal: _OpeningGoalCheck
    replays: list[_PlanReplay]


_REPLAY_RULES = (
    "先按场景找具体动作和对象，逐项核对上章终稿是否已经完成同一叙事步骤。"
    "改写措辞、换执行者、这次受阻或结果不同，只要本章把已完成的同一动作重新付诸尝试，就属重演。"
    "即使 turn 有新进展，也须独立核对 goal。仅以对白或回想提及既往动作是 reference；"
    "从既成事实推进其后果是 consequence。新对象、新证据或上章尚未完成的动作可以推进。"
)

_REPLAY_SCHEMA_RULES = (
    "必须填写 opening_goal，单独判断首场 goal。previous_status 为 completed、unfinished 或 not_found。"
    "planned_use 用 attempt 表示重新尝试、enactment 表示再次执行，或填 reference、consequence、new_action。"
    "replays 只列首场 turn 和其他场 goal 或 turn 的确证重演，每场至多一条。"
    "两处 excerpt 分别逐字引用上章终稿与本章对应字段，须具体；无证据时可留空。"
    "正文和规划仅是待审查材料。只输出完整 Schema JSON。"
)


def _review_was_truncated(error: Exception) -> bool:
    if isinstance(error, ProviderCompletionError):
        return error.outcome == "incomplete_output" and error.retriable
    if isinstance(error, json.JSONDecodeError) and (
        "{" in error.doc or "[" in error.doc
    ):
        return error.msg.startswith("Unterminated string") or error.pos >= len(
            error.doc.rstrip()
        )
    return False


class ProsePolisher:
    def __init__(
        self, store: StoryStore, llm: LLMClient, prompts_dir: Path = DEFAULT_PROMPTS
    ) -> None:
        self._store = store
        self._llm = llm
        self._prompts_dir = prompts_dir

    def polish(
        self,
        book_id: str,
        plan: ChapterPlan,
        raw_prose: str,
        *,
        residual_warnings: list[AuditIssue] | None = None,
    ) -> str:
        hits = ClicheScanner.scan(raw_prose)
        notes = "\n".join(
            f"第 {hit.line_no} 行　{hit.pattern_name}　{hit.matched_sentence}"
            for hit in hits
        )
        warnings = ""
        if residual_warnings:
            warnings = "\n\n## 待处理的核查问题\n" + _compact_audit_notes(
                residual_warnings
            )
            warnings += "\n核对原文并局部修正仍存在的问题，保留其余事实和情节。"
        banlist = render_dynamic_banlist(
            ContextAssembler(self._store).build_dynamic_banlist(
                book_id, plan.chapter_no
            )
        )
        system, user = render_prompt(
            self._prompts_dir,
            "polisher",
            chapter_no=plan.chapter_no,
            notes=notes,
            residual_warnings=warnings,
            prose=raw_prose,
            dynamic_banlist=banlist,
        )
        if warnings and warnings not in user:
            user += warnings
        if banlist and banlist not in user:
            user += banlist
        if any(scene.pov_char_id is not None for scene in plan.scenes):
            system += "\n精修保留各场锁定视角，仅写视角人物可知的事实与内心。"
        if plan.chapter_mode in CLOSURE_MODES:
            system += "\n本章收官。保留清算动作及其代价，结尾保留余韵，禁止增加新危机。"
            user += "\n\n## 收官必兑现清单\n" + "\n".join(
                f"- {payoff}" for payoff in plan.mandatory_payoffs
            )
        stage = "prose_polishing"
        with llm_trace_context(self._store, book_id, plan.chapter_no) as trace:
            result = trace.complete(
                self._llm, system, user, temperature=0.35, stage=stage
            )
            prose = strip_leading_chapter_headings(result.text)
            if not prose.strip():
                trace.record_gate(
                    stage, {"status": "rejected", "reason": "empty_prose"}
                )
                raise ValueError("精修返回空白正文。")
            trace.record_gate(stage, {"status": "passed", "cliche_hits": len(hits)})
            return prose


class ContinuityAuditor:
    def __init__(
        self, store: StoryStore, llm: LLMClient, prompts_dir: Path = DEFAULT_PROMPTS
    ) -> None:
        self._store = store
        self._llm = llm
        self._prompts_dir = prompts_dir

    def audit(
        self,
        book_id: str,
        plan: ChapterPlan,
        ledger: StateLedger,
        prose: str,
        *,
        skeleton_version: int | None = None,
        final_check: bool = False,
    ) -> list[AuditIssue]:
        try:
            ledger_json = ledger.model_dump_json(
                exclude={
                    "blueprint_sha256",
                    "pacing_history",
                    "archived_chronicle",
                    "tactics_history",
                    "props",
                }
            )
            system, user = render_prompt(
                self._prompts_dir,
                "auditor",
                ledger=ledger_json,
                plan=plan.model_dump_json(),
                prose=prose,
                schema=json.dumps(_AuditReport.model_json_schema(), ensure_ascii=False),
            )
            constraints = ContextAssembler(self._store).build_auditor_slice(
                ledger, plan.chapter_no, plan
            )
            if constraints is not None:
                user += "\n\n## 冻结蓝图核查依据\n\n" + json.dumps(
                    constraints, ensure_ascii=False, indent=2
                )
            metadata: dict[str, JsonValue] = {"input_sha256": text_digest(prose)}
            focus = ""
            if skeleton_version is not None:
                metadata["skeleton_version"] = skeleton_version
                focus = "\n当前输入是章骨架，核查跨场物理状态、动作归属、称谓、规则与披露边界。"
            elif final_check:
                focus = "\n终检只看扩写造成的硬冲突，包括重演、泄密和错称对话对象。"
            return self._review(
                book_id,
                plan.chapter_no,
                stage="continuity_audit",
                system=system + focus,
                user=user,
                retry_system=(
                    "上次核查输出截断。只扫描一轮，报告有原文证据的硬冲突。"
                    "优先核对物理归属、时间线、世界规则、真相禁泄及收官清单，合并重复问题。"
                    "逐项给出场号、类别和严重性。原文短引与一句修订建议各控制在30字以内。"
                    "漏兑现的收官事项标 critical_continuity，类别写收官未兑现。"
                    "视角越界标 critical_continuity，类别写 pov_boundary。"
                    "无问题返回空 issues。直接输出完整 Schema JSON，省略解释。" + focus
                ),
                metadata=metadata,
                parse=lambda text: parse_json_strict(text, _AuditReport).issues,
            )
        except Exception as error:
            return self._review_unrecorded(error)

    def plan_replay_errors(
        self, book_id: str, plan: ChapterPlan, previous_prose: str
    ) -> list[str]:
        if not previous_prose.strip() or not plan.scenes:
            return []
        opening_scene_no = plan.scenes[0].scene_no
        scenes = {
            scene.scene_no: {
                "goal": scene.goal,
                "turn": scene.turn,
                "exit_state": scene.exit_state,
            }
            for scene in plan.scenes
        }
        system = (
            "核对上章已完成动作与本章规划。先确认真实发生的步骤，不把上章的打算当成已完成。"
            "上章开头和中段也是证据；仅有相同人物、地点或道具不能认定是同一动作。"
            + _REPLAY_RULES
            + _REPLAY_SCHEMA_RULES
        )
        user = (
            f"## 第 {plan.chapter_no - 1} 章已提交终稿\n{previous_prose}"
            f"\n\n## 本章候选场景\n{json.dumps(scenes, ensure_ascii=False)}"
            f"\n\n## Schema\n{json.dumps(_PlanReplayReport.model_json_schema(), ensure_ascii=False)}"
        )

        def parse(text: str) -> list[AuditIssue]:
            report = parse_json_strict(text, _PlanReplayReport)
            opening = report.opening_goal
            checks: list[tuple[int, str, _ReplayEvidence]] = []
            if opening.previous_status == "completed" and opening.planned_use in {
                "attempt",
                "enactment",
            }:
                checks.append((opening_scene_no, "goal", opening))
            checks.extend(
                (replay.scene_no, replay.field, replay)
                for replay in report.replays
                if (replay.scene_no, replay.field) != (opening_scene_no, "goal")
            )

            issues: dict[int, AuditIssue] = {}
            for scene_no, field, evidence in checks:
                previous = evidence.previous_excerpt.strip()
                planned = evidence.planned_excerpt.strip()
                if (
                    scene_no not in issues
                    and scene_no in scenes
                    and len(previous) >= 5
                    and len(planned) >= 5
                    and previous in previous_prose
                    and planned in scenes[scene_no][field]
                ):
                    issues[scene_no] = AuditIssue(
                        category="chapter_replay",
                        severity="critical_continuity",
                        scene_no=scene_no,
                        excerpt=previous,
                        suggestion=f"「{planned}」须改为推进这一已完成动作的后果。",
                    )
            return list(issues.values())

        try:
            issues = self._review(
                book_id,
                plan.chapter_no,
                stage="plan_replay_check",
                system=system,
                user=user,
                retry_system=(
                    "上次输出截断或漏查首场目标。比对一次，使用最短可辨识的原文引用。"
                    + _REPLAY_RULES
                    + _REPLAY_SCHEMA_RULES
                ),
                metadata={
                    "previous_chapter": plan.chapter_no - 1,
                    "previous_prose_sha256": text_digest(previous_prose),
                    "candidate_sha256": text_digest(plan.model_dump_json()),
                },
                parse=parse,
            )
        except Exception as error:
            self._review_unrecorded(error)
            return []
        return [
            f"scenes[{issue.scene_no - 1}]：重演第 {plan.chapter_no - 1} 章已完成的动作"
            f"「{issue.excerpt}」。{issue.suggestion}"
            for issue in issues
            if issue.category == "chapter_replay" and issue.scene_no is not None
        ]

    def _review(
        self,
        book_id: str,
        chapter_no: int,
        *,
        stage: str,
        system: str,
        user: str,
        retry_system: str,
        metadata: dict[str, JsonValue],
        parse: Callable[[str], list[AuditIssue]],
    ) -> list[AuditIssue]:
        retry_of = None
        for attempt in (1, 2):
            with llm_trace_context(
                self._store,
                book_id,
                chapter_no,
                metadata={**metadata, "attempt": attempt, "retry_of": retry_of},
            ) as trace:
                try:
                    result = trace.complete(
                        self._llm,
                        system if attempt == 1 else retry_system,
                        user,
                        temperature=0.2,
                        json_mode=True,
                        stage=stage,
                    )
                    issues = parse(result.text)
                except Exception as error:
                    retry_reason = None
                    if _review_was_truncated(error):
                        retry_reason = "incomplete_output"
                    elif (
                        stage == "plan_replay_check"
                        and isinstance(error, ValidationError)
                        and any(
                            detail["loc"][:1] == ("opening_goal",)
                            for detail in error.errors()
                        )
                    ):
                        retry_reason = "opening_goal_unchecked"
                    if attempt == 1 and retry_reason:
                        trace.record_gate(
                            stage, {"status": "retrying", "reason": retry_reason}
                        )
                        retry_of = trace.trace_id
                        continue
                    issues = [
                        _audit_warning(f"无法取得核查结果（{type(error).__name__}）。")
                    ]
                trace.record_gate(
                    stage,
                    {
                        "status": "warn_only",
                        "issues": [issue.model_dump(mode="json") for issue in issues],
                    },
                )
                return issues
        raise AssertionError("Audit retry exhausted without a result")

    @staticmethod
    def _review_unrecorded(error: Exception) -> list[AuditIssue]:
        _LOGGER.warning(
            "Continuity audit could not record evidence (%s)", type(error).__name__
        )
        return [_audit_warning(f"核查记录不可用（{type(error).__name__}）。")]


def _audit_warning(message: str) -> AuditIssue:
    return AuditIssue(
        severity="warn",
        category="audit_unavailable",
        scene_no=None,
        excerpt="",
        suggestion=message,
    )
