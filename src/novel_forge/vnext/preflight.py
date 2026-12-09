"""Validate the chapters a director is about to lock, before any optional model call."""

import re
import unicodedata
from collections.abc import Iterable
from typing import Literal

from pydantic import Field

from novel_forge.v2.models import AuditIssue, BookBlueprint

from .blueprint_bridge import blueprint_truth_windows, bootstrap_director_from_blueprint
from .epistemic_guard import effect_digest, event_entity_fields
from .checkpoints import RunCheckpoint, chapter_ir_digest, stage_route
from .lowering import chapter_ir_to_v2_plan_and_skeleton, world_state_to_v2_ledger
from .models import (
    Contract,
    DirectorState,
    ReplayViolation,
    SceneIR,
    VolumeAST,
    WorldState,
    canonical_sha256,
)
from .prompting import DEFAULT_PROMPTS
from .volume_diagnostics import VolumeDiagnosticScanner
from .world_engine import WorldReplayEngine


class PreflightIssue(Contract):
    code: str
    severity: Literal["HIGH", "WARN", "INFO"]
    chapter_no: int
    scene_no: int | None = None
    detail: str


class PreflightReport(Contract):
    target_chapters: list[int]
    status: Literal["PASS", "BLOCKED", "UNKNOWN"] = "PASS"
    issues: list[PreflightIssue] = Field(default_factory=list)
    cached_chapters: list[int] = Field(default_factory=list)


class PreflightRejectedError(ValueError):
    def __init__(self, report: PreflightReport):
        self.preflight_report = report
        super().__init__(
            f"锁章预检 {report.status}："
            + "；".join(
                f"第{i.chapter_no}章{f'场{i.scene_no}' if i.scene_no else ''} {i.code} {i.detail}"
                for i in report.issues
                if i.severity == "HIGH" or i.code == "AUDIT_UNAVAILABLE"
            )
        )


_STORY_FIELDS = (
    "goal",
    "obstacle",
    "turn",
    "physical_blocking",
    "entry_physical_state",
    "exit_physical_state",
)
_CLAUSE = re.compile(r"[，,。！？；;!?\n]")
_QUOTED = re.compile(r'“[^”]*”|「[^」]*」|"[^"]*"')
_CARRY = re.compile(
    r"袖中|袖内|入袖|袖袋|袖里|袖口|怀中|入怀|怀里|贴身|随身|手持|握着|握住|紧握|攥着|手里|手中|携带|揣着|佩在"
)
_CEDED = re.compile(
    r"扣留|扣押|收缴|没收|封存|封入|交出|移交|交给|交由|缴给|留在.{1,12}(?:处|手中|堂上|柜中|库中)"
)
_RECOVER = re.compile(r"取回|领回|收回原物|归还|返还|发还|交还|交回|夺回")
_NEGATED = re.compile(
    r"没有|并未|不再|不曾|未能|并非|不在|并不|并无|禁止|严禁|不可|不能|不得|未将|未把"
)
_CONTROL_NOTE = re.compile(
    r"(?:不得|不要|不许|严禁|禁止|不能|不可|避免|暂不|勿).{0,7}(?:提及|揭露|泄露|透露|披露|揭示|点明|说明|写出|说出|明示|暗示|推断|揭穿)"
)
_PROP_NOUNS = (
    "账册",
    "账本",
    "账簿",
    "铜印",
    "令牌",
    "木牌",
    "印章",
    "钥匙",
    "火尺",
    "拓样",
)


def _narrative(scene: SceneIR):
    for field in _STORY_FIELDS:
        yield field, getattr(scene, field)
    for beat in scene.key_dialogue_beats or scene.key_dialogue:
        yield "key_dialogue_beats", beat
    if not scene.exit_physical_state:
        yield "exit_state", scene.exit_state
    for patch in scene.back_patch_directives:
        if patch.status != "REJECTED":
            # must_not_reveal and the director's rationale are private control annotations.
            yield (
                "back_patch_directives.insertion_instruction",
                patch.insertion_instruction,
            )


def _normal(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum()
    )


def _truth_issues(chapter, blueprint):
    if blueprint is None:
        return
    protected = []
    for truth in blueprint.ground_truths:
        if (
            truth.early_leak_forbidden
            and chapter.chapter_no < truth.reveal_window_start
        ):
            complete = _normal(truth.truth)
            fragments = {_normal(part) for part in _CLAUSE.split(truth.truth)}
            phrases = {part for part in fragments if len(part) >= 8}
            if complete:
                phrases.add(complete)
            protected.append((truth, phrases))
    for scene in chapter.scenes:
        for field, value in _narrative(scene):
            # Remove the prohibition, including its answer key, only within its own clause.
            visible = _normal(
                " ".join(
                    _CONTROL_NOTE.split(part, maxsplit=1)[0]
                    for part in _CLAUSE.split(value)
                )
            )
            for truth, phrases in protected:
                if any(phrase in visible for phrase in phrases):
                    yield PreflightIssue(
                        code="PREFLIGHT_EARLY_TRUTH_LEAK",
                        severity="HIGH",
                        chapter_no=chapter.chapter_no,
                        scene_no=scene.scene_no,
                        detail=f"{field} 提前写明 {truth.truth_id}，最早披露章为 {truth.reveal_window_start}。",
                    )


def _physical_clauses(text):
    return [
        s for s in _CLAUSE.split(_QUOTED.sub("", text)) if s and not _NEGATED.search(s)
    ]


def _aliases(props):
    by_name = {}
    for prop in props.values():
        for term in {
            prop.name,
            prop.prop_id,
            *(s for s in _PROP_NOUNS if prop.name.endswith(s)),
        }:
            by_name.setdefault(term, set()).add(prop.prop_id)
    return {
        term: next(iter(ids)) for term, ids in by_name.items() if term and len(ids) == 1
    }


def _prop_mentions(text, aliases):
    return {key for term, key in aliases.items() if term in text}


def _claimant(text, actors, pov):
    named = {
        key
        for key, actor in actors.items()
        if (actor.name and actor.name in text) or key in text
    }
    if not named:
        return pov
    return named.pop() if len(named) == 1 else None


def _custody_claims(scene, entry, exit_world, last, number):
    aliases = _aliases(entry.props | exit_world.props)
    transfers = {
        e.payload.get("prop_id") for e in scene.events if e.op == "TRANSFER_PROP"
    }
    issues = []
    for field, allowed in (
        ("entry_physical_state", (entry,)),
        ("physical_blocking", (entry, exit_world)),
        ("exit_physical_state", (exit_world,)),
    ):
        for text in _physical_clauses(getattr(scene, field)):
            if not _CARRY.search(text) or _CEDED.search(text):
                continue
            actor = _claimant(text, entry.actors, scene.pov_char_id)
            if actor is None:
                continue
            for prop_id in _prop_mentions(text, aliases):
                records = [s.props[prop_id] for s in allowed if prop_id in s.props]
                conflict = records and all(
                    (r.holder_id or r.location) and r.holder_id != actor
                    for r in records
                )
                returned = field != "entry_physical_state" and prop_id in transfers
                if conflict or (
                    last.get(prop_id) == actor
                    and not returned
                    and not _RECOVER.search(text)
                ):
                    issues.append(
                        PreflightIssue(
                            code="PREFLIGHT_PROP_STATE_MISMATCH",
                            severity="HIGH",
                            chapter_no=number,
                            scene_no=scene.scene_no,
                            detail=f"{field} 记载 {actor} 随身操作 {prop_id}，与入退场归属或上场交出处置冲突。",
                        )
                    )
    surrendered = {}
    for text in _physical_clauses(
        scene.physical_blocking + "；" + (scene.exit_physical_state or scene.exit_state)
    ):
        for key in _prop_mentions(text, aliases):
            if _RECOVER.search(text):
                surrendered.pop(key, None)
            elif _CEDED.search(text):
                surrendered[key] = (
                    entry.props[key].holder_id
                    if key in entry.props and entry.props[key].holder_id
                    else scene.pov_char_id
                )
    return issues, surrendered


def _audit_chapter(ast, chapter, before, blueprint, store, story_store, llm):
    from .rendering import _Pass4Auditor

    if blueprint is None or store is None or story_store is None or llm is None:
        return None, False
    director_data = ast.roadmap.get("director_state")
    director = (
        DirectorState.model_validate(director_data)
        if director_data
        else bootstrap_director_from_blueprint(blueprint, ast.volume_no)
    )
    ledger = world_state_to_v2_ledger(before, director, blueprint)
    plan, skeleton = chapter_ir_to_v2_plan_and_skeleton(chapter)
    bp_digest = canonical_sha256(blueprint.model_dump(mode="json"))
    before_digest = canonical_sha256(before.model_dump(mode="json"))
    version = "preflight-skeleton-v1"
    digest = canonical_sha256(
        {
            "version": version,
            "ir": chapter_ir_digest(chapter),
            "blueprint": bp_digest,
            "entry": before_digest,
            "plan": plan.model_dump(mode="json"),
            "skeleton": skeleton.model_dump(mode="json"),
            "ledger": ledger.model_dump(mode="json"),
            "route": stage_route(llm, "continuity_audit"),
            "templates": [
                (DEFAULT_PROMPTS / f"auditor_{part}.md").read_text(encoding="utf-8")
                for part in ("system", "user")
            ],
        }
    )
    receipt = RunCheckpoint(
        run_key=f"{ast.book_id}:{ast.volume_no}",
        book_id=ast.book_id,
        volume_no=ast.volume_no,
        phase="pass3_preflight",
        unit_id=f"{chapter.chapter_no}:{digest}",
        input_digest=digest,
        base_commit_digest=before_digest,
        effective_blueprint_digest=bp_digest,
        stage_version=version,
    )
    # Claim before calling the provider. The short transaction ends before network I/O.
    with store.compilation_transaction(ast):
        existing = store.get_checkpoint(
            ast.book_id, ast.volume_no, receipt.phase, receipt.unit_id
        )
        if existing and existing.status != "STALE":
            if existing.input_digest != digest or existing.status != "COMPLETED":
                return None, False
            payload = existing.bounded_payload_json
            if canonical_sha256(payload) != existing.output_digest:
                raise ValueError("preflight audit cache digest mismatch")
            return [AuditIssue.model_validate(item) for item in payload["issues"]], True
        store.save_checkpoint(receipt)
    try:
        issues = _Pass4Auditor(story_store, llm, blueprint).audit(
            ast.book_id,
            plan,
            ledger,
            skeleton.model_dump_json(),
            skeleton_version=chapter.ir_revision,
        )
    except Exception:
        # A provider or adapter exception yields an indeterminate audit, never a pass.
        issues = None
    if issues is None or any(issue.category == "audit_unavailable" for issue in issues):
        store.save_checkpoint(receipt.model_copy(update={"status": "FAILED"}))
        return None, False
    payload = {"issues": [i.model_dump(mode="json") for i in issues]}
    store.save_checkpoint(
        receipt.model_copy(
            update={
                "status": "COMPLETED",
                "bounded_payload_json": payload,
                "output_digest": canonical_sha256(payload),
            }
        )
    )
    return issues, False


def check_collision_outcomes(chapter, obligations, *, bind=False):
    scenes = {scene.scene_no: scene for scene in chapter.scenes}
    by_id = {row["collision_id"]: row for row in obligations}
    outcomes, claimed_events = {}, set()
    errors = []

    def reject(identity, detail):
        errors.append(
            ReplayViolation(
                chapter_no=chapter.chapter_no,
                code="UNRESOLVED_DAEMON_COLLISION",
                detail=f"{identity}: {detail}",
            )
        )

    for outcome in chapter.resolved_collisions:
        identity = outcome.collision_id
        if identity not in by_id or identity in outcomes:
            reject(identity, "未排期或重复的碰撞")
            continue
        outcomes[identity] = outcome
        obligation = by_id[identity]
        operation = obligation["operation_id"]
        tagged = [
            e
            for e in chapter.ordered_events()
            if operation
            and e.operation_id == operation
            and not e.references_operation_id
        ]
        if outcome.status != "EXECUTED" and (tagged or outcome.realization_event_ids):
            reject(identity, "已取消或替代的操作仍有落地效果")
        if obligation.get("terminal_reason"):
            if (
                outcome.status != "CANCELLED"
                or outcome.reason != obligation["terminal_reason"]
            ):
                reject(identity, "宿主取消原因不匹配")
            continue
        if outcome.status != "EXECUTED":
            if not outcome.reason.strip():
                reject(identity, "取消或替代必须说明原因")
            continue
        if not outcome.scene_nos or any(n not in scenes for n in outcome.scene_nos):
            reject(identity, "缺少真实的落地场次")
            continue
        selected = [scenes[n] for n in outcome.scene_nos]
        events = {e.event_id: e for scene in selected for e in scene.events}
        events.update(
            (e.event_id, e) for e in chapter.events if e.scene_no in outcome.scene_nos
        )
        effects = obligation["effects"]

        def matching_effect(event):
            if event.references_operation_id or (
                event.operation_id and operation != event.operation_id
            ):
                return None
            return next(
                (
                    effect
                    for effect in effects
                    if effect["op"] == event.op
                    and (
                        event.effect_id is None
                        or event.effect_id == effect["effect_id"]
                    )
                    and effect["effect_digest"] == effect_digest(event)
                    and set(effect["entities"])
                    <= set(event_entity_fields(event).values())
                ),
                None,
            )

        bound_ids = outcome.realization_event_ids or [e.event_id for e in tagged]
        if tagged and any(e.event_id not in bound_ids for e in tagged):
            reject(identity, "该操作另有未绑定的场内效果")
        if bound_ids:
            used_effects = set()
            for eid in bound_ids:
                event = events.get(eid)
                effect = matching_effect(event) if event else None
                if (
                    not effect
                    or eid in claimed_events
                    or effect["effect_id"] in used_effects
                ):
                    reject(identity, "落地事件不存在、重复使用、跨场或不对应提案效果")
                    continue
                claimed_events.add(eid)
                used_effects.add(effect["effect_id"])
                if bind and operation:
                    event.operation_id = operation
                    event.effect_id = effect["effect_id"]
                elif operation and event.operation_key() != (
                    operation,
                    effect["effect_id"],
                ):
                    reject(identity, "落地事件缺少已预约的操作与效果身份")
        elif not any(
            set(effect["entities"]).intersection(scene.cast_ids)
            for scene in selected
            for effect in effects
        ):
            reject(identity, "指定场次没有实际关联的实体或落地事件")
    for identity in sorted(by_id.keys() - outcomes.keys()):
        reject(identity, "缺少到期碰撞的结局")
    return errors


def stored_collision_violations(ast, chapter):
    obligations = ast.roadmap.get("daemon_collision_obligations", {}).get(
        str(chapter.chapter_no), []
    )
    return check_collision_outcomes(chapter, obligations)


def run_prelock_preflight(
    volume_ast: VolumeAST,
    base_state: WorldState,
    blueprint: BookBlueprint | None,
    target_chapters: Iterable[int],
    *,
    pre_audit: bool = False,
    store=None,
    story_store=None,
    llm=None,
    replay_report=None,
) -> PreflightReport:
    targets = set(target_chapters)
    result = PreflightReport(target_chapters=sorted(targets))
    if not targets:
        return result
    expected = volume_ast.roadmap.get("effective_blueprint_digest")
    if expected and (
        blueprint is None
        or canonical_sha256(blueprint.model_dump(mode="json")) != expected
    ):
        result.issues.append(
            PreflightIssue(
                code="PREFLIGHT_BLUEPRINT_MISMATCH",
                chapter_no=min(targets),
                severity="HIGH",
                detail="预检需要与卷编译凭据匹配的有效蓝图。",
            )
        )
        result.status = "BLOCKED"
        return result
    chapters = {c.chapter_no: c for c in volume_ast.chapters}
    if targets - chapters.keys():
        raise ValueError("preflight targeted an unknown chapter")
    replay = replay_report or WorldReplayEngine.replay_volume(
        base_state, volume_ast, blueprint
    )
    result.issues.extend(
        PreflightIssue(
            **v.model_dump(include={"code", "chapter_no", "scene_no", "detail"}),
            severity="HIGH",
        )
        for v in replay.violations
    )
    diagnostics = VolumeDiagnosticScanner.scan(volume_ast, base_state)
    result.issues.extend(
        PreflightIssue(
            code=i.code,
            chapter_no=i.chapter_no,
            scene_no=i.scene_no,
            detail=i.detail,
            severity="HIGH" if i.severity == "HIGH" else "WARN",
        )
        for i in diagnostics.items
        if i.chapter_no in targets
    )
    world = base_state.model_copy(deep=True)
    windows = blueprint_truth_windows(blueprint) if blueprint else {}
    last = {}
    chapter_entries = {}
    for chapter in volume_ast.chapters:
        n = chapter.chapter_no
        if n > max(targets):
            break
        if n in targets:
            result.issues.extend(_truth_issues(chapter, blueprint))
            for v in stored_collision_violations(volume_ast, chapter):
                result.issues.append(
                    PreflightIssue(
                        code=v.code,
                        chapter_no=n,
                        scene_no=v.scene_no,
                        detail=v.detail,
                        severity="HIGH",
                    )
                )
            if pre_audit:
                chapter_entries[n] = world.model_copy(deep=True)
        entries = {}
        WorldReplayEngine._replay_chapter(
            world, chapter, windows, True, scene_entries=entries
        )
        for idx, scene in enumerate(chapter.scenes):
            next_state = (
                entries[chapter.scenes[idx + 1].scene_no]
                if idx + 1 < len(chapter.scenes)
                else world
            )
            issues, last = _custody_claims(
                scene, entries[scene.scene_no], next_state, last, n
            )
            if n in targets:
                result.issues.extend(issues)
    if any(i.severity == "HIGH" for i in result.issues):
        result.status = "BLOCKED"
        return result
    if pre_audit:
        for n in sorted(targets):
            try:
                issues, cached = _audit_chapter(
                    volume_ast,
                    chapters[n],
                    chapter_entries[n],
                    blueprint,
                    store,
                    story_store,
                    llm,
                )
            except (ValueError, KeyError, TypeError, OSError, RuntimeError):
                # Invalid cached JSON and input lowering failures leave no usable audit.
                issues, cached = None, False
            if issues is None:
                result.issues.append(
                    PreflightIssue(
                        chapter_no=n,
                        code="AUDIT_UNAVAILABLE",
                        severity="WARN",
                        detail="未取得可核验的模型预审结果。",
                    )
                )
                result.status = "UNKNOWN"
                break
            if cached:
                result.cached_chapters.append(n)
            for issue in issues:
                severity = {
                    "info": "INFO",
                    "warn": "WARN",
                    "critical_continuity": "HIGH",
                }[issue.severity]
                result.issues.append(
                    PreflightIssue(
                        code=issue.category,
                        chapter_no=n,
                        scene_no=issue.scene_no,
                        severity=severity,
                        detail=issue.suggestion,
                    )
                )
            if any(i.severity == "HIGH" for i in result.issues):
                result.status = "BLOCKED"
                break
    return result
