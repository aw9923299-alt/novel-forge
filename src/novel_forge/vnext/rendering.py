"""INVARIANT: Only validated locked IR can enter the existing V2 rendering path."""

import re
from dataclasses import replace
from difflib import SequenceMatcher
from pathlib import Path

from novel_forge.v2.context_assembler import ContextAssembler
from novel_forge.v2.dual_editor import ContinuityAuditor, ProsePolisher
from novel_forge.v2.llm_port import LLMClient
from novel_forge.v2.models import (
    CLOSURE_MODES,
    AuditIssue,
    BookBlueprint,
    ChapterArtifact,
    ChapterPlan,
    StateLedger,
)
from novel_forge.v2.relay_writer import SceneRelayWriter
from novel_forge.v2.storage import StoryStore

from .director_gate import LockRejectedError, _atomic_text
from .lowering import (
    WriterTruthMask,
    actor_status_anchors,
    chapter_ir_to_v2_plan_and_skeleton,
    world_state_to_v2_ledger,
)
from .models import (
    ChapterIR,
    Contract,
    DirectorState,
    VolumeAST,
    WorldState,
    canonical_sha256,
)
from .prompting import DEFAULT_PROMPTS
from .storage import RevisionConflictError, VNextStore
from .training_archive import (
    SkeletonProsePair,
    _archive_lock,
    append_skeleton_prose_pair,
)
from .world_engine import WorldReplayEngine


class ChapterNotLockedError(ValueError):
    pass


class Pass4RenderReport(Contract):
    volume_ast: VolumeAST
    rendered_chapters: list[int]
    output_paths: list[Path]
    training_pairs_written: int


class _RenderCheckpoint(Contract):
    input_sha256: str
    artifact: ChapterArtifact
    scene_prose: dict[int, str]
    draft_versions: dict[int, int]


_NO_INFERENCE = (
    "删除这一场从物件或痕迹推断来历、归属、同源或幕后关联的叙述和对白。"
    "只保留锁定场景要求的可见细节及必要动作，保留原定退场状态。"
)

_NO_MISSING_PAYOFF = re.compile(r"无需修订[；;。]本章无强制兑现清单[，,]核查通过[。.]?")
_COVERED_SCENES = re.compile(
    r"planned_deltas\s*为空[，,]\s*mandatory_payoffs\s*为空[；;]"
    r"正文(?P<count>[一二三四]|[1-4])场均已落地[，,]无跳过项[。.]?"
)
_RETAIN_ATTRIBUTED_SPEECH = re.compile(
    r"[^，,。；;]{1,90}属可听闻的外部信息[，,]不越界"
    r"(?:[；;]但需确认[^，,。；;]{1,32}未由此推断(?P<guard>[^，,。；;]{1,36})动机)?"
    r"[。；;]建议保留原句"
    r"(?:[，,]不加任何[^，,。；;“”]{0,36}(?P<terms>(?:“[^”]+”){1,4})的内心判断)?[。.]?"
)
_REPORTED_SPEECH = re.compile(r"“[^”]*(?:吩咐|交代|说了|传话)[^”]*”")
_PRIVATE_INFERENCE = re.compile(
    r"心想|心知|暗想|暗自|脑海|心里|心中|心头|内心|意识到|猜到|认定|断定|料定"
    r"|尚需|可能|疑似|或许"
)


def _explicitly_compliant(
    issue: AuditIssue, plan: ChapterPlan, prose: dict[int, str]
) -> bool:
    suggestion, excerpt = issue.suggestion.strip(), issue.excerpt.strip()
    if issue.category == "收官未兑现" and issue.scene_no is None:
        covered = _COVERED_SCENES.fullmatch(excerpt)
        if covered is None or not _NO_MISSING_PAYOFF.fullmatch(suggestion):
            return False
        count = covered["count"].translate(str.maketrans("一二三四", "1234"))
        return (
            plan.chapter_mode not in CLOSURE_MODES
            and not plan.planned_deltas
            and not plan.mandatory_payoffs
            and int(count) == len(plan.scenes) == len(prose)
        )
    if issue.category != "pov_boundary" or issue.scene_no not in prose:
        return False
    compliant = _RETAIN_ATTRIBUTED_SPEECH.fullmatch(suggestion)
    if (
        compliant is None
        or not _REPORTED_SPEECH.search(excerpt)
        or _PRIVATE_INFERENCE.search(excerpt)
        or _PRIVATE_INFERENCE.search(suggestion.split("属可听闻的外部信息", 1)[0])
    ):
        return False
    scene = prose[issue.scene_no]
    terms = re.findall(r"“([^”]+)”", compliant["terms"] or "")
    guard = compliant["guard"]
    return (
        excerpt in scene
        and (guard is None or any(term in guard for term in terms))
        and not _PRIVATE_INFERENCE.search(scene)
        and all(term not in scene for term in terms)
    )


def _normalize_audit_severity(
    issues: list[AuditIssue], plan: ChapterPlan, prose: dict[int, str]
) -> list[AuditIssue]:
    # INVARIANT: A no-op disposition can override a critical label only with matching evidence.
    return [
        issue.model_copy(update={"severity": "info"})
        if issue.severity == "critical_continuity"
        and _explicitly_compliant(issue, plan, prose)
        else issue
        for issue in issues
    ]


class _Pass4Auditor(ContinuityAuditor):
    def __init__(self, store: StoryStore, llm: LLMClient):
        super().__init__(store, llm, prompts_dir=DEFAULT_PROMPTS)

    def _review(self, book_id, chapter_no, *, system, retry_system, **kwargs):
        # INVARIANT: A truncated reply must be retried against the same severity rubric.
        return super()._review(
            book_id,
            chapter_no,
            system=system,
            retry_system=system
            + "\n上次输出未完成。按本规则复核，缩短原文引句和修订建议，只输出完整 JSON。",
            **kwargs,
        )


def _writer_note(issue: AuditIssue, mask: WriterTruthMask) -> AuditIssue:
    # SECURITY: Return actionable clauses without copying the auditor's answer key.
    clauses = re.split(r"[。；\n，、]|[.]\s+", issue.suggestion)
    action = "，".join(
        part.strip()
        for part in clauses
        if part.strip()
        and not mask.hides(part)
        and not re.search(r"TRUTH[-_]\w+|揭示窗口|披露窗口|提前泄露|^属|^同源", part)
    )
    protected = mask.hides(issue.suggestion) or any(
        word in issue.category.lower()
        for word in ("剧透", "泄", "披露", "spoiler", "reveal")
    )
    return issue.model_copy(
        update={
            "category": "可知信息边界" if protected else issue.category,
            "excerpt": "",
            "suggestion": (_NO_INFERENCE if protected else "") + action,
        }
    )


class _WriterStore:
    def __init__(
        self, store: StoryStore, writer_blueprint: BookBlueprint, mask: WriterTruthMask
    ):
        self.store, self.writer_blueprint, self.mask = store, writer_blueprint, mask

    def __getattr__(self, name):
        return getattr(self.store, name)

    def get_latest_frozen_blueprint(self, book_id, *, blueprint_sha256=None):
        record = self.store.get_latest_frozen_blueprint(
            book_id, blueprint_sha256=blueprint_sha256
        )
        return (self.writer_blueprint, record[1]) if record is not None else None

    def get_ledger(self, book_id, chapter_no=None):
        ledger = self.store.get_ledger(book_id, chapter_no)
        return self.mask.ledger(ledger) if ledger is not None else None

    def get_volume_arc_freezes(self, book_id):
        return [
            item.model_copy(
                update={"arcs": [self.mask.model(arc) for arc in item.arcs]}
            )
            for item in self.store.get_volume_arc_freezes(book_id)
        ]


class _WriterContext(ContextAssembler):
    def __init__(self, store: _WriterStore, style_anchor_path: Path | None):
        super().__init__(store, style_anchor_path)
        self.mask = store.mask

    def build_scene_context(
        self, book_id, chapter_no, plan, scene_no, prev_scene_prose, next_scene_head
    ):
        context = super().build_scene_context(
            book_id,
            chapter_no,
            plan,
            scene_no,
            self.mask.text(prev_scene_prose),
            self.mask.text(next_scene_head),
        )
        constraints = dict(context.continuity_slice or {})
        constraints["入场角色状态归属"] = actor_status_anchors(
            self._chapter_ledger(book_id, chapter_no), context.scene.cast_ids
        )
        return replace(
            context,
            style_anchor=self.mask.text(context.style_anchor),
            continuity_slice=self.mask.tree(constraints),
            dynamic_banlist=self.mask.model(context.dynamic_banlist)
            if context.dynamic_banlist
            else None,
        )


class _WriterPort:
    def __init__(self, llm: LLMClient, mask: WriterTruthMask):
        self.llm, self.mask = llm, mask
        self.provider = getattr(llm, "provider", "unknown")

    def complete(self, system, user, **options):
        if self.mask.locked_ids:
            system += "\n本章只写输入明确列出的可见动作、物件外观与未解疑问。禁止补写来历、归属、比对结论或别人的内幕。"
        user = re.sub(
            r"(<original_scene>\n)(.*?)(\n</original_scene>)",
            lambda match: match[1] + self.mask.text(match[2]) + match[3],
            user,
            flags=re.DOTALL,
        )
        return self.llm.complete(
            self.mask.redact_literals(system),
            self.mask.redact_literals(user),
            **options,
        )


def _echoes_excerpt(prose: str, excerpt: str) -> bool:
    if not excerpt:
        return False
    if any(
        len(quote) >= 4 and quote in prose
        for quote in re.findall(r"“([^”]+)”", excerpt)
    ):
        return True
    return (
        SequenceMatcher(
            None, re.sub(r"\W", "", excerpt), re.sub(r"\W", "", prose), autojunk=False
        )
        .find_longest_match()
        .size
        >= 8
    )


_HANDOFF_ISSUE = re.compile(
    r"收官|裁决|结算未|归属|去向|交接|发还|退场|离场|位置|"
    r"payoff|settlement|ownership|handoff|location|exit[_ ]state",
    re.IGNORECASE,
)


def _dependent_scenes(
    chapter: ChapterIR, hard: list[AuditIssue], prose: dict[int, str]
) -> set[int]:
    refs = {scene.scene_no: set(scene.cast_ids) for scene in chapter.scenes}
    for event in chapter.ordered_events():
        if event.scene_no in refs:
            refs[event.scene_no].update(event.entity_refs)
    return {
        number + 1
        for issue in hard
        if (number := issue.scene_no) is not None
        and number + 1 in prose
        and (
            _echoes_excerpt(prose[number + 1], issue.excerpt)
            or (
                _HANDOFF_ISSUE.search(f"{issue.category} {issue.suggestion}")
                and refs[number] & refs[number + 1]
            )
        )
    }


class VolumeRenderer:
    def __init__(
        self,
        vnext: VNextStore,
        v2: StoryStore,
        llm: LLMClient,
        blueprint: BookBlueprint,
        workspace: Path,
    ):
        self.vnext, self.v2, self.llm, self.blueprint, self.workspace = (
            vnext,
            v2,
            llm,
            blueprint,
            workspace,
        )

    def _directory(self, ast: VolumeAST) -> Path:
        root = self.workspace.resolve()
        path = root / ast.book_id / "vnext_renders" / f"vol{ast.volume_no:02d}"
        if not path.resolve().is_relative_to(root):
            raise ValueError("render directory escapes the workspace")
        return path

    def _ledger(self, world: WorldState, director: DirectorState) -> StateLedger:
        ledger = world_state_to_v2_ledger(world, director, self.blueprint)
        frozen = self.v2.get_latest_frozen_blueprint(world.book_id)
        if frozen is not None:
            if frozen[0] != self.blueprint:
                raise ValueError(
                    "the render blueprint differs from the V2 frozen record"
                )
            ledger.blueprint_sha256 = frozen[1].blueprint_sha256
        return ledger

    def render(
        self,
        ast: VolumeAST,
        base: WorldState,
        director: DirectorState,
        chapter_nos: list[int] | None,
        style_anchor_path: Path | None,
        archive_training_pairs: bool,
    ) -> Pass4RenderReport:
        chapters = {chapter.chapter_no: chapter for chapter in ast.chapters}
        targets = (
            sorted(set(chapter_nos))
            if chapter_nos is not None
            else [
                number
                for number, chapter in chapters.items()
                if chapter.lifecycle == "LOCKED_IR"
            ]
        )
        refused = [
            number
            for number in targets
            if number not in chapters
            or chapters[number].lifecycle not in {"LOCKED_IR", "RENDERED_PROSE"}
        ]
        if refused:
            raise ChapterNotLockedError(
                f"chapters must be LOCKED_IR before render: {refused}"
            )
        targets = [
            number
            for number in targets
            if chapters[number].lifecycle != "RENDERED_PROSE"
        ]
        replay = WorldReplayEngine.replay_volume(base, ast, self.blueprint)
        if not replay.is_clean:
            raise LockRejectedError(replay)
        if not targets:
            return Pass4RenderReport(
                volume_ast=ast,
                rendered_chapters=[],
                output_paths=[],
                training_pairs_written=0,
            )
        directory = self._directory(ast)
        directory.mkdir(parents=True, exist_ok=True)
        with _archive_lock(directory / ".render.lock"):
            head = self.vnext.get_volume_ast(ast.book_id, ast.volume_no)
            if head != ast:
                raise RevisionConflictError(
                    "selected render revision is no longer current"
                )
            pending = [
                number
                for number, chapter in chapters.items()
                if chapter.lifecycle not in {"RENDERED_PROSE", "PUBLISHED_FROZEN"}
            ]
            if targets != pending[: len(targets)]:
                raise ChapterNotLockedError(
                    "render targets must advance the V2 chapter frontier in order"
                )
            return self._render_locked(
                ast,
                base,
                director,
                targets,
                directory,
                style_anchor_path,
                archive_training_pairs,
            )

    def _render_locked(
        self,
        ast,
        base,
        director,
        targets,
        directory,
        style_anchor_path,
        archive_training_pairs,
    ):
        auditor = _Pass4Auditor(self.v2, self.llm)
        world = base
        outputs = []
        count = 0
        result = ast
        for chapter in ast.chapters:
            if chapter.chapter_no > targets[-1]:
                break
            before = world
            single = VolumeAST(
                book_id=ast.book_id,
                volume_no=ast.volume_no,
                base_world_chapter=before.as_of_chapter,
                chapters=[chapter],
            )
            world = WorldReplayEngine.replay_volume(
                before, single, self.blueprint
            ).final_state
            if chapter.chapter_no not in targets:
                continue
            previous, after = (
                self._ledger(before, director),
                self._ledger(world, director),
            )
            checkpoint = self._render_chapter(
                chapter,
                previous,
                after,
                directory,
                auditor,
                style_anchor_path,
            )
            assert checkpoint.artifact.polished_prose
            path = directory / f"ch{chapter.chapter_no:02d}_final.md"
            _atomic_text(path, checkpoint.artifact.polished_prose.rstrip() + "\n")
            outputs.append(path)
            if archive_training_pairs:
                count += self._archive(chapter, ast, before, checkpoint)
            revision = result.model_copy(deep=True)
            rendered = next(
                item
                for item in revision.chapters
                if item.chapter_no == chapter.chapter_no
            )
            rendered.lifecycle = "RENDERED_PROSE"
            manifests = revision.roadmap.setdefault("rendered_chapters", {})
            manifests[str(chapter.chapter_no)] = canonical_sha256(
                checkpoint.artifact.polished_prose
            )
            revision.ast_revision += 1
            replay = WorldReplayEngine.replay_volume(base, revision, self.blueprint)
            with self.vnext.compilation_transaction(result):
                self.vnext.save_volume_compilation(revision, replay)
            result = revision
        return Pass4RenderReport(
            volume_ast=result,
            rendered_chapters=targets,
            output_paths=outputs,
            training_pairs_written=count,
        )

    def _render_chapter(
        self,
        chapter,
        previous,
        after,
        directory,
        auditor,
        style_anchor_path,
    ):
        book, number = after.book_id, chapter.chapter_no
        mask = WriterTruthMask(self.blueprint, chapter)
        plan, skeleton = chapter_ir_to_v2_plan_and_skeleton(chapter)
        plan, skeleton = mask.model(plan), mask.model(skeleton)
        journal = directory / f"ch{number:02d}_receipt.json"
        input_hash = canonical_sha256(
            {
                "chapter": chapter.model_dump(mode="json"),
                "before": previous.model_dump(mode="json", exclude={"volume_arc_goal"}),
                "after": after.model_dump(mode="json"),
                "writer_plan": plan.model_dump(mode="json"),
                "writer_skeleton": skeleton.model_dump(mode="json"),
                "style_sha256": canonical_sha256(
                    style_anchor_path.read_text(encoding="utf-8")
                )
                if style_anchor_path
                else None,
            }
        )
        committed = self.v2.get_chapter_artifact(book, number)
        if journal.is_file():
            checkpoint = _RenderCheckpoint.model_validate_json(journal.read_bytes())
            if checkpoint.input_sha256 != input_hash:
                raise RevisionConflictError(
                    "render checkpoint belongs to different inputs"
                )
            if committed is not None and committed.status == "committed":
                if (
                    committed != checkpoint.artifact
                    or self.v2.get_ledger(book, number) != after
                ):
                    raise RevisionConflictError(
                        "V2 commit differs from the prepared render receipt"
                    )
                self.v2.sync_chapter_mirrors(book, number)
                return checkpoint
        elif committed is not None and committed.status == "committed":
            raise RevisionConflictError(
                "the chapter already has a V2 commit without a V-Next render receipt"
            )
        else:
            checkpoint = None

        frontier = self.v2.get_ledger(book)
        if frontier is None and previous.current_chapter == 0:
            self.v2.save_ledger_snapshot(previous)
            frontier = self.v2.get_ledger(book)
        if frontier is None or frontier.model_dump(
            exclude={"volume_arc_goal"}
        ) != previous.model_dump(exclude={"volume_arc_goal"}):
            raise RevisionConflictError(
                "V2 ledger frontier differs from the exact chapter entry world"
            )
        if checkpoint is None:
            stored_plan = self.v2.get_latest_plan(book, number)
            if stored_plan is None:
                self.v2.save_plan(book, plan, human_approved=True)
            elif stored_plan != plan:
                raise RevisionConflictError(
                    "existing V2 plan differs from the locked IR"
                )
            stored_skeleton = self.v2.get_latest_skeleton(book, number)
            if stored_skeleton is None:
                self.v2.save_skeleton(book, number, skeleton)
            elif stored_skeleton.model_dump(exclude={"version"}) != skeleton.model_dump(
                exclude={"version"}
            ):
                raise RevisionConflictError(
                    "existing V2 skeleton differs from the locked IR"
                )
            writer_store = _WriterStore(self.v2, mask.blueprint(self.blueprint), mask)
            writer_port = _WriterPort(self.llm, mask)
            writer = SceneRelayWriter(
                self.v2, writer_port, _WriterContext(writer_store, style_anchor_path)
            )
            # INVARIANT: V2 binds Provider traces to the canonical store by object identity.
            polisher = ProsePolisher(self.v2, writer_port)
            drafts, prose, issues = self._audit_and_polish(
                chapter, plan, previous, writer, auditor, polisher, mask
            )
            raw = "\n\n".join(draft.prose for draft in drafts)
            title = plan.title_candidate.strip()
            heading = (
                f"# 第 {number} 章 {title}\n\n" if title else f"# 第 {number} 章\n\n"
            )
            checkpoint = _RenderCheckpoint(
                input_sha256=input_hash,
                scene_prose=prose,
                draft_versions={draft.scene_no: draft.version for draft in drafts},
                artifact=ChapterArtifact(
                    status="committed",
                    raw_prose=raw,
                    polished_prose=heading + "\n\n".join(prose.values()),
                    audit_issues=issues,
                ),
            )
            _atomic_text(journal, checkpoint.model_dump_json(indent=2) + "\n")
        drafts = self.v2.get_scene_drafts(book, number)
        if (
            any(draft.stale for draft in drafts)
            or {draft.scene_no: draft.version for draft in drafts}
            != checkpoint.draft_versions
        ):
            raise RevisionConflictError(
                "V2 scene drafts changed after render preparation"
            )
        self.v2.commit_chapter(
            frontier, after, checkpoint.artifact, expected_drafts=drafts
        )
        return checkpoint

    def _audit_and_polish(
        self, chapter, plan, previous, writer, auditor, polisher, mask
    ):
        book, number = previous.book_id, chapter.chapter_no
        drafts = writer.draft_chapter(book, number, plan)

        def polish(draft, warnings=None):
            scene_plan = plan.model_copy(
                update={"scenes": [plan.scenes[draft.scene_no - 1]]}
            )
            return polisher.polish(
                book, scene_plan, draft.prose, residual_warnings=warnings
            )

        prose = {draft.scene_no: polish(draft) for draft in drafts}
        max_repair_rounds = 2
        max_repair_scenes = min(len(chapter.scenes), 4)
        for round_no in range(max_repair_rounds + 1):
            issues = auditor.audit(
                book,
                plan,
                previous,
                "\n\n".join(
                    f"### 场景 {scene_no}\n{text}" for scene_no, text in prose.items()
                ),
                final_check=True,
            )
            if any(issue.category == "audit_unavailable" for issue in issues):
                raise ValueError(f"第 {number} 章正文终检不可用，无法提交。")
            issues = _normalize_audit_severity(issues, plan, prose)
            hard = [
                issue for issue in issues if issue.severity == "critical_continuity"
            ]
            if not hard:
                return drafts, prose, issues
            targets = {issue.scene_no for issue in hard}
            if round_no == max_repair_rounds:
                raise ValueError(
                    f"第 {number} 章正文定向重写后复审未通过：{[issue.category for issue in hard]}"
                )
            if len(targets) > max_repair_scenes or not targets <= prose.keys():
                raise ValueError(
                    f"第 {number} 章正文终检未通过：{[issue.category for issue in hard]}"
                )
            dependent = _dependent_scenes(chapter, hard, prose) - targets
            targets |= dependent
            if len(targets) > max_repair_scenes:
                raise ValueError(
                    f"第 {number} 章正文终检未通过：关联场景超过局部重写上限"
                )
            repaired: set[int] = set()
            for scene_no in sorted(targets):
                guidance = ["按已更新的前场正文衔接。只修正下面的硬伤，其余内容保留。"]
                if scene_no - 1 in repaired:
                    tail = mask.text(prose[scene_no - 1][-250:])
                    guidance.append(
                        "【紧接前场修订后尾段：严禁重复前场已完成的交接/裁决动作，"
                        "严禁违背前场刚确立的物件留存去向与人物退场位置】\n" + tail
                    )
                for issue in hard:
                    if issue.scene_no != scene_no:
                        continue
                    if excerpt := mask.redact_literals(issue.excerpt.strip())[:400]:
                        guidance.append(
                            "以下原句存在硬伤，必须彻底删除或改写，同义转述也须删去：\n"
                            + excerpt
                        )
                    guidance.append(_writer_note(issue, mask).suggestion)
                if scene_no in dependent:
                    guidance.append(
                        "删除本场对前场被删改细节的复述和推论，仅承接前场新版中仍存在的动作。"
                    )
                patched = writer.patch_scene(
                    book,
                    number,
                    scene_no,
                    "\n".join(guidance),
                    plan=plan,
                    preserve_following=True,
                    expected_drafts=drafts,
                )
                drafts[scene_no - 1] = patched
                prose[scene_no] = polish(
                    patched,
                    [
                        _writer_note(issue, mask)
                        for issue in issues
                        if issue.severity != "critical_continuity"
                        and issue.scene_no in (None, scene_no)
                    ],
                )
                repaired.add(scene_no)
        raise AssertionError("unreachable continuity gate")

    def _archive(
        self,
        chapter: ChapterIR,
        ast: VolumeAST,
        before: WorldState,
        checkpoint: _RenderCheckpoint,
    ) -> int:
        path = self.workspace / ast.book_id / "training_pairs.jsonl"
        existing = {}
        if path.is_file():
            with path.open("rb") as stream:
                for line in stream:
                    pair = SkeletonProsePair.model_validate_json(line)
                    existing[
                        pair.book_id, pair.volume_no, pair.chapter_no, pair.scene_no
                    ] = pair
        count = 0
        for scene in chapter.scenes:
            pair = SkeletonProsePair(
                book_id=ast.book_id,
                volume_no=ast.volume_no,
                chapter_no=chapter.chapter_no,
                scene_no=scene.scene_no,
                scene_ir_json=scene.model_dump(mode="json"),
                generated_prose=checkpoint.scene_prose[scene.scene_no],
                world_slice_summary=(
                    f"入场时点第 {before.as_of_chapter} 章 · "
                    + "；".join(
                        f"{key} 在 {before.actors[key].location}"
                        for key in scene.cast_ids
                        if key in before.actors
                    )
                ),
                quality_tags=["locked-ir", "v2-final"],
            )
            key = pair.book_id, pair.volume_no, pair.chapter_no, pair.scene_no
            saved = existing.get(key)
            if saved is None:
                append_skeleton_prose_pair(path, pair)
                count += 1
            elif saved.model_dump(
                exclude={"human_edited_prose", "quality_tags"}
            ) != pair.model_dump(exclude={"human_edited_prose", "quality_tags"}):
                raise RevisionConflictError(
                    "training pair differs from the committed scene"
                )
        return count

    def export(self, volume_no: int, output_dir: Path) -> Path:
        ast = self.vnext.get_volume_ast(self.blueprint.book_id, volume_no)
        if ast is None:
            raise ValueError(f"volume {volume_no} was not compiled")
        manifest = ast.roadmap.get("rendered_chapters", {})
        prose = []
        for chapter in ast.chapters:
            if chapter.lifecycle not in {"RENDERED_PROSE", "PUBLISHED_FROZEN"}:
                continue
            artifact = self.v2.get_chapter_artifact(ast.book_id, chapter.chapter_no)
            if (
                artifact is None
                or artifact.status != "committed"
                or not artifact.polished_prose
                or manifest.get(str(chapter.chapter_no))
                != canonical_sha256(artifact.polished_prose)
            ):
                raise RevisionConflictError(
                    f"chapter {chapter.chapter_no} lacks matching V2 final prose"
                )
            prose.append(artifact.polished_prose.rstrip())
        if not prose:
            raise ValueError("the volume has no rendered chapters to export")
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        path = output / f"vol{volume_no:02d}_manuscript.md"
        _atomic_text(path, "\n\n".join(prose) + "\n")
        return path
