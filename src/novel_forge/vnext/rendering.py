"""INVARIANT: Only validated locked IR can enter the existing V2 rendering path."""

from pathlib import Path

from novel_forge.v2.context_assembler import ContextAssembler
from novel_forge.v2.dual_editor import ContinuityAuditor, ProsePolisher
from novel_forge.v2.llm_port import LLMClient
from novel_forge.v2.models import (
    AuditIssue,
    BookBlueprint,
    ChapterArtifact,
    StateLedger,
)
from novel_forge.v2.relay_writer import SceneRelayWriter
from novel_forge.v2.storage import StoryStore

from .director_gate import LockRejectedError, _atomic_text
from .lowering import chapter_ir_to_v2_plan_and_skeleton, world_state_to_v2_ledger
from .models import (
    ChapterIR,
    Contract,
    DirectorState,
    VolumeAST,
    WorldState,
    canonical_sha256,
)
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


def _writer_note(issue: AuditIssue, protected: set[str]) -> AuditIssue:
    suggestion = issue.suggestion.strip()
    # SECURITY: Auditor excerpts and disclosure diagnoses can contain the answer key.
    if (
        any(
            word in issue.category.lower()
            for word in ("剧透", "泄", "披露", "spoiler", "reveal")
        )
        or any(word in suggestion for word in ("同源", "幕后真相", "禁泄", "不可披露"))
        or any(secret in suggestion for secret in protected)
    ):
        return issue.model_copy(
            update={
                "category": "可知信息边界",
                "excerpt": "",
                "suggestion": _NO_INFERENCE,
            }
        )
    return issue.model_copy(update={"excerpt": ""})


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
        writer = SceneRelayWriter(
            self.v2, self.llm, ContextAssembler(self.v2, style_anchor_path)
        )
        auditor = ContinuityAuditor(self.v2, self.llm)
        polisher = ProsePolisher(self.v2, self.llm)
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
                writer,
                auditor,
                polisher,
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
        writer,
        auditor,
        polisher,
        style_anchor_path,
    ):
        book, number = after.book_id, chapter.chapter_no
        plan, skeleton = chapter_ir_to_v2_plan_and_skeleton(chapter)
        journal = directory / f"ch{number:02d}_receipt.json"
        input_hash = canonical_sha256(
            {
                "chapter": chapter.model_dump(mode="json"),
                "before": previous.model_dump(mode="json", exclude={"volume_arc_goal"}),
                "after": after.model_dump(mode="json"),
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
            drafts, prose, issues = self._audit_and_polish(
                chapter, plan, previous, writer, auditor, polisher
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

    def _audit_and_polish(self, chapter, plan, previous, writer, auditor, polisher):
        book, number = previous.book_id, chapter.chapter_no
        protected = {
            text
            for truth in self.blueprint.ground_truths
            if truth.early_leak_forbidden and number < truth.reveal_window_start
            for text in (truth.truth, truth.truth_id)
            if text.strip()
        }
        for scene in chapter.scenes:
            for patch in scene.back_patch_directives:
                secrets = patch.must_not_reveal
                protected.update(
                    item.strip()
                    for item in ([secrets] if isinstance(secrets, str) else secrets)
                    if item.strip()
                )
        drafts = writer.draft_chapter(book, number, plan)
        issues = auditor.audit(
            book,
            plan,
            previous,
            "\n\n".join(draft.prose for draft in drafts),
            final_check=True,
        )
        hard = [issue for issue in issues if issue.severity == "critical_continuity"]
        targets = {issue.scene_no for issue in hard}
        if hard and (
            len(targets) > 2 or not targets <= {draft.scene_no for draft in drafts}
        ):
            raise ValueError(
                f"第 {number} 章正文终检未通过：{[issue.category for issue in hard]}"
            )
        notes = [_writer_note(issue, protected) for issue in issues]
        for scene_no in sorted(targets):
            guidance = "\n".join(
                dict.fromkeys(
                    note.suggestion
                    for note in notes
                    if note.scene_no == scene_no
                    and note.severity == "critical_continuity"
                )
            )
            patched = writer.patch_scene(
                book,
                number,
                scene_no,
                "只修正以下核查问题，遵守锁定骨架与前后场衔接。\n" + guidance,
                plan=plan,
                preserve_following=True,
                expected_drafts=drafts,
            )
            drafts = [
                patched if draft.scene_no == scene_no else draft for draft in drafts
            ]
        prose = {}
        for draft in drafts:
            scene_plan = plan.model_copy(
                update={"scenes": [plan.scenes[draft.scene_no - 1]]}
            )
            warnings = [
                note
                for note in notes
                if note.severity != "critical_continuity"
                and note.scene_no in (None, draft.scene_no)
            ]
            prose[draft.scene_no] = polisher.polish(
                book, scene_plan, draft.prose, residual_warnings=warnings
            )
        if hard:
            issues = auditor.audit(
                book,
                plan,
                previous,
                "\n\n".join(prose.values()),
                final_check=True,
            )
            remaining = [
                issue.category
                for issue in issues
                if issue.severity == "critical_continuity"
            ]
            if remaining:
                raise ValueError(f"第 {number} 章正文定向重写后复审未通过：{remaining}")
        return drafts, prose, issues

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
