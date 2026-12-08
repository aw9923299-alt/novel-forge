import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

from ._accepted_export import resolve_accepted_manuscript
from .blueprint import blueprint_to_initial_ledger, verify_blueprint_freeze
from .context_assembler import ContextAssembler, frozen_blueprint_for_ledger
from .delta_extractor import StateDeltaExtractor
from .dual_editor import (
    ContinuityAuditor,
    ProsePolisher,
    strip_leading_chapter_headings,
)
from .llm_port import LLMClient, text_digest
from .models import (
    AuditIssue,
    AuditRepair,
    BookBlueprint,
    ChapterPlan,
    ChapterSkeleton,
    FrozenBlueprintManifest,
    SceneDraft,
    StateLedger,
)
from .pacing import PacingObserver
from .planner import ConflictPlanner
from .prompts import DEFAULT_CONFIG as DEFAULT_CONFIG
from .relay_writer import (
    SceneBoundaryReplayError,
    SceneRelayWriter,
    chapter_boundary_replays,
)
from .skeleton_builder import SkeletonBuilder, skeleton_alignment_errors
from .storage import SceneDraftConflictError, StoryStore
from .validator import PreFlightValidator


_AUTO_REPAIR_SCENE_LIMIT = 2


def _audit_prose(drafts: list[SceneDraft]) -> str:
    return "\n\n".join(
        f'<scene scene_no="{draft.scene_no}">\n{draft.prose}\n</scene>'
        for draft in drafts
    )


def _repair_warning(issue: AuditIssue, category: str, reason: str) -> AuditIssue:
    return issue.model_copy(
        update={
            "severity": "warn",
            "category": category,
            "suggestion": f"{reason} {issue.suggestion}",
        }
    )


def _brief_ledger(book_id: str, path: Path) -> StateLedger:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError("创作简报为空。")
    if path.suffix.lower() != ".json":
        sections: dict[str, list[str]] = {}
        heading = ""
        for line in text.splitlines():
            if line.startswith("#"):
                heading = line.lstrip("#").strip()
            else:
                sections.setdefault(heading, []).append(line)
        goal = (
            "\n".join(sections.get("卷纲目标", sections.get("卷纲", []))).strip()
            or text
        )
        rules = "\n".join(sections.get("世界规则", [])).strip() or text
        return StateLedger(
            book_id=book_id,
            current_chapter=0,
            world_rules_summary=rules[:1500],
            volume_arc_goal=goal,
        )

    brief = json.loads(text)
    if not isinstance(brief, dict):
        raise ValueError("brief.json 必须是一个 JSON 对象。")
    goal = brief.get("volume_arc_goal") or brief.get("idea")
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("brief.json 需要 volume_arc_goal 或 idea。")
    if "world_rules_summary" in brief:
        return StateLedger.model_validate(
            {
                **brief,
                "book_id": book_id,
                "current_chapter": 0,
                "volume_arc_goal": goal,
            }
        )
    rules = "\n".join(
        value
        for key in ("constraints", "source_boundaries")
        for value in (brief.get(key) if isinstance(brief.get(key), list) else [])
        if isinstance(value, str)
    )
    return StateLedger(
        book_id=book_id,
        current_chapter=0,
        world_rules_summary=(rules or goal)[:1500],
        volume_arc_goal=goal,
    )


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(file.name)
    try:
        with file:
            file.write(text.encode("utf-8"))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class ChapterPipeline:
    def __init__(
        self,
        store: StoryStore,
        llm: LLMClient | None = None,
        *,
        config_dir: Path = DEFAULT_CONFIG,
    ) -> None:
        self.store = store
        self._llm = llm
        self._config_dir = config_dir
        self._prompts_dir = config_dir / "prompts"
        self._validator = PreFlightValidator()

    def _client(self) -> LLMClient:
        if self._llm is None:
            raise ValueError("此步骤需要 LLMClient。")
        return self._llm

    def _book_dir(self, book_id: str) -> Path:
        root = self.store.workspace_dir
        if root is None:
            raise ValueError("此步骤需要工作区目录。")
        path = root / book_id
        if path.parent != root or path.resolve() != path or book_id in {"", ".", ".."}:
            raise ValueError("book_id 必须是单一工作区名称。")
        return path

    def _assembler(self, book_id: str) -> ContextAssembler:
        style = self._config_dir / "style_anchor.md"
        if self.store.workspace_dir is not None:
            book_style = self._book_dir(book_id) / "style_anchor.md"
            if book_style.is_symlink():
                raise ValueError("书章工作区样章须为普通文件。")
            if book_style.is_file():
                style = book_style
        return ContextAssembler(self.store, style)

    def init_book(
        self, book_id: str, brief_path: Path, style_anchor_path: Path
    ) -> StateLedger:
        return self._initialize(_brief_ledger(book_id, brief_path), style_anchor_path)

    def init_book_from_blueprint(
        self, book_id: str, freeze_dir: Path, style_anchor_path: Path
    ) -> StateLedger:
        blueprint, manifest = verify_blueprint_freeze(freeze_dir)
        if book_id != blueprint.book_id:
            raise ValueError("冻结蓝图的 book_id 与待初始化故事不一致。")
        ledger = blueprint_to_initial_ledger(blueprint, manifest)
        return self._initialize(ledger, style_anchor_path, (blueprint, manifest))

    def _initialize(
        self,
        ledger: StateLedger,
        style_anchor_path: Path,
        frozen: tuple[BookBlueprint, FrozenBlueprintManifest] | None = None,
    ) -> StateLedger:
        style = style_anchor_path.read_text(encoding="utf-8-sig")
        if not style.strip():
            raise ValueError("文风样章为空。")
        target = self._book_dir(ledger.book_id) / "style_anchor.md"
        current = self.store.get_ledger(ledger.book_id)
        if current is not None and current.current_chapter > 0:
            raise ValueError("已有入账章节的故事不能重新初始化。")
        if frozen is not None:
            self.store.save_frozen_blueprint(*frozen)
        self.store.save_ledger_snapshot(ledger)
        _atomic_text(target, style)
        return ledger

    def _frontier(self, book_id: str, chapter_no: int) -> StateLedger:
        ledger = self.store.get_ledger(book_id)
        if ledger is None:
            raise LookupError("请先初始化故事账本。")
        if ledger.current_chapter + 1 != chapter_no:
            raise ValueError(
                f"当前待写章节为 {ledger.current_chapter + 1}，收到 {chapter_no}。"
            )
        return ledger

    def plan(self, book_id: str, chapter_no: int) -> ChapterPlan:
        self._frontier(book_id, chapter_no)
        return ConflictPlanner(
            self.store,
            self._client(),
            self._assembler(book_id),
            self._validator,
            self._prompts_dir,
        ).plan_chapter(book_id, chapter_no)

    def _checked_plan(
        self, book_id: str, chapter_no: int, *, reread: bool = False
    ) -> ChapterPlan:
        ledger = self._frontier(book_id, chapter_no)
        saved = self.store.get_latest_plan(book_id, chapter_no)
        if reread:
            path = self._book_dir(book_id) / f"ch{chapter_no:02d}_plan.json"
            if path.is_symlink():
                raise ValueError("规划镜像须为普通文件。")
            plan = ChapterPlan.model_validate_json(
                path.read_bytes().decode("utf-8-sig")
            )
        else:
            plan = saved
        if plan is None:
            raise LookupError("请先生成本章规划。")
        if plan.chapter_no != chapter_no:
            raise ValueError(f"规划章节号必须为 {chapter_no}。")
        expected_mode = None
        expected_payoffs = () if plan == saved else None
        assembled = None
        if plan != saved:
            assembled = self._assembler(book_id).build_planning_context(
                book_id, chapter_no
            )
            if assembled.blueprint_slice is not None:
                expected_mode, expected_payoffs = (
                    assembled.expected_chapter_mode,
                    assembled.expected_payoffs,
                )
        result = self._validator.validate_plan(
            plan,
            ledger,
            expected_mode,
            expected_payoffs=expected_payoffs,
            enforce_scene_coverage=ledger.blueprint_sha256 is not None or plan != saved,
        )
        if not result.passed:
            raise ValueError("\n".join(result.errors))
        if assembled is not None and assembled.previous_committed_prose:
            replays = ContinuityAuditor(
                self.store, self._client(), self._prompts_dir
            ).plan_replay_errors(book_id, plan, assembled.previous_committed_prose)
            if replays:
                raise ValueError("\n".join(replays))
        if reread:
            self.store.load_plan_from_workspace(book_id, chapter_no, expected_plan=plan)
        return plan

    def skeleton(
        self,
        book_id: str,
        chapter_no: int,
        *,
        auto_revise: bool = True,
        reread_plan: bool = False,
        reuse: bool = False,
        review: Callable[[Path], None] | None = None,
    ) -> ChapterSkeleton:
        previous_plan = self.store.get_latest_plan(book_id, chapter_no)
        plan = self._checked_plan(book_id, chapter_no, reread=reread_plan)
        existing = (
            self.store.get_latest_skeleton(book_id, chapter_no) if reuse else None
        )
        reusable = (
            existing is not None
            and previous_plan == plan
            and not skeleton_alignment_errors(plan, existing)
        )
        if reusable and review is None:
            return existing
        client = self._client()
        builder = SkeletonBuilder(
            self.store,
            client,
            self._assembler(book_id),
            ContinuityAuditor(self.store, client, self._prompts_dir),
            self._prompts_dir,
        )
        if not reusable:
            builder.build_skeleton(book_id, chapter_no)
        if review is not None:
            path = self._book_dir(book_id) / f"ch{chapter_no:02d}_skeleton.json"
            review(path)
            if path.is_symlink():
                raise ValueError("骨架镜像须为普通文件。")
            edited = ChapterSkeleton.model_validate_json(
                path.read_text(encoding="utf-8-sig")
            )
            errors = skeleton_alignment_errors(plan, edited)
            if errors:
                raise ValueError("\n".join(errors))
            if edited != self.store.get_latest_skeleton(book_id, chapter_no):
                self.store.load_skeleton_from_workspace(
                    book_id, chapter_no, expected_skeleton=edited
                )
        result, _ = builder.audit_and_revise_skeleton(book_id, chapter_no, auto_revise)
        return result

    @staticmethod
    def _working_text(plan: ChapterPlan, drafts: list[SceneDraft]) -> str | None:
        if [draft.scene_no for draft in drafts] != [
            scene.scene_no for scene in plan.scenes
        ]:
            return None
        if any(draft.stale or not draft.prose.strip() for draft in drafts):
            return None
        return "\n\n".join(draft.prose for draft in drafts)

    def _sync_working(
        self, book_id: str, plan: ChapterPlan, before: list[SceneDraft]
    ) -> None:
        drafts = self.store.get_scene_drafts(book_id, plan.chapter_no)
        if drafts == before:
            return
        raw = self._working_text(plan, drafts)
        status = "drafted" if raw is not None else "planned"
        artifact = self.store.get_chapter_artifact(book_id, plan.chapter_no)
        if (
            artifact is not None
            and artifact.status == status
            and artifact.raw_prose == raw
        ):
            return
        self.store.save_chapter_artifact(
            book_id,
            plan.chapter_no,
            status=status,
            raw_prose=raw,
            expected_drafts=drafts,
        )

    def draft(
        self,
        book_id: str,
        chapter_no: int,
        *,
        reread: bool = True,
        from_scene_no: int = 1,
        use_skeleton: bool = True,
    ) -> list[SceneDraft]:
        plan = self._checked_plan(book_id, chapter_no, reread=reread)
        writer = SceneRelayWriter(
            self.store, self._client(), self._assembler(book_id), self._prompts_dir
        )
        before = self.store.get_scene_drafts(book_id, chapter_no)
        try:
            return writer.draft_chapter(
                book_id,
                chapter_no,
                plan,
                from_scene_no=from_scene_no,
                use_skeleton=use_skeleton,
            )
        finally:
            self._sync_working(book_id, plan, before)

    def patch_scene(
        self,
        book_id: str,
        chapter_no: int,
        scene_no: int,
        instruction: str = "",
        *,
        cascade: bool = False,
    ) -> SceneDraft:
        plan = self._checked_plan(book_id, chapter_no)
        writer = SceneRelayWriter(
            self.store, self._client(), self._assembler(book_id), self._prompts_dir
        )
        before = self.store.get_scene_drafts(book_id, chapter_no)
        try:
            return writer.patch_scene(
                book_id, chapter_no, scene_no, instruction, plan=plan, cascade=cascade
            )
        finally:
            self._sync_working(book_id, plan, before)

    def _repair_critical_issues(
        self,
        book_id: str,
        plan: ChapterPlan,
        drafts: list[SceneDraft],
        writer: SceneRelayWriter,
        critical: list[AuditIssue],
        *,
        use_skeleton: bool = True,
    ) -> AuditRepair:
        repair = AuditRepair()
        grouped: dict[int, list[AuditIssue]] = defaultdict(list)
        for issue in critical:
            scene_no = issue.scene_no
            if scene_no is not None and 1 <= scene_no <= len(drafts):
                grouped[scene_no].append(issue)
            else:
                repair.warnings.append(
                    _repair_warning(issue, "unlocated", "场号无效，未自动修补。")
                )

        ranked = sorted(grouped, key=lambda no: (-len(grouped[no]), no))
        for scene_no in ranked[_AUTO_REPAIR_SCENE_LIMIT:]:
            repair.warnings.extend(
                _repair_warning(issue, "scene_limit", "超出本章自动修补上限。")
                for issue in grouped[scene_no]
            )
        for scene_no in sorted(ranked[:_AUTO_REPAIR_SCENE_LIMIT]):
            issues = grouped[scene_no]
            edits = "\n".join(
                f"- 原文：{issue.excerpt}\n  修订：{issue.suggestion}"
                for issue in issues
            )
            try:
                patched = writer.patch_scene(
                    book_id,
                    plan.chapter_no,
                    scene_no,
                    author_instruction=(
                        "只修补下列连续性问题，保留其他情节和与相邻两场衔接的事实。\n"
                        + edits
                    ),
                    plan=plan,
                    cascade=False,
                    preserve_following=True,
                    use_skeleton=use_skeleton,
                    expected_drafts=drafts,
                )
            except Exception as error:
                repair.warnings.extend(
                    _repair_warning(
                        issue,
                        "following_scene_replay"
                        if isinstance(error, SceneBoundaryReplayError)
                        else "patch_failed",
                        str(error)
                        if isinstance(error, SceneBoundaryReplayError)
                        else f"自动修补失败（{type(error).__name__}）。",
                    )
                    for issue in issues
                )
            else:
                drafts[scene_no - 1] = patched
                repair.auto_patched_scenes.append(scene_no)
        return repair

    def finalize(
        self,
        book_id: str,
        chapter_no: int,
        *,
        auto_repair: bool | None = None,
        use_skeleton: bool = True,
        enable_prose_repair: bool | None = None,
    ) -> StateLedger:
        existing = self.store.get_ledger(book_id, chapter_no)
        artifact = self.store.get_chapter_artifact(book_id, chapter_no)
        if (
            existing is not None
            and chapter_no > 0
            and artifact is not None
            and artifact.status == "committed"
        ):
            self.store.sync_chapter_mirrors(book_id, chapter_no)
            return self._record_pacing(
                existing, self.store.get_latest_plan(book_id, chapter_no)
            )
        plan = self._checked_plan(book_id, chapter_no)
        prior = self._frontier(book_id, chapter_no)
        drafts = self.store.get_scene_drafts(book_id, chapter_no)
        raw = self._working_text(plan, drafts)
        if raw is None:
            raise ValueError("请先补齐本章全部场景并重写已失效草稿。")
        client = self._client()
        auditor = ContinuityAuditor(self.store, client, self._prompts_dir)
        skeleton = (
            self.store.get_latest_skeleton(book_id, chapter_no)
            if use_skeleton
            else None
        )
        if enable_prose_repair is None:
            enable_prose_repair = (
                auto_repair if auto_repair is not None else skeleton is None
            )
        repair = None
        reused_audit = (
            artifact is not None
            and artifact.status == "drafted"
            and artifact.raw_prose == raw
            and artifact.auto_repair is not None
        )
        if reused_audit:
            issues, repair = artifact.audit_issues, artifact.auto_repair
        else:
            issues = auditor.audit(
                book_id,
                plan,
                prior,
                _audit_prose(drafts),
                final_check=skeleton is not None,
            )
        critical = [
            issue
            for issue in issues
            if issue.severity == "critical_continuity"
            and issue.category != "pov_boundary"
        ]
        repair_attempted = repair is not None and bool(
            repair.auto_patched_scenes or repair.warnings
        )
        repairing = enable_prose_repair and bool(critical) and not repair_attempted
        if repairing:
            writer = SceneRelayWriter(
                self.store, client, self._assembler(book_id), self._prompts_dir
            )
            repair = self._repair_critical_issues(
                book_id, plan, drafts, writer, critical, use_skeleton=use_skeleton
            )
            if repair.auto_patched_scenes:
                raw = "\n\n".join(draft.prose for draft in drafts)
                if skeleton is None:
                    residual = auditor.audit(book_id, plan, prior, _audit_prose(drafts))
                    repair.warnings.extend(
                        _repair_warning(
                            issue,
                            "boundary_replay"
                            if issue.category == "boundary_replay"
                            else "residual",
                            "修补后仍有连续性问题。",
                        )
                        if issue.severity == "critical_continuity"
                        else issue
                        for issue in residual
                        if issue.severity != "info"
                    )
        if repair is None and skeleton is not None:
            repair = AuditRepair()
        if repair is not None and (not reused_audit or repairing):
            try:
                self.store.save_chapter_artifact(
                    book_id,
                    chapter_no,
                    status="drafted",
                    raw_prose=raw,
                    audit_issues=issues,
                    auto_repair=repair,
                    expected_drafts=drafts,
                )
            except (OSError, SceneDraftConflictError) as error:
                repair.warnings.append(
                    AuditIssue(
                        severity="warn",
                        category="repair_checkpoint",
                        excerpt="",
                        suggestion=f"未能同步修补工作稿（{type(error).__name__}）。",
                    )
                )
        boundary_issues = chapter_boundary_replays(drafts)
        editorial_issues = [*boundary_issues]
        editorial_issues.extend(
            issue
            for issue in issues
            if issue.category == "pov_boundary"
            or skeleton is not None
            or repair is None
            or not repair.auto_patched_scenes
        )
        if repair is not None:
            editorial_issues.extend(repair.warnings)
        warnings = [issue for issue in editorial_issues if issue.severity != "info"]
        final = ProsePolisher(self.store, client, self._prompts_dir).polish(
            book_id,
            plan,
            raw,
            residual_warnings=warnings,
        )
        ledger = StateDeltaExtractor(
            self.store, client, self._prompts_dir
        ).extract_and_commit(
            book_id,
            plan,
            final,
            raw_prose=raw,
            audit_issues=[*issues, *boundary_issues],
            auto_repair=repair,
            expected_drafts=drafts,
            expected_ledger=prior,
        )
        return self._record_pacing(ledger, plan)

    def _record_pacing(
        self, ledger: StateLedger, plan: ChapterPlan | None
    ) -> StateLedger:
        chapter_no = ledger.current_chapter
        if plan is None or any(
            item.chapter_no == chapter_no for item in ledger.pacing_history
        ):
            return ledger
        blueprint = frozen_blueprint_for_ledger(self.store, ledger)
        observation = PacingObserver(blueprint).observe_chapter(
            chapter_no, plan, ledger
        )
        return self.store.append_pacing_observation(ledger, observation)

    def rollback(self, book_id: str, chapter_no: int) -> StateLedger:
        ledger = self.store.get_ledger(book_id, chapter_no)
        if ledger is None:
            raise LookupError(f"找不到第 {chapter_no} 章快照。")
        self.store.rollback_to_chapter(book_id, chapter_no)
        return ledger

    def export_book(
        self,
        book_id: str,
        out_dir: Path,
        *,
        accepted_workspaces: Path | None = None,
    ) -> Path:
        ledger = self.store.get_ledger(book_id)
        if ledger is None:
            raise LookupError(f"找不到 {book_id} 的账本。")
        manuscript = [f"# {book_id}"]
        accepted = (
            _read_accepted_rows(accepted_workspaces, book_id)
            if accepted_workspaces is not None
            else {}
        )
        rows: list[dict] = []
        candidate_files: dict[str, str] = {}
        for chapter_no in range(1, ledger.current_chapter + 1):
            plan = self.store.get_latest_plan(book_id, chapter_no)
            artifact = self.store.get_chapter_artifact(book_id, chapter_no)
            if (
                plan is None
                or artifact is None
                or artifact.status != "committed"
                or not artifact.polished_prose
            ):
                raise ValueError(f"第 {chapter_no} 章缺少已入账的规划或终稿。")
            prose = artifact.polished_prose
            filename = f"chapter-{chapter_no}-candidate.txt"
            manuscript.append(
                f"## 第 {chapter_no} 章　{plan.title_candidate}\n\n{strip_leading_chapter_headings(prose)}"
            )
            candidate_files[filename] = prose
            if chapter_no in accepted:
                accepted_prose, row = accepted[chapter_no]
                if accepted_prose != prose:
                    raise ValueError(f"第 {chapter_no} 章 V2 终稿与验收正文不一致。")
            else:
                row = {
                    "book_id": book_id,
                    "chapter_number": chapter_no,
                    "acceptance": None,
                    "run": {
                        "command": {
                            "chapter_plan_content_hash": text_digest(
                                plan.model_dump_json()
                            )
                        }
                    },
                    "v2_commit": {
                        "status": artifact.status,
                        "candidate_file": filename,
                        "content_hash": text_digest(prose),
                        "audit_issues": [
                            issue.model_dump(mode="json")
                            for issue in artifact.audit_issues
                        ],
                        "auto_repair": (
                            artifact.auto_repair.model_dump(mode="json")
                            if artifact.auto_repair is not None
                            else None
                        ),
                    },
                }
            rows.append(row)
        for filename, prose in candidate_files.items():
            _atomic_text(out_dir / filename, prose)
        _atomic_text(
            out_dir / "chapter-workspaces.json", json.dumps(rows, indent=2) + "\n"
        )
        path = out_dir / "manuscript.md"
        _atomic_text(path, "\n\n".join(manuscript) + "\n")
        return path


def _read_accepted_rows(path: Path, book_id: str) -> dict[int, tuple[str, dict]]:
    workspaces = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(workspaces, list):
        raise ValueError("验收工作区导出须为 JSON 数组。")
    result: dict[int, tuple[str, dict]] = {}
    for row in workspaces:
        if not isinstance(row, dict):
            raise ValueError("验收工作区条目须为 JSON 对象。")
        acceptance = row.get("acceptance")
        if row.get("book_id") != book_id or not isinstance(acceptance, dict):
            continue
        if acceptance.get("status") != "COMMITTED":
            continue
        try:
            resolved = resolve_accepted_manuscript(row)
            prose = resolved["candidate"]["content"]["text"]
            chapter_no = acceptance["accepted_through_chapter"]
            plan_hash = row["run"]["command"]["chapter_plan_content_hash"]
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            raise ValueError("导入的章节验收证据无法校验。") from error
        if (
            type(chapter_no) is not int
            or chapter_no < 1
            or not isinstance(prose, str)
            or not plan_hash
        ):
            raise ValueError("验收工作区缺少有效章节号、规划哈希或正文。")
        if chapter_no in result and result[chapter_no] != (prose, row):
            raise ValueError(f"第 {chapter_no} 章存在冲突的验收工作区记录。")
        result[chapter_no] = prose, row
    return result
