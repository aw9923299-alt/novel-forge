"""INVARIANT: Only validated locked IR can enter the existing V2 rendering path."""

import json
import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path

from novel_forge.v2.context_assembler import ContextAssembler, extract_tail_prose
from novel_forge.v2.dual_editor import (
    ContinuityAuditor,
    ProsePolisher,
    strip_leading_chapter_headings,
)
from novel_forge.v2.llm_port import LLMClient
from novel_forge.v2.prompts import DEFAULT_CONFIG as V2_CONFIG
from novel_forge.v2.models import (
    CLOSURE_MODES,
    AuditIssue,
    BookBlueprint,
    ChapterArtifact,
    ChapterPlan,
    StateLedger,
    SceneDraft,
)
from novel_forge.v2.relay_writer import SceneRelayWriter
from novel_forge.v2.storage import StoryStore

from .blueprint_bridge import blueprint_truth_windows
from .checkpoints import (
    RunCheckpoint,
    artifact_has_final_text_hash,
    chapter_ir_digest,
    final_text_hash,
    stage_route,
)
from .commit_coordinator import commit_rendered_chapter, confirm_legacy_rendered_chapter
from .director_gate import LockRejectedError, _atomic_text
from .lowering import (
    WriterTruthMask,
    actor_status_anchors,
    derive_v2_entity_events,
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
from .preflight import PreflightRejectedError, run_prelock_preflight
from .prompting import DEFAULT_PROMPTS
from .storage import RevisionConflictError, VNextStore
from .training_archive import (
    SkeletonProsePair,
    _archive_lock,
    write_training_shard,
)
from .world_engine import WorldReplayEngine


class ChapterNotLockedError(ValueError):
    pass


class Pass4RenderReport(Contract):
    volume_ast: VolumeAST
    rendered_chapters: list[int]
    output_paths: list[Path]
    training_pairs_written: int


@dataclass
class _SceneResult:
    draft: SceneDraft
    polished: SceneDraft
    manifest: dict


class _RequestReady(Exception):
    """Stop a read-only V2 prompt preparation before dispatch."""


class _PromptProbe:
    def complete(self, system, user, **options):
        self.visible = {"system": system, "user": user}
        raise _RequestReady()


class _ProbeStore:
    def __init__(self, authority):
        self.authority = authority

    def __getattr__(self, name):
        return getattr(self.authority, name)

    def record_llm_trace(self, *args, **options):
        # Preparing an existing V2 request does not contact a provider.
        pass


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
    def __init__(self, store, llm, blueprint):
        super().__init__(
            _EffectiveBlueprintStore(store, blueprint), llm, prompts_dir=DEFAULT_PROMPTS
        )
        self.reviewer = ContinuityAuditor(store, llm, DEFAULT_PROMPTS)

    def _review(self, book_id, chapter_no, *, system, retry_system, **kwargs):
        # INVARIANT: A truncated reply must be retried against the same severity rubric.
        return self.reviewer._review(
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


@dataclass(frozen=True)
class _BlueprintBinding:
    blueprint_sha256: str


class _EffectiveBlueprintStore:
    def __init__(self, store, blueprint):
        self.store, self.blueprint = store, blueprint

    def __getattr__(self, name):
        return getattr(self.store, name)

    def get_latest_frozen_blueprint(self, book_id, *, blueprint_sha256=None):
        record = self.store.get_latest_frozen_blueprint(
            book_id, blueprint_sha256=blueprint_sha256
        )
        binding = (
            record[1]
            if record
            else _BlueprintBinding(
                canonical_sha256(self.blueprint.model_dump(mode="json"))
            )
        )
        return self.blueprint, binding

    def get_volume_arc_freezes(self, book_id):
        return []  # The VolumeContext has already applied the freezes through this volume.


class _WriterStore(_EffectiveBlueprintStore):
    def __init__(self, store, writer_blueprint, mask):
        super().__init__(store, writer_blueprint)
        self.mask = mask

    def get_ledger(self, book_id, chapter_no=None):
        ledger = self.store.get_ledger(book_id, chapter_no)
        return self.mask.ledger(ledger) if ledger is not None else None


class _WriterContext(ContextAssembler):
    def __init__(
        self, store: _WriterStore, style_anchor_path, entry, upstream, downstream
    ):
        super().__init__(store, style_anchor_path)
        self.mask = store.mask
        self.entry = self.mask.ledger(entry)
        self.upstream, self.downstream = upstream, downstream

    def _chapter_ledger(self, book_id, chapter_no):
        return self.entry

    def build_scene_context(
        self, book_id, chapter_no, plan, scene_no, prev_scene_prose, next_scene_head
    ):
        context = super().build_scene_context(
            book_id,
            chapter_no,
            plan,
            scene_no,
            self.mask.text(self.upstream),
            self.mask.text(self.downstream),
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
    def __init__(self, llm: LLMClient, mask: WriterTruthMask, admitted=None):
        self.llm, self.mask, self.admitted = llm, mask, admitted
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
        if options.get("stage") == "scene_writing":
            # The initial forward relay depends only on committed upstream scenes.
            # Keep the boundary instruction stable if a future scene is revised.
            user = re.sub(
                r"<next_scene_skeleton>.*?</next_scene_skeleton>",
                "<next_scene_skeleton>仅完成本场已锁定的转折和退场状态。</next_scene_skeleton>",
                user,
                flags=re.DOTALL,
            )
        self.visible = {
            "system": self.mask.redact_literals(system),
            "user": self.mask.redact_literals(user),
        }
        response = self.llm.complete(
            self.visible["system"], self.visible["user"], **options
        )
        if self.admitted is not None:
            self.admitted(self.visible, response.text)
        return response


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
        frozen = self.v2.get_latest_frozen_blueprint(world.book_id)
        return world_state_to_v2_ledger(
            world,
            director,
            self.blueprint,
            blueprint_sha256=frozen[1].blueprint_sha256 if frozen else None,
        )

    def render(
        self,
        ast: VolumeAST,
        base: WorldState,
        director: DirectorState,
        chapter_nos: list[int] | None = None,
        style_anchor_path: Path | None = None,
        archive_training_pairs: bool = True,
        *,
        resume: bool = True,
        rebuild_exports: bool = False,
    ) -> Pass4RenderReport:
        if rebuild_exports:
            return self.rebuild_exports(ast, chapter_nos, archive_training_pairs)
        chapters = {ch.chapter_no: ch for ch in ast.chapters}
        selected = (
            sorted(set(chapter_nos)) if chapter_nos is not None else list(chapters)
        )
        if set(selected) - chapters.keys():
            raise ChapterNotLockedError("unknown render chapter")
        ready = {"RENDERED_PROSE", "PUBLISHED_FROZEN"}
        if chapter_nos is not None and any(
            chapters[n].lifecycle not in ready | {"LOCKED_IR"} for n in selected
        ):
            raise ChapterNotLockedError("chapters must be LOCKED_IR before render")
        targets = [n for n in selected if chapters[n].lifecycle == "LOCKED_IR"]
        pending = [n for n in chapters if chapters[n].lifecycle not in ready]
        if targets != pending[: len(targets)]:
            raise ChapterNotLockedError(
                "render targets must advance the V2 chapter frontier in order"
            )
        replay = WorldReplayEngine.replay_volume(base, ast, self.blueprint)
        if not replay.is_clean:
            raise LockRejectedError(replay)
        directory = self._directory(ast)
        directory.mkdir(parents=True, exist_ok=True)
        paths, created = [], 0
        with _archive_lock(directory / ".render.lock"):
            if self.vnext.get_volume_ast(ast.book_id, ast.volume_no) != ast:
                raise RevisionConflictError(
                    "selected render revision is no longer current"
                )
            # Historical locked revisions can predate the lock-time gate. Recheck every
            # still-unwritten target together, before any writer or polisher can run.
            writable = {
                number
                for number in targets
                if (artifact := self.v2.get_chapter_artifact(ast.book_id, number))
                is None
                or artifact.status != "committed"
            }
            if writable:
                preflight = run_prelock_preflight(
                    ast, base, self.blueprint, writable, replay_report=replay
                )
                if preflight.status != "PASS":
                    raise PreflightRejectedError(preflight)
            current = ast
            world = base.model_copy(deep=True)
            windows = blueprint_truth_windows(self.blueprint)
            for chapter in ast.chapters:
                number = chapter.chapter_no
                if number in selected and chapter.lifecycle in ready:
                    _, shards = self._materialize(
                        current, chapter, directory, archive_training_pairs, False
                    )
                    created += shards
                if not targets or number > targets[-1]:
                    continue
                before = world.model_copy(deep=True)
                entries = {}
                issues = WorldReplayEngine._replay_chapter(
                    world, chapter, windows, True, scene_entries=entries
                )
                if issues:
                    raise RevisionConflictError(
                        "chapter replay no longer agrees with volume evidence"
                    )
                if number not in targets:
                    continue
                current = self._render_chapter(
                    current,
                    chapter,
                    base,
                    before,
                    world,
                    entries,
                    director,
                    style_anchor_path,
                    resume,
                    archive_training_pairs,
                    permit_new_render=number in writable,
                )
                path, shards = self._materialize(
                    current, chapter, directory, archive_training_pairs, False
                )
                paths.append(path)
                created += shards
        return Pass4RenderReport(
            volume_ast=current,
            rendered_chapters=targets,
            output_paths=paths,
            training_pairs_written=created,
        )

    def rebuild_exports(self, ast, chapter_nos=None, archive_training_pairs=True):
        """Reproduce immutable committed artifacts using only their stored evidence."""
        chapters = {
            ch.chapter_no: ch
            for ch in ast.chapters
            if ch.lifecycle in {"RENDERED_PROSE", "PUBLISHED_FROZEN"}
        }
        selected = sorted(chapters if chapter_nos is None else set(chapter_nos))
        if not set(selected) <= chapters.keys():
            raise ChapterNotLockedError(
                "the requested chapter has no committed exports"
            )
        directory = self._directory(ast)
        directory.mkdir(parents=True, exist_ok=True)
        outputs, count = [], 0
        with _archive_lock(directory / ".render.lock"):
            if self.vnext.get_volume_ast(ast.book_id, ast.volume_no) != ast:
                raise RevisionConflictError(
                    "selected export revision is no longer current"
                )
            for n in selected:
                path, created = self._materialize(
                    ast, chapters[n], directory, archive_training_pairs, True
                )
                count += created
                outputs.append(path)
        return Pass4RenderReport(
            volume_ast=ast,
            rendered_chapters=[],
            output_paths=outputs,
            training_pairs_written=count,
        )

    def _materialize(self, ast, chapter, directory, archive, rebuilding):
        n = chapter.chapter_no
        book = ast.book_id
        artifact = self.v2.get_chapter_artifact(book, n)
        manifests = ast.roadmap.get("commit_manifest", {})
        manifest = manifests.get(str(n))
        if (
            artifact is None
            or artifact.status != "committed"
            or not artifact.polished_prose
        ):
            raise RevisionConflictError(f"chapter {n} lacks matching V2 final prose")
        final = artifact.polished_prose
        if ast.roadmap.get("rendered_chapters", {}).get(str(n)) != canonical_sha256(
            final
        ):
            raise RevisionConflictError(
                "V2 final prose differs from the volume manifest"
            )
        path = directory / f"ch{n:02d}_final.md"
        if manifest is not None:
            cp = self.vnext.get_checkpoint(book, ast.volume_no, "pass4_commit", str(n))
            if (
                cp is None
                or cp.status != "COMPLETED"
                or cp.input_digest != manifest["input_digest"]
                or not artifact_has_final_text_hash(artifact)
                or cp.output_digest != manifest["final_text_hash"]
                or cp.payload_refs_json.get("manifest_digest")
                != canonical_sha256(manifest)
                or final_text_hash(final) != manifest["final_text_hash"]
                or chapter_ir_digest(chapter) != manifest["chapter_ir_digest"]
            ):
                raise RevisionConflictError("render commit evidence no longer matches")
        self.v2.sync_chapter_mirrors(book, n)
        _write_if_changed(path, final.rstrip() + "\n")
        if manifest is None:
            if rebuilding and archive:
                raise RevisionConflictError(
                    f"legacy chapter {n} has no per-scene writer input or polished version evidence"
                )
            return path, 0
        receipt = directory / f"ch{n:02d}_receipt.json"
        summary = {
            **manifest,
            "scenes": [
                {k: v for k, v in row.items() if k != "writer_input"}
                for row in manifest["scenes"]
            ],
        }
        _write_if_changed(
            receipt,
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        )
        count = 0
        if archive and manifest["archive_training_pairs"]:
            contracts = {s.scene_no: s for s in chapter.scenes}
            manifest_hash = canonical_sha256(manifest)
            for data in manifest["scenes"]:
                sc = data["scene_no"]
                draft = self.v2.get_scene_draft(book, n, sc, data["polished_version"])
                if not draft or final_text_hash(draft.prose) != data["polished_hash"]:
                    raise RevisionConflictError(
                        "committed polished scene differs from its manifest"
                    )
                if canonical_sha256(data["writer_input"]) != data["writer_input_hash"]:
                    raise RevisionConflictError(
                        "committed writer input differs from its manifest"
                    )
                scene = contracts[sc]
                if (
                    canonical_sha256(scene.model_dump(mode="json"))
                    != data["scene_contract_hash"]
                ):
                    raise RevisionConflictError(
                        "scene contract differs from the commit manifest"
                    )
                pair = SkeletonProsePair(
                    schema_version=2,
                    book_id=book,
                    volume_no=ast.volume_no,
                    chapter_no=n,
                    scene_no=sc,
                    scene_ir_json=scene.model_dump(mode="json"),
                    generated_prose=draft.prose,
                    world_slice_summary=data["world_slice_summary"],
                    entry_state_hash=data["entry_state_hash"],
                    writer_input_hash=data["writer_input_hash"],
                    writer_input=data["writer_input"],
                    scene_contract_hash=data["scene_contract_hash"],
                    commit_manifest_hash=manifest_hash,
                    quality_tags=[
                        "locked-ir",
                        "v2-final",
                        *data.get("source_tags", []),
                    ],
                )
                book_dir = self.workspace / book
                target = (
                    book_dir
                    / "training_shards"
                    / f"vol{ast.volume_no:02d}"
                    / f"ch{n:02d}_s{sc:02d}.json"
                )
                existed = target.is_file()
                write_training_shard(book_dir, pair)
                count += int(not existed)
        return path, count

    def _finish_legacy_commit(
        self, ast, chapter, base, previous, ledger, artifact, style
    ):
        # v3.2 wrote V2 first and persisted this receipt before committing it.
        # Only advance the old IR marker after validating that original evidence.
        directory = self._directory(ast)
        receipt = directory / f"ch{chapter.chapter_no:02d}_receipt.json"
        if not receipt.is_file():
            raise RevisionConflictError(
                "legacy V2 commit is missing its v3.2 render receipt"
            )
        old = json.loads(receipt.read_bytes())
        plan, skeleton = chapter_ir_to_v2_plan_and_skeleton(chapter)
        mask = WriterTruthMask(self.blueprint, chapter)
        expected = canonical_sha256(
            {
                "chapter": chapter.model_dump(mode="json"),
                "before": previous.model_dump(mode="json", exclude={"volume_arc_goal"}),
                "after": ledger.model_dump(mode="json"),
                "writer_plan": mask.model(plan).model_dump(mode="json"),
                "writer_skeleton": mask.model(skeleton).model_dump(mode="json"),
                "style_sha256": canonical_sha256(style.read_text(encoding="utf-8"))
                if style
                else None,
            }
        )
        book, number = ast.book_id, chapter.chapter_no
        drafts = self.v2.get_scene_drafts(book, number)
        numbers = [str(scene.scene_no) for scene in chapter.scenes]
        final_scenes = old.get("scene_prose", {})
        heading = (
            f"# 第 {number} 章"
            + (
                " " + plan.title_candidate.strip()
                if plan.title_candidate.strip()
                else ""
            )
            + "\n\n"
        )
        if (
            old.get("input_sha256") != expected
            or ChapterArtifact.model_validate(old["artifact"]) != artifact
            or self.v2.get_ledger(book, number) != ledger
            or self.v2.get_ledger(book, number - 1) != previous
            or {str(d.scene_no): d.version for d in drafts} != old.get("draft_versions")
            or any(d.stale for d in drafts)
            or set(numbers) != set(final_scenes)
            or artifact.raw_prose != "\n\n".join(d.prose for d in drafts)
            or artifact.polished_prose
            != heading + "\n\n".join(final_scenes[n] for n in numbers)
        ):
            raise RevisionConflictError(
                "legacy V2 commit differs from the v3.2 render receipt"
            )
        revision = ast.model_copy(deep=True)
        next(
            c for c in revision.chapters if c.chapter_no == number
        ).lifecycle = "RENDERED_PROSE"
        revision.ast_revision += 1
        revision.roadmap.setdefault("rendered_chapters", {})[str(number)] = (
            canonical_sha256(artifact.polished_prose)
        )
        report = WorldReplayEngine.replay_volume(base, revision, self.blueprint)
        return confirm_legacy_rendered_chapter(
            self.vnext,
            self.v2,
            expected=ast,
            revision=revision,
            replay=report,
            previous=previous,
            ledger=ledger,
            artifact=artifact,
            expected_drafts=drafts,
        )

    def _render_chapter(
        self,
        ast,
        chapter,
        base,
        before,
        after,
        entries,
        director,
        style,
        resume,
        archive,
        *,
        permit_new_render,
    ):
        number, book = chapter.chapter_no, ast.book_id
        previous, ledger = self._ledger(before, director), self._ledger(after, director)
        committed = self.v2.get_chapter_artifact(book, number)
        if committed is not None and committed.status == "committed":
            return self._finish_legacy_commit(
                ast, chapter, base, previous, ledger, committed, style
            )
        if not permit_new_render:
            raise RevisionConflictError(
                "legacy commit disappeared after preflight; reload the volume"
            )
        frontier = self.v2.get_ledger(book)
        if frontier is None and previous.current_chapter == 0:
            self.v2.save_ledger_snapshot(previous)
            committed = self.v2.get_chapter_artifact(book, number)
        if committed is not None and committed.status == "committed":
            return self._finish_legacy_commit(
                ast, chapter, base, previous, ledger, committed, style
            )
        frontier = self.v2.get_ledger(book)
        if frontier is None or frontier != previous:
            raise RevisionConflictError(
                "V2 ledger frontier differs from the exact chapter entry world"
            )
        plan, skeleton = chapter_ir_to_v2_plan_and_skeleton(chapter)
        mask = WriterTruthMask(self.blueprint, chapter)
        plan, skeleton = mask.model(plan), mask.model(skeleton)
        existing = self.v2.get_latest_plan(book, number)
        if existing != plan:
            self.v2.save_plan(book, plan, human_approved=True)
        stored_skeleton = self.v2.get_latest_skeleton(book, number)
        if not stored_skeleton or stored_skeleton.model_dump(
            exclude={"version"}
        ) != skeleton.model_dump(exclude={"version"}):
            self.v2.save_skeleton(
                book,
                number,
                skeleton,
                expected_version=stored_skeleton.version if stored_skeleton else 0,
            )
        skeleton = self.v2.get_latest_skeleton(book, number)
        baseline = ast.roadmap.get("parent_volume_commit_digest") or canonical_sha256(
            base.model_dump(mode="json")
        )
        prior_commit = ast.roadmap.get("commit_manifest", {}).get(str(number - 1))
        if prior_commit:
            baseline = canonical_sha256(prior_commit)
        work = _ChapterWork(
            self,
            ast,
            chapter,
            previous,
            entries,
            director,
            style,
            mask,
            plan,
            skeleton,
            baseline,
            resume,
        )
        results, issues, audit_hash = work.run()
        title = plan.title_candidate.strip()
        heading = f"# 第 {number} 章" + (" " + title if title else "") + "\n\n"
        final = heading + "\n\n".join(r.polished.prose for r in results)
        artifact = ChapterArtifact(
            status="committed",
            raw_prose="\n\n".join(r.draft.prose for r in results),
            polished_prose=final,
            audit_issues=issues,
        )
        commit_digest = canonical_sha256(
            {
                "chapter_ir_digest": chapter_ir_digest(chapter),
                "entry": canonical_sha256(previous.model_dump(mode="json")),
                "exit": canonical_sha256(ledger.model_dump(mode="json")),
                "audit": audit_hash,
                "scenes": [r.manifest for r in results],
                "base": baseline,
                "effective_blueprint_digest": work.blueprint_digest,
            }
        )
        manifest = {
            "input_digest": commit_digest,
            "chapter_ir_digest": chapter_ir_digest(chapter),
            "final_text_hash": final_text_hash(final),
            "scenes": [r.manifest for r in results],
            "book_id": book,
            "volume_no": ast.volume_no,
            "chapter_no": number,
            "archive_training_pairs": archive,
        }
        revision = ast.model_copy(deep=True)
        next(
            c for c in revision.chapters if c.chapter_no == number
        ).lifecycle = "RENDERED_PROSE"
        revision.ast_revision += 1
        revision.roadmap.setdefault("rendered_chapters", {})[str(number)] = (
            canonical_sha256(final)
        )
        revision.roadmap.setdefault("commit_manifest", {})[str(number)] = manifest
        watermark = revision.roadmap.get("entity_index_watermark", 0)
        revision.roadmap["entity_index_watermark"] = (
            number if watermark == number - 1 else watermark
        )
        evidence = WorldReplayEngine.replay_volume(base, revision, self.blueprint)
        cp = work.checkpoint(
            "pass4_commit",
            str(number),
            commit_digest,
            final_text_hash(final),
            {"manifest_digest": canonical_sha256(manifest)},
        )
        expected_drafts = self.v2.get_scene_drafts(book, number)
        if expected_drafts != [r.polished for r in results]:
            raise RevisionConflictError(
                "current V2 scene drafts differ from audited scene versions"
            )
        return commit_rendered_chapter(
            self.vnext,
            self.v2,
            expected=ast,
            revision=revision,
            replay=evidence,
            previous=frontier,
            ledger=ledger,
            artifact=artifact,
            expected_drafts=expected_drafts,
            entity_events=derive_v2_entity_events(
                chapter, chapter.ordered_events(), final, world_state=after
            ),
            checkpoint=cp,
        )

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


def _write_if_changed(path: Path, content: str) -> None:
    if not path.is_file() or path.read_bytes() != content.encode():
        _atomic_text(path, content)


class _ChapterWork:
    """Resolve each expensive stage against the exact V2 request before making a paid call."""

    def __init__(
        self,
        renderer,
        ast,
        chapter,
        previous,
        entries,
        director,
        style,
        mask,
        plan,
        skeleton,
        base_digest,
        resume,
    ):
        self.renderer, self.ast, self.chapter = renderer, ast, chapter
        self.previous, self.entries, self.director = previous, entries, director
        self.style, self.mask, self.plan, self.skeleton = style, mask, plan, skeleton
        self.base_digest, self.resume = base_digest, resume
        self.book, self.number = ast.book_id, chapter.chapter_no
        self.story, self.store, self.llm = renderer.v2, renderer.vnext, renderer.llm
        self.blueprint_digest = canonical_sha256(
            renderer.blueprint.model_dump(mode="json")
        )
        self.style_hash = final_text_hash(
            (style or V2_CONFIG / "style_anchor.md").read_text(encoding="utf-8-sig")
        )
        self.writer_store = _WriterStore(
            self.story, mask.blueprint(renderer.blueprint), mask
        )

        # V2 also accepts edits outside Pass 4. Separate those revisions from
        # model outputs (including outputs written just before an interruption).
        self.claimed_outputs = set()
        self.external_sources = {}
        existing_receipts = (
            self.store.list_checkpoints(self.book, self.ast.volume_no, "pass4_scene")
            if self.story.get_scene_drafts(self.book, self.number)
            else ()
        )
        for cp in existing_receipts:
            parts = cp.unit_id.split(":")
            if (
                len(parts) != 4
                or parts[0] != str(self.number)
                or not parts[1].isdigit()
            ):
                continue
            scene_no = int(parts[1])
            ref = cp.payload_refs_json
            if cp.output_digest:
                self.claimed_outputs.add(
                    (scene_no, ref.get("version"), cp.output_digest)
                )
            if parts[2:] == ["0", "prose_polishing"] and "external_v2_source" in ref:
                self.external_sources[scene_no] = ref["external_v2_source"]

    def _external_source(self, n, latest):
        if latest is None:
            return None
        signature = (n, latest.version, final_text_hash(latest.prose))
        if signature not in self.claimed_outputs:
            return latest
        ref = self.external_sources.get(n)
        if ref is None:
            return None
        original = self.story.get_scene_draft(self.book, self.number, n, ref["version"])
        if original is None or final_text_hash(original.prose) != ref["prose_hash"]:
            raise RevisionConflictError(
                "external V2 source version no longer matches its receipt"
            )
        return original

    def checkpoint(
        self,
        phase,
        unit,
        digest,
        output_hash,
        refs=None,
        payload=None,
        *,
        status="COMPLETED",
    ):
        return RunCheckpoint(
            run_key=f"{self.book}:{self.ast.volume_no}",
            book_id=self.book,
            volume_no=self.ast.volume_no,
            phase=phase,
            unit_id=unit,
            input_digest=digest,
            base_commit_digest=self.base_digest,
            effective_blueprint_digest=self.blueprint_digest,
            stage_version="v3.3-render-1",
            payload_refs_json=refs or {},
            bounded_payload_json=payload or {},
            output_digest=output_hash,
            status=status,
        )

    def _cached(self, phase, unit, digest, statuses=("COMPLETED",)):
        cp = self.store.get_checkpoint(self.book, self.ast.volume_no, phase, unit)
        if (
            self.resume
            and cp is not None
            and cp.status in statuses
            and cp.input_digest == digest
            and cp.base_commit_digest == self.base_digest
            and cp.effective_blueprint_digest == self.blueprint_digest
            and cp.stage_version == "v3.3-render-1"
        ):
            return cp
        return None

    def _visible_request(self, execute):
        probe = _PromptProbe()
        try:
            execute(_ProbeStore(self.story), _WriterPort(probe, self.mask))
        except _RequestReady:
            return probe.visible
        raise RuntimeError("V2 prompt preparation unexpectedly completed")

    def _stage(self, scene, round_no, stage, deps, execute):
        unit = f"{self.number}:{scene.scene_no}:{round_no}:{stage}"
        visible = self._visible_request(execute)
        visible_hash = canonical_sha256(visible)
        digest = canonical_sha256(
            {
                "visible_input": visible_hash,
                "scene_contract_hash": deps["scene_contract_hash"],
                "entry_state_hash": deps["entry_state_hash"],
                "upstream": deps["upstream"],
                "source": deps["source"],
                "external_v2_source": deps.get("external_v2_source"),
                "version": "v3.3-render-1",
                "blueprint": self.blueprint_digest,
                "base": self.base_digest,
                "route": stage_route(self.llm, stage),
                "style": self.style_hash,
            }
        )
        cp = self._cached("pass4_scene", unit, digest, ("IN_PROGRESS", "COMPLETED"))
        if cp and cp.output_digest:
            ref = cp.payload_refs_json
            saved = self.story.get_scene_draft(
                self.book, self.number, scene.scene_no, ref["version"]
            )
            if saved and final_text_hash(saved.prose) == cp.output_digest:
                if saved.stale and stage == "prose_polishing":
                    # V2 invalidates all latest drafts on any skeleton change. A
                    # matching scene-level digest revalidates this prefix without
                    # reissuing a writer/polisher request.
                    saved = self.story.save_scene_draft(
                        self.book,
                        self.number,
                        scene.scene_no,
                        saved.prose,
                        expected_drafts=self.story.get_scene_drafts(
                            self.book, self.number
                        ),
                        expected_skeleton=self.skeleton,
                    )
                    ref = {**ref, "version": saved.version}
                    cp = cp.model_copy(
                        update={"status": "IN_PROGRESS", "payload_refs_json": ref}
                    )
                    self.store.save_checkpoint(cp)
                if cp.status == "IN_PROGRESS":
                    self.store.save_checkpoint(
                        cp.model_copy(update={"status": "COMPLETED"})
                    )
                return saved, visible_hash, visible
        latest = self.story.get_scene_draft(self.book, self.number, scene.scene_no)
        version = latest.version + 1 if latest else 1
        descriptor = {
            "stage": stage,
            "system_hash": final_text_hash(visible["system"]),
            "user_hash": final_text_hash(visible["user"]),
            "route": stage_route(self.llm, stage),
        }
        refs = {
            "version": version,
            "writer_input_hash": visible_hash,
            "writer_input": descriptor,
        }
        if "external_v2_source" in deps:
            refs["external_v2_source"] = deps["external_v2_source"]
        started = self.checkpoint(
            "pass4_scene", unit, digest, "", refs, status="IN_PROGRESS"
        )
        self.store.save_checkpoint(started)

        def admit_response(dispatched, response):
            if dispatched != visible:
                raise RevisionConflictError("writer context changed before dispatch")
            output = (
                strip_leading_chapter_headings(response)
                if stage == "prose_polishing"
                else response
            )
            # Bind the candidate to the next V2 version before the V2 write. A crash
            # after that write can then complete the receipt after verifying its bytes.
            self.store.save_checkpoint(
                started.model_copy(update={"output_digest": final_text_hash(output)})
            )

        port = _WriterPort(self.llm, self.mask, admit_response)
        result = execute(self.story, port)
        if result.version != version:
            raise RevisionConflictError("V2 scene version advanced outside the render")
        cp = self.checkpoint(
            "pass4_scene", unit, digest, final_text_hash(result.prose), refs
        )
        self.store.save_checkpoint(cp)
        return result, visible_hash, visible

    def _scene(self, scene, results, round_no=0, instruction="", warnings=None):
        n = scene.scene_no
        original = results[n].draft if round_no else None
        if n == 1:
            upstream = (
                extract_tail_prose(
                    self.story.get_latest_working_prose(self.book, self.number - 1)
                    or ""
                )
                if self.number > 1
                else ""
            )
        else:
            upstream = results[n - 1].polished.prose
        downstream = (
            results[n + 1].polished.prose[:300] if round_no and n + 1 in results else ""
        )
        entry = self.entries[n]
        entry_hash = canonical_sha256(entry.model_dump(mode="json"))
        contract_hash = canonical_sha256(scene.model_dump(mode="json"))
        context = _WriterContext(
            self.writer_store,
            self.style,
            self.renderer._ledger(entry, self.director),
            upstream,
            downstream,
        )
        deps = {
            "scene_contract_hash": contract_hash,
            "entry_state_hash": entry_hash,
            "upstream": final_text_hash(upstream),
            "source": final_text_hash(original.prose) if original else "",
        }
        latest = self.story.get_scene_drafts(self.book, self.number)

        def write(store, port):
            return SceneRelayWriter(store, port, context)._write_scene(
                self.book,
                self.plan,
                n,
                latest,
                original=original,
                author_instruction=instruction,
                skeleton=self.skeleton,
                include_next=bool(round_no),
                invalidate_following=False,
            )

        current = next((d for d in latest if d.scene_no == n), None)
        if (
            round_no
            and current is not None
            and current != results[n].polished
            and (n, current.version, final_text_hash(current.prose))
            not in self.claimed_outputs
        ):
            raise RevisionConflictError(
                "V2 scene changed after continuity audit; resume with the external revision"
            )
        external = None if round_no else self._external_source(n, current)
        external_ref = (
            results[n].manifest.get("external_v2_source") if round_no else None
        )
        if external is not None:
            raw = external
            external_ref = {
                "version": raw.version,
                "prose_hash": final_text_hash(raw.prose),
            }
            deps["external_v2_source"] = external_ref
            # A direct V2 edit is a source draft, not a model completion. Ground
            # its polish in the same masked scene/entry/upstream contract the
            # writer would have received and send the result through final audit.
            request = self._visible_request(write)
            warnings = [
                AuditIssue(
                    severity="info",
                    category="外部修订的锁定场景依据",
                    scene_no=n,
                    excerpt="",
                    suggestion="沿用修订稿的措辞与动作，核对本场的写作契约与前场承接。\n"
                    + request["user"],
                )
            ]
        else:
            stage = "scene_patching" if round_no else "scene_writing"
            raw, writer_hash, writer_input = self._stage(
                scene, round_no, stage, deps, write
            )
        latest = self.story.get_scene_drafts(self.book, self.number)
        now = next((d for d in latest if d.scene_no == n), None)
        if now != current and now != raw:
            raise RevisionConflictError(
                "V2 scene changed before polishing; resume with the external revision"
            )
        scene_plan = self.plan.model_copy(update={"scenes": [self.plan.scenes[n - 1]]})

        def polish(store, port):
            text = ProsePolisher(store, port).polish(
                self.book,
                scene_plan,
                self.mask.text(raw.prose) if external is not None else raw.prose,
                residual_warnings=warnings,
            )
            return store.save_scene_draft(
                self.book,
                self.number,
                n,
                text,
                expected_drafts=latest,
                expected_skeleton=self.skeleton,
            )

        polished, polish_hash, polish_input = self._stage(
            scene,
            round_no,
            "prose_polishing",
            {**deps, "source": final_text_hash(raw.prose)},
            polish,
        )
        if external is not None:
            writer_hash, writer_input = polish_hash, polish_input
        visible_positions = [
            f"{key} 在 {entry.actors[key].location}"
            for key in scene.cast_ids
            if key in entry.actors
        ]
        visible_positions.extend(
            f"{key} 由 {prop.holder_id} 持有"
            for key, prop in sorted(entry.props.items())
            if prop.holder_id in scene.cast_ids
        )
        summary = self.mask.text(
            f"第 {self.number} 章第 {n} 场入场 · " + "；".join(visible_positions)
        )
        manifest = dict(
            scene_no=n,
            draft_version=raw.version,
            polished_version=polished.version,
            draft_hash=final_text_hash(raw.prose),
            polished_hash=final_text_hash(polished.prose),
            writer_input_hash=writer_hash,
            writer_input=writer_input,
            entry_state_hash=entry_hash,
            scene_contract_hash=contract_hash,
            world_slice_summary=summary,
        )
        if external_ref is not None:
            manifest["external_v2_source"] = external_ref
            manifest["source_tags"] = [
                "external_v2_edit",
                "prose_polishing" if external is not None else "scene_patching",
            ]
        results[n] = _SceneResult(raw, polished, manifest)

    def _audit(self, results, round_no):
        prose = {n: r.polished.prose for n, r in results.items()}
        auditor = _Pass4Auditor(self.story, self.llm, self.renderer.blueprint)
        unit = f"{self.number}:{round_no}"
        digest = canonical_sha256(
            {
                "scene_versions": [r.manifest for r in results.values()],
                "ir": chapter_ir_digest(self.chapter),
                "blueprint": self.blueprint_digest,
                "route": stage_route(self.llm, "continuity_audit"),
                "ledger": self.previous.model_dump(mode="json"),
                "templates": [
                    final_text_hash(
                        (DEFAULT_PROMPTS / f"auditor_{part}.md").read_text(
                            encoding="utf-8"
                        )
                    )
                    for part in ("system", "user")
                ],
                "base": self.base_digest,
                "version": "v3.3-render-1",
            }
        )
        cp = self._cached("pass4_audit", unit, digest)
        if (
            cp
            and canonical_sha256(cp.bounded_payload_json["issues"]) == cp.output_digest
        ):
            return [
                AuditIssue.model_validate(v) for v in cp.bounded_payload_json["issues"]
            ], digest
        self.store.save_checkpoint(
            self.checkpoint("pass4_audit", unit, digest, "", status="IN_PROGRESS")
        )
        issues = auditor.audit(
            self.book,
            self.plan,
            self.previous,
            "\n\n".join(f"### 场景 {n}\n{text}" for n, text in prose.items()),
            final_check=True,
        )
        if any(issue.category == "audit_unavailable" for issue in issues):
            raise ValueError(f"第 {self.number} 章正文终检不可用，无法提交。")
        issues = _normalize_audit_severity(issues, self.plan, prose)
        payload = [item.model_dump(mode="json") for item in issues]
        self.store.save_checkpoint(
            self.checkpoint(
                "pass4_audit",
                unit,
                digest,
                canonical_sha256(payload),
                payload={"issues": payload},
            )
        )
        return issues, digest

    def run(self):
        results = {}
        for scene in self.chapter.scenes:
            self._scene(scene, results)
        for round_no in range(3):
            issues, digest = self._audit(results, round_no)
            hard = [
                issue for issue in issues if issue.severity == "critical_continuity"
            ]
            if not hard:
                return list(results.values()), issues, digest
            if round_no == 2:
                raise ValueError(
                    f"第 {self.number} 章正文定向重写后复审未通过：{[i.category for i in hard]}"
                )
            prose = {n: r.polished.prose for n, r in results.items()}
            targets = {issue.scene_no for issue in hard}
            if not targets <= prose.keys():
                raise ValueError(
                    f"第 {self.number} 章正文终检未通过：{[i.category for i in hard]}"
                )
            dependent = _dependent_scenes(self.chapter, hard, prose) - targets
            targets |= dependent
            if len(targets) > 4:
                raise ValueError(
                    f"第 {self.number} 章正文终检未通过：关联场景超过局部重写上限"
                )
            repaired = set()
            for n in sorted(targets):
                guidance = ["按已更新的前场正文衔接。只修正下面的硬伤，其余内容保留。"]
                if n - 1 in repaired:
                    guidance.append(
                        "【紧接前场修订后尾段：严禁重复前场已完成的交接/裁决动作，"
                        "严禁违背前场刚确立的物件留存去向与人物退场位置】\n"
                        + self.mask.text(results[n - 1].polished.prose[-250:])
                    )
                for issue in hard:
                    if issue.scene_no == n:
                        if excerpt := self.mask.redact_literals(issue.excerpt.strip())[
                            :400
                        ]:
                            guidance.append(
                                "以下原句存在硬伤，必须彻底删除或改写，同义转述也须删去：\n"
                                + excerpt
                            )
                        guidance.append(_writer_note(issue, self.mask).suggestion)
                if n in dependent:
                    guidance.append(
                        "删除本场对前场被删改细节的复述和推论，仅承接前场新版中仍存在的动作。"
                    )
                warnings = [
                    _writer_note(issue, self.mask)
                    for issue in issues
                    if issue.severity != "critical_continuity"
                    and issue.scene_no in (None, n)
                ]
                self._scene(
                    self.chapter.scenes[n - 1],
                    results,
                    round_no + 1,
                    "\n".join(guidance),
                    warnings,
                )
                repaired.add(n)
        raise AssertionError("unreachable continuity gate")
