"""INVARIANT: Director edits and lock transitions write new revisions after validation."""

from collections.abc import Iterable
from html import escape
from pathlib import Path
from re import fullmatch
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from .back_patcher import (
    EDITABLE_LIFECYCLES,
    assert_chapter_editable,
    prepare_chapter_edit,
)
from .models import (
    BackPatchAttemptResult,
    BackPatchBatchReport,
    BackPatchForeshadowingEdge,
    ChapterIR,
    Contract,
    ReplayReport,
    VolumeAST,
    WorldState,
    canonical_sha256,
)
from .checkpoints import (
    artifact_has_final_text_hash,
    chapter_ir_digest,
    final_text_hash,
)
from .commit_coordinator import locked_artifact_reader
from .storage import VNextStore
from .preflight import PreflightReport, PreflightRejectedError, run_prelock_preflight
from .volume_diagnostics import VolumeDiagnosticReport
from .world_engine import ImmutableChapterError, WorldReplayEngine

if TYPE_CHECKING:
    from novel_forge.v2.models import BookBlueprint
    from novel_forge.v2.storage import StoryStore


class LockRejectedError(ValueError):
    def __init__(self, replay_report: ReplayReport):
        self.replay_report = replay_report
        self.violations = replay_report.violations
        super().__init__(f"volume has {len(self.violations)} replay violations")


class LockResult(Contract):
    volume_ast: VolumeAST
    replay_report: ReplayReport
    locked_chapters: list[int]
    preflight: PreflightReport | None = None
    ast_sha256: str


def _atomic_text(path: Path, content: str) -> None:
    temp = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", newline="\n", delete=False
        ) as stream:
            temp = Path(stream.name)
            stream.write(content)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _cell(text) -> str:
    if text is None or text == "":
        return "—"
    return escape(str(text)).replace("|", r"\|").replace("\r", "").replace("\n", " ")


def _review_lines(
    ast: VolumeAST,
    replay: ReplayReport | None,
    diagnostics: VolumeDiagnosticReport | None,
    audits: list[BackPatchAttemptResult],
) -> list[str]:
    if replay is not None and replay.ast_sha256 != ast.replay_input_sha256():
        raise ValueError("review replay evidence does not match the volume revision")
    if diagnostics is not None and (
        diagnostics.book_id,
        diagnostics.volume_no,
        diagnostics.ast_revision,
    ) != (ast.book_id, ast.volume_no, ast.ast_revision):
        raise ValueError("review diagnostics do not match the volume revision")
    lines = [
        f"# 第 {ast.volume_no:02d} 卷导演审阅 · 修订 {ast.ast_revision}",
        "",
        "## 1. 卷编译与重放状态",
        "",
        f"- 书目 **{_cell(ast.book_id)}** · 编译 **{ast.status}** · 基态第 {ast.base_world_chapter} 章",
        "- 重放 未提供"
        if replay is None
        else (
            f"- 重放 **{'通过' if replay.is_clean else '拦截'}** · {len(replay.violations)} 项违规 · {replay.elapsed_ms:.2f} ms"
        ),
    ]
    advisory = ast.roadmap.get("lab_advisory")
    if isinstance(advisory, dict):
        mechanisms = ", ".join(advisory.get("mechanism_ids", []))
        templates = ", ".join(advisory.get("template_ids", []))
        genre = ", ".join(advisory.get("genre_tags", []))
        lines.append(
            f"- 平面 A 参考 · SHA-256 {_cell(advisory.get('advisory_sha256'))} "
            f"· 领域 {_cell(advisory.get('domain'))} · 题材 {_cell(genre)} "
            f"· 机制 {_cell(mechanisms)} · 模板 {_cell(templates)}"
        )
    lines += [
        "",
        "## 2. 全卷节奏模式与生命周期",
        "",
        "| 章 | 标题 | 节奏模式 | 生命周期 | IR 修订 |",
        "| ---: | --- | --- | --- | ---: |",
    ]
    for chapter in ast.chapters:
        lines.append(
            f"| {chapter.chapter_no} | {_cell(chapter.title)} | {_cell(chapter.chapter_mode)} | "
            f"{chapter.lifecycle} | {chapter.ir_revision} |"
        )
    lines += [
        "",
        "## 3. 伏笔连线与倒推补丁审计",
        "",
        "| 线索或补丁 | 埋设章 | 回收章 |",
        "| --- | ---: | ---: |",
    ]
    connections = set()
    for edge in ast.foreshadowing_edges:
        if isinstance(edge, BackPatchForeshadowingEdge):
            connections.add(
                (
                    edge.target_chapter,
                    edge.origin_chapter,
                    " / ".join(edge.setup_ids) or edge.patch_id,
                )
            )
        else:
            connections.add(
                (edge.source_chapter, edge.target_chapter or 0, edge.clue_id)
            )
    setups = {}
    for chapter in ast.chapters:
        for identity in chapter.payoff_ids_resolved:
            if identity in setups:
                connections.add((setups[identity], chapter.chapter_no, identity))
        for identity in chapter.setup_ids_planted:
            setups.setdefault(identity, chapter.chapter_no)
        for event in chapter.ordered_events():
            if event.op == "PLANT_LATENT_CLUE" and isinstance(
                identity := event.payload.get("clue_id"), str
            ):
                setups.setdefault(identity, chapter.chapter_no)
    for source, target, name in sorted(connections):
        lines.append(f"| {_cell(name)} | {source} | {_cell(target or None)} |")
    if not connections:
        lines.append("| — | — | — |")
    lines += [
        "",
        "| 补丁 | 级别 | 回写章 / 场 | 来源章 | 审计状态 | 波及章 / 建议 |",
        "| --- | --- | --- | ---: | --- | --- |",
    ]
    for audit in audits:
        details = " / ".join(map(str, audit.affected_chapters))
        if audit.downgrade_suggestion:
            details = f"{details} {audit.downgrade_suggestion}".strip()
        lines.append(
            f"| {_cell(audit.patch_id)} | {audit.tier} | {audit.target_chapter} / {_cell(audit.target_scene_no)} | "
            f"{audit.origin_chapter} | {audit.status} | {_cell(details)} |"
        )
    if not audits:
        lines.append("| — | — | — | — | — | — |")
    lines += ["", "## 4. 静态诊断与重放违规", ""]
    if diagnostics is None:
        lines.append("- 静态诊断未提供。")
    elif not diagnostics.items:
        lines.append("- 静态诊断通过。")
    else:
        lines.extend(
            f"- 第 {item.chapter_no} 章 **{item.code}** · {_cell(item.detail)} {_cell(item.suggestion)}"
            for item in diagnostics.items
        )
    if replay is not None:
        lines.extend(
            f"- 第 {item.chapter_no} 章 / 场 {_cell(item.scene_no)} **{item.code}** · {_cell(item.detail)}"
            for item in replay.violations
        )
    lines += ["", "## 5. 逐章物理动线与关键对白", ""]
    for chapter in ast.chapters:
        lines += [f"### 第 {chapter.chapter_no} 章 {_cell(chapter.title)}", ""]
        for scene in chapter.scenes:
            movements = (
                [scene.physical_blocking] if scene.physical_blocking.strip() else []
            )
            for event in chapter.ordered_events():
                if event.scene_no != scene.scene_no:
                    continue
                if event.op == "MOVE_ACTOR":
                    who = event.payload.get("actor_id") or event.actor_id
                    movements.append(f"{who} → {event.payload.get('location', '')}")
                elif event.op == "TRANSFER_PROP":
                    source = event.payload.get("from_holder_id") or event.payload.get(
                        "from_location"
                    )
                    target = event.payload.get("to_holder_id") or event.payload.get(
                        "to_location"
                    )
                    movements.append(
                        f"{event.payload.get('prop_id')}：{source} → {target}"
                    )
            lines.append(
                f"- 场 {scene.scene_no} · {_cell(scene.location or scene.region)} · 退场 {_cell(scene.exit_physical_state.strip() or scene.exit_state)}"
            )
            lines.append(
                f"  - 动线 {_cell('；'.join(movements))} · 对白 {_cell(' / '.join(scene.key_dialogue_beats or scene.key_dialogue))}"
            )
        if not chapter.scenes:
            lines.append("- 本章暂无场次。")
        lines.append("")
    return lines


def export_director_review(
    volume_ast: VolumeAST,
    output_dir: Path,
    replay_report: ReplayReport | None = None,
    diagnostics: VolumeDiagnosticReport | None = None,
    *,
    store: VNextStore | None = None,
    batch_reports: Iterable[BackPatchBatchReport] = (),
) -> Path:
    ast = volume_ast
    audits = [item for batch in batch_reports for item in batch.results]
    if store is not None:
        if replay_report is None:
            replay_report = store.get_volume_replay_report(
                ast.book_id, ast.volume_no, ast.ast_revision
            )
        if not audits:
            audits = [
                patch.attempt
                for patch in store.list_volume_back_patches(
                    ast.book_id, ast.volume_no, ast.ast_revision
                )
                if patch.attempt is not None
            ]
    if not audits:
        audits = [
            BackPatchAttemptResult(
                patch_id=patch.patch_id,
                origin_chapter=patch.origin_chapter,
                target_chapter=patch.target_chapter,
                target_scene_no=patch.target_scene_no,
                tier=patch.tier,
                status="APPLIED",
            )
            for chapter in ast.chapters
            for scene in chapter.scenes
            for patch in scene.back_patch_directives
            if patch.status == "APPLIED"
        ]
    lines = _review_lines(ast, replay_report, diagnostics, audits)
    output_dir = Path(output_dir)
    chapter_dir = output_dir / "chapters"
    chapter_dir.mkdir(parents=True, exist_ok=True)
    for chapter in ast.chapters:
        if chapter.lifecycle != "PUBLISHED_FROZEN":
            path = (
                chapter_dir
                / f"vol{ast.volume_no:02d}_ch{chapter.chapter_no:02d}_ir.json"
            )
            _atomic_text(path, chapter.model_dump_json(indent=2) + "\n")
    path = (
        output_dir / f"vol{ast.volume_no:02d}_rev{ast.ast_revision}_director_review.md"
    )
    _atomic_text(path, "\n".join(lines).rstrip() + "\n")
    return path


def import_manual_chapter_edit(
    volume_ast: VolumeAST,
    base_state: WorldState,
    source_path: Path,
    store: VNextStore | None = None,
    blueprint: "BookBlueprint | None" = None,
    *,
    chapter_no: int | None = None,
) -> tuple[VolumeAST, ReplayReport]:
    path = Path(source_path)
    edited = ChapterIR.model_validate_json(path.read_bytes())
    if canonical := fullmatch(r"vol(\d+)_ch(\d+)_ir\.json", path.name):
        if (int(canonical[1]), int(canonical[2])) != (
            volume_ast.volume_no,
            edited.chapter_no,
        ):
            raise ValueError("edited chapter does not match the review filename")
    if chapter_no is not None and chapter_no != edited.chapter_no:
        raise ValueError("edited chapter does not match the requested chapter")
    chapters = {chapter.chapter_no: chapter for chapter in volume_ast.chapters}
    if edited.chapter_no not in chapters:
        raise ValueError(f"unknown chapter {edited.chapter_no}")
    previous = chapters[edited.chapter_no]
    assert_chapter_editable(previous)
    if edited.ir_revision != previous.ir_revision:
        raise ValueError("edited chapter IR revision is stale")
    chapters[edited.chapter_no] = prepare_chapter_edit(previous, edited)
    trial = VolumeAST.model_validate(
        {
            **volume_ast.model_dump(),
            "chapters": [chapter.model_dump() for chapter in chapters.values()],
            "ast_revision": volume_ast.ast_revision + 1,
        }
    )
    replay = WorldReplayEngine.replay_volume(base_state, trial, blueprint)
    if not replay.is_clean:
        return volume_ast, replay
    if store is not None:
        with store.compilation_transaction(volume_ast):
            store.save_volume_compilation(trial, replay)
    return trial, replay


def _lock_targets(
    ast: VolumeAST, chapter_nos: list[int] | None, count: int | None
) -> list[int]:
    if chapter_nos is not None and count is not None:
        raise ValueError("choose explicit chapters or a sliding lock")
    if count is not None and count < 0:
        raise ValueError("sliding_lock_count must be nonnegative")
    editable = [
        chapter.chapter_no
        for chapter in ast.chapters
        if chapter.lifecycle in EDITABLE_LIFECYCLES
    ]
    if chapter_nos is not None:
        unknown = set(chapter_nos) - {chapter.chapter_no for chapter in ast.chapters}
        if unknown:
            raise ValueError(f"unknown chapters: {sorted(unknown)}")
        return sorted(set(chapter_nos).intersection(editable))
    if count is None:
        return editable
    if not editable:
        return []
    prefix = []
    for offset, chapter_no in enumerate(editable[:count]):
        if chapter_no != editable[0] + offset:
            break
        prefix.append(chapter_no)
    return prefix


def lock_chapters(
    volume_ast: VolumeAST,
    base_state: WorldState,
    store: VNextStore,
    chapter_nos: list[int] | None = None,
    sliding_lock_count: int | None = None,
    blueprint: "BookBlueprint | None" = None,
    *,
    pre_audit: bool = False,
    story_store=None,
    llm=None,
) -> LockResult:
    replay = WorldReplayEngine.replay_volume(base_state, volume_ast, blueprint)
    if not replay.is_clean:
        raise LockRejectedError(replay)
    targets = _lock_targets(volume_ast, chapter_nos, sliding_lock_count)
    if not targets:
        return LockResult(
            volume_ast=volume_ast,
            replay_report=replay,
            locked_chapters=[],
            ast_sha256=canonical_sha256(volume_ast.model_dump(mode="json")),
        )
    preflight = run_prelock_preflight(
        volume_ast,
        base_state,
        blueprint,
        targets,
        pre_audit=pre_audit,
        store=store,
        story_store=story_store,
        llm=llm,
        replay_report=replay,
    )
    if preflight.status != "PASS":
        raise PreflightRejectedError(preflight)
    target_set = set(targets)
    trial = volume_ast.model_copy(deep=True)
    trial.ast_revision += 1
    for chapter in trial.chapters:
        if chapter.chapter_no in target_set:
            assert_chapter_editable(chapter)
            chapter.lifecycle = "LOCKED_IR"
    trial.status = (
        "PARTIALLY_LOCKED"
        if any(chapter.lifecycle in EDITABLE_LIFECYCLES for chapter in trial.chapters)
        else "LOCKED"
    )
    # INVARIANT: Lifecycle transitions do not change event replay inputs other than revision metadata.
    replay.ast_sha256 = trial.replay_input_sha256()
    with store.compilation_transaction(volume_ast):
        digest = store.save_volume_compilation(trial, replay)
    return LockResult(
        volume_ast=trial,
        replay_report=replay,
        locked_chapters=targets,
        preflight=preflight,
        ast_sha256=digest,
    )


class ChapterNotPublishedReadyError(ImmutableChapterError):
    """The chapter's render commit has not been proven."""


def freeze_published_chapters(
    volume_ast: VolumeAST,
    store: VNextStore,
    chapter_nos: Iterable[int],
    story_store: "StoryStore | None" = None,
) -> VolumeAST:
    targets = set(chapter_nos)
    if not targets:
        return volume_ast
    trial = volume_ast.model_copy(deep=True)
    chapters = {chapter.chapter_no: chapter for chapter in trial.chapters}
    if not targets <= chapters.keys():
        raise ChapterNotPublishedReadyError(
            f"missing chapters: {sorted(targets - chapters.keys())}"
        )
    trial.ast_revision += 1
    trial.status = (
        "PARTIALLY_LOCKED"
        if any(chapter.lifecycle in EDITABLE_LIFECYCLES for chapter in trial.chapters)
        else "LOCKED"
    )
    for number in sorted(targets):
        lifecycle = chapters[number].lifecycle
        if lifecycle not in {"RENDERED_PROSE", "PUBLISHED_FROZEN"}:
            raise ChapterNotPublishedReadyError(
                f"chapter {number}: cannot publish from {lifecycle}, requires RENDERED_PROSE"
            )
    if story_store is None:
        raise ChapterNotPublishedReadyError(
            f"chapters {sorted(targets)}: missing V2 commit evidence"
        )
    with (
        locked_artifact_reader(
            store, story_store, trial.book_id, trial.volume_no
        ) as read_artifact,
        store.compilation_transaction(volume_ast),
    ):
        for number in sorted(targets):
            artifact = read_artifact(number)
            if (
                artifact is None
                or artifact.status != "committed"
                or not (artifact.polished_prose or "").strip()
            ):
                raise ChapterNotPublishedReadyError(
                    f"chapter {number}: missing committed V2 final prose"
                )
            manifest = trial.roadmap.get("commit_manifest", {}).get(str(number))
            if not isinstance(manifest, dict):
                raise ChapterNotPublishedReadyError(
                    f"chapter {number}: missing commit manifest"
                )
            receipt = store.get_checkpoint(
                trial.book_id, trial.volume_no, "pass4_commit", str(number)
            )
            if receipt is None or receipt.status != "COMPLETED":
                raise ChapterNotPublishedReadyError(
                    f"chapter {number}: missing completed commit checkpoint"
                )
            checks = {
                "manifest hash": receipt.payload_refs_json.get("manifest_digest")
                == canonical_sha256(manifest),
                "input digest": receipt.input_digest == manifest.get("input_digest"),
                "locked IR digest": manifest.get("chapter_ir_digest")
                == chapter_ir_digest(chapters[number]),
                "V2 final text hash": artifact_has_final_text_hash(artifact),
                "manifest final text hash": receipt.output_digest
                == manifest.get("final_text_hash")
                == final_text_hash(artifact.polished_prose),
                "rendered prose mirror": trial.roadmap.get("rendered_chapters", {}).get(
                    str(number)
                )
                == canonical_sha256(artifact.polished_prose),
            }
            missing = [name for name, verified in checks.items() if not verified]
            if missing:
                raise ChapterNotPublishedReadyError(
                    f"chapter {number}: inconsistent {', '.join(missing)}"
                )
        if all(chapters[n].lifecycle == "PUBLISHED_FROZEN" for n in targets):
            return volume_ast
        for number in targets:
            chapters[number].lifecycle = "PUBLISHED_FROZEN"
        replay = store.get_volume_replay_report(
            volume_ast.book_id, volume_ast.volume_no, volume_ast.ast_revision
        )
        if replay is not None:
            if (
                not replay.is_clean
                or replay.ast_sha256 != volume_ast.replay_input_sha256()
            ):
                raise LockRejectedError(replay)
            replay.ast_sha256 = trial.replay_input_sha256()
        store.save_volume_compilation(trial, replay)
    return trial


class DirectorGate:
    export_director_review = staticmethod(export_director_review)
    import_manual_chapter_edit = staticmethod(import_manual_chapter_edit)
    lock_chapters = staticmethod(lock_chapters)
    freeze_published_chapters = staticmethod(freeze_published_chapters)
