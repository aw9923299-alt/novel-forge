"""INVARIANT: Every AST change and its event index share one mutation boundary."""

from collections.abc import Iterable
from contextvars import ContextVar
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import ContextManager, Protocol

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .checkpoints import (
    Phase,
    RunCheckpoint,
    _PREFLIGHT_UNIT,
    checkpoint_from_sql,
    sql_checkpoint_unit,
)
from .volume_context import terminal_volume_digest, has_frozen_evidence
from .models import (
    BackPatchDirective,
    ChapterIR,
    DaemonMoveProposal,
    ReplayReport,
    VolumeAST,
    WorldEvent,
    canonical_sha256,
)
from .world_engine import assert_chapter_mutable
from .prompting import VNEXT_CONFIG

_DDL = VNEXT_CONFIG / "schema_postgres.sql"
_SCHEMA_LOCK = "novel_forge_vnext.schema"
_VOLUME_LOCK = "novel_forge_vnext.volume"
_COMPILATION_STATE = "_vnext_workflow_status"
_STATUS_PROJECTION = {"COMPILING": "DRAFT", "AWAITING_DIRECTOR": "COMPILED"}


def _stored_status(ast: VolumeAST) -> tuple[str, dict]:
    # COMPATIBILITY: The frozen SQL constraint stores the coarse state; JSON retains the workflow state.
    if _COMPILATION_STATE in ast.roadmap:
        raise ValueError("roadmap uses a reserved workflow status key")
    status = _STATUS_PROJECTION.get(ast.status)
    if status is None:
        return ast.status, ast.roadmap
    return status, {**ast.roadmap, _COMPILATION_STATE: ast.status}


class VNextStore(Protocol):
    def compilation_transaction(self, expected: VolumeAST) -> ContextManager[None]: ...

    def save_checkpoint(self, checkpoint: RunCheckpoint) -> None: ...
    def get_checkpoint(
        self, book_id: str, volume_no: int, phase: Phase, unit_id: str
    ) -> RunCheckpoint | None: ...
    def list_checkpoints(
        self, book_id: str, volume_no: int, phase: Phase | None = None
    ) -> list[RunCheckpoint]: ...
    def invalidate_checkpoints(
        self,
        book_id: str,
        volume_no: int,
        phase: Phase,
        unit_ids: Iterable[str] | None = None,
    ) -> None: ...

    def save_volume_compilation(
        self, ast: VolumeAST, replay_report: ReplayReport | None = None
    ) -> str: ...
    def get_volume_ast(
        self, book_id: str, volume_no: int, ast_revision: int | None = None
    ) -> VolumeAST | None: ...

    def get_volume_replay_report(
        self, book_id: str, volume_no: int, ast_revision: int
    ) -> ReplayReport | None: ...
    def update_chapter_ir(
        self, book_id: str, volume_no: int, ast_revision: int, chapter: ChapterIR
    ) -> None: ...
    def query_events_by_entities(
        self,
        book_id: str,
        entity_ids: Iterable[str],
        regions: Iterable[str],
        before_chapter: int,
        limit: int | None,
        *,
        scope: str = "committed_frontier",
        selected_revision: tuple[int, int] | None = None,
    ) -> list[WorldEvent]: ...
    def save_back_patch(
        self, book_id: str, volume_no: int, ast_revision: int, patch: BackPatchDirective
    ) -> None: ...
    def list_back_patches(
        self, book_id: str, volume_no: int, ast_revision: int
    ) -> list[BackPatchDirective]: ...

    def list_volume_back_patches(
        self, book_id: str, volume_no: int, through_revision: int
    ) -> list[BackPatchDirective]: ...
    def save_daemon_turn(
        self, book_id: str, volume_no: int, ast_revision: int, turn: DaemonMoveProposal
    ) -> None: ...
    def list_daemon_turns(
        self, book_id: str, volume_no: int, ast_revision: int
    ) -> list[DaemonMoveProposal]: ...
    def delete_volume_revision(
        self, book_id: str, volume_no: int, ast_revision: int
    ) -> None: ...


def _copy_ast(ast: VolumeAST) -> VolumeAST:
    return VolumeAST.model_validate(ast.model_dump())


def _digest(ast: VolumeAST) -> str:
    return canonical_sha256(ast.model_dump(mode="json"))


class RevisionConflictError(ValueError):
    pass


def _require_head(expected: VolumeAST, current: VolumeAST | None) -> None:
    if current is not None and _digest(expected) != _digest(current):
        raise RevisionConflictError("volume changed since this revision was read")


def _report_data(ast: VolumeAST, report: ReplayReport | None) -> dict | None:
    if report is None:
        return None
    final_chapter = max(
        (chapter.chapter_no for chapter in ast.chapters), default=ast.base_world_chapter
    )
    if (
        report.final_state.book_id != ast.book_id
        or report.final_state.as_of_chapter != final_chapter
        or report.is_clean != (not report.violations)
        or set(report.chapter_snapshots_meta)
        != {chapter.chapter_no for chapter in ast.chapters}
        or report.ast_sha256 != ast.replay_input_sha256()
    ):
        raise ValueError("replay report does not bind to the compilation")
    if ast.chapters and (
        report.chapter_snapshots_meta[final_chapter].world_sha256
        != canonical_sha256(report.final_state.model_dump(mode="json"))
    ):
        raise ValueError("final world differs from the last replay snapshot")
    return report.model_dump(mode="json")


def _same_report(first: dict | None, second: dict | None) -> bool:
    if first is None or second is None:
        return first is second
    return {key: value for key, value in first.items() if key != "elapsed_ms"} == {
        key: value for key, value in second.items() if key != "elapsed_ms"
    }


def _guard_frozen(frozen: Iterable[ChapterIR], incoming: VolumeAST) -> None:
    drafts = {chapter.chapter_no: chapter for chapter in incoming.chapters}
    for chapter in frozen:
        replacement = drafts.get(chapter.chapter_no)
        if replacement is None or canonical_sha256(
            replacement.model_dump(mode="json")
        ) != canonical_sha256(chapter.model_dump(mode="json")):
            assert_chapter_mutable(chapter)


def _replace_chapter(ast: VolumeAST, chapter: ChapterIR) -> VolumeAST:
    for index, current in enumerate(ast.chapters):
        if current.chapter_no == chapter.chapter_no:
            assert_chapter_mutable(current)
            updated = ast.model_dump()
            updated["chapters"][index] = chapter.model_dump()
            updated["status"] = "DRAFT"
            return VolumeAST.model_validate(updated)
    raise KeyError(f"unknown chapter {chapter.chapter_no}")


def _check_event_scope(scope: str, revision: tuple[int, int] | None) -> None:
    if scope not in {"committed_frontier", "working_prefix", "selected_revision"}:
        raise ValueError("unknown event history scope")
    if (scope == "selected_revision") != (revision is not None):
        raise ValueError(
            "an explicit revision is required only for revision inspection"
        )


def _check_checkpoint_write(
    previous: RunCheckpoint | None, incoming: RunCheckpoint
) -> None:
    if previous is None or previous == incoming:
        return
    if previous.phase == "pass4_commit" and previous.status == "COMPLETED":
        raise RevisionConflictError("immutable chapter completion receipt differs")
    if incoming.status == "IN_PROGRESS":
        return
    fields = (
        "run_key",
        "input_digest",
        "stage_version",
        "effective_blueprint_digest",
        "base_commit_digest",
    )
    same_input = all(getattr(previous, key) == getattr(incoming, key) for key in fields)
    if previous.status == "STALE":
        if same_input:
            raise RevisionConflictError("checkpoint was invalidated before completion")
        return
    if not same_input or previous.status == "COMPLETED":
        raise RevisionConflictError("checkpoint changed before completion")


def _check_limit(limit: int | None) -> None:
    if limit is not None and limit < 0:
        raise ValueError("limit must be nonnegative")


class InMemoryVNextStore:
    def __init__(self) -> None:
        self._lock = RLock()
        self._checkpoints: dict[tuple[str, int, Phase, str], RunCheckpoint] = {}
        self._asts: dict[tuple[str, int, int], VolumeAST] = {}
        self._reports: dict[tuple[str, int, int], dict | None] = {}
        self._patches: dict[
            tuple[str, int, int], dict[tuple[str, str], BackPatchDirective]
        ] = {}
        self._turns: dict[tuple[str, int, int], dict[str, DaemonMoveProposal]] = {}

    def ensure_schema(self) -> None:
        pass

    @contextmanager
    def compilation_transaction(self, expected: VolumeAST):
        with self._lock:
            _require_head(
                expected, self.get_volume_ast(expected.book_id, expected.volume_no)
            )
            checkpoints = self._checkpoints.copy()
            asts, reports = self._asts.copy(), self._reports.copy()
            patches = {key: rows.copy() for key, rows in self._patches.items()}
            turns = {key: rows.copy() for key, rows in self._turns.items()}
            try:
                yield
            except BaseException:
                self._checkpoints = checkpoints
                self._asts, self._reports, self._patches, self._turns = (
                    asts,
                    reports,
                    patches,
                    turns,
                )
                raise

    def save_checkpoint(self, checkpoint: RunCheckpoint) -> None:
        cp = RunCheckpoint.model_validate(checkpoint.model_dump())
        key = (cp.book_id, cp.volume_no, cp.phase, cp.unit_id)
        with self._lock:
            _check_checkpoint_write(self._checkpoints.get(key), cp)
            self._checkpoints[key] = cp

    def get_checkpoint(
        self, book_id: str, volume_no: int, phase: Phase, unit_id: str
    ) -> RunCheckpoint | None:
        with self._lock:
            cp = self._checkpoints.get((book_id, volume_no, phase, unit_id))
            return cp.model_copy(deep=True) if cp else None

    def list_checkpoints(
        self, book_id: str, volume_no: int, phase: Phase | None = None
    ) -> list[RunCheckpoint]:
        with self._lock:
            return [
                cp.model_copy(deep=True)
                for key, cp in sorted(self._checkpoints.items())
                if key[:2] == (book_id, volume_no)
                and (phase is None or key[2] == phase)
            ]

    def invalidate_checkpoints(
        self,
        book_id: str,
        volume_no: int,
        phase: Phase,
        unit_ids: Iterable[str] | None = None,
    ) -> None:
        wanted = set(unit_ids) if unit_ids is not None else None
        with self._lock:
            for key, cp in self._checkpoints.items():
                if key[:3] == (book_id, volume_no, phase) and (
                    wanted is None or cp.unit_id in wanted
                ):
                    if cp.phase == "pass4_commit" and cp.status == "COMPLETED":
                        continue
                    self._checkpoints[key] = cp.model_copy(update={"status": "STALE"})

    def _frozen(self, book_id: str, volume_no: int) -> Iterable[ChapterIR]:
        return (
            chapter
            for key, ast in self._asts.items()
            if key[:2] == (book_id, volume_no)
            for chapter in ast.chapters
            if chapter.lifecycle == "PUBLISHED_FROZEN"
        )

    def save_volume_compilation(
        self, ast: VolumeAST, replay_report: ReplayReport | None = None
    ) -> str:
        ast = _copy_ast(ast)
        key = ast.book_id, ast.volume_no, ast.ast_revision
        report = _report_data(ast, replay_report)
        digest = _digest(ast)
        _stored_status(ast)
        with self._lock:
            if key in self._asts:
                if _digest(self._asts[key]) != digest or not _same_report(
                    self._reports[key], report
                ):
                    raise ValueError(
                        "volume revision already exists with different evidence"
                    )
            else:
                _guard_frozen(self._frozen(*key[:2]), ast)
                self._asts[key], self._reports[key] = ast, report
        return digest

    def get_volume_ast(
        self, book_id: str, volume_no: int, ast_revision: int | None = None
    ) -> VolumeAST | None:
        with self._lock:
            if ast_revision is None:
                ast_revision = max(
                    (key[2] for key in self._asts if key[:2] == (book_id, volume_no)),
                    default=None,
                )
            ast = self._asts.get((book_id, volume_no, ast_revision))
            return ast.model_copy(deep=True) if ast is not None else None

    def update_chapter_ir(
        self, book_id: str, volume_no: int, ast_revision: int, chapter: ChapterIR
    ) -> None:
        key = book_id, volume_no, ast_revision
        with self._lock:
            ast = _replace_chapter(self._asts[key], chapter)
            _guard_frozen(self._frozen(book_id, volume_no), ast)
            self._asts[key], self._reports[key] = ast, None

    def get_volume_replay_report(
        self, book_id: str, volume_no: int, ast_revision: int
    ) -> ReplayReport | None:
        with self._lock:
            data = self._reports.get((book_id, volume_no, ast_revision))
            return ReplayReport.model_validate(data) if data is not None else None

    def query_events_by_entities(
        self,
        book_id: str,
        entity_ids: Iterable[str],
        regions: Iterable[str],
        before_chapter: int,
        limit: int | None,
        *,
        scope: str = "committed_frontier",
        selected_revision: tuple[int, int] | None = None,
    ) -> list[WorldEvent]:
        _check_event_scope(scope, selected_revision)
        _check_limit(limit)
        refs, locations = set(entity_ids), set(regions)
        if not (refs or locations) or limit == 0:
            return []
        with self._lock:
            latest = {}
            for (book, volume, revision), ast in self._asts.items():
                if book == book_id and (
                    volume not in latest or latest[volume].ast_revision < revision
                ):
                    latest[volume] = ast
            if selected_revision is not None:
                ast = self._asts.get((book_id, *selected_revision))
                selected = [(ast, chapter) for chapter in ast.chapters] if ast else []
            else:
                selected = []
                terminal = None
                for expected_no, ast in enumerate(
                    sorted(latest.values(), key=lambda item: item.volume_no), 1
                ):
                    parent = ast.roadmap.get("parent_volume_commit_digest")
                    if (
                        ast.volume_no != expected_no
                        or ast.base_world_chapter != len(selected)
                        or (
                            expected_no > 1
                            and parent is not None
                            and parent != terminal
                        )
                    ):
                        break
                    end = str(ast.chapter_end)
                    report = (
                        self._reports[(book_id, ast.volume_no, ast.ast_revision)] or {}
                    )
                    meta = report.get("chapter_snapshots_meta", {}).get(end, {})
                    terminal = terminal_volume_digest(
                        ast.roadmap.get("commit_manifest", {}).get(end),
                        meta.get("world_sha256"),
                        ast.roadmap.get("rendered_chapters", {}).get(end),
                    )
                    for chapter in ast.chapters:
                        if (
                            chapter.lifecycle == "PUBLISHED_FROZEN"
                            and not has_frozen_evidence(
                                ast.roadmap,
                                chapter.chapter_no,
                                self._checkpoints.get(
                                    (
                                        book_id,
                                        ast.volume_no,
                                        "pass4_commit",
                                        str(chapter.chapter_no),
                                    )
                                ),
                            )
                        ):
                            break
                        if chapter.chapter_no != len(
                            selected
                        ) + 1 or chapter.lifecycle not in {
                            "RENDERED_PROSE",
                            "PUBLISHED_FROZEN",
                        }:
                            break
                        selected.append((ast, chapter))
                    else:
                        continue
                    break
            found = [
                (
                    event.chapter_no,
                    event.seq_in_chapter,
                    ast.volume_no,
                    event.event_id,
                    event,
                )
                for ast, chapter in selected
                if chapter.chapter_no < before_chapter
                for event in chapter.ordered_events()
                if event.region in locations or refs.intersection(event.entity_refs)
            ]
            found.sort(reverse=True, key=lambda hit: hit[:4])
            return [hit[-1].model_copy(deep=True) for hit in found[:limit]]

    def save_back_patch(
        self, book_id: str, volume_no: int, ast_revision: int, patch: BackPatchDirective
    ) -> None:
        key = book_id, volume_no, ast_revision
        with self._lock:
            self._require_revision(key)
            saved = self._patches.setdefault(key, {}).setdefault(
                (patch.patch_id, patch.attempt_id or ""), patch.model_copy(deep=True)
            )
            if saved != patch:
                raise ValueError(
                    "back patch identity already exists with different evidence"
                )

    def list_back_patches(
        self, book_id: str, volume_no: int, ast_revision: int
    ) -> list[BackPatchDirective]:
        with self._lock:
            patches = self._patches.get((book_id, volume_no, ast_revision), {}).values()
            return [
                item.model_copy(deep=True)
                for item in sorted(
                    patches, key=lambda item: (item.patch_id, item.attempt_id or "")
                )
            ]

    def list_volume_back_patches(
        self, book_id: str, volume_no: int, through_revision: int
    ) -> list[BackPatchDirective]:
        with self._lock:
            return [
                patch
                for book, volume, revision in sorted(self._patches)
                if (book, volume) == (book_id, volume_no)
                and revision <= through_revision
                for patch in self.list_back_patches(book, volume, revision)
            ]

    def save_daemon_turn(
        self, book_id: str, volume_no: int, ast_revision: int, turn: DaemonMoveProposal
    ) -> None:
        key = book_id, volume_no, ast_revision
        with self._lock:
            self._require_revision(key)
            saved = self._turns.setdefault(key, {}).setdefault(
                turn.turn_id, turn.model_copy(deep=True)
            )
            if saved != turn:
                raise ValueError(
                    "daemon turn identity already exists with different evidence"
                )

    def list_daemon_turns(
        self, book_id: str, volume_no: int, ast_revision: int
    ) -> list[DaemonMoveProposal]:
        with self._lock:
            turns = self._turns.get((book_id, volume_no, ast_revision), {}).values()
            return [
                item.model_copy(deep=True)
                for item in sorted(turns, key=lambda item: item.turn_id)
            ]

    def _require_revision(self, key: tuple[str, int, int]) -> None:
        if key not in self._asts:
            raise KeyError(f"unknown volume revision {key}")

    def delete_volume_revision(
        self, book_id: str, volume_no: int, ast_revision: int
    ) -> None:
        key = book_id, volume_no, ast_revision
        with self._lock:
            ast = self._asts.get(key)
            if ast is not None:
                for chapter in ast.chapters:
                    assert_chapter_mutable(chapter)
                del self._asts[key]
                self._reports.pop(key, None)
                self._patches.pop(key, None)
                self._turns.pop(key, None)


class PostgresVNextStore:
    def __init__(self, dsn: str, *, ddl_path: Path | None = None) -> None:
        if not dsn.strip():
            raise ValueError("a PostgreSQL DSN is required")
        self._dsn = dsn
        self._ddl_path = Path(ddl_path) if ddl_path is not None else _DDL
        self._active_write: ContextVar[tuple[str, int, psycopg.Cursor] | None] = (
            ContextVar("vnext_active_volume_write", default=None)
        )

    @contextmanager
    def _cursor(self):
        if active := self._active_write.get():
            yield active[2]
            return
        with (
            psycopg.connect(self._dsn, row_factory=dict_row) as db,
            db.cursor() as cursor,
        ):
            yield cursor

    @contextmanager
    def _write_volume(self, book_id: str, volume_no: int):
        if active := self._active_write.get():
            if active[:2] != (book_id, volume_no):
                raise ValueError("a compilation transaction owns one volume")
            yield active[2]
            return
        with self._cursor() as cursor:
            cursor.execute(
                "SELECT pg_advisory_xact_lock(hashtext(%s), hashtext(%s))",
                (_VOLUME_LOCK, f"{volume_no}:{book_id}"),
            )
            yield cursor

    @contextmanager
    def compilation_transaction(self, expected: VolumeAST):
        key = expected.book_id, expected.volume_no
        with self._write_volume(*key) as cursor:
            _require_head(expected, self._load_ast(cursor, *key, None))
            token = self._active_write.set((*key, cursor))
            try:
                yield
            finally:
                self._active_write.reset(token)

    def save_checkpoint(self, checkpoint: RunCheckpoint) -> None:
        cp = RunCheckpoint.model_validate(checkpoint.model_dump())
        key = (cp.book_id, cp.volume_no, cp.phase, cp.unit_id)
        with self._write_volume(cp.book_id, cp.volume_no) as cursor:
            previous = self._checkpoint(cursor, *key)
            _check_checkpoint_write(previous, cp)
            if previous == cp:
                return
            cursor.execute(
                """
                INSERT INTO novel_forge_vnext.run_checkpoints
                (book_id, volume_no, phase, unit_id, run_key, input_digest, base_commit_digest,
                 effective_blueprint_digest, stage_version, payload_refs_json, bounded_payload_json,
                 output_digest, status)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (book_id, volume_no, phase, unit_id) DO UPDATE SET
                    run_key = EXCLUDED.run_key, input_digest = EXCLUDED.input_digest,
                    base_commit_digest = EXCLUDED.base_commit_digest,
                    effective_blueprint_digest = EXCLUDED.effective_blueprint_digest,
                    stage_version = EXCLUDED.stage_version, payload_refs_json = EXCLUDED.payload_refs_json,
                    bounded_payload_json = EXCLUDED.bounded_payload_json, output_digest = EXCLUDED.output_digest,
                    status = EXCLUDED.status, updated_at = clock_timestamp()
                """,
                (
                    cp.book_id,
                    cp.volume_no,
                    *sql_checkpoint_unit(cp.phase, cp.unit_id),
                    cp.run_key,
                    cp.input_digest,
                    cp.base_commit_digest,
                    cp.effective_blueprint_digest,
                    cp.stage_version,
                    Jsonb(cp.payload_refs_json),
                    Jsonb(cp.bounded_payload_json),
                    cp.output_digest,
                    cp.status,
                ),
            )

    @staticmethod
    def _checkpoint(cursor, book_id, volume_no, phase, unit_id) -> RunCheckpoint | None:
        row = cursor.execute(
            """SELECT to_jsonb(c) - 'updated_at' AS receipt FROM novel_forge_vnext.run_checkpoints c
               WHERE book_id=%s AND volume_no=%s AND phase=%s AND unit_id=%s""",
            (book_id, volume_no, *sql_checkpoint_unit(phase, unit_id)),
        ).fetchone()
        return checkpoint_from_sql(row["receipt"]) if row else None

    def get_checkpoint(
        self, book_id: str, volume_no: int, phase: Phase, unit_id: str
    ) -> RunCheckpoint | None:
        with self._cursor() as cursor:
            return self._checkpoint(cursor, book_id, volume_no, phase, unit_id)

    def list_checkpoints(
        self, book_id: str, volume_no: int, phase: Phase | None = None
    ) -> list[RunCheckpoint]:
        sql_phase = "pass4_audit" if phase == "pass3_preflight" else phase
        with self._cursor() as cursor:
            rows = cursor.execute(
                """SELECT to_jsonb(c) - 'updated_at' AS receipt FROM novel_forge_vnext.run_checkpoints c
                   WHERE book_id=%s AND volume_no=%s AND (%s::text IS NULL OR phase=%s)
                     AND (%s::text IS NULL OR phase<>'pass4_audit' OR starts_with(unit_id,%s)=%s)""",
                (
                    book_id,
                    volume_no,
                    sql_phase,
                    sql_phase,
                    phase,
                    _PREFLIGHT_UNIT,
                    phase == "pass3_preflight",
                ),
            ).fetchall()
        return sorted(
            (checkpoint_from_sql(row["receipt"]) for row in rows),
            key=lambda cp: (cp.phase, cp.unit_id),
        )

    def invalidate_checkpoints(
        self,
        book_id: str,
        volume_no: int,
        phase: Phase,
        unit_ids: Iterable[str] | None = None,
    ) -> None:
        sql_phase = "pass4_audit" if phase == "pass3_preflight" else phase
        wanted = (
            [sql_checkpoint_unit(phase, unit)[1] for unit in unit_ids]
            if unit_ids is not None
            else None
        )
        with self._write_volume(book_id, volume_no) as cursor:
            cursor.execute(
                """UPDATE novel_forge_vnext.run_checkpoints SET status='STALE', updated_at=clock_timestamp()
                   WHERE book_id=%s AND volume_no=%s AND phase=%s AND (%s::text[] IS NULL OR unit_id=ANY(%s::text[]))
                   AND (phase<>'pass4_audit' OR starts_with(unit_id,%s)=%s)
                   AND status <> 'STALE' AND NOT (phase='pass4_commit' AND status='COMPLETED')""",
                (
                    book_id,
                    volume_no,
                    sql_phase,
                    wanted,
                    wanted,
                    _PREFLIGHT_UNIT,
                    phase == "pass3_preflight",
                ),
            )

    def ensure_schema(self) -> None:
        ddl = self._ddl_path.read_text(encoding="utf-8")
        with self._cursor() as cursor:
            cursor.execute(
                "SELECT pg_advisory_xact_lock(hashtext(%s), 0)", (_SCHEMA_LOCK,)
            )
            cursor.execute(ddl, prepare=False)

    def save_volume_compilation(
        self, ast: VolumeAST, replay_report: ReplayReport | None = None
    ) -> str:
        ast = _copy_ast(ast)
        key = ast.book_id, ast.volume_no, ast.ast_revision
        report = _report_data(ast, replay_report)
        digest = _digest(ast)
        status, roadmap = _stored_status(ast)
        with self._write_volume(*key[:2]) as cursor:
            existing = cursor.execute(
                """
                SELECT ast_sha256, replay_report_json
                FROM novel_forge_vnext.volume_compilations
                WHERE book_id = %s AND volume_no = %s AND ast_revision = %s
                """,
                key,
            ).fetchone()
            if existing is not None:
                if existing["ast_sha256"] != digest or not _same_report(
                    existing["replay_report_json"], report
                ):
                    raise ValueError(
                        "volume revision already exists with different evidence"
                    )
                return digest
            _guard_frozen(self._frozen(cursor, *key[:2]), ast)
            cursor.execute(
                """
                INSERT INTO novel_forge_vnext.volume_compilations
                    (book_id, volume_no, ast_revision, status, base_world_chapter,
                     roadmap_json, replay_report_json, ast_sha256, foreshadowing_edges_json)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                (
                    *key,
                    status,
                    ast.base_world_chapter,
                    Jsonb(roadmap),
                    Jsonb(report) if report is not None else None,
                    digest,
                    Jsonb(ast.model_dump(mode="json").get("foreshadowing_edges", [])),
                ),
            )
            for chapter in ast.chapters:
                cursor.execute(
                    """
                    INSERT INTO novel_forge_vnext.volume_ir_chapters
                        (book_id, volume_no, ast_revision, chapter_no, lifecycle, chapter_ir_json)
                    VALUES (%s,%s,%s,%s,%s,%s)
                    """,
                    (
                        *key,
                        chapter.chapter_no,
                        chapter.lifecycle,
                        Jsonb(chapter.model_dump(mode="json")),
                    ),
                )
                self._index_events(cursor, key, chapter)
        return digest

    @staticmethod
    def _frozen(cursor, book_id: str, volume_no: int) -> Iterable[ChapterIR]:
        rows = cursor.execute(
            """
            SELECT chapter_ir_json
            FROM novel_forge_vnext.volume_ir_chapters
            WHERE book_id = %s AND volume_no = %s AND lifecycle = 'PUBLISHED_FROZEN'
            """,
            (book_id, volume_no),
        ).fetchall()
        return (ChapterIR.model_validate(row["chapter_ir_json"]) for row in rows)

    @staticmethod
    def _index_events(cursor, key: tuple[str, int, int], chapter: ChapterIR) -> None:
        cursor.executemany(
            """
            INSERT INTO novel_forge_vnext.world_events
                (book_id, volume_no, ast_revision, event_id, chapter_no, scene_no, seq_in_chapter,
                 origin, op, actor_id, region, entity_refs, payload_json, preconditions, observable_tell)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """,
            [
                (
                    *key,
                    event.event_id,
                    event.chapter_no,
                    event.scene_no,
                    event.seq_in_chapter,
                    event.origin,
                    event.op,
                    event.actor_id,
                    event.region,
                    event.entity_refs,
                    Jsonb(event.payload),
                    event.preconditions,
                    event.observable_tell,
                )
                for event in chapter.ordered_events()
            ],
        )

    @staticmethod
    def _load_ast(
        cursor, book_id: str, volume_no: int, revision: int | None
    ) -> VolumeAST | None:
        row = cursor.execute(
            """
            SELECT v.book_id, v.volume_no, v.ast_revision, v.status, v.base_world_chapter,
                   v.ast_sha256, v.roadmap_json AS roadmap,
                   v.foreshadowing_edges_json AS foreshadowing_edges,
                   COALESCE((
                       SELECT jsonb_agg(c.chapter_ir_json ORDER BY c.chapter_no)
                       FROM novel_forge_vnext.volume_ir_chapters AS c
                       WHERE (c.book_id, c.volume_no, c.ast_revision) =
                             (v.book_id, v.volume_no, v.ast_revision)
                   ), '[]'::jsonb) AS chapters
            FROM novel_forge_vnext.volume_compilations AS v
            WHERE v.book_id = %s AND v.volume_no = %s
              AND (%s::integer IS NULL OR v.ast_revision = %s)
            ORDER BY v.ast_revision DESC
            LIMIT 1
            """,
            (book_id, volume_no, revision, revision),
        ).fetchone()
        if row is None:
            return None
        digest = row.pop("ast_sha256")
        status = row["roadmap"].pop(_COMPILATION_STATE, None)
        if status is not None:
            if _STATUS_PROJECTION.get(status) != row["status"]:
                raise ValueError(
                    "volume workflow status differs from its SQL projection"
                )
            row["status"] = status
        ast = VolumeAST.model_validate(row)
        if _digest(ast) != digest:
            raise ValueError("volume content differs from its stored digest")
        return ast

    def get_volume_ast(
        self, book_id: str, volume_no: int, ast_revision: int | None = None
    ) -> VolumeAST | None:
        with self._cursor() as cursor:
            return self._load_ast(cursor, book_id, volume_no, ast_revision)

    def get_volume_replay_report(
        self, book_id: str, volume_no: int, ast_revision: int
    ) -> ReplayReport | None:
        with self._cursor() as cursor:
            row = cursor.execute(
                """
                SELECT replay_report_json FROM novel_forge_vnext.volume_compilations
                WHERE book_id = %s AND volume_no = %s AND ast_revision = %s
                """,
                (book_id, volume_no, ast_revision),
            ).fetchone()
        data = row["replay_report_json"] if row else None
        return ReplayReport.model_validate(data) if data is not None else None

    def update_chapter_ir(
        self, book_id: str, volume_no: int, ast_revision: int, chapter: ChapterIR
    ) -> None:
        key = book_id, volume_no, ast_revision
        with self._write_volume(book_id, volume_no) as cursor:
            current = self._load_ast(cursor, *key)
            if current is None:
                raise KeyError(f"unknown volume revision {key}")
            ast = _replace_chapter(current, chapter)
            _guard_frozen(self._frozen(cursor, book_id, volume_no), ast)
            chapter = next(
                item for item in ast.chapters if item.chapter_no == chapter.chapter_no
            )
            cursor.execute(
                """
                UPDATE novel_forge_vnext.volume_ir_chapters
                SET lifecycle = %s, chapter_ir_json = %s, updated_at = now()
                WHERE book_id = %s AND volume_no = %s AND ast_revision = %s AND chapter_no = %s
                """,
                (
                    chapter.lifecycle,
                    Jsonb(chapter.model_dump(mode="json")),
                    *key,
                    chapter.chapter_no,
                ),
            )
            cursor.execute(
                """
                DELETE FROM novel_forge_vnext.world_events
                WHERE book_id = %s AND volume_no = %s AND ast_revision = %s AND chapter_no = %s
                """,
                (*key, chapter.chapter_no),
            )
            self._index_events(cursor, key, chapter)
            cursor.execute(
                """
                UPDATE novel_forge_vnext.volume_compilations
                SET status = %s, ast_sha256 = %s, replay_report_json = NULL, roadmap_json = %s
                WHERE book_id = %s AND volume_no = %s AND ast_revision = %s
                """,
                (ast.status, _digest(ast), Jsonb(ast.roadmap), *key),
            )

    def query_events_by_entities(
        self,
        book_id: str,
        entity_ids: Iterable[str],
        regions: Iterable[str],
        before_chapter: int,
        limit: int | None,
        *,
        scope: str = "committed_frontier",
        selected_revision: tuple[int, int] | None = None,
    ) -> list[WorldEvent]:
        _check_event_scope(scope, selected_revision)
        _check_limit(limit)
        refs, locations = sorted(set(entity_ids)), sorted(set(regions))
        if not (refs or locations) or limit == 0:
            return []
        with self._cursor() as cursor:
            if selected_revision is not None:
                restriction = "e.volume_no = %s AND e.ast_revision = %s"
                prefix = ""
                args = []
                selector_args = list(selected_revision)
            else:
                # Pin both the selected revisions and their cross-volume parent commitments.
                heads = cursor.execute(
                    """
                    WITH latest AS (
                        SELECT DISTINCT ON (volume_no) * FROM novel_forge_vnext.volume_compilations
                        WHERE book_id=%s ORDER BY volume_no,ast_revision DESC
                    )
                    SELECT v.volume_no,v.ast_revision,v.base_world_chapter,
                        v.roadmap_json->>'parent_volume_commit_digest' AS parent,
                        v.roadmap_json->'commit_manifest'->(c.last_chapter::text) AS manifest,
                        v.replay_report_json->'chapter_snapshots_meta'->(c.last_chapter::text)->>'world_sha256' AS world_hash,
                        v.roadmap_json->'rendered_chapters'->>(c.last_chapter::text) AS text_hash,
                        c.last_chapter
                    FROM latest v CROSS JOIN LATERAL (
                        SELECT max(chapter_no) AS last_chapter FROM novel_forge_vnext.volume_ir_chapters ch
                        WHERE (ch.book_id,ch.volume_no,ch.ast_revision)=(v.book_id,v.volume_no,v.ast_revision)
                    ) c ORDER BY v.volume_no
                """,
                    (book_id,),
                ).fetchall()
                selected_volumes, selected_revisions = [], []
                terminal, last_chapter = None, 0
                for expected_no, head in enumerate(heads, 1):
                    if (
                        head["volume_no"] != expected_no
                        or head["base_world_chapter"] != last_chapter
                        or (
                            expected_no > 1
                            and head["parent"] is not None
                            and head["parent"] != terminal
                        )
                    ):
                        break
                    selected_volumes.append(expected_no)
                    selected_revisions.append(head["ast_revision"])
                    terminal = terminal_volume_digest(
                        head["manifest"], head["world_hash"], head["text_hash"]
                    )
                    last_chapter = head["last_chapter"]
                prefix = """
                    WITH heads AS (
                        SELECT * FROM unnest(%s::int[],%s::int[]) AS h(volume_no,ast_revision)
                    ), selected AS (
                        SELECT c.volume_no,c.ast_revision,c.chapter_no,c.lifecycle,
                               CASE WHEN v.roadmap_json->'commit_manifest'->(c.chapter_no::text) IS NOT NULL
                                  THEN cp.status='COMPLETED' AND
                                       cp.input_digest=v.roadmap_json->'commit_manifest'->(c.chapter_no::text)->>'input_digest' AND
                                       cp.output_digest=v.roadmap_json->'commit_manifest'->(c.chapter_no::text)->>'final_text_hash'
                                  ELSE v.roadmap_json->'rendered_chapters'->>(c.chapter_no::text) ~ '^[a-f0-9]{64}$'
                               END AS frozen_evidence,
                               row_number() OVER (ORDER BY c.volume_no,c.chapter_no) AS expected
                        FROM novel_forge_vnext.volume_ir_chapters c
                        JOIN heads USING (volume_no,ast_revision)
                        JOIN novel_forge_vnext.volume_compilations v USING (book_id,volume_no,ast_revision)
                        LEFT JOIN novel_forge_vnext.run_checkpoints cp ON cp.book_id=c.book_id AND cp.volume_no=c.volume_no
                            AND cp.phase='pass4_commit' AND cp.unit_id=c.chapter_no::text
                        WHERE c.book_id=%s
                    ), frontier AS (
                        SELECT *, bool_and(expected=chapter_no AND (lifecycle='RENDERED_PROSE' OR
                            (lifecycle='PUBLISHED_FROZEN' AND coalesce(frozen_evidence,false))))
                            OVER (ORDER BY volume_no,chapter_no) AS committed FROM selected
                    )
                """
                restriction = """EXISTS (SELECT 1 FROM frontier f WHERE f.committed AND
                    (f.volume_no,f.ast_revision,f.chapter_no)=(e.volume_no,e.ast_revision,e.chapter_no))"""
                args = [selected_volumes, selected_revisions, book_id]
                selector_args = []
            rows = cursor.execute(
                prefix
                + """
                SELECT COALESCE(
                    jsonb_path_query_first(c.chapter_ir_json, '$.events[*] ? (@.event_id == $id)', identity.vars),
                    jsonb_path_query_first(c.chapter_ir_json, '$.offscreen_events[*] ? (@.event_id == $id)', identity.vars),
                    jsonb_path_query_first(c.chapter_ir_json, '$.scenes[*].events[*] ? (@.event_id == $id)', identity.vars)
                ) AS canonical_event
                FROM novel_forge_vnext.world_events AS e
                JOIN novel_forge_vnext.volume_ir_chapters AS c
                    USING (book_id, volume_no, ast_revision, chapter_no)
                CROSS JOIN LATERAL (SELECT jsonb_build_object('id', e.event_id) AS vars) AS identity
                WHERE e.book_id = %s AND e.chapter_no < %s AND """
                + restriction
                + """
                  AND (e.entity_refs && %s::text[] OR e.region = ANY(%s::text[]))
                ORDER BY e.chapter_no DESC, e.seq_in_chapter DESC, e.volume_no DESC,
                         e.event_id COLLATE "C" DESC LIMIT %s
                """,
                (
                    *args,
                    book_id,
                    before_chapter,
                    *selector_args,
                    refs,
                    locations,
                    limit,
                ),
            ).fetchall()
        # The event index selects hits. The chapter JSON preserves visibility and operation evidence.
        return [WorldEvent.model_validate(row["canonical_event"]) for row in rows]

    def save_back_patch(
        self, book_id: str, volume_no: int, ast_revision: int, patch: BackPatchDirective
    ) -> None:
        key = book_id, volume_no, ast_revision
        data = patch.model_dump(mode="json")
        with self._write_volume(book_id, volume_no) as cursor:
            self._require_revision(cursor, key)
            cursor.execute(
                """
                INSERT INTO novel_forge_vnext.back_patches
                    (book_id, volume_no, ast_revision, patch_id, origin_chapter, target_chapter,
                     target_scene_no, tier, status, patch_json, attempt_id)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT DO NOTHING
                """,
                (
                    *key,
                    patch.patch_id,
                    patch.origin_chapter,
                    patch.target_chapter,
                    patch.target_scene_no,
                    patch.tier,
                    patch.status,
                    Jsonb(data),
                    patch.attempt_id or "",
                ),
            )
            saved = cursor.execute(
                """
                SELECT patch_json FROM novel_forge_vnext.back_patches
                WHERE book_id = %s AND volume_no = %s AND ast_revision = %s AND patch_id = %s
                  AND attempt_id = %s
                """,
                (*key, patch.patch_id, patch.attempt_id or ""),
            ).fetchone()
            if saved["patch_json"] != data:
                raise ValueError(
                    "back patch identity already exists with different evidence"
                )

    def list_back_patches(
        self, book_id: str, volume_no: int, ast_revision: int
    ) -> list[BackPatchDirective]:
        with self._cursor() as cursor:
            rows = cursor.execute(
                """
                SELECT patch_json FROM novel_forge_vnext.back_patches
                WHERE book_id = %s AND volume_no = %s AND ast_revision = %s
                ORDER BY patch_id COLLATE "C", attempt_id COLLATE "C"
                """,
                (book_id, volume_no, ast_revision),
            ).fetchall()
        return [BackPatchDirective.model_validate(row["patch_json"]) for row in rows]

    def list_volume_back_patches(
        self, book_id: str, volume_no: int, through_revision: int
    ) -> list[BackPatchDirective]:
        with self._cursor() as cursor:
            rows = cursor.execute(
                """
                SELECT patch_json FROM novel_forge_vnext.back_patches
                WHERE book_id = %s AND volume_no = %s AND ast_revision <= %s
                ORDER BY ast_revision, patch_id COLLATE "C", attempt_id COLLATE "C"
                """,
                (book_id, volume_no, through_revision),
            ).fetchall()
        return [BackPatchDirective.model_validate(row["patch_json"]) for row in rows]

    def save_daemon_turn(
        self, book_id: str, volume_no: int, ast_revision: int, turn: DaemonMoveProposal
    ) -> None:
        key = book_id, volume_no, ast_revision
        data = turn.model_dump(mode="json")
        with self._write_volume(book_id, volume_no) as cursor:
            self._require_revision(cursor, key)
            cursor.execute(
                """
                INSERT INTO novel_forge_vnext.daemon_turns
                    (book_id, volume_no, ast_revision, turn_id, daemon_id, triggered_at_chapter,
                     trigger_reason, fog_of_war_sha256, proposal_json, arbitration_status)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT DO NOTHING
                """,
                (
                    *key,
                    turn.turn_id,
                    turn.daemon_id,
                    turn.triggered_at_chapter,
                    turn.trigger_reason,
                    turn.fog_of_war_sha256,
                    Jsonb(data),
                    turn.arbitration_status,
                ),
            )
            saved = cursor.execute(
                """
                SELECT proposal_json FROM novel_forge_vnext.daemon_turns
                WHERE book_id = %s AND volume_no = %s AND ast_revision = %s AND turn_id = %s
                """,
                (*key, turn.turn_id),
            ).fetchone()
            if saved["proposal_json"] != data:
                raise ValueError(
                    "daemon turn identity already exists with different evidence"
                )

    def list_daemon_turns(
        self, book_id: str, volume_no: int, ast_revision: int
    ) -> list[DaemonMoveProposal]:
        with self._cursor() as cursor:
            rows = cursor.execute(
                """
                SELECT proposal_json FROM novel_forge_vnext.daemon_turns
                WHERE book_id = %s AND volume_no = %s AND ast_revision = %s
                ORDER BY turn_id COLLATE "C"
                """,
                (book_id, volume_no, ast_revision),
            ).fetchall()
        return [DaemonMoveProposal.model_validate(row["proposal_json"]) for row in rows]

    @staticmethod
    def _require_revision(cursor, key: tuple[str, int, int]) -> None:
        row = cursor.execute(
            """
            SELECT 1 FROM novel_forge_vnext.volume_compilations
            WHERE book_id = %s AND volume_no = %s AND ast_revision = %s
            """,
            key,
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown volume revision {key}")

    def delete_volume_revision(
        self, book_id: str, volume_no: int, ast_revision: int
    ) -> None:
        with self._write_volume(book_id, volume_no) as cursor:
            key = book_id, volume_no, ast_revision
            ast = self._load_ast(cursor, *key)
            if ast is None:
                return
            for chapter in ast.chapters:
                assert_chapter_mutable(chapter)
            cursor.execute(
                """
                DELETE FROM novel_forge_vnext.volume_compilations
                WHERE book_id = %s AND volume_no = %s AND ast_revision = %s
                """,
                key,
            )
