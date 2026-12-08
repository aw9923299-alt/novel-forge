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


def _check_limit(limit: int | None) -> None:
    if limit is not None and limit < 0:
        raise ValueError("limit must be nonnegative")


class InMemoryVNextStore:
    def __init__(self) -> None:
        self._lock = RLock()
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
            asts, reports = self._asts.copy(), self._reports.copy()
            patches = {key: rows.copy() for key, rows in self._patches.items()}
            turns = {key: rows.copy() for key, rows in self._turns.items()}
            try:
                yield
            except BaseException:
                self._asts, self._reports, self._patches, self._turns = (
                    asts,
                    reports,
                    patches,
                    turns,
                )
                raise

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
    ) -> list[WorldEvent]:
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
            found = [
                (
                    event.chapter_no,
                    event.seq_in_chapter,
                    ast.volume_no,
                    event.event_id,
                    event,
                )
                for ast in latest.values()
                for chapter in ast.chapters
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
    ) -> list[WorldEvent]:
        _check_limit(limit)
        refs, locations = sorted(set(entity_ids)), sorted(set(regions))
        if not (refs or locations) or limit == 0:
            return []
        with self._cursor() as cursor:
            rows = cursor.execute(
                """
                SELECT e.event_id, e.chapter_no, e.scene_no, e.seq_in_chapter, e.origin, e.op,
                       e.actor_id, e.region, e.entity_refs, e.payload_json AS payload,
                       e.preconditions, e.observable_tell
                FROM novel_forge_vnext.world_events AS e
                JOIN (
                    SELECT volume_no, max(ast_revision) AS ast_revision
                    FROM novel_forge_vnext.volume_compilations
                    WHERE book_id = %s
                    GROUP BY volume_no
                ) AS latest USING (volume_no, ast_revision)
                WHERE e.book_id = %s AND e.chapter_no < %s
                  AND (e.entity_refs && %s::text[] OR e.region = ANY(%s::text[]))
                ORDER BY e.chapter_no DESC, e.seq_in_chapter DESC, e.volume_no DESC,
                         e.event_id COLLATE "C" DESC
                LIMIT %s
                """,
                (book_id, book_id, before_chapter, refs, locations, limit),
            ).fetchall()
        return [WorldEvent.model_validate(row) for row in rows]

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
