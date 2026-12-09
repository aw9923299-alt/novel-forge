"""Commit one completed render to both stores before publishing its filesystem mirrors."""

from collections.abc import Sequence
from contextlib import contextmanager
from copy import copy
from dataclasses import replace

from psycopg.rows import dict_row

from novel_forge.v2.models import (
    ChapterArtifact,
    EntityEventRecord,
    SceneDraft,
    StateLedger,
)
from novel_forge.v2.storage import InMemoryStoryStore, PostgresStoryStore

from .checkpoints import (
    RunCheckpoint,
    artifact_has_final_text_hash,
    bind_final_text_hash,
    chapter_ir_digest,
    final_text_hash,
)
from .models import ReplayReport, VolumeAST, canonical_sha256
from .storage import (
    InMemoryVNextStore,
    PostgresVNextStore,
    RevisionConflictError,
    _VOLUME_LOCK,
)


@contextmanager
def _atomic_stores(vnext, story, book, volume, *, stage_memory_story=True):
    if isinstance(story, InMemoryStoryStore) and isinstance(vnext, InMemoryVNextStore):
        with story._lock, vnext._lock:
            if not stage_memory_story:
                yield story, None
                return
            # Copy only collections changed by the V2 commit; their existing values are immutable here.
            staged = copy(story)
            staged.workspace_dir = None
            staged._books = {}
            if history := story._books.get(book):
                staged._books[book] = replace(
                    history,
                    ledgers=history.ledgers.copy(),
                    artifacts=history.artifacts.copy(),
                    entity_events=history.entity_events.copy(),
                )
            yield staged, None
            if book in staged._books:
                story._books[book] = staged._books[book]
        return
    if not isinstance(story, PostgresStoryStore) or not isinstance(
        vnext, PostgresVNextStore
    ):
        raise TypeError("chapter commit requires matching memory or PostgreSQL stores")
    # A factory-backed V2 store can point elsewhere. Confirm the physical endpoint before a shared write.
    with story._connection() as conn:
        with vnext._cursor() as check:
            left, right = conn.info, check.connection.info
            if (left.dbname, left.hostaddr or left.host, left.port) != (
                right.dbname,
                right.hostaddr or right.host,
                right.port,
            ):
                raise ValueError("V2 and V-Next must share a PostgreSQL database")
        with conn.transaction(), conn.cursor(row_factory=dict_row) as cursor:
            story._lock_shared_transaction(conn, book)
            cursor.execute(
                "SELECT pg_advisory_xact_lock(hashtext(%s), hashtext(%s))",
                (_VOLUME_LOCK, f"{volume}:{book}"),
            )
            token = vnext._active_write.set((book, volume, cursor))
            try:
                yield story, conn
            finally:
                vnext._active_write.reset(token)


@contextmanager
def locked_artifact_reader(vnext, story, book_id: str, volume_no: int):
    """Hold the same book-then-volume locks as chapter commit while validating publication."""
    with _atomic_stores(vnext, story, book_id, volume_no, stage_memory_story=False) as (
        reader,
        conn,
    ):

        def read(chapter_no: int) -> ChapterArtifact | None:
            if conn is None:
                return reader.get_chapter_artifact(book_id, chapter_no)
            return reader._read_artifact(conn, book_id, chapter_no)

        yield read


def _require_render_revision(expected, revision, replay, number, expected_roadmap):
    if revision.roadmap != expected_roadmap or not replay.is_clean:
        raise RevisionConflictError(
            "render roadmap or replay differs from the permitted transition"
        )
    installed = expected.model_copy(
        deep=False,
        update={
            "ast_revision": expected.ast_revision + 1,
            "roadmap": expected_roadmap,
            "chapters": [
                chapter.model_copy(update={"lifecycle": "RENDERED_PROSE"})
                if chapter.chapter_no == number
                else chapter
                for chapter in expected.chapters
            ],
        },
    )
    if installed != revision or replay.ast_sha256 != revision.replay_input_sha256():
        raise RevisionConflictError(
            "render revision differs from the locked compilation"
        )


def _validate_transition(expected, revision, replay, checkpoint, artifact):
    if artifact.status != "committed" or not artifact.polished_prose:
        raise RevisionConflictError("render commit requires final prose")
    number = int(checkpoint.unit_id)
    key = str(number)
    text_hash = final_text_hash(artifact.polished_prose)
    if (
        checkpoint.book_id,
        checkpoint.volume_no,
        checkpoint.phase,
        checkpoint.status,
        checkpoint.unit_id,
        checkpoint.output_digest,
    ) != (
        expected.book_id,
        expected.volume_no,
        "pass4_commit",
        "COMPLETED",
        key,
        text_hash,
    ):
        raise RevisionConflictError(
            "chapter commit checkpoint identity or final text hash differs"
        )
    before = next(
        (item for item in expected.chapters if item.chapter_no == number), None
    )
    if before is None or before.lifecycle != "LOCKED_IR":
        raise RevisionConflictError("chapter commit requires its locked source IR")
    manifest = revision.roadmap.get("commit_manifest", {}).get(key)
    if not isinstance(manifest, dict) or (
        manifest.get("input_digest"),
        manifest.get("final_text_hash"),
        manifest.get("chapter_ir_digest"),
    ) != (checkpoint.input_digest, text_hash, chapter_ir_digest(before)):
        raise RevisionConflictError(
            "chapter manifest differs from its locked IR, input or final text"
        )
    if checkpoint.payload_refs_json.get("manifest_digest") != canonical_sha256(
        manifest
    ):
        raise RevisionConflictError(
            "completion receipt is not bound to the full manifest"
        )
    old_watermark = expected.roadmap.get("entity_index_watermark", 0)
    expected_roadmap = {
        **expected.roadmap,
        "commit_manifest": {
            **expected.roadmap.get("commit_manifest", {}),
            key: manifest,
        },
        "rendered_chapters": {
            **expected.roadmap.get("rendered_chapters", {}),
            key: canonical_sha256(artifact.polished_prose),
        },
        "entity_index_watermark": number
        if old_watermark + 1 == number
        else old_watermark,
    }
    _require_render_revision(expected, revision, replay, number, expected_roadmap)
    return number


def commit_rendered_chapter(
    vnext,
    story,
    *,
    expected: VolumeAST,
    revision: VolumeAST,
    replay: ReplayReport,
    previous: StateLedger,
    ledger: StateLedger,
    artifact: ChapterArtifact,
    expected_drafts: Sequence[SceneDraft],
    entity_events: Sequence[EntityEventRecord],
    checkpoint: RunCheckpoint,
) -> VolumeAST:
    number = _validate_transition(expected, revision, replay, checkpoint, artifact)
    book, volume = expected.book_id, expected.volume_no
    if ledger.book_id != book or ledger.current_chapter != number:
        raise RevisionConflictError(
            "render ledger differs from its compilation identity"
        )
    with _atomic_stores(vnext, story, book, volume) as (writer, conn):
        head = vnext.get_volume_ast(book, volume)
        if head is None:
            raise RevisionConflictError("render source revision does not exist")
        existing = vnext.get_checkpoint(book, volume, "pass4_commit", str(number))
        if existing is not None and existing.status == "COMPLETED":
            committed = (
                writer.get_chapter_artifact(book, number)
                if conn is None
                else writer._read_artifact(conn, book, number)
            )
            snapshot = (
                writer.get_ledger(book, number)
                if conn is None
                else writer._read_ledger(conn, book, number)
            )
            manifest = head.roadmap.get("commit_manifest", {}).get(str(number), {})
            if (
                existing.input_digest != checkpoint.input_digest
                or existing.output_digest != checkpoint.output_digest
                or not artifact_has_final_text_hash(committed)
                or existing.payload_refs_json.get("manifest_digest")
                != canonical_sha256(manifest)
                or committed.polished_prose != artifact.polished_prose
                or snapshot != ledger
                or manifest != revision.roadmap["commit_manifest"][str(number)]
            ):
                raise RevisionConflictError(
                    "existing chapter commit differs from the requested identity"
                )
            return head
        with vnext.compilation_transaction(expected):
            kwargs = {
                "expected_drafts": expected_drafts,
                "entity_events": entity_events,
            }
            if conn is not None:
                kwargs["conn"] = conn
            writer.commit_chapter(
                previous, ledger, bind_final_text_hash(artifact), **kwargs
            )
            vnext.save_volume_compilation(revision, replay)
            vnext.save_checkpoint(checkpoint)
    return revision


def confirm_legacy_rendered_chapter(
    vnext,
    story,
    *,
    expected: VolumeAST,
    revision: VolumeAST,
    replay: ReplayReport,
    previous: StateLedger,
    ledger: StateLedger,
    artifact: ChapterArtifact,
    expected_drafts: Sequence[SceneDraft],
) -> VolumeAST:
    """Recheck canonical V2 rows after validating the v3.2 filesystem receipt; preserve its legacy scope."""
    book, volume, number = expected.book_id, expected.volume_no, ledger.current_chapter
    source = next((c for c in expected.chapters if c.chapter_no == number), None)
    if (
        source is None
        or source.lifecycle != "LOCKED_IR"
        or previous.book_id != book
        or ledger.book_id != book
        or previous.current_chapter != number - 1
        or artifact.status != "committed"
        or not artifact.polished_prose
    ):
        raise RevisionConflictError(
            "legacy render cannot be bound to the locked chapter"
        )
    roadmap = {
        **expected.roadmap,
        "rendered_chapters": {
            **expected.roadmap.get("rendered_chapters", {}),
            str(number): canonical_sha256(artifact.polished_prose),
        },
    }
    _require_render_revision(expected, revision, replay, number, roadmap)
    with _atomic_stores(vnext, story, book, volume, stage_memory_story=False) as (
        reader,
        conn,
    ):
        if vnext.get_volume_ast(book, volume) is None:
            raise RevisionConflictError("legacy render source revision does not exist")
        if conn is None:
            before = reader.get_ledger(book, number - 1)
            after = reader.get_ledger(book, number)
            committed = reader.get_chapter_artifact(book, number)
            drafts = reader.get_scene_drafts(book, number)
        else:
            before = reader._read_ledger(conn, book, number - 1)
            after = reader._read_ledger(conn, book, number)
            committed = reader._read_artifact(conn, book, number)
            drafts = reader._read_scene_drafts(conn, book, number)
        if (before, after, committed, drafts) != (
            previous,
            ledger,
            artifact,
            list(expected_drafts),
        ) or any(draft.stale for draft in drafts):
            raise RevisionConflictError(
                "legacy V2 chapter evidence changed after receipt verification"
            )
        with vnext.compilation_transaction(expected):
            vnext.save_volume_compilation(revision, replay)
    return revision
