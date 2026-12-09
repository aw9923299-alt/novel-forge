import json
import os
import re
import stat
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import TYPE_CHECKING, ContextManager, Protocol

from pydantic import BaseModel, JsonValue

from ._database import connection_factory
from .blueprint import (
    blueprint_payload,
    validate_freeze_binding,
    validate_volume_arc_freeze,
)
from .models import (
    AuditIssue,
    AuditRepair,
    BookBlueprint,
    ChapterArtifact,
    ChapterPlan,
    ChapterSkeleton,
    EntityEventRecord,
    ChapterStatus,
    FrozenBlueprintManifest,
    PacingObservation,
    SceneDraft,
    StateDelta,
    StateLedger,
    VolumeArcFreeze,
)

if TYPE_CHECKING:
    from psycopg import Connection

ConnectionFactory = Callable[[], ContextManager["Connection"]]


class SceneDraftConflictError(RuntimeError):
    pass


def _check_draft_context(
    current: Sequence[SceneDraft],
    expected: Sequence[SceneDraft],
    chapter_no: int,
) -> None:
    if list(current) != list(expected):
        raise SceneDraftConflictError(
            f"第 {chapter_no} 章的场景草稿已变化，须用当前草稿重新生成。"
        )


class StoryStore(Protocol):
    workspace_dir: Path | None

    def ensure_schema(self) -> None: ...
    def save_frozen_blueprint(
        self, blueprint: BookBlueprint, manifest: FrozenBlueprintManifest
    ) -> None: ...
    def get_latest_frozen_blueprint(
        self, book_id: str, *, blueprint_sha256: str | None = None
    ) -> tuple[BookBlueprint, FrozenBlueprintManifest] | None: ...
    def save_volume_arc_freeze(
        self, freeze: VolumeArcFreeze, *, expected_ledger: StateLedger | None = None
    ) -> None: ...
    def get_volume_arc_freezes(self, book_id: str) -> list[VolumeArcFreeze]: ...
    def save_ledger_snapshot(self, ledger: StateLedger) -> None: ...
    def append_pacing_observation(
        self, ledger: StateLedger, observation: PacingObservation
    ) -> StateLedger: ...
    def get_ledger(
        self, book_id: str, chapter_no: int | None = None
    ) -> StateLedger | None: ...
    def get_recent_conflict_tags(
        self, book_id: str, chapter_no: int | None = None
    ) -> list[list[str]]: ...
    def save_plan(
        self, book_id: str, plan: ChapterPlan, *, human_approved: bool = False
    ) -> int: ...
    def get_plan(
        self, book_id: str, chapter_no: int, version: int | None = None
    ) -> ChapterPlan | None: ...
    def get_latest_plan(self, book_id: str, chapter_no: int) -> ChapterPlan | None: ...
    def is_plan_human_approved(
        self, book_id: str, chapter_no: int, version: int | None = None
    ) -> bool: ...
    def load_plan_from_workspace(
        self, book_id: str, chapter_no: int, *, expected_plan: ChapterPlan | None = None
    ) -> ChapterPlan: ...
    def save_skeleton(
        self,
        book_id: str,
        chapter_no: int,
        skeleton: ChapterSkeleton,
        *,
        expected_version: int | None = None,
    ) -> int: ...
    def get_latest_skeleton(
        self, book_id: str, chapter_no: int
    ) -> ChapterSkeleton | None: ...
    def load_skeleton_from_workspace(
        self,
        book_id: str,
        chapter_no: int,
        *,
        expected_skeleton: ChapterSkeleton | None = None,
    ) -> ChapterSkeleton: ...
    def save_scene_draft(
        self,
        book_id: str,
        chapter_no: int,
        scene_no: int,
        prose: str,
        *,
        stale: bool = False,
        invalidate_following: bool = False,
        expected_drafts: Sequence[SceneDraft] | None = None,
        expected_skeleton: ChapterSkeleton | None = None,
    ) -> SceneDraft: ...
    def get_scene_draft(
        self, book_id: str, chapter_no: int, scene_no: int, version: int | None = None
    ) -> SceneDraft | None: ...
    def get_scene_drafts(self, book_id: str, chapter_no: int) -> list[SceneDraft]: ...
    def mark_scenes_stale(
        self, book_id: str, chapter_no: int, from_scene_no: int
    ) -> None: ...
    def save_chapter_artifact(
        self,
        book_id: str,
        chapter_no: int,
        *,
        status: ChapterStatus,
        raw_prose: str | None = None,
        polished_prose: str | None = None,
        audit_issues: list[AuditIssue] | None = None,
        auto_repair: AuditRepair | None = None,
        committed_deltas: list[StateDelta] | None = None,
        expected_drafts: Sequence[SceneDraft] | None = None,
    ) -> None: ...
    def commit_chapter(
        self,
        previous: StateLedger,
        ledger: StateLedger,
        artifact: ChapterArtifact,
        *,
        expected_drafts: Sequence[SceneDraft] | None = None,
        entity_events: Sequence[EntityEventRecord] = (),
    ) -> None: ...
    def save_entity_events(
        self, book_id: str, events: list[EntityEventRecord]
    ) -> None: ...
    def query_entity_history(
        self,
        book_id: str,
        entity_type: str,
        entity_id: str,
        limit: int = 3,
        before_chapter: int | None = None,
    ) -> list[EntityEventRecord]: ...
    def list_recent_final_prose(
        self, book_id: str, before_chapter: int, limit: int = 8
    ) -> list[tuple[int, str]]: ...
    def get_chapter_artifact(
        self, book_id: str, chapter_no: int
    ) -> ChapterArtifact | None: ...
    def get_latest_working_prose(self, book_id: str, chapter_no: int) -> str | None: ...
    def record_llm_trace(
        self,
        book_id: str,
        chapter_no: int,
        *,
        trace_id: str,
        span_id: str,
        stage: str,
        provider: str,
        model: str,
        evidence: dict[str, JsonValue],
    ) -> None: ...
    def get_llm_calls(
        self, book_id: str, chapter_no: int
    ) -> list[tuple[str, dict[str, JsonValue]]]: ...
    def rollback_to_chapter(self, book_id: str, chapter_no: int) -> None: ...
    def sync_chapter_mirrors(self, book_id: str, chapter_no: int) -> None: ...


_MIRROR_NAME = re.compile(
    r"(?:ch([0-9]{2,})_(?:ledger\.json|plan\.json|skeleton\.(?:json|md)|raw\.md|polished\.md|final\.md)"
    r"|ledger_ch([0-9]{2,})\.json)"
)
_BOOK_LOCK_NAMESPACE = 0x4E465632
_SCHEMA_LOCK_NAMESPACE = 0x4E465633
_ROLLBACK_TABLES = (
    "entity_event_index",
    "ledger_snapshots",
    "chapter_plans",
    "chapter_skeletons",
    "scene_drafts",
    "chapter_artifacts",
    "llm_traces",
)


_SCHEMA_DDL = """
CREATE SCHEMA IF NOT EXISTS {schema};

CREATE TABLE IF NOT EXISTS {schema}.ledger_snapshots (
    book_id TEXT NOT NULL,
    chapter_no INTEGER NOT NULL CHECK (chapter_no >= 0),
    ledger_json JSONB NOT NULL CHECK (jsonb_typeof(ledger_json) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, chapter_no)
);

CREATE TABLE IF NOT EXISTS {schema}.chapter_plans (
    book_id TEXT NOT NULL,
    chapter_no INTEGER NOT NULL CHECK (chapter_no > 0),
    version INTEGER NOT NULL CHECK (version > 0),
    plan_json JSONB NOT NULL CHECK (jsonb_typeof(plan_json) = 'object'),
    human_approved BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, chapter_no, version)
);

CREATE TABLE IF NOT EXISTS {schema}.chapter_skeletons (
    book_id TEXT NOT NULL,
    chapter_no INTEGER NOT NULL CHECK (chapter_no > 0),
    version INTEGER NOT NULL CHECK (version > 0),
    skeleton_json JSONB NOT NULL CHECK (jsonb_typeof(skeleton_json) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, chapter_no, version)
);

CREATE TABLE IF NOT EXISTS {schema}.scene_drafts (
    book_id TEXT NOT NULL,
    chapter_no INTEGER NOT NULL CHECK (chapter_no > 0),
    scene_no INTEGER NOT NULL CHECK (scene_no BETWEEN 1 AND 4),
    version INTEGER NOT NULL CHECK (version > 0),
    prose TEXT NOT NULL,
    stale BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, chapter_no, scene_no, version)
);

CREATE TABLE IF NOT EXISTS {schema}.chapter_artifacts (
    book_id TEXT NOT NULL,
    chapter_no INTEGER NOT NULL CHECK (chapter_no > 0),
    status TEXT NOT NULL CHECK (status IN ('planned', 'drafted', 'polished', 'committed')),
    raw_prose TEXT,
    polished_prose TEXT,
    audit_issues_json JSONB NOT NULL CHECK (jsonb_typeof(audit_issues_json) = 'array'),
    committed_deltas_json JSONB NOT NULL CHECK (jsonb_typeof(committed_deltas_json) = 'array'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, chapter_no)
);

CREATE TABLE IF NOT EXISTS {schema}.llm_traces (
    trace_id TEXT NOT NULL,
    span_id TEXT NOT NULL,
    book_id TEXT NOT NULL,
    chapter_no INTEGER NOT NULL CHECK (chapter_no > 0),
    stage TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    evidence_json JSONB NOT NULL CHECK (jsonb_typeof(evidence_json) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (trace_id, span_id)
);

CREATE TABLE IF NOT EXISTS {schema}.book_blueprints (
    book_id TEXT NOT NULL,
    freeze_id TEXT NOT NULL,
    blueprint_sha256 TEXT NOT NULL,
    blueprint_json JSONB NOT NULL CHECK (jsonb_typeof(blueprint_json) = 'object'),
    manifest_json JSONB NOT NULL CHECK (jsonb_typeof(manifest_json) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, freeze_id)
);

CREATE TABLE IF NOT EXISTS {schema}.volume_arc_freezes (
    book_id TEXT NOT NULL,
    volume_no INT NOT NULL CHECK (volume_no > 0),
    freeze_id TEXT NOT NULL,
    arcs_sha256 TEXT NOT NULL,
    arcs_json JSONB NOT NULL CHECK (jsonb_typeof(arcs_json) = 'array'),
    manifest_json JSONB NOT NULL CHECK (jsonb_typeof(manifest_json) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, volume_no, freeze_id)
);

CREATE TABLE IF NOT EXISTS {schema}.entity_event_index (
    book_id TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    chapter_no INT NOT NULL,
    entity_name TEXT NOT NULL,
    summary TEXT NOT NULL,
    state_snapshot_json JSONB NOT NULL,
    prose_excerpt TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (book_id, entity_type, entity_id, chapter_no)
);
CREATE INDEX IF NOT EXISTS idx_v2_entity_event_lookup
    ON {schema}.entity_event_index (book_id, entity_type, entity_id, chapter_no DESC);

ALTER TABLE {schema}.ledger_snapshots
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
ALTER TABLE {schema}.chapter_plans
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
ALTER TABLE {schema}.scene_drafts
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
ALTER TABLE {schema}.chapter_artifacts
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
ALTER TABLE {schema}.llm_traces
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
"""


def _check_chapter_no(chapter_no: int, *, minimum: int = 1) -> None:
    if chapter_no < minimum:
        raise ValueError(f"chapter_no must be >= {minimum}")


def _assert_same_snapshot(existing: StateLedger, ledger: StateLedger) -> None:
    if existing != ledger:
        raise ValueError(
            f"ledger snapshot for book_id {ledger.book_id!r}, "
            f"chapter_no {ledger.current_chapter} is immutable"
        )


def _append_observation(
    existing: StateLedger | None,
    artifact: ChapterArtifact | None,
    expected: StateLedger,
    observation: PacingObservation,
) -> StateLedger:
    chapter = observation.chapter_no
    if (
        chapter < 1
        or chapter != expected.current_chapter
        or existing is None
        or artifact is None
        or artifact.status != "committed"
    ):
        raise SceneDraftConflictError("Pacing requires the matching committed chapter")
    if observation in existing.pacing_history:
        return existing
    _assert_same_snapshot(existing, expected)
    if any(item.chapter_no >= chapter for item in existing.pacing_history):
        raise ValueError(f"Pacing observation for chapter_no {chapter} is immutable")
    return existing.model_copy(
        update={"pacing_history": [*existing.pacing_history, observation]}
    ).model_copy(deep=True)


def _json_mirror(model: BaseModel | None) -> str | None:
    return model.model_dump_json(indent=2) + "\n" if model is not None else None


@dataclass(frozen=True, slots=True)
class _PlanRevision:
    plan: ChapterPlan
    human_approved: bool


@dataclass(frozen=True, slots=True)
class _Trace:
    book_id: str
    chapter_no: int
    trace_id: str
    span_id: str
    stage: str
    provider: str
    model: str
    evidence: dict[str, JsonValue]

    def assert_same_record(self, existing: "_Trace") -> None:
        if existing != self:
            raise ValueError(
                f"LLM trace {self.trace_id!r}, span {self.span_id!r} is immutable"
            )


def _validate_chapter_commit(
    previous: StateLedger, ledger: StateLedger, artifact: ChapterArtifact
) -> None:
    if (
        previous.book_id != ledger.book_id
        or previous.current_chapter + 1 != ledger.current_chapter
    ):
        raise ValueError(
            "Chapter commit must advance the same book by exactly one chapter"
        )
    if artifact.status != "committed" or not artifact.polished_prose:
        raise ValueError("Chapter commit requires committed final prose")


def _next_skeleton(
    chapter_no: int,
    skeleton: ChapterSkeleton,
    previous: ChapterSkeleton | None,
    expected_version: int | None,
) -> ChapterSkeleton:
    _check_chapter_no(chapter_no)
    if skeleton.chapter_no != chapter_no:
        raise ValueError(f"skeleton.chapter_no must be {chapter_no}")
    expected = list(range(1, len(skeleton.scenes) + 1))
    if (
        not 3 <= len(expected) <= 4
        or [scene.scene_no for scene in skeleton.scenes] != expected
    ):
        raise ValueError(
            "skeleton.scenes must contain 3 to 4 consecutively numbered scenes"
        )
    version = previous.version if previous is not None else 0
    if expected_version is not None and expected_version != version:
        raise SceneDraftConflictError("章骨架已更新，请重新读取。")
    return ChapterSkeleton.model_validate(
        {**skeleton.model_dump(), "version": version + 1}
    )


def render_skeleton(skeleton: ChapterSkeleton) -> str:
    return "\n\n".join(
        f'<scene scene_no="{scene.scene_no}">\n'
        f"{scene.location}｜{'、'.join(scene.cast_ids)}\n"
        f"入场　{scene.entry_physical_state}\n动作　{scene.physical_blocking}\n"
        f"对白　{'｜'.join(scene.key_dialogue_beats)}\n离场　{scene.exit_physical_state}\n</scene>"
        for scene in skeleton.scenes
    )


class _WorkspaceStoryStore(ABC):
    def __init__(self, workspace_dir: Path | None) -> None:
        self.workspace_dir = (
            workspace_dir.resolve() if workspace_dir is not None else None
        )

    @abstractmethod
    def save_plan(
        self, book_id: str, plan: ChapterPlan, *, human_approved: bool = False
    ) -> int: ...

    @abstractmethod
    def get_plan(
        self, book_id: str, chapter_no: int, version: int | None = None
    ) -> ChapterPlan | None: ...

    def get_latest_plan(self, book_id: str, chapter_no: int) -> ChapterPlan | None:
        return self.get_plan(book_id, chapter_no)

    def load_plan_from_workspace(
        self, book_id: str, chapter_no: int, *, expected_plan: ChapterPlan | None = None
    ) -> ChapterPlan:
        directory = self._book_directory(book_id)
        if directory is None:
            raise ValueError(
                "workspace_dir is required to load a plan from the workspace"
            )
        path = directory / f"ch{chapter_no:02d}_plan.json"
        if path.is_symlink():
            raise ValueError(f"workspace plan must be a regular file: {path}")
        plan = ChapterPlan.model_validate_json(path.read_text(encoding="utf-8-sig"))
        if plan.chapter_no != chapter_no:
            raise ValueError(
                f"{path.name}: chapter_no must be {chapter_no}, got {plan.chapter_no}"
            )
        if expected_plan is not None and plan != expected_plan:
            raise SceneDraftConflictError("规划文件在校验期间变化，请重新确认。")
        self.save_plan(book_id, plan, human_approved=True)
        return plan

    @abstractmethod
    def save_skeleton(
        self,
        book_id: str,
        chapter_no: int,
        skeleton: ChapterSkeleton,
        *,
        expected_version: int | None = None,
    ) -> int: ...

    @abstractmethod
    def get_latest_skeleton(
        self, book_id: str, chapter_no: int
    ) -> ChapterSkeleton | None: ...

    def load_skeleton_from_workspace(
        self,
        book_id: str,
        chapter_no: int,
        *,
        expected_skeleton: ChapterSkeleton | None = None,
    ) -> ChapterSkeleton:
        _check_chapter_no(chapter_no)
        directory = self._book_directory(book_id)
        if directory is None:
            raise ValueError(
                "workspace_dir is required to load a skeleton from the workspace"
            )
        path = directory / f"ch{chapter_no:02d}_skeleton.json"
        if path.is_symlink():
            raise ValueError(f"workspace skeleton must be a regular file: {path}")
        skeleton = ChapterSkeleton.model_validate_json(
            path.read_text(encoding="utf-8-sig")
        )
        if expected_skeleton is not None and skeleton != expected_skeleton:
            raise SceneDraftConflictError("骨架文件在校验期间变化，请重新确认。")
        current = self.get_latest_skeleton(book_id, chapter_no)
        version = self.save_skeleton(
            book_id,
            chapter_no,
            skeleton,
            expected_version=skeleton.version if current is not None else 0,
        )
        return skeleton.model_copy(update={"version": version})

    def _publish_skeleton(
        self,
        directory: Path | None,
        chapter_no: int,
        skeleton: ChapterSkeleton | None,
    ) -> None:
        markdown = None
        if skeleton is not None:
            markdown = f"# 第 {chapter_no} 章骨架 · 第 {skeleton.version} 版\n\n"
            markdown += render_skeleton(skeleton) + "\n"
            if skeleton.audit_issues:
                markdown += (
                    "\n## 核查记录\n\n"
                    + "\n".join(
                        f"- 第 {issue.scene_no or '未定位'} 场 · {issue.suggestion}"
                        for issue in skeleton.audit_issues
                    )
                    + "\n"
                )
        self._publish(
            directory,
            chapter_no,
            {"skeleton.json": _json_mirror(skeleton), "skeleton.md": markdown},
        )

    def record_llm_trace(
        self,
        book_id: str,
        chapter_no: int,
        *,
        trace_id: str,
        span_id: str,
        stage: str,
        provider: str,
        model: str,
        evidence: dict[str, JsonValue],
    ) -> None:
        self._book_directory(book_id)
        _check_chapter_no(chapter_no)
        payload = json.loads(json.dumps(evidence, allow_nan=False))
        if not isinstance(payload, dict):
            raise ValueError("LLM trace evidence must be a JSON object")
        self._save_trace(
            _Trace(
                book_id, chapter_no, trace_id, span_id, stage, provider, model, payload
            )
        )

    @abstractmethod
    def _save_trace(self, trace: _Trace) -> None: ...

    def _book_directory(self, book_id: str) -> Path | None:
        if (
            not book_id
            or book_id.endswith((".", " "))
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', book_id)
            or PureWindowsPath(book_id).is_reserved()
        ):
            raise ValueError(
                f"book_id must be a single safe workspace name: {book_id!r}"
            )
        if self.workspace_dir is None:
            return None
        directory = self.workspace_dir / book_id
        try:
            entry = directory.lstat()
        except FileNotFoundError:
            return directory
        if stat.S_ISLNK(entry.st_mode) or getattr(
            entry, "st_reparse_tag", 0
        ) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1):
            raise ValueError(
                f"book_id must name its own workspace directory: {book_id!r}"
            )
        return directory

    def _publish(
        self, directory: Path | None, chapter_no: int, mirrors: dict[str, str | None]
    ) -> None:
        if directory is None:
            return
        for suffix, content in mirrors.items():
            filename = (
                f"ledger_ch{chapter_no:02d}.json"
                if suffix == "committed_ledger"
                else f"ch{chapter_no:02d}_{suffix}"
            )
            path = directory / filename
            if content is None:
                path.unlink(missing_ok=True)
            else:
                self._atomic_write(path, content)

    def _publish_chapter(
        self,
        directory: Path | None,
        chapter_no: int,
        ledger: StateLedger | None,
        revision: _PlanRevision | None,
        artifact: ChapterArtifact | None,
    ) -> None:
        committed = artifact is not None and artifact.status == "committed"
        self._publish(
            directory,
            chapter_no,
            {
                "ledger.json": _json_mirror(ledger),
                "plan.json": _json_mirror(revision.plan if revision else None),
                "raw.md": artifact.raw_prose if artifact else None,
                "polished.md": artifact.polished_prose if artifact else None,
                "final.md": artifact.polished_prose if committed else None,
                "committed_ledger": _json_mirror(ledger) if committed else None,
            },
        )

    @staticmethod
    def _remove_future_mirrors(directory: Path | None, chapter_no: int) -> None:
        if directory is not None and directory.is_dir():
            for path in directory.iterdir():
                match = _MIRROR_NAME.fullmatch(path.name)
                if match is not None and int(match[1] or match[2]) > chapter_no:
                    path.unlink(missing_ok=True)

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_file = NamedTemporaryFile(dir=path.parent, delete=False)
        temporary = Path(temp_file.name)
        try:
            with temp_file:
                temp_file.write(content.encode("utf-8"))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@dataclass(slots=True)
class _BookHistory:
    blueprints: dict[str, tuple[BookBlueprint, FrozenBlueprintManifest]] = field(
        default_factory=dict
    )
    volume_freezes: dict[tuple[int, str], VolumeArcFreeze] = field(default_factory=dict)
    ledgers: dict[int, StateLedger] = field(default_factory=dict)
    skeletons: dict[int, list[ChapterSkeleton]] = field(default_factory=dict)
    plans: dict[int, list[_PlanRevision]] = field(default_factory=dict)
    drafts: dict[tuple[int, int], list[SceneDraft]] = field(default_factory=dict)
    artifacts: dict[int, ChapterArtifact] = field(default_factory=dict)
    entity_events: dict[tuple[str, str, int], EntityEventRecord] = field(
        default_factory=dict
    )


class InMemoryStoryStore(_WorkspaceStoryStore):
    def __init__(self, workspace_dir: Path | None = None) -> None:
        super().__init__(workspace_dir)
        self._books: dict[str, _BookHistory] = {}
        self._traces: dict[tuple[str, str], _Trace] = {}
        self._lock = RLock()

    def ensure_schema(self) -> None:
        return None

    def save_frozen_blueprint(
        self, blueprint: BookBlueprint, manifest: FrozenBlueprintManifest
    ) -> None:
        record = blueprint.model_copy(deep=True), manifest.model_copy(deep=True)
        validate_freeze_binding(*record)
        self._book_directory(manifest.book_id)
        with self._lock:
            history = self._books.setdefault(manifest.book_id, _BookHistory())
            if history.blueprints.setdefault(manifest.freeze_id, record) != record:
                raise ValueError(
                    f"Blueprint freeze {manifest.freeze_id!r} is immutable"
                )

    def get_latest_frozen_blueprint(
        self, book_id: str, *, blueprint_sha256: str | None = None
    ) -> tuple[BookBlueprint, FrozenBlueprintManifest] | None:
        with self._lock:
            history = self._books.get(book_id)
            if history is None:
                return None
            record = max(
                (
                    pair
                    for pair in history.blueprints.values()
                    if blueprint_sha256 is None
                    or pair[1].blueprint_sha256 == blueprint_sha256
                ),
                key=lambda pair: (pair[1].frozen_at, pair[1].freeze_id),
                default=None,
            )
            return deepcopy(record)

    def save_volume_arc_freeze(
        self, freeze: VolumeArcFreeze, *, expected_ledger: StateLedger | None = None
    ) -> None:
        freeze = freeze.model_copy(deep=True)
        validate_volume_arc_freeze(freeze)
        self._book_directory(freeze.book_id)
        with self._lock:
            if (
                expected_ledger is not None
                and self.get_ledger(freeze.book_id) != expected_ledger
            ):
                raise ValueError("入账前沿已变，须基于最新账本重滚卷纲。")
            history = self._books.setdefault(freeze.book_id, _BookHistory())
            key = freeze.volume_no, freeze.freeze_id
            if history.volume_freezes.setdefault(key, freeze) != freeze:
                raise ValueError(f"Volume arc freeze {freeze.freeze_id!r} is immutable")

    def get_volume_arc_freezes(self, book_id: str) -> list[VolumeArcFreeze]:
        with self._lock:
            history = self._books.get(book_id)
            if history is None:
                return []
            return deepcopy(
                sorted(
                    history.volume_freezes.values(),
                    key=lambda item: (item.volume_no, item.frozen_at, item.freeze_id),
                )
            )

    def append_pacing_observation(
        self, ledger: StateLedger, observation: PacingObservation
    ) -> StateLedger:
        book_id, chapter = ledger.book_id, ledger.current_chapter
        directory = self._book_directory(book_id)
        with self._lock:
            history = self._books.get(book_id)
            updated = _append_observation(
                history.ledgers.get(chapter) if history else None,
                history.artifacts.get(chapter) if history else None,
                ledger,
                observation,
            )
            assert history is not None
            history.ledgers[chapter] = updated
            mirrors = {
                "ledger.json": _json_mirror(updated),
                "committed_ledger": _json_mirror(updated),
            }
            self._publish(directory, chapter, mirrors)
            return updated.model_copy(deep=True)

    def save_ledger_snapshot(self, ledger: StateLedger) -> None:
        ledger = StateLedger.model_validate(ledger.model_dump())
        directory = self._book_directory(ledger.book_id)
        with self._lock:
            history = self._books.setdefault(ledger.book_id, _BookHistory())
            existing = history.ledgers.setdefault(ledger.current_chapter, ledger)
            _assert_same_snapshot(existing, ledger)
            self._publish(
                directory,
                ledger.current_chapter,
                {"ledger.json": _json_mirror(existing)},
            )

    def get_ledger(
        self, book_id: str, chapter_no: int | None = None
    ) -> StateLedger | None:
        with self._lock:
            history = self._books.get(book_id)
            if not history or not history.ledgers:
                return None
            key = max(history.ledgers) if chapter_no is None else chapter_no
            ledger = history.ledgers.get(key)
            return ledger.model_copy(deep=True) if ledger else None

    def get_recent_conflict_tags(
        self, book_id: str, chapter_no: int | None = None
    ) -> list[list[str]]:
        with self._lock:
            history = self._books.get(book_id)
            if not history or not history.ledgers:
                return []
            end = max(history.ledgers) if chapter_no is None else chapter_no
            return [
                list(history.ledgers[number].recent_conflict_tags)
                for number in range(max(1, end - 2), end + 1)
                if number in history.ledgers
            ]

    def save_plan(
        self, book_id: str, plan: ChapterPlan, *, human_approved: bool = False
    ) -> int:
        plan = ChapterPlan.model_validate(plan.model_dump())
        directory = self._book_directory(book_id)
        with self._lock:
            history = self._books.setdefault(book_id, _BookHistory())
            versions = history.plans.setdefault(plan.chapter_no, [])
            versions.append(_PlanRevision(plan, human_approved))
            self._publish(directory, plan.chapter_no, {"plan.json": _json_mirror(plan)})
            return len(versions)

    def _plan_revision(
        self, book_id: str, chapter_no: int, version: int | None = None
    ) -> _PlanRevision | None:
        history = self._books.get(book_id)
        revisions = history.plans.get(chapter_no, []) if history else []
        number = len(revisions) if version is None else version
        return revisions[number - 1] if 1 <= number <= len(revisions) else None

    def get_plan(
        self, book_id: str, chapter_no: int, version: int | None = None
    ) -> ChapterPlan | None:
        with self._lock:
            revision = self._plan_revision(book_id, chapter_no, version)
            return revision.plan.model_copy(deep=True) if revision else None

    def is_plan_human_approved(
        self, book_id: str, chapter_no: int, version: int | None = None
    ) -> bool:
        with self._lock:
            revision = self._plan_revision(book_id, chapter_no, version)
            return revision.human_approved if revision else False

    def save_skeleton(
        self,
        book_id: str,
        chapter_no: int,
        skeleton: ChapterSkeleton,
        *,
        expected_version: int | None = None,
    ) -> int:
        directory = self._book_directory(book_id)
        with self._lock:
            history = self._books.setdefault(book_id, _BookHistory())
            artifact = history.artifacts.get(chapter_no)
            if artifact is not None and artifact.status == "committed":
                raise SceneDraftConflictError("已入账章节不能更新骨架")
            versions = history.skeletons.get(chapter_no, [])
            previous = versions[-1] if versions else None
            saved = _next_skeleton(chapter_no, skeleton, previous, expected_version)
            if previous is None or previous.scenes != saved.scenes:
                self._mark_scenes_stale(history, chapter_no, 1)
            history.skeletons.setdefault(chapter_no, []).append(saved)
            self._publish_skeleton(directory, chapter_no, saved)
            return saved.version

    def get_latest_skeleton(
        self, book_id: str, chapter_no: int
    ) -> ChapterSkeleton | None:
        with self._lock:
            history = self._books.get(book_id)
            versions = history.skeletons.get(chapter_no) if history else None
            return versions[-1].model_copy(deep=True) if versions else None

    def save_scene_draft(
        self,
        book_id: str,
        chapter_no: int,
        scene_no: int,
        prose: str,
        *,
        stale: bool = False,
        invalidate_following: bool = False,
        expected_drafts: Sequence[SceneDraft] | None = None,
        expected_skeleton: ChapterSkeleton | None = None,
    ) -> SceneDraft:
        self._book_directory(book_id)
        _check_chapter_no(chapter_no)
        draft = SceneDraft(scene_no=scene_no, prose=prose, version=1, stale=stale)
        with self._lock:
            if expected_drafts is not None:
                latest = self.get_ledger(book_id)
                if latest is not None and latest.current_chapter >= chapter_no:
                    raise SceneDraftConflictError("已入账章节不能更新场景")
                _check_draft_context(
                    self.get_scene_drafts(book_id, chapter_no),
                    expected_drafts,
                    chapter_no,
                )
            if (
                expected_skeleton is not None
                and self.get_latest_skeleton(book_id, chapter_no) != expected_skeleton
            ):
                raise SceneDraftConflictError("写作所用的章骨架已变化。")
            history = self._books.setdefault(book_id, _BookHistory())
            versions = history.drafts.setdefault((chapter_no, draft.scene_no), [])
            draft.version = len(versions) + 1
            versions.append(draft)
            if invalidate_following:
                self._mark_scenes_stale(history, chapter_no, draft.scene_no + 1)
            return draft.model_copy(deep=True)

    def get_scene_draft(
        self, book_id: str, chapter_no: int, scene_no: int, version: int | None = None
    ) -> SceneDraft | None:
        with self._lock:
            history = self._books.get(book_id)
            drafts = history.drafts.get((chapter_no, scene_no), []) if history else []
            number = len(drafts) if version is None else version
            return (
                drafts[number - 1].model_copy(deep=True)
                if 1 <= number <= len(drafts)
                else None
            )

    def get_scene_drafts(self, book_id: str, chapter_no: int) -> list[SceneDraft]:
        with self._lock:
            history = self._books.get(book_id)
            if history is None:
                return []
            return [
                revisions[-1].model_copy(deep=True)
                for (chapter, _), revisions in sorted(history.drafts.items())
                if chapter == chapter_no
            ]

    def mark_scenes_stale(
        self, book_id: str, chapter_no: int, from_scene_no: int
    ) -> None:
        self._book_directory(book_id)
        _check_chapter_no(chapter_no)
        if from_scene_no < 1:
            raise ValueError("from_scene_no must be >= 1")
        with self._lock:
            history = self._books.get(book_id)
            if history is not None:
                self._mark_scenes_stale(history, chapter_no, from_scene_no)

    @staticmethod
    def _mark_scenes_stale(
        history: _BookHistory, chapter_no: int, from_scene_no: int
    ) -> None:
        for (chapter, scene), revisions in history.drafts.items():
            if chapter == chapter_no and scene >= from_scene_no:
                revisions[-1].stale = True

    def save_chapter_artifact(
        self,
        book_id: str,
        chapter_no: int,
        *,
        status: ChapterStatus,
        raw_prose: str | None = None,
        polished_prose: str | None = None,
        audit_issues: list[AuditIssue] | None = None,
        auto_repair: AuditRepair | None = None,
        committed_deltas: list[StateDelta] | None = None,
        expected_drafts: Sequence[SceneDraft] | None = None,
    ) -> None:
        directory = self._book_directory(book_id)
        _check_chapter_no(chapter_no)
        artifact = ChapterArtifact(
            status=status,
            raw_prose=raw_prose,
            polished_prose=polished_prose,
            audit_issues=audit_issues or [],
            auto_repair=auto_repair,
            committed_deltas=committed_deltas or [],
        ).model_copy(deep=True)
        with self._lock:
            if expected_drafts is not None:
                latest = self.get_ledger(book_id)
                if latest is not None and latest.current_chapter >= chapter_no:
                    raise SceneDraftConflictError("已入账章节不能更新工作稿")
                _check_draft_context(
                    self.get_scene_drafts(book_id, chapter_no),
                    expected_drafts,
                    chapter_no,
                )
            history = self._books.setdefault(book_id, _BookHistory())
            history.artifacts[chapter_no] = artifact
            self._publish(
                directory,
                chapter_no,
                {"raw.md": raw_prose, "polished.md": polished_prose},
            )

    def commit_chapter(
        self,
        previous: StateLedger,
        ledger: StateLedger,
        artifact: ChapterArtifact,
        *,
        expected_drafts: Sequence[SceneDraft] | None = None,
        entity_events: Sequence[EntityEventRecord] = (),
    ) -> None:
        _validate_chapter_commit(previous, ledger, artifact)
        book_id, chapter_no = ledger.book_id, ledger.current_chapter
        if any(event.chapter_no != chapter_no for event in entity_events):
            raise ValueError("Entity events must belong to the committed chapter")
        directory = self._book_directory(book_id)
        snapshot = ledger.model_copy(deep=True)
        record = artifact.model_copy(deep=True)
        events = self._copy_entity_events(entity_events)
        with self._lock:
            if self.get_ledger(book_id) != previous:
                raise SceneDraftConflictError(
                    "Ledger frontier changed before chapter commit"
                )
            if expected_drafts is not None:
                _check_draft_context(
                    self.get_scene_drafts(book_id, chapter_no),
                    expected_drafts,
                    chapter_no,
                )
            history = self._books[book_id]
            history.ledgers[chapter_no] = snapshot
            history.artifacts[chapter_no] = record
            history.entity_events.update(events)
            self._publish(
                directory,
                chapter_no,
                {
                    "ledger.json": _json_mirror(snapshot),
                    "raw.md": record.raw_prose,
                    "polished.md": record.polished_prose,
                    "final.md": record.polished_prose,
                    "committed_ledger": _json_mirror(snapshot),
                },
            )

    @staticmethod
    def _copy_entity_events(
        events: Sequence[EntityEventRecord],
    ) -> dict[tuple[str, str, int], EntityEventRecord]:
        return {
            (event.entity_type, event.entity_id, event.chapter_no): event.model_copy(
                deep=True
            )
            for event in events
        }

    def save_entity_events(self, book_id: str, events: list[EntityEventRecord]) -> None:
        records = self._copy_entity_events(events)
        with self._lock:
            self._books.setdefault(book_id, _BookHistory()).entity_events.update(
                records
            )

    def query_entity_history(
        self,
        book_id: str,
        entity_type: str,
        entity_id: str,
        limit: int = 3,
        before_chapter: int | None = None,
    ) -> list[EntityEventRecord]:
        with self._lock:
            history = self._books.get(book_id)
            if history is None or limit <= 0:
                return []
            events = (
                value
                for (kind, key, number), value in history.entity_events.items()
                if kind == entity_type
                and key == entity_id
                and (before_chapter is None or number < before_chapter)
            )
            return [
                event.model_copy(deep=True)
                for event in sorted(events, key=lambda event: -event.chapter_no)[:limit]
            ]

    def list_recent_final_prose(
        self, book_id: str, before_chapter: int, limit: int = 8
    ) -> list[tuple[int, str]]:
        with self._lock:
            history = self._books.get(book_id)
            if history is None or limit <= 0:
                return []
            return [
                (number, artifact.polished_prose)
                for number, artifact in sorted(history.artifacts.items(), reverse=True)
                if number < before_chapter
                and artifact.status == "committed"
                and artifact.polished_prose is not None
            ][:limit]

    def get_chapter_artifact(
        self, book_id: str, chapter_no: int
    ) -> ChapterArtifact | None:
        with self._lock:
            history = self._books.get(book_id)
            artifact = history.artifacts.get(chapter_no) if history else None
            return artifact.model_copy(deep=True) if artifact else None

    def get_latest_working_prose(self, book_id: str, chapter_no: int) -> str | None:
        with self._lock:
            history = self._books.get(book_id)
            artifact = history.artifacts.get(chapter_no) if history else None
            if artifact is None:
                return None
            return (
                artifact.polished_prose
                if artifact.polished_prose is not None
                else artifact.raw_prose
            )

    def _save_trace(self, trace: _Trace) -> None:
        with self._lock:
            existing = self._traces.setdefault((trace.trace_id, trace.span_id), trace)
            trace.assert_same_record(existing)

    def get_llm_calls(
        self, book_id: str, chapter_no: int
    ) -> list[tuple[str, dict[str, JsonValue]]]:
        with self._lock:
            return [
                (trace.stage, deepcopy(trace.evidence))
                for trace in self._traces.values()
                if trace.book_id == book_id
                and trace.chapter_no == chapter_no
                and trace.span_id == "call"
            ]

    def rollback_to_chapter(self, book_id: str, chapter_no: int) -> None:
        directory = self._book_directory(book_id)
        _check_chapter_no(chapter_no, minimum=0)
        with self._lock:
            retained_traces = {
                key: trace
                for key, trace in self._traces.items()
                if trace.book_id != book_id or trace.chapter_no <= chapter_no
            }
            history = self._books.get(book_id)
            if history:
                self._books[book_id] = _BookHistory(
                    blueprints=history.blueprints,
                    volume_freezes=history.volume_freezes,
                    skeletons={
                        key: value
                        for key, value in history.skeletons.items()
                        if key <= chapter_no
                    },
                    ledgers={
                        key: value
                        for key, value in history.ledgers.items()
                        if key <= chapter_no
                    },
                    plans={
                        key: value
                        for key, value in history.plans.items()
                        if key <= chapter_no
                    },
                    drafts={
                        key: value
                        for key, value in history.drafts.items()
                        if key[0] <= chapter_no
                    },
                    artifacts={
                        key: value
                        for key, value in history.artifacts.items()
                        if key <= chapter_no
                    },
                    entity_events={
                        key: value
                        for key, value in history.entity_events.items()
                        if key[2] <= chapter_no
                    },
                )
            self._traces = retained_traces
            self._remove_future_mirrors(directory, chapter_no)

    def sync_chapter_mirrors(self, book_id: str, chapter_no: int) -> None:
        directory = self._book_directory(book_id)
        with self._lock:
            self._publish_skeleton(
                directory, chapter_no, self.get_latest_skeleton(book_id, chapter_no)
            )
            self._publish_chapter(
                directory,
                chapter_no,
                self.get_ledger(book_id, chapter_no),
                self._plan_revision(book_id, chapter_no),
                self.get_chapter_artifact(book_id, chapter_no),
            )


class PostgresStoryStore(_WorkspaceStoryStore):
    def __init__(
        self,
        dsn_or_conn_factory: str | ConnectionFactory | None,
        workspace_dir: Path,
        schema: str = "novel_forge_v2",
        *,
        role: str | None = None,
    ) -> None:
        super().__init__(workspace_dir)
        if not schema or "\x00" in schema or len(schema.encode("utf-8")) > 63:
            raise ValueError(
                "schema must be a valid PostgreSQL identifier of at most 63 bytes"
            )
        if schema in {"public", "information_schema"} or schema.startswith("pg_"):
            raise ValueError("story tables need a schema dedicated to V2")
        from psycopg import sql
        from psycopg.pq import TransactionStatus
        from psycopg.rows import tuple_row
        from psycopg.types.json import Jsonb

        self.schema = schema
        self._sql = sql.SQL
        self._schema_identifier = sql.Identifier(schema)
        self._tuple_row = tuple_row
        self._idle = TransactionStatus.IDLE
        self._jsonb = Jsonb
        if callable(dsn_or_conn_factory):
            self._connection_factory = dsn_or_conn_factory
        else:
            url = (
                dsn_or_conn_factory or os.environ.get("NOVEL_FORGE_DATABASE_URL") or ""
            ).strip()
            if not url:
                raise ValueError(
                    "NOVEL_FORGE_DATABASE_URL or a database DSN is required"
                )
            self._connection_factory = connection_factory(url, role=role)

    @contextmanager
    def _connection(self) -> Iterator["Connection"]:
        with self._connection_factory() as db:
            if db.info.transaction_status != self._idle:
                raise ValueError(
                    "connection factory must supply an idle PostgreSQL session"
                )
            yield db

    def _execute(self, db: "Connection", query: str, params: tuple | None = None):
        statement = self._sql(query).format(schema=self._schema_identifier)
        return db.cursor(row_factory=self._tuple_row).execute(statement, params)

    def ensure_schema(self) -> None:
        with self._connection() as db, db.transaction(), db.cursor() as cursor:
            cursor.execute(
                "SELECT pg_catalog.pg_advisory_xact_lock(%s, pg_catalog.hashtext(%s))",
                (_SCHEMA_LOCK_NAMESPACE, self.schema),
            )
            statement = self._sql(_SCHEMA_DDL).format(schema=self._schema_identifier)
            cursor.execute(statement, prepare=False)

    @contextmanager
    def _book_connection(self, book_id: str) -> Iterator["Connection"]:
        params = (_BOOK_LOCK_NAMESPACE, f"{self.schema}:{book_id}")
        with self._connection() as db:
            try:
                with db.transaction():
                    db.execute(
                        "SELECT pg_catalog.pg_advisory_lock(%s, pg_catalog.hashtext(%s))",
                        params,
                    )
            except BaseException:
                db.close()
                raise
            try:
                yield db
            finally:
                if not db.closed:
                    try:
                        with db.transaction():
                            db.execute(
                                "SELECT pg_catalog.pg_advisory_unlock(%s, pg_catalog.hashtext(%s))",
                                params,
                            )
                    except BaseException:
                        db.close()
                        raise

    def save_frozen_blueprint(
        self, blueprint: BookBlueprint, manifest: FrozenBlueprintManifest
    ) -> None:
        blueprint, manifest = (
            blueprint.model_copy(deep=True),
            manifest.model_copy(deep=True),
        )
        validate_freeze_binding(blueprint, manifest)
        self._book_directory(manifest.book_id)
        key = manifest.book_id, manifest.freeze_id
        values = (
            blueprint_payload(blueprint, manifest.blueprint_sha256),
            manifest.model_dump(mode="json"),
        )
        with self._book_connection(manifest.book_id) as db, db.transaction():
            write = self._execute(
                db,
                """
                INSERT INTO {schema}.book_blueprints
                    (book_id, freeze_id, blueprint_sha256, blueprint_json, manifest_json)
                VALUES (%s, %s, %s, %s, %s) ON CONFLICT (book_id, freeze_id) DO NOTHING
                """,
                (
                    *key,
                    manifest.blueprint_sha256,
                    *(self._jsonb(item) for item in values),
                ),
            )
            if write.rowcount == 0:
                existing = self._execute(
                    db,
                    """
                    SELECT blueprint_sha256, blueprint_json, manifest_json
                    FROM {schema}.book_blueprints WHERE book_id = %s AND freeze_id = %s
                    """,
                    key,
                ).fetchone()
                if existing != (manifest.blueprint_sha256, *values):
                    raise ValueError(
                        f"Blueprint freeze {manifest.freeze_id!r} is immutable"
                    )

    def get_latest_frozen_blueprint(
        self, book_id: str, *, blueprint_sha256: str | None = None
    ) -> tuple[BookBlueprint, FrozenBlueprintManifest] | None:
        with self._connection() as db:
            row = self._execute(
                db,
                """
                SELECT freeze_id, blueprint_sha256, blueprint_json, manifest_json
                FROM {schema}.book_blueprints
                WHERE book_id = %s AND (%s::text IS NULL OR blueprint_sha256 = %s)
                ORDER BY manifest_json->>'frozen_at' COLLATE "C" DESC, freeze_id COLLATE "C" DESC
                LIMIT 1
                """,
                (book_id, blueprint_sha256, blueprint_sha256),
            ).fetchone()
        if row is None:
            return None
        freeze_id, digest, blueprint_json, manifest_json = row
        blueprint = BookBlueprint.model_validate(blueprint_json)
        manifest = FrozenBlueprintManifest.model_validate(manifest_json)
        if (manifest.book_id, manifest.freeze_id, manifest.blueprint_sha256) != (
            book_id,
            freeze_id,
            digest,
        ):
            raise ValueError(
                "Stored blueprint freeze identity does not match its manifest"
            )
        validate_freeze_binding(blueprint, manifest)
        if blueprint_payload(blueprint, digest) != blueprint_json:
            raise ValueError(
                "Stored blueprint payload does not match its frozen representation"
            )
        return blueprint, manifest

    def save_volume_arc_freeze(
        self, freeze: VolumeArcFreeze, *, expected_ledger: StateLedger | None = None
    ) -> None:
        freeze = freeze.model_copy(deep=True)
        validate_volume_arc_freeze(freeze)
        self._book_directory(freeze.book_id)
        key = freeze.book_id, freeze.volume_no, freeze.freeze_id
        manifest = freeze.model_dump(mode="json", exclude={"arcs"})
        arcs = [arc.model_dump(mode="json") for arc in freeze.arcs]
        with self._book_connection(freeze.book_id) as db, db.transaction():
            if (
                expected_ledger is not None
                and self._read_ledger(db, freeze.book_id, None) != expected_ledger
            ):
                raise ValueError("入账前沿已变，须基于最新账本重滚卷纲。")
            write = self._execute(
                db,
                """
                INSERT INTO {schema}.volume_arc_freezes
                    (book_id, volume_no, freeze_id, arcs_sha256, arcs_json, manifest_json)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (book_id, volume_no, freeze_id) DO NOTHING
                """,
                (*key, freeze.arcs_sha256, self._jsonb(arcs), self._jsonb(manifest)),
            )
            if write.rowcount == 0:
                existing = self._execute(
                    db,
                    """
                    SELECT arcs_sha256, arcs_json, manifest_json FROM {schema}.volume_arc_freezes
                    WHERE book_id = %s AND volume_no = %s AND freeze_id = %s
                    """,
                    key,
                ).fetchone()
                if existing != (freeze.arcs_sha256, arcs, manifest):
                    raise ValueError(
                        f"Volume arc freeze {freeze.freeze_id!r} is immutable"
                    )

    def get_volume_arc_freezes(self, book_id: str) -> list[VolumeArcFreeze]:
        with self._connection() as db:
            rows = self._execute(
                db,
                """
                SELECT volume_no, freeze_id, arcs_sha256, arcs_json, manifest_json
                FROM {schema}.volume_arc_freezes WHERE book_id = %s
                ORDER BY volume_no, manifest_json->>'frozen_at' COLLATE "C", freeze_id COLLATE "C"
                """,
                (book_id,),
            ).fetchall()
        freezes = []
        for volume_no, freeze_id, digest, arcs, manifest in rows:
            freeze = VolumeArcFreeze.model_validate({**manifest, "arcs": arcs})
            if (
                freeze.book_id,
                freeze.volume_no,
                freeze.freeze_id,
                freeze.arcs_sha256,
            ) != (book_id, volume_no, freeze_id, digest):
                raise ValueError(
                    "Stored volume arc freeze identity does not match its manifest"
                )
            validate_volume_arc_freeze(freeze)
            freezes.append(freeze)
        return freezes

    def append_pacing_observation(
        self, ledger: StateLedger, observation: PacingObservation
    ) -> StateLedger:
        book_id, chapter = ledger.book_id, ledger.current_chapter
        directory = self._book_directory(book_id)
        with self._book_connection(book_id) as db:
            with db.transaction():
                existing = self._read_ledger(db, book_id, chapter)
                updated = _append_observation(
                    existing,
                    self._read_artifact(db, book_id, chapter),
                    ledger,
                    observation,
                )
                if updated != existing:
                    self._execute(
                        db,
                        """
                        UPDATE {schema}.ledger_snapshots SET ledger_json = %s
                        WHERE book_id = %s AND chapter_no = %s
                        """,
                        (
                            self._jsonb(updated.model_dump(mode="json")),
                            book_id,
                            chapter,
                        ),
                    )
            mirrors = {
                "ledger.json": _json_mirror(updated),
                "committed_ledger": _json_mirror(updated),
            }
            self._publish(directory, chapter, mirrors)
            return updated

    def save_ledger_snapshot(self, ledger: StateLedger) -> None:
        ledger = StateLedger.model_validate(ledger.model_dump())
        directory = self._book_directory(ledger.book_id)
        key = (ledger.book_id, ledger.current_chapter)
        with self._book_connection(ledger.book_id) as db:
            with db.transaction():
                write = self._execute(
                    db,
                    """
                    INSERT INTO {schema}.ledger_snapshots (book_id, chapter_no, ledger_json)
                    VALUES (%s, %s, %s) ON CONFLICT (book_id, chapter_no) DO NOTHING
                    """,
                    (*key, self._jsonb(ledger.model_dump(mode="json"))),
                )
                if write.rowcount == 0:
                    existing = self._read_ledger(db, *key)
                    assert existing is not None
                    _assert_same_snapshot(existing, ledger)
            self._publish(
                directory, ledger.current_chapter, {"ledger.json": _json_mirror(ledger)}
            )

    def _read_ledger(
        self, db: "Connection", book_id: str, chapter_no: int | None
    ) -> StateLedger | None:
        row = self._execute(
            db,
            """
            SELECT ledger_json FROM {schema}.ledger_snapshots
            WHERE book_id = %s AND (%s::integer IS NULL OR chapter_no = %s)
            ORDER BY chapter_no DESC LIMIT 1
            """,
            (book_id, chapter_no, chapter_no),
        ).fetchone()
        return StateLedger.model_validate(row[0]) if row else None

    def get_ledger(
        self, book_id: str, chapter_no: int | None = None
    ) -> StateLedger | None:
        with self._connection() as db:
            return self._read_ledger(db, book_id, chapter_no)

    def get_recent_conflict_tags(
        self, book_id: str, chapter_no: int | None = None
    ) -> list[list[str]]:
        with self._connection() as db:
            rows = self._execute(
                db,
                """
                WITH frontier(n) AS (
                    SELECT COALESCE(%s, MAX(chapter_no)) FROM {schema}.ledger_snapshots
                    WHERE book_id = %s
                )
                SELECT ledger_json FROM {schema}.ledger_snapshots CROSS JOIN frontier
                WHERE book_id = %s AND chapter_no > 0 AND chapter_no BETWEEN n - 2 AND n
                ORDER BY chapter_no
                """,
                (chapter_no, book_id, book_id),
            ).fetchall()
        return [StateLedger.model_validate(row[0]).recent_conflict_tags for row in rows]

    def save_plan(
        self, book_id: str, plan: ChapterPlan, *, human_approved: bool = False
    ) -> int:
        plan = ChapterPlan.model_validate(plan.model_dump())
        directory = self._book_directory(book_id)
        with self._book_connection(book_id) as db:
            with db.transaction():
                row = self._execute(
                    db,
                    """
                    INSERT INTO {schema}.chapter_plans (
                        book_id, chapter_no, version, plan_json, human_approved
                    )
                    SELECT %s, %s, COALESCE(MAX(version), 0) + 1, %s, %s
                    FROM {schema}.chapter_plans WHERE book_id = %s AND chapter_no = %s
                    RETURNING version
                    """,
                    (
                        book_id,
                        plan.chapter_no,
                        self._jsonb(plan.model_dump(mode="json")),
                        human_approved,
                        book_id,
                        plan.chapter_no,
                    ),
                ).fetchone()
                assert row is not None
                version = row[0]
            self._publish(directory, plan.chapter_no, {"plan.json": _json_mirror(plan)})
            return version

    def _read_plan(
        self,
        db: "Connection",
        book_id: str,
        chapter_no: int,
        version: int | None = None,
    ) -> _PlanRevision | None:
        row = self._execute(
            db,
            """
            SELECT plan_json, human_approved FROM {schema}.chapter_plans
            WHERE book_id = %s AND chapter_no = %s AND (%s::integer IS NULL OR version = %s)
            ORDER BY version DESC LIMIT 1
            """,
            (book_id, chapter_no, version, version),
        ).fetchone()
        return (
            _PlanRevision(ChapterPlan.model_validate(row[0]), row[1]) if row else None
        )

    def get_plan(
        self, book_id: str, chapter_no: int, version: int | None = None
    ) -> ChapterPlan | None:
        with self._connection() as db:
            revision = self._read_plan(db, book_id, chapter_no, version)
        return revision.plan if revision else None

    def is_plan_human_approved(
        self, book_id: str, chapter_no: int, version: int | None = None
    ) -> bool:
        with self._connection() as db:
            revision = self._read_plan(db, book_id, chapter_no, version)
        return revision.human_approved if revision else False

    def save_skeleton(
        self,
        book_id: str,
        chapter_no: int,
        skeleton: ChapterSkeleton,
        *,
        expected_version: int | None = None,
    ) -> int:
        directory = self._book_directory(book_id)
        with self._book_connection(book_id) as db:
            with db.transaction():
                artifact = self._read_artifact(db, book_id, chapter_no)
                if artifact is not None and artifact.status == "committed":
                    raise SceneDraftConflictError("已入账章节不能更新骨架")
                previous = self._read_skeleton(db, book_id, chapter_no)
                saved = _next_skeleton(chapter_no, skeleton, previous, expected_version)
                self._execute(
                    db,
                    """
                    INSERT INTO {schema}.chapter_skeletons
                        (book_id, chapter_no, version, skeleton_json)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (
                        book_id,
                        chapter_no,
                        saved.version,
                        self._jsonb(saved.model_dump(mode="json")),
                    ),
                )
                if previous is None or previous.scenes != saved.scenes:
                    self._mark_scenes_stale(db, book_id, chapter_no, 1)
            self._publish_skeleton(directory, chapter_no, saved)
            return saved.version

    def _read_skeleton(
        self,
        db: "Connection",
        book_id: str,
        chapter_no: int,
    ) -> ChapterSkeleton | None:
        row = self._execute(
            db,
            """
            SELECT skeleton_json FROM {schema}.chapter_skeletons
            WHERE book_id = %s AND chapter_no = %s ORDER BY version DESC LIMIT 1
            """,
            (book_id, chapter_no),
        ).fetchone()
        return ChapterSkeleton.model_validate(row[0]) if row else None

    def get_latest_skeleton(
        self, book_id: str, chapter_no: int
    ) -> ChapterSkeleton | None:
        with self._connection() as db:
            return self._read_skeleton(db, book_id, chapter_no)

    def save_scene_draft(
        self,
        book_id: str,
        chapter_no: int,
        scene_no: int,
        prose: str,
        *,
        stale: bool = False,
        invalidate_following: bool = False,
        expected_drafts: Sequence[SceneDraft] | None = None,
        expected_skeleton: ChapterSkeleton | None = None,
    ) -> SceneDraft:
        self._book_directory(book_id)
        _check_chapter_no(chapter_no)
        draft = SceneDraft(scene_no=scene_no, prose=prose, version=1, stale=stale)
        with self._book_connection(book_id) as db, db.transaction():
            if expected_drafts is not None:
                latest = self._read_ledger(db, book_id, None)
                if latest is not None and latest.current_chapter >= chapter_no:
                    raise SceneDraftConflictError("已入账章节不能更新场景")
                _check_draft_context(
                    self._read_scene_drafts(db, book_id, chapter_no),
                    expected_drafts,
                    chapter_no,
                )
            if (
                expected_skeleton is not None
                and self._read_skeleton(db, book_id, chapter_no) != expected_skeleton
            ):
                raise SceneDraftConflictError("写作所用的章骨架已变化。")
            row = self._execute(
                db,
                """
                INSERT INTO {schema}.scene_drafts (
                    book_id, chapter_no, scene_no, version, prose, stale
                )
                SELECT %s, %s, %s, COALESCE(MAX(version), 0) + 1, %s, %s
                FROM {schema}.scene_drafts
                WHERE book_id = %s AND chapter_no = %s AND scene_no = %s
                RETURNING version
                """,
                (
                    book_id,
                    chapter_no,
                    draft.scene_no,
                    draft.prose,
                    draft.stale,
                    book_id,
                    chapter_no,
                    draft.scene_no,
                ),
            ).fetchone()
            assert row is not None
            draft.version = row[0]
            if invalidate_following:
                self._mark_scenes_stale(db, book_id, chapter_no, draft.scene_no + 1)
        return draft

    def get_scene_draft(
        self, book_id: str, chapter_no: int, scene_no: int, version: int | None = None
    ) -> SceneDraft | None:
        with self._connection() as db:
            row = self._execute(
                db,
                """
                SELECT prose, version, stale FROM {schema}.scene_drafts
                WHERE book_id = %s AND chapter_no = %s AND scene_no = %s
                  AND (%s::integer IS NULL OR version = %s)
                ORDER BY version DESC LIMIT 1
                """,
                (book_id, chapter_no, scene_no, version, version),
            ).fetchone()
        return (
            SceneDraft(scene_no=scene_no, prose=row[0], version=row[1], stale=row[2])
            if row
            else None
        )

    def get_scene_drafts(self, book_id: str, chapter_no: int) -> list[SceneDraft]:
        with self._connection() as db:
            return self._read_scene_drafts(db, book_id, chapter_no)

    def _read_scene_drafts(
        self, db: "Connection", book_id: str, chapter_no: int
    ) -> list[SceneDraft]:
        rows = self._execute(
            db,
            """
            SELECT DISTINCT ON (scene_no) scene_no, prose, version, stale
            FROM {schema}.scene_drafts WHERE book_id = %s AND chapter_no = %s
            ORDER BY scene_no, version DESC
            """,
            (book_id, chapter_no),
        ).fetchall()
        return [
            SceneDraft(scene_no=scene_no, prose=prose, version=version, stale=stale)
            for scene_no, prose, version, stale in rows
        ]

    def mark_scenes_stale(
        self, book_id: str, chapter_no: int, from_scene_no: int
    ) -> None:
        self._book_directory(book_id)
        _check_chapter_no(chapter_no)
        if from_scene_no < 1:
            raise ValueError("from_scene_no must be >= 1")
        with self._book_connection(book_id) as db, db.transaction():
            self._mark_scenes_stale(db, book_id, chapter_no, from_scene_no)

    def _mark_scenes_stale(
        self, db: "Connection", book_id: str, chapter_no: int, from_scene_no: int
    ) -> None:
        self._execute(
            db,
            """
            WITH latest AS (
                SELECT scene_no, MAX(version) AS version FROM {schema}.scene_drafts
                WHERE book_id = %s AND chapter_no = %s AND scene_no >= %s
                GROUP BY scene_no
            )
            UPDATE {schema}.scene_drafts AS draft SET stale = TRUE FROM latest
            WHERE draft.book_id = %s AND draft.chapter_no = %s
              AND draft.scene_no = latest.scene_no AND draft.version = latest.version
            """,
            (book_id, chapter_no, from_scene_no, book_id, chapter_no),
        )

    def save_chapter_artifact(
        self,
        book_id: str,
        chapter_no: int,
        *,
        status: ChapterStatus,
        raw_prose: str | None = None,
        polished_prose: str | None = None,
        audit_issues: list[AuditIssue] | None = None,
        auto_repair: AuditRepair | None = None,
        committed_deltas: list[StateDelta] | None = None,
        expected_drafts: Sequence[SceneDraft] | None = None,
    ) -> None:
        directory = self._book_directory(book_id)
        _check_chapter_no(chapter_no)
        artifact = ChapterArtifact(
            status=status,
            raw_prose=raw_prose,
            polished_prose=polished_prose,
            audit_issues=audit_issues or [],
            auto_repair=auto_repair,
            committed_deltas=committed_deltas or [],
        )
        with self._book_connection(book_id) as db:
            with db.transaction():
                if expected_drafts is not None:
                    latest = self._read_ledger(db, book_id, None)
                    if latest is not None and latest.current_chapter >= chapter_no:
                        raise SceneDraftConflictError("已入账章节不能更新工作稿")
                    _check_draft_context(
                        self._read_scene_drafts(db, book_id, chapter_no),
                        expected_drafts,
                        chapter_no,
                    )
                self._write_artifact(db, book_id, chapter_no, artifact)
            self._publish(
                directory,
                chapter_no,
                {"raw.md": raw_prose, "polished.md": polished_prose},
            )

    def _write_artifact(
        self,
        db: "Connection",
        book_id: str,
        chapter_no: int,
        artifact: ChapterArtifact,
    ) -> None:
        payload = artifact.model_dump(mode="json")
        issues = payload["audit_issues"]
        if issues and artifact.auto_repair is not None:
            issues[0]["auto_repair"] = payload["auto_repair"]
        self._execute(
            db,
            """
            INSERT INTO {schema}.chapter_artifacts (
                book_id, chapter_no, status, raw_prose, polished_prose,
                audit_issues_json, committed_deltas_json
            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (book_id, chapter_no) DO UPDATE SET
                status = EXCLUDED.status, raw_prose = EXCLUDED.raw_prose,
                polished_prose = EXCLUDED.polished_prose,
                audit_issues_json = EXCLUDED.audit_issues_json,
                committed_deltas_json = EXCLUDED.committed_deltas_json
            """,
            (
                book_id,
                chapter_no,
                artifact.status,
                artifact.raw_prose,
                artifact.polished_prose,
                self._jsonb(issues),
                self._jsonb(payload["committed_deltas"]),
            ),
        )

    def commit_chapter(
        self,
        previous: StateLedger,
        ledger: StateLedger,
        artifact: ChapterArtifact,
        *,
        expected_drafts: Sequence[SceneDraft] | None = None,
        entity_events: Sequence[EntityEventRecord] = (),
        conn: "Connection | None" = None,
    ) -> None:
        _validate_chapter_commit(previous, ledger, artifact)
        book_id, chapter_no = ledger.book_id, ledger.current_chapter
        if any(event.chapter_no != chapter_no for event in entity_events):
            raise ValueError("Entity events must belong to the committed chapter")

        def write(db):
            if self._read_ledger(db, book_id, None) != previous:
                raise SceneDraftConflictError(
                    "Ledger frontier changed before chapter commit"
                )
            if expected_drafts is not None:
                _check_draft_context(
                    self._read_scene_drafts(db, book_id, chapter_no),
                    expected_drafts,
                    chapter_no,
                )
            self._execute(
                db,
                """
                INSERT INTO {schema}.ledger_snapshots (book_id, chapter_no, ledger_json)
                VALUES (%s, %s, %s)
                """,
                (book_id, chapter_no, self._jsonb(ledger.model_dump(mode="json"))),
            )
            self._write_artifact(db, book_id, chapter_no, artifact)
            self._write_entity_events(db, book_id, entity_events)

        if conn is not None:
            self._lock_shared_transaction(conn, book_id)
            write(conn)
            return
        directory = self._book_directory(book_id)
        with self._book_connection(book_id) as db:
            with db.transaction():
                write(db)
            self._publish(
                directory,
                chapter_no,
                {
                    "ledger.json": _json_mirror(ledger),
                    "raw.md": artifact.raw_prose,
                    "polished.md": artifact.polished_prose,
                    "final.md": artifact.polished_prose,
                    "committed_ledger": _json_mirror(ledger),
                },
            )

    def _write_entity_events(
        self, db: "Connection", book_id: str, events: Sequence[EntityEventRecord]
    ) -> None:
        for event in events:
            self._execute(
                db,
                """
                INSERT INTO {schema}.entity_event_index (
                    book_id, entity_type, entity_id, chapter_no,
                    entity_name, summary, state_snapshot_json, prose_excerpt
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (book_id, entity_type, entity_id, chapter_no) DO UPDATE SET
                    entity_name = EXCLUDED.entity_name,
                    summary = EXCLUDED.summary,
                    state_snapshot_json = EXCLUDED.state_snapshot_json,
                    prose_excerpt = EXCLUDED.prose_excerpt
                """,
                (
                    book_id,
                    event.entity_type,
                    event.entity_id,
                    event.chapter_no,
                    event.entity_name,
                    event.summary,
                    self._jsonb(event.state_snapshot),
                    event.prose_excerpt,
                ),
            )

    def _lock_shared_transaction(self, db: "Connection", book_id: str) -> None:
        from psycopg.pq import TransactionStatus

        if db.info.transaction_status != TransactionStatus.INTRANS:
            raise ValueError("shared write requires an open PostgreSQL transaction")
        db.execute(
            "SELECT pg_catalog.pg_advisory_xact_lock(%s, pg_catalog.hashtext(%s))",
            (_BOOK_LOCK_NAMESPACE, f"{self.schema}:{book_id}"),
        )

    def save_entity_events(
        self,
        book_id: str,
        events: list[EntityEventRecord],
        *,
        conn: "Connection | None" = None,
    ) -> None:
        if not events:
            return
        if conn is not None:
            self._lock_shared_transaction(conn, book_id)
            self._write_entity_events(conn, book_id, events)
            return
        with self._book_connection(book_id) as db, db.transaction():
            self._write_entity_events(db, book_id, events)

    def query_entity_history(
        self,
        book_id: str,
        entity_type: str,
        entity_id: str,
        limit: int = 3,
        before_chapter: int | None = None,
    ) -> list[EntityEventRecord]:
        if limit <= 0:
            return []
        query = """
            SELECT entity_type, entity_id, chapter_no, entity_name, summary,
                   state_snapshot_json AS state_snapshot, prose_excerpt
            FROM {schema}.entity_event_index
            WHERE book_id = %s AND entity_type = %s AND entity_id = %s
        """
        params = (book_id, entity_type, entity_id)
        if before_chapter is not None:
            query += " AND chapter_no < %s"
            params = (*params, before_chapter)
        with self._connection() as db:
            rows = self._execute(
                db, query + " ORDER BY chapter_no DESC LIMIT %s", (*params, limit)
            ).fetchall()
        return [
            EntityEventRecord(
                entity_type=kind,
                entity_id=key,
                chapter_no=chapter,
                entity_name=name,
                summary=summary,
                state_snapshot=snapshot,
                prose_excerpt=excerpt,
            )
            for kind, key, chapter, name, summary, snapshot, excerpt in rows
        ]

    def list_recent_final_prose(
        self, book_id: str, before_chapter: int, limit: int = 8
    ) -> list[tuple[int, str]]:
        if limit <= 0:
            return []
        with self._connection() as db:
            rows = self._execute(
                db,
                """
                SELECT chapter_no, polished_prose FROM {schema}.chapter_artifacts
                WHERE book_id = %s AND chapter_no < %s AND status = 'committed'
                    AND polished_prose IS NOT NULL
                ORDER BY chapter_no DESC LIMIT %s
                """,
                (book_id, before_chapter, limit),
            ).fetchall()
        return rows

    def _read_artifact(
        self, db: "Connection", book_id: str, chapter_no: int
    ) -> ChapterArtifact | None:
        row = self._execute(
            db,
            """
            SELECT status, raw_prose, polished_prose, audit_issues_json, committed_deltas_json
            FROM {schema}.chapter_artifacts WHERE book_id = %s AND chapter_no = %s
            """,
            (book_id, chapter_no),
        ).fetchone()
        if row is None:
            return None
        status, raw_prose, polished_prose, issues, deltas = row
        return ChapterArtifact.model_validate(
            {
                "status": status,
                "raw_prose": raw_prose,
                "polished_prose": polished_prose,
                "audit_issues": issues,
                "auto_repair": issues[0].get("auto_repair") if issues else None,
                "committed_deltas": deltas,
            }
        )

    def get_chapter_artifact(
        self, book_id: str, chapter_no: int
    ) -> ChapterArtifact | None:
        with self._connection() as db:
            return self._read_artifact(db, book_id, chapter_no)

    def get_latest_working_prose(self, book_id: str, chapter_no: int) -> str | None:
        with self._connection() as db:
            row = self._execute(
                db,
                """
                SELECT COALESCE(polished_prose, raw_prose)
                FROM {schema}.chapter_artifacts WHERE book_id = %s AND chapter_no = %s
                """,
                (book_id, chapter_no),
            ).fetchone()
        return row[0] if row else None

    def _save_trace(self, trace: _Trace) -> None:
        with self._book_connection(trace.book_id) as db, db.transaction():
            cursor = self._execute(
                db,
                """
                INSERT INTO {schema}.llm_traces (
                    book_id, chapter_no, trace_id, span_id, stage, provider, model, evidence_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (trace_id, span_id) DO NOTHING
                """,
                (
                    trace.book_id,
                    trace.chapter_no,
                    trace.trace_id,
                    trace.span_id,
                    trace.stage,
                    trace.provider,
                    trace.model,
                    self._jsonb(trace.evidence),
                ),
            )
            if cursor.rowcount == 0:
                row = self._execute(
                    db,
                    """
                    SELECT book_id, chapter_no, trace_id, span_id, stage, provider, model, evidence_json
                    FROM {schema}.llm_traces WHERE trace_id = %s AND span_id = %s
                    """,
                    (trace.trace_id, trace.span_id),
                ).fetchone()
                assert row is not None
                trace.assert_same_record(_Trace(*row))

    def get_llm_calls(
        self, book_id: str, chapter_no: int
    ) -> list[tuple[str, dict[str, JsonValue]]]:
        with self._connection() as db:
            return self._execute(
                db,
                """
                SELECT stage, evidence_json FROM {schema}.llm_traces
                WHERE book_id = %s AND chapter_no = %s AND span_id = 'call'
                """,
                (book_id, chapter_no),
            ).fetchall()

    def rollback_to_chapter(self, book_id: str, chapter_no: int) -> None:
        directory = self._book_directory(book_id)
        _check_chapter_no(chapter_no, minimum=0)
        with self._book_connection(book_id) as db:
            with db.transaction():
                for table in _ROLLBACK_TABLES:
                    self._execute(
                        db,
                        f"DELETE FROM {{schema}}.{table} WHERE book_id = %s AND chapter_no > %s",
                        (book_id, chapter_no),
                    )
            self._remove_future_mirrors(directory, chapter_no)

    def sync_chapter_mirrors(self, book_id: str, chapter_no: int) -> None:
        directory = self._book_directory(book_id)
        with self._book_connection(book_id) as db:
            with db.transaction():
                ledger = self._read_ledger(db, book_id, chapter_no)
                revision = self._read_plan(db, book_id, chapter_no)
                artifact = self._read_artifact(db, book_id, chapter_no)
                skeleton = self._read_skeleton(db, book_id, chapter_no)
            self._publish_chapter(directory, chapter_no, ledger, revision, artifact)
            self._publish_skeleton(directory, chapter_no, skeleton)
