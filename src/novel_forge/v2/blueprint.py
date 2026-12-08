import ctypes
import json
import os
import re
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import TYPE_CHECKING, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from .entity_memory import arc_entity_text, recall_entity_memory
from .llm_port import (
    LLMClient,
    json_validation_errors,
    llm_trace_context,
    parse_json_strict,
    text_digest,
)
from .models import (
    BookBlueprint,
    CharacterBlueprint,
    CharacterState,
    FrozenBlueprintManifest,
    GenreFacets,
    InformationGap,
    NarrativeArcSegment,
    PropState,
    StateLedger,
    StoryTruth,
    ThemeContract,
    VolumeArcFreeze,
    VolumeBlueprint,
    WorldRule,
)
from .prompts import render_prompt
from .validator import BlueprintValidator, ValidationResult, arcs_cover_volume

if TYPE_CHECKING:
    from .storage import StoryStore

_BLUEPRINT_FILE = "frozen_blueprint.json"
_MANIFEST_FILE = "freeze_manifest.json"
_DRAFT_FILES = {
    "blueprint_theme_world": "01_theme_world.json",
    "blueprint_outline_cast": "02_outline_cast.json",
    "blueprint_arcs": "03_arcs_pacing.json",
}
_Draft = TypeVar("_Draft", bound=BaseModel)


class _ThemeWorld(BaseModel):
    model_config = ConfigDict(extra="forbid")

    theme: ThemeContract
    world_rules: list[WorldRule]
    ground_truths: list[StoryTruth]
    key_props: list[PropState] = Field(default_factory=list)
    initial_genre_facets: GenreFacets | None = None


class _OutlineCast(BaseModel):
    model_config = ConfigDict(extra="forbid")

    volumes: list[VolumeBlueprint]
    characters: list[CharacterBlueprint]


class _TruthWindow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    truth_id: str
    reveal_window_start: int
    reveal_window_end: int


class _Arcs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arcs: list[NarrativeArcSegment]
    calibrated_truth_windows: list[_TruthWindow] = Field(default_factory=list)


class BlueprintValidationError(ValueError):
    def __init__(self, result: ValidationResult) -> None:
        self.result = result
        self.errors = result.errors
        super().__init__("\n".join(result.errors))


def _require_valid(blueprint: BookBlueprint, validator: BlueprintValidator) -> None:
    result = validator.validate(blueprint)
    if not result.passed:
        raise BlueprintValidationError(result)


def _workspace_name(value: str, field: str) -> str:
    if (
        not value
        or value.endswith((".", " "))
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
        or PureWindowsPath(value).is_reserved()
    ):
        raise ValueError(f"{field} 须为单一安全目录名。")
    return value


def blueprint_directory(workspace_dir: Path, book_id: str) -> Path:
    root = workspace_dir.resolve()
    directory = root / _workspace_name(book_id, "book_id") / "blueprint"
    if directory.resolve() != directory:
        raise ValueError("蓝图工作区路径不可链接至其他位置。")
    return directory


def _read_text(path: Path) -> str:
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"需要普通蓝图文件：{path}")
    return path.read_text(encoding="utf-8-sig")


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            file.write(content.encode("utf-8"))
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _pretty_json(value: BaseModel) -> str:
    return value.model_dump_json(indent=2) + "\n"


class _DraftTraceSink:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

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
        _atomic_text(
            self.directory / trace_id / f"{span_id}.json",
            json.dumps(
                {
                    "book_id": book_id,
                    "stage": stage,
                    "trace_id": trace_id,
                    "span_id": span_id,
                    "provider": provider,
                    "model": model,
                    "evidence": evidence,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )


class BlueprintBuilder:
    def __init__(
        self,
        llm: LLMClient | None,
        validator: BlueprintValidator,
        prompts_dir: Path,
        workspace_dir: Path,
        max_retries: int = 2,
        *,
        store: "StoryStore | None" = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self._max_retries = max_retries
        self._llm = llm
        self._validator = validator
        self._prompts_dir = prompts_dir
        self._workspace_dir = workspace_dir
        self._store = store

    def _read(self, book_id: str, stage: str, schema: type[_Draft]) -> _Draft:
        path = blueprint_directory(self._workspace_dir, book_id) / _DRAFT_FILES[stage]
        source = _read_text(path)
        try:
            json.loads(source)
            return parse_json_strict(source, schema)
        except ValueError as error:
            raise ValueError(f"{path.name}\n{error}") from error

    def _draft(
        self,
        book_id: str,
        stage: str,
        inputs: dict[str, str],
        schema: type[_Draft],
        validate: Callable[[_Draft], list[str]],
        *,
        rolling_draft: Path | None = None,
        rolling_chapter: int = 0,
    ) -> _Draft:
        if self._llm is None:
            raise ValueError("起草蓝图需要 LLMClient。")
        directory = blueprint_directory(self._workspace_dir, book_id)
        path = (
            rolling_draft
            if rolling_draft is not None
            else directory / _DRAFT_FILES[stage]
        )
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        system, user = render_prompt(
            self._prompts_dir, stage, **inputs, schema=schema_json
        )
        sink = _DraftTraceSink(directory / "draft_runs")
        if sink.directory.resolve() != sink.directory:
            raise ValueError("蓝图起草记录目录不可链接至其他位置。")
        errors: list[str] = []
        for attempt in range(1, self._max_retries + 2):
            request = user
            if errors:
                request += (
                    "\n\n上次输出有以下字段错误。修正后重交完整 JSON。\n- "
                    + "\n- ".join(errors)
                )
            with llm_trace_context(
                self._store
                if rolling_draft is not None and self._store is not None
                else sink,
                book_id,
                rolling_chapter,
                metadata={
                    "workspace": str(self._workspace_dir.resolve()),
                    "output_schema": schema.__name__.removeprefix("_"),
                    "schema_version": BookBlueprint.model_fields[
                        "schema_version"
                    ].default,
                    "schema_sha256": text_digest(schema_json),
                    "working_draft": str(path),
                    "next_step": "freeze_volume_arcs"
                    if rolling_draft is not None
                    else "assemble_blueprint",
                    "attempt": attempt,
                },
            ) as trace:
                run = sink.directory / trace.trace_id
                input_path = run / "inputs.json"
                output_path = run / path.name
                trace.metadata.update(
                    {
                        "input_artifact": str(input_path),
                        "output_artifact": str(output_path),
                    }
                )
                _atomic_text(
                    input_path,
                    json.dumps(
                        {**inputs, "validation_errors": errors},
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                )
                response = trace.complete(
                    self._llm,
                    system,
                    request,
                    temperature=0.35,
                    json_mode=True,
                    stage=stage,
                )
                try:
                    draft = parse_json_strict(response.text, schema)
                    errors = validate(draft)
                except BlueprintValidationError as error:
                    errors = error.errors
                except (ValueError, RecursionError) as error:
                    errors = json_validation_errors(error)
                if errors:
                    _atomic_text(run / "rejected_response.txt", response.text)
                    trace.record_gate(stage, {"status": "rejected", "errors": errors})
                    continue
                text = _pretty_json(draft)
                _atomic_text(output_path, text)
                trace.record_gate(
                    stage, {"status": "passed", "scope": "draft_schema_and_domain"}
                )
                _atomic_text(path, text)
                return draft
        raise BlueprintValidationError(ValidationResult(passed=False, errors=errors))

    def _layer_errors(
        self,
        blueprint: BookBlueprint,
        fields: tuple[str, ...],
        *,
        bounds: bool = False,
    ) -> list[str]:
        result = self._validator.validate(
            blueprint, check_truth_bounds=bounds, require_earlier_arcs=True
        )
        return [error for error in result.errors if error.startswith(fields)]

    @staticmethod
    def _assemble(
        book_id: str,
        title: str,
        theme: _ThemeWorld,
        outline: _OutlineCast | None = None,
        arcs: _Arcs | None = None,
    ) -> BookBlueprint:
        truths = {truth.truth_id: truth for truth in theme.ground_truths}
        seen: set[str] = set()
        errors: list[str] = []
        if arcs is not None:
            for index, window in enumerate(arcs.calibrated_truth_windows):
                field = f"calibrated_truth_windows[{index}].truth_id"
                if window.truth_id not in truths or window.truth_id in seen:
                    errors.append(
                        f"{field}：须唯一引用已存在的真相 {window.truth_id!r}。"
                    )
                else:
                    truths[window.truth_id] = truths[window.truth_id].model_copy(
                        update=window.model_dump(exclude={"truth_id"})
                    )
                seen.add(window.truth_id)
        if errors:
            raise BlueprintValidationError(
                ValidationResult(passed=False, errors=errors)
            )
        return BookBlueprint(
            book_id=book_id,
            title=title,
            theme=theme.theme,
            world_rules=theme.world_rules,
            ground_truths=[truths[truth.truth_id] for truth in theme.ground_truths],
            volumes=outline.volumes if outline else [],
            characters=outline.characters if outline else [],
            arcs=arcs.arcs if arcs else [],
            key_props=theme.key_props,
            initial_genre_facets=theme.initial_genre_facets,
        )

    def draft_theme_world(self, book_id: str, premise_text: str) -> _ThemeWorld:
        if not premise_text.strip():
            raise ValueError("创作前提为空。")
        return self._draft(
            book_id,
            "blueprint_theme_world",
            {"premise": premise_text},
            _ThemeWorld,
            lambda draft: self._layer_errors(
                self._assemble(book_id, book_id, draft),
                ("theme.", "world_rules", "ground_truths"),
            ),
        )

    def draft_outline_cast(self, book_id: str, premise_text: str = "") -> _OutlineCast:
        theme = self._read(book_id, "blueprint_theme_world", _ThemeWorld)
        return self._draft(
            book_id,
            "blueprint_outline_cast",
            {"theme_world": _pretty_json(theme), "premise": premise_text},
            _OutlineCast,
            lambda draft: self._layer_errors(
                self._assemble(book_id, book_id, theme, draft),
                ("volumes", "characters", "key_props"),
            ),
        )

    def draft_arcs(self, book_id: str) -> _Arcs:
        theme = self._read(book_id, "blueprint_theme_world", _ThemeWorld)
        outline = self._read(book_id, "blueprint_outline_cast", _OutlineCast)
        return self._draft(
            book_id,
            "blueprint_arcs",
            {"theme_world": _pretty_json(theme), "outline_cast": _pretty_json(outline)},
            _Arcs,
            lambda draft: self._layer_errors(
                self._assemble(book_id, book_id, theme, outline, draft),
                ("arcs", "ground_truths"),
                bounds=True,
            ),
        )

    def draft_all(self, book_id: str, premise_text: str) -> None:
        self.draft_theme_world(book_id, premise_text)
        self.draft_outline_cast(book_id, premise_text)
        self.draft_arcs(book_id)

    def assemble_blueprint(self, book_id: str, title: str) -> BookBlueprint:
        blueprint = self._assemble(
            book_id,
            title,
            self._read(book_id, "blueprint_theme_world", _ThemeWorld),
            self._read(book_id, "blueprint_outline_cast", _OutlineCast),
            self._read(book_id, "blueprint_arcs", _Arcs),
        )
        result = self._validator.validate(blueprint, require_earlier_arcs=True)
        if not result.passed:
            raise BlueprintValidationError(result)
        return blueprint

    def roll_volume_arcs(
        self, book_id: str, volume_no: int, freeze_id: str | None = None
    ) -> VolumeArcFreeze:
        store = self._store
        if store is None:
            raise ValueError("滚动卷纲需要 StoryStore。")
        ledger = store.get_ledger(book_id)
        if ledger is None:
            raise LookupError("滚动卷纲需要已初始化的账本。")
        record = store.get_latest_frozen_blueprint(
            book_id, blueprint_sha256=ledger.blueprint_sha256
        )
        if record is None:
            raise LookupError("找不到已冻结的全书蓝图。")
        blueprint, manifest = record
        volume = next(
            (item for item in blueprint.volumes if item.volume_no == volume_no), None
        )
        if volume is None:
            raise ValueError(f"蓝图没有第 {volume_no} 卷。")
        identifier = _workspace_name(
            uuid4().hex if freeze_id is None else freeze_id, "freeze_id"
        )
        directory = blueprint_directory(self._workspace_dir, book_id)
        parent = directory / "volume_freezes" / f"vol{volume_no:02d}"
        if parent.resolve() != parent:
            raise ValueError("滚动卷纲冻结目录不可通过链接。")
        target = parent / identifier
        freezes = store.get_volume_arc_freezes(book_id)
        for existing in freezes:
            if existing.volume_no == volume_no and existing.freeze_id == identifier:
                if existing.base_blueprint_sha256 != manifest.blueprint_sha256:
                    raise ValueError("冻结 ID 已用于另一版全书蓝图。")
                _mirror_volume_freeze(target, existing)
                return existing
        prior_end = max(
            (
                item.chapter_end
                for item in blueprint.volumes
                if item.volume_no < volume_no
            ),
            default=0,
        )
        if not prior_end <= ledger.current_chapter < volume.chapter_start:
            raise ValueError("请在前卷入账且目标卷尚未开始时滚动卷纲。")
        if os.path.lexists(target):
            raise FileExistsError(f"冻结目录已存在：{target}")

        current = merge_volume_arc_freezes(
            blueprint, freezes, manifest.blueprint_sha256
        )
        timestamp = datetime.now(UTC).isoformat()

        def freeze_for(draft: _Arcs) -> VolumeArcFreeze:
            windows = [
                window.model_dump(mode="json")
                for window in draft.calibrated_truth_windows
            ]
            return VolumeArcFreeze(
                book_id=book_id,
                volume_no=volume_no,
                freeze_id=identifier,
                arcs_sha256=volume_arcs_digest(draft.arcs, windows),
                arcs=draft.arcs,
                calibrated_truth_windows=windows,
                frozen_at=timestamp,
                base_blueprint_sha256=manifest.blueprint_sha256,
                based_on_chapter=ledger.current_chapter,
            )

        def validate(draft: _Arcs) -> list[str]:
            candidate = freeze_for(draft)
            try:
                validate_volume_arc_freeze(candidate)
            except ValueError as error:
                return [str(error)]
            errors = []
            if not arcs_cover_volume(draft.arcs, volume):
                errors.append("arcs：滚动弧段须覆盖目标卷的完整章域。")
            for index, arc in enumerate(draft.arcs):
                if arc.chapter_mode is None or not any(
                    item.strip() for item in arc.mandatory_payoffs
                ):
                    errors.append(
                        f"arcs[{index}]：滚动弧段须给出 chapter_mode 与 mandatory_payoffs。"
                    )
            existing_truths = {truth.truth_id: truth for truth in current.ground_truths}
            resolved = {
                gap.gap_id
                for gap in ledger.info_gaps.values()
                if gap.status == "resolved"
            }
            resolved.update(
                truth_id
                for entry in ledger.archived_chronicle
                for truth_id in entry.resolved_truth_ids
            )
            for window in draft.calibrated_truth_windows:
                truth = existing_truths.get(window.truth_id)
                if (
                    truth is None
                    or truth.truth_id in resolved
                    or truth.reveal_window_start <= ledger.current_chapter
                    or not volume.chapter_start
                    <= window.reveal_window_start
                    <= window.reveal_window_end
                    <= volume.chapter_end
                ):
                    errors.append(
                        f"calibrated_truth_windows.{window.truth_id}：只可校准未披露真相，窗口须落在目标卷。"
                    )
            replaced = [item for item in freezes if item.volume_no != volume_no]
            effective = merge_volume_arc_freezes(
                blueprint, [*replaced, candidate], manifest.blueprint_sha256
            )
            errors.extend(
                self._validator.validate(effective, require_earlier_arcs=True).errors
            )
            return errors

        references = [
            volume.volume_goal,
            *volume.turning_points,
            *arc_entity_text(arc for arc in current.arcs if arc.volume_no == volume_no),
        ]
        ledger_input = ledger.model_dump(
            mode="json", exclude={"pacing_history", "tactics_history"}
        )
        ledger_input.update(
            recall_entity_memory(
                store,
                ledger,
                volume.chapter_start,
                references=references,
            )
        )
        draft = self._draft(
            book_id,
            "blueprint_roll_volume",
            {
                "volume": _pretty_json(volume),
                "blueprint": _pretty_json(current),
                "ledger": json.dumps(ledger_input, ensure_ascii=False),
            },
            _Arcs,
            validate,
            rolling_draft=directory / f"vol{volume_no:02d}_{identifier}_draft.json",
            rolling_chapter=volume.chapter_start,
        )
        freeze = freeze_for(draft)
        store.save_volume_arc_freeze(freeze, expected_ledger=ledger)
        _mirror_volume_freeze(target, freeze)
        return freeze


def _canonical_digest(value: object) -> str:
    return text_digest(
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    )


def blueprint_payload(
    blueprint: BookBlueprint, frozen_sha256: str | None = None
) -> dict:
    payload = blueprint.model_dump(mode="json")
    if (
        frozen_sha256 is None
        or blueprint.initial_genre_facets is not None
        or payload["key_props"]
        or any(
            arc["chapter_mode"] is not None or arc["mandatory_payoffs"]
            for arc in payload["arcs"]
        )
    ):
        return payload
    legacy = {
        **payload,
        "arcs": [
            {
                key: value
                for key, value in arc.items()
                if key not in {"chapter_mode", "mandatory_payoffs"}
            }
            for arc in payload["arcs"]
        ],
    }
    del legacy["key_props"]
    return legacy if _canonical_digest(legacy) == frozen_sha256 else payload


def blueprint_digest(blueprint: BookBlueprint) -> str:
    return _canonical_digest(blueprint_payload(blueprint))


def volume_arcs_digest(arcs: list[NarrativeArcSegment], windows: list[dict]) -> str:
    return _canonical_digest(
        {
            "arcs": [arc.model_dump(mode="json") for arc in arcs],
            "calibrated_truth_windows": windows,
        }
    )


def validate_volume_arc_freeze(freeze: VolumeArcFreeze) -> None:
    _workspace_name(freeze.book_id, "book_id")
    _workspace_name(freeze.freeze_id, "freeze_id")
    if not freeze.arcs or any(arc.volume_no != freeze.volume_no for arc in freeze.arcs):
        raise ValueError("arcs：滚动冻结须包含目标卷的叙事弧，且不得替换其他卷。")
    if freeze.arcs_sha256 != volume_arcs_digest(
        freeze.arcs, freeze.calibrated_truth_windows
    ):
        raise ValueError("滚动卷纲 SHA-256 与冻结清单不一致。")
    seen = set()
    for data in freeze.calibrated_truth_windows:
        window = _TruthWindow.model_validate(data, strict=True)
        if (
            window.truth_id in seen
            or not 1 <= window.reveal_window_start <= window.reveal_window_end
        ):
            raise ValueError(
                f"calibrated_truth_windows.{window.truth_id}：ID 重复或窗口无效。"
            )
        seen.add(window.truth_id)


def merge_volume_arc_freezes(
    blueprint: BookBlueprint,
    freezes: list[VolumeArcFreeze],
    base_sha256: str,
) -> BookBlueprint:
    latest: dict[int, VolumeArcFreeze] = {}
    for freeze in sorted(freezes, key=lambda item: (item.frozen_at, item.freeze_id)):
        if freeze.base_blueprint_sha256 in (None, base_sha256):
            latest[freeze.volume_no] = freeze
    if not latest:
        return blueprint
    arcs = {
        volume.volume_no: [
            arc for arc in blueprint.arcs if arc.volume_no == volume.volume_no
        ]
        for volume in blueprint.volumes
    }
    truths = {truth.truth_id: truth for truth in blueprint.ground_truths}
    for number, freeze in sorted(latest.items()):
        arcs[number] = freeze.arcs
        for window in freeze.calibrated_truth_windows:
            key = window["truth_id"]
            if key in truths:
                truths[key] = truths[key].model_copy(
                    update={
                        "reveal_window_start": window["reveal_window_start"],
                        "reveal_window_end": window["reveal_window_end"],
                    }
                )
    return blueprint.model_copy(
        update={
            "arcs": [arc for number in sorted(arcs) for arc in arcs[number]],
            "ground_truths": list(truths.values()),
        }
    )


def _mirror_volume_freeze(target: Path, freeze: VolumeArcFreeze) -> None:
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    path = target / "volume_arc_freeze.json"
    if not target.exists():
        with TemporaryDirectory(prefix=".volume-freeze-", dir=parent) as temporary:
            stage = Path(temporary) / target.name
            _atomic_text(stage / path.name, _pretty_json(freeze))
            _sync_directory(stage)
            try:
                _publish_directory(stage, target)
            except FileExistsError:
                pass
            _sync_directory(parent)
    if (
        path.resolve() != path
        or VolumeArcFreeze.model_validate_json(_read_text(path)) != freeze
    ):
        raise ValueError(f"滚动卷纲冻结镜像与数据库不一致：{path}")


def validate_freeze_binding(
    blueprint: BookBlueprint, manifest: FrozenBlueprintManifest
) -> None:
    if blueprint.book_id != manifest.book_id:
        raise ValueError("冻结清单的 book_id 与蓝图不一致。")
    payload = blueprint_payload(blueprint, manifest.blueprint_sha256)
    if _canonical_digest(payload) != manifest.blueprint_sha256:
        raise ValueError("冻结蓝图 SHA-256 与清单不一致。")
    result = BlueprintValidator.validate(
        blueprint, require_first_volume_coverage="key_props" in payload
    )
    if not result.passed:
        raise BlueprintValidationError(result)


def _publish_directory(stage: Path, target: Path) -> None:
    if os.name == "nt":
        os.rename(stage, target)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    paths = os.fsencode(stage), os.fsencode(target)
    if sys.platform == "darwin":
        rename = libc.renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        args = (*paths, 4)
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        rename = libc.renameat2
        rename.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        args = (-100, paths[0], -100, paths[1], 1)
    else:
        raise RuntimeError("当前平台不支持原子发布且拒绝覆盖冻结目录。")
    rename.restype = ctypes.c_int
    if rename(*args) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))


def _sync_directory(path: Path) -> None:
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def prepare_blueprint_freeze(
    blueprint: BookBlueprint, workspace_dir: Path, freeze_id: str | None = None
) -> tuple[Path, FrozenBlueprintManifest]:
    blueprint = blueprint.model_copy(deep=True)
    _require_valid(blueprint, BlueprintValidator())
    identifier = _workspace_name(
        uuid4().hex if freeze_id is None else freeze_id, "freeze_id"
    )
    parent = blueprint_directory(workspace_dir, blueprint.book_id) / "frozen"
    if parent.resolve() != parent:
        raise ValueError("冻结目录不可链接至其他位置。")
    target = parent / identifier
    if os.path.lexists(target):
        raise FileExistsError(f"冻结目录已存在：{target}")
    manifest = FrozenBlueprintManifest(
        book_id=blueprint.book_id,
        freeze_id=identifier,
        blueprint_sha256=blueprint_digest(blueprint),
        frozen_at=datetime.now(UTC).isoformat(),
        blueprint_path=str(target / _BLUEPRINT_FILE),
    )
    summary = [
        f"# {blueprint.title}",
        "",
        blueprint.theme.thematic_question,
        "",
        *(
            f"- 第 {volume.volume_no} 卷《{volume.title}》"
            f"（第 {volume.chapter_start}–{volume.chapter_end} 章）{volume.volume_goal}"
            for volume in sorted(blueprint.volumes, key=lambda item: item.volume_no)
        ),
        "",
        f"冻结版本 {identifier} · `{manifest.blueprint_sha256}`",
    ]
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".freeze-", dir=parent.parent) as temporary:
        stage = Path(temporary) / identifier
        _atomic_text(
            stage / _BLUEPRINT_FILE,
            json.dumps(blueprint_payload(blueprint), ensure_ascii=False, indent=2)
            + "\n",
        )
        _atomic_text(stage / _MANIFEST_FILE, _pretty_json(manifest))
        _atomic_text(stage / "blueprint_summary.md", "\n".join(summary) + "\n")
        verify_blueprint_freeze(stage)
        _sync_directory(stage)
        _publish_directory(stage, target)
        _sync_directory(parent)
    return target, manifest


def verify_blueprint_freeze(
    freeze_dir: Path,
) -> tuple[BookBlueprint, FrozenBlueprintManifest]:
    if freeze_dir.is_symlink():
        raise ValueError("不可通过符号链接校验冻结目录。")
    directory = freeze_dir.resolve()
    manifest = FrozenBlueprintManifest.model_validate_json(
        _read_text(directory / _MANIFEST_FILE)
    )
    source = _read_text(directory / _BLUEPRINT_FILE)
    if _canonical_digest(json.loads(source)) != manifest.blueprint_sha256:
        raise ValueError("冻结蓝图 SHA-256 与清单不一致。")
    blueprint = parse_json_strict(source, BookBlueprint)
    if (
        manifest.freeze_id != directory.name
        or Path(manifest.blueprint_path).name != _BLUEPRINT_FILE
    ):
        raise ValueError("冻结清单的目录标识或文件名不匹配。")
    validate_freeze_binding(blueprint, manifest)
    return blueprint, manifest


def latest_blueprint_freeze_dir(workspace_dir: Path, book_id: str) -> Path:
    parent = blueprint_directory(workspace_dir, book_id) / "frozen"
    if parent.resolve() != parent:
        raise ValueError("冻结目录不可链接至其他位置。")
    candidates = (
        [path for path in parent.iterdir() if path.is_dir()] if parent.is_dir() else []
    )
    if not candidates:
        raise LookupError(f"{book_id!r} 尚无冻结蓝图。")

    def freeze_key(path: Path) -> tuple[str, str]:
        manifest = FrozenBlueprintManifest.model_validate_json(
            _read_text(path / _MANIFEST_FILE)
        )
        return manifest.frozen_at, manifest.freeze_id

    return max(candidates, key=freeze_key)


def blueprint_to_initial_ledger(
    blueprint: BookBlueprint, manifest: FrozenBlueprintManifest
) -> StateLedger:
    validate_freeze_binding(blueprint, manifest)
    rules = "\n".join(
        f"{rule.rule_id}｜{rule.rule.strip()}｜代价 {rule.cost.strip()}｜例外 {rule.exception.strip()}"
        for rule in blueprint.world_rules
    )
    first = next(volume for volume in blueprint.volumes if volume.volume_no == 1)
    last_chapter = max(volume.chapter_end for volume in blueprint.volumes)
    prop_aliases = {
        alias for prop in blueprint.key_props for alias in (prop.prop_id, prop.name)
    }
    return StateLedger(
        book_id=blueprint.book_id,
        current_chapter=0,
        world_rules_summary=rules[:1500],
        volume_arc_goal=first.volume_goal,
        characters={
            char.char_id: CharacterState(
                char_id=char.char_id,
                name=char.name,
                status="alive",
                location=char.initial_location,
                current_goal=char.desire,
                resources=[
                    resource
                    for resource in char.initial_resources
                    if resource not in prop_aliases
                ],
                relationships=char.initial_relationships,
                last_seen_chapter=0,
            )
            for char in blueprint.characters
        },
        info_gaps={
            truth.truth_id: InformationGap(
                gap_id=truth.truth_id,
                fact_truth=truth.truth,
                stakes=f"披露窗为第 {truth.reveal_window_start}–{truth.reveal_window_end} 章。",
                status="active",
                introduced_chapter=0,
            )
            for truth in blueprint.ground_truths
            if truth.reveal_window_start <= 2
            or (
                truth.reveal_window_start == first.chapter_start
                and truth.reveal_window_end == last_chapter
            )
        },
        blueprint_sha256=manifest.blueprint_sha256,
        props={
            prop.prop_id: prop.model_copy(deep=True) for prop in blueprint.key_props
        },
        genre_facets=(blueprint.initial_genre_facets or GenreFacets()).model_copy(
            deep=True
        ),
    )
