"""INVARIANT: Concurrent writers publish whole JSONL records through atomic replacement."""

import json
import os
from itertools import chain
from contextlib import contextmanager
from pathlib import Path
import re
from typing import Annotated, Literal
from shutil import copyfileobj
from tempfile import NamedTemporaryFile

from pydantic import Field, JsonValue, model_validator

from .models import Contract, Identifier, Positive, canonical_sha256


Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class SkeletonProsePair(Contract):
    schema_version: Literal[1, 2] = 1
    entry_state_hash: Digest | None = None
    writer_input_hash: Digest | None = None
    scene_contract_hash: Digest | None = None
    commit_manifest_hash: Digest | None = None
    writer_input: dict[str, JsonValue] | None = None
    book_id: Identifier
    volume_no: Positive
    chapter_no: Positive
    scene_no: Positive
    scene_ir_json: dict[str, JsonValue]
    world_slice_summary: str
    generated_prose: str
    human_edited_prose: str | None = None
    quality_tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_scene_provenance(self):
        if self.schema_version == 2 and any(
            value is None
            for value in (
                self.entry_state_hash,
                self.writer_input_hash,
                self.scene_contract_hash,
                self.commit_manifest_hash,
                self.writer_input,
            )
        ):
            raise ValueError(
                "v2 training shards require writer input and all four digests"
            )
        if self.schema_version == 2 and (
            set(self.writer_input) != {"system", "user"}
            or any(not isinstance(value, str) for value in self.writer_input.values())
            or canonical_sha256(self.writer_input) != self.writer_input_hash
            or canonical_sha256(self.scene_ir_json) != self.scene_contract_hash
        ):
            raise ValueError(
                "training shard writer input or scene contract differs from its digest"
            )
        return self


@contextmanager
def _archive_lock(path: Path):
    with path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        # WHY: The OS releases this lock when the handle closes, including on process exit.
        yield


def append_skeleton_prose_pair(path: str | Path, pair: SkeletonProsePair) -> None:
    """Keep the pre-shard single-file API for existing callers."""
    path = Path(path).resolve()
    row = (pair.model_dump_json(exclude_unset=True) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with _archive_lock(path.with_name(path.name + ".lock")):
        temp = None
        try:
            with NamedTemporaryFile(
                dir=path.parent, prefix=f".{path.name}.", delete=False
            ) as stream:
                temp = Path(stream.name)
                if path.exists():
                    with path.open("rb") as previous:
                        if previous.seek(0, os.SEEK_END):
                            previous.seek(-1, os.SEEK_END)
                            if previous.read(1) != b"\n":
                                raise ValueError(
                                    "existing training archive has a partial last record"
                                )
                        previous.seek(0)
                        copyfileobj(previous, stream)
                stream.write(row)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


def write_training_shard(book_dir: Path, pair: SkeletonProsePair) -> Path:
    """Publish an immutable scene. A repeated export verifies the existing evidence."""
    if pair.schema_version != 2:
        raise ValueError("new training shards require schema_version=2")
    directory = book_dir / "training_shards" / f"vol{pair.volume_no:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"ch{pair.chapter_no:02d}_s{pair.scene_no:02d}.json"
    row = (
        json.dumps(
            pair.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    with _archive_lock(directory / ".shards.lock"):
        if path.exists():
            if path.read_bytes() != row:
                raise ValueError(f"training shard conflict: {path.name}")
            return path
        temp = None
        try:
            with NamedTemporaryFile(dir=directory, delete=False) as stream:
                temp = Path(stream.name)
                stream.write(row)
                stream.flush()
                os.fsync(stream.fileno())
            temp.replace(path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    return path


def _manuscript_order(keys):
    """Stable bytewise radix sort of the three database integers, including sparse volumes."""
    ordered = list(keys)
    for field in (2, 1, 0):
        bits = max((key[field].bit_length() for key in ordered), default=0)
        for shift in range(0, bits, 8):
            buckets = [[] for _ in range(256)]
            for key in ordered:
                buckets[(key[field] >> shift) & 255].append(key)
            ordered = list(chain.from_iterable(buckets))
    return ordered


def export_training_pairs_jsonl(shards_dir: Path, output_jsonl: Path) -> int:
    """Merge scene files once, in numeric manuscript order, before replacing the export."""
    paths = {}
    for path in shards_dir.glob("vol*/ch*_s*.json"):
        match = re.fullmatch(
            r"vol(\d+)/ch(\d+)_s(\d+)\.json", path.relative_to(shards_dir).as_posix()
        )
        if not match:
            raise ValueError(f"invalid training shard path: {path}")
        key = tuple(map(int, match.groups()))
        if key in paths:
            raise ValueError(f"duplicate training shard: {path}")
        paths[key] = path
    if output_jsonl.resolve().is_relative_to(shards_dir.resolve()):
        raise ValueError(
            "training export must be outside the immutable shard directory"
        )
    # Pre-shard books may have older samples and human corrections only in this export.
    legacy_rows = {}
    legacy_source = shards_dir.parent / "training_pairs.jsonl"
    if legacy_source.is_file():
        with legacy_source.open("rb") as source:
            for line in source:
                if not line.strip():
                    continue
                pair = SkeletonProsePair.model_validate_json(line)
                if pair.schema_version == 1 or pair.human_edited_prose is not None:
                    key = pair.volume_no, pair.chapter_no, pair.scene_no
                    if key in legacy_rows:
                        raise ValueError(f"duplicate legacy training record: {key}")
                    legacy_rows[key] = pair
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=output_jsonl.parent, delete=False) as stream:
            temp = Path(stream.name)
            keys = _manuscript_order(paths.keys() | legacy_rows.keys())
            for key in keys:
                legacy = legacy_rows.get(key)
                if key in paths:
                    data = paths[key].read_bytes()
                    pair = SkeletonProsePair.model_validate_json(data)
                    if pair.schema_version != 2 or key != (
                        pair.volume_no,
                        pair.chapter_no,
                        pair.scene_no,
                    ):
                        raise ValueError(
                            f"training shard identity mismatch: {paths[key]}"
                        )
                    if legacy is not None:
                        if (legacy.book_id, legacy.generated_prose) != (
                            pair.book_id,
                            pair.generated_prose,
                        ):
                            raise ValueError(
                                f"legacy training record conflicts with shard: {key}"
                            )
                        if legacy.human_edited_prose is not None:
                            pair.human_edited_prose = legacy.human_edited_prose
                            pair.quality_tags = legacy.quality_tags
                            data = pair.model_dump_json().encode("utf-8")
                else:
                    data = legacy.model_dump_json(exclude_unset=True).encode("utf-8")
                stream.write(data.rstrip(b"\r\n") + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(output_jsonl)
        return len(keys)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
