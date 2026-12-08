"""INVARIANT: Concurrent writers publish whole JSONL records through atomic replacement."""

import os
from contextlib import contextmanager
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile

from pydantic import Field, JsonValue

from .models import Contract, Identifier, Positive


class SkeletonProsePair(Contract):
    book_id: Identifier
    volume_no: Positive
    chapter_no: Positive
    scene_no: Positive
    scene_ir_json: dict[str, JsonValue]
    world_slice_summary: str
    generated_prose: str
    human_edited_prose: str | None = None
    quality_tags: list[str] = Field(default_factory=list)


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
    path = Path(path).resolve()
    row = (pair.model_dump_json() + "\n").encode("utf-8")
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
