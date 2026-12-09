"""CONSTRAINT: Lab files are read and published independently of online stores."""

import json
import os
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile

ROOT_CONFIG = Path(__file__).resolve().parents[3] / "config"
DEFAULT_PROMPTS = ROOT_CONFIG / "lab" / "prompts"
DEFAULT_CATALOG = ROOT_CONFIG / "lab_seeds" / "craft_catalog_v1.json"


def _unique_members(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


def _invalid_constant(_value):
    raise ValueError("non-finite JSON number")


def decode_json(data: str):
    return json.loads(
        data, object_pairs_hook=_unique_members, parse_constant=_invalid_constant
    )


def canonical_json(value) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def safe_segment(name: str) -> str:
    if (
        not name
        or name in {".", ".."}
        or name.strip() != name
        or name.endswith(".")
        or any(ord(char) < 32 or char in '/\\:*?"<>|' for char in name)
        or PureWindowsPath(name).is_reserved()
    ):
        raise ValueError("invalid lab directory name")
    return name


def asset_path(root: Path, *parts: str) -> Path:
    root = root.resolve()
    path = root.joinpath(*(safe_segment(part) for part in parts))
    if not path.resolve().is_relative_to(root):
        raise ValueError("asset path escapes the lab directory")
    return path


def atomic_lines(path: Path, lines: Iterable[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    count = 0
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            for line in lines:
                stream.write(line + "\n")
                count += 1
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return count


def write_asset(path: Path, asset) -> None:
    atomic_lines(path, (canonical_json(asset.model_dump(mode="json")),))
