"""INVARIANT: The seed catalog is read-only and retains its original IDs."""

import re
from copy import deepcopy
from pathlib import Path

from ._io import DEFAULT_CATALOG, decode_json


class CraftCatalog:
    def __init__(self, path: Path = DEFAULT_CATALOG):
        entries = decode_json(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(entries, list) or not entries:
            raise ValueError("craft catalog must contain a nonempty list")
        self._entries = {}
        for entry in entries:
            if not isinstance(entry, dict) or not all(
                isinstance(entry.get(field), str) and entry[field].strip()
                for field in ("mechanism_id", "family", "name", "narrative_problem")
            ):
                raise ValueError("invalid craft catalog entry")
            identity = entry["mechanism_id"]
            if (
                not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", identity)
                or identity in self._entries
            ):
                raise ValueError("invalid or duplicate mechanism ID")
            self._entries[identity] = entry

    def list_families(self) -> list[str]:
        return sorted({entry["family"] for entry in self._entries.values()})

    def get(self, mechanism_id: str) -> dict | None:
        return deepcopy(self._entries.get(mechanism_id))

    def filter_by_family(self, family: str) -> list[dict]:
        return [
            deepcopy(entry)
            for _, entry in sorted(self._entries.items())
            if entry["family"].casefold() == family.casefold()
        ]

    def all_ids(self) -> set[str]:
        return set(self._entries)

    def render_compact_index(self) -> str:
        return "\n".join(
            "\n".join(
                [
                    f"[{family}]",
                    *(
                        f"{entry['mechanism_id']}: {entry['name']}/{entry['narrative_problem']}"
                        for entry in self.filter_by_family(family)
                    ),
                ]
            )
            for family in self.list_families()
        )
