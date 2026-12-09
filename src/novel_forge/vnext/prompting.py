"""CONSTRAINT: V-Next generation consumes scoped data and strict JSON outputs."""

import json
import sys
from pathlib import Path
from string import Template

from pydantic import BaseModel, ValidationError

from .models import WorldEvent

_CHECKOUT = Path(__file__).resolve().parents[3] / "config" / "vnext"
VNEXT_CONFIG = (
    _CHECKOUT
    if _CHECKOUT.is_dir()
    else Path(sys.prefix) / "share/novel-forge/config/vnext"
)
DEFAULT_PROMPTS = VNEXT_CONFIG / "prompts"

_EVENT_PAYLOAD_KEYS = {
    "MOVE_ACTOR": {"location"},
    "TRANSFER_PROP": {
        "prop_id",
        "from_holder_id",
        "from_location",
        "to_holder_id",
        "to_location",
    },
    "MUTATE_RESOURCE": {"owner_id", "resource_key", "delta"},
    "SET_BELIEF": {"holder_id", "fact_id", "stance", "believed_content", "confidence"},
    "CHANGE_RELATION": {"source_id", "target_id", "stance"},
    "ADVANCE_CLOCK": {"elapsed_days_delta", "current_date"},
    "PLANT_LATENT_CLUE": {
        "clue_id",
        "surface_desc",
        "location",
        "holder_id",
        "fact_id",
    },
    "PLANT_LATENT_PROP": {"prop_id", "name", "holder_id", "location", "condition"},
    "ACTOR_STATUS": {"status"},
    "RESOLVE_TRUTH": {"truth_id", "clue_id"},
}


def normalize_event_payload(item):
    if (
        not isinstance(item, dict)
        or "payload" in item
        or not isinstance(op := item.get("op"), str)
    ):
        return item
    flat_keys = item.keys() - WorldEvent.model_fields.keys()
    if not flat_keys or not flat_keys <= _EVENT_PAYLOAD_KEYS.get(op, set()):
        return item
    # COMPATIBILITY: Restore the wire shape without changing any operation values.
    return {
        **{key: val for key, val in item.items() if key not in flat_keys},
        "payload": {key: val for key, val in item.items() if key in flat_keys},
    }


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError("non-finite JSON number")


def parse_output[T: BaseModel](
    text: str, schema: type[T], *, context: dict[str, object] | None = None
) -> T:
    return schema.model_validate(
        json.loads(
            text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant
        ),
        context=context,
    )


def validation_detail(error: ValueError | RecursionError) -> str:
    if isinstance(error, ValidationError):
        return "；".join(
            f"{'.'.join(map(str, item['loc'])) or 'JSON'}: {item['msg'][:200]}"
            for item in error.errors(
                include_input=False, include_url=False, include_context=False
            )[:5]
        )
    return str(error)[:220]


def event_contract(prompts_dir: Path) -> str:
    path = prompts_dir / "world_event_contract.md"
    return (path if path.is_file() else DEFAULT_PROMPTS / path.name).read_text(
        encoding="utf-8"
    )


def render_prompt(
    prompts_dir: Path,
    name: str,
    context,
    *,
    events: bool = False,
    lab_advisory: str = "",
) -> tuple[str, str]:
    system = (prompts_dir / f"{name}_system.md").read_text(encoding="utf-8")
    template = Template((prompts_dir / f"{name}_user.md").read_text(encoding="utf-8"))
    user = template.substitute(
        context=json.dumps(context, ensure_ascii=False, separators=(",", ":")),
        lab_advisory=lab_advisory or "无",
    )
    if lab_advisory and "lab_advisory" not in template.get_identifiers():
        user += "\n\n## 平面 A 参考\n" + lab_advisory
    if events:
        user += "\n\n" + event_contract(prompts_dir)
    return system, user
