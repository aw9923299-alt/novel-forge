"""CONSTRAINT: V-Next generation consumes scoped data and strict JSON outputs."""

import json
import sys
from pathlib import Path
from string import Template

from pydantic import BaseModel, ValidationError

_CHECKOUT = Path(__file__).resolve().parents[3] / "config" / "vnext"
VNEXT_CONFIG = (
    _CHECKOUT
    if _CHECKOUT.is_dir()
    else Path(sys.prefix) / "share/novel-forge/config/vnext"
)
DEFAULT_PROMPTS = VNEXT_CONFIG / "prompts"


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError("non-finite JSON number")


def parse_output[T: BaseModel](text: str, schema: type[T]) -> T:
    return schema.model_validate(
        json.loads(
            text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant
        )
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
    prompts_dir: Path, name: str, context, *, events: bool = False
) -> tuple[str, str]:
    system = (prompts_dir / f"{name}_system.md").read_text(encoding="utf-8")
    template = Template((prompts_dir / f"{name}_user.md").read_text(encoding="utf-8"))
    user = template.substitute(
        context=json.dumps(context, ensure_ascii=False, separators=(",", ":"))
    )
    if events:
        user += "\n\n" + event_contract(prompts_dir)
    return system, user
