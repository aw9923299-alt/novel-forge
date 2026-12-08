import sys
from pathlib import Path
from string import Template

_CHECKOUT_CONFIG = Path(__file__).resolve().parents[3] / "config" / "v2_lean"
DEFAULT_CONFIG = (
    _CHECKOUT_CONFIG
    if (_CHECKOUT_CONFIG / "prompts").is_dir()
    else Path(sys.prefix) / "share" / "novel-forge" / "config" / "v2_lean"
)
DEFAULT_PROMPTS = DEFAULT_CONFIG / "prompts"


def render_prompt(directory: Path, name: str, **values: str | int) -> tuple[str, str]:
    system = (directory / f"{name}_system.md").read_text(encoding="utf-8").strip()
    user = Template((directory / f"{name}_user.md").read_text(encoding="utf-8"))
    return system, user.substitute(values)
