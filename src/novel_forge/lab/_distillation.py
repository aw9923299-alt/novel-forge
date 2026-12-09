"""SECURITY: Distillation retries keep source text and rejected output in memory."""

from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from string import Template
from typing import TYPE_CHECKING

from pydantic import ValidationError

from ._io import canonical_json, decode_json, digest
from .deidentify import AntiPlagiarismGate, CleanlinessViolationError
from .models import LabContract, NormalizedChapter

if TYPE_CHECKING:
    from novel_forge.v2.llm_port import LLMClient


def source_digest(chapters: Sequence[NormalizedChapter]) -> str:
    if not chapters or len({chapter.work_id for chapter in chapters}) != 1:
        raise ValueError("distillation requires chapters from one work")
    indices = [chapter.chapter_index for chapter in chapters]
    if indices != sorted(set(indices)):
        raise ValueError("distillation requires unique ascending chapter indices")
    return digest(
        canonical_json(
            [
                [
                    chapter.chapter_index,
                    chapter.volume_title,
                    chapter.title,
                    chapter.content_sha256,
                ]
                for chapter in chapters
            ]
        )
    )


def created_at() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def require_clean(gate, asset, chapters, forbidden_names):
    report = gate.check(asset, chapters, forbidden_names, include_metadata=True)
    if not report.passed:
        raise CleanlinessViolationError(report)
    return report


def distill_clean[T: LabContract](
    port: "LLMClient",
    prompts_dir: Path,
    prompt_name: str,
    schema: type[T],
    context: dict,
    chapters: Sequence[NormalizedChapter],
    gate: AntiPlagiarismGate,
    forbidden_names: Sequence[str],
    max_rewrites: int,
    normalize: Callable[[T], T],
) -> T:
    if type(max_rewrites) is not int or max_rewrites < 0:
        raise ValueError("max_rewrites must be a nonnegative integer")
    system = (prompts_dir / f"{prompt_name}_system.md").read_text(encoding="utf-8-sig")
    template = Template(
        (prompts_dir / f"{prompt_name}_user.md").read_text(encoding="utf-8-sig")
    )
    variables = dict(
        context, schema=canonical_json(schema.model_json_schema()), feedback="无"
    )
    for attempt in range(1 + min(max_rewrites, 1)):
        response = port.complete(
            system,
            template.substitute(variables),
            stage=f"lab_{prompt_name}",
            json_mode=True,
            temperature=0.25,
        )
        try:
            output = normalize(schema.model_validate(decode_json(response.text)))
        except ValidationError as exc:
            locations = ", ".join(
                ".".join(map(str, issue["loc"]))
                for issue in exc.errors(include_input=False)
            )
            raise ValueError(
                f"{prompt_name} schema validation failed: {locations}"
            ) from None
        except (ValueError, RecursionError):
            raise ValueError(
                f"{prompt_name} produced invalid JSON or chapter metadata"
            ) from None
        try:
            require_clean(gate, output, chapters, forbidden_names)
        except CleanlinessViolationError as exc:
            if attempt or max_rewrites == 0:
                raise
            variables["feedback"] = canonical_json(
                {
                    "leaked_spans": exc.report.leaked_spans,
                    "leaked_proper_nouns": exc.report.leaked_proper_nouns,
                    "rewrite": "重新抽象机制，彻底移除这些片段与专名，仍只输出目标 JSON。",
                }
            )
        else:
            return output
    raise AssertionError("unreachable distillation retry state")
