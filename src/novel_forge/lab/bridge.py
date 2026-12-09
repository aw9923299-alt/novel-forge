"""SECURITY: The bridge exposes only validated, clean micro-assets."""

from collections.abc import Iterator, Sequence
from pathlib import Path

from pydantic import Field, JsonValue, ValidationError

from ._io import atomic_lines, canonical_json, decode_json, safe_segment
from .models import (
    DomainMechanismGraph,
    DomainMechanismNode,
    LabContract,
    NovelDistillationBundle,
    PacingTemplate,
    Positive,
    Text,
)


def _clean_assets[T: LabContract](
    root: Path, pattern: str, schema: type[T]
) -> Iterator[T]:
    root = root.resolve()
    for path in sorted(root.glob(pattern)):
        if not path.is_file() or not path.resolve().is_relative_to(root):
            continue
        try:
            asset = schema.model_validate(
                decode_json(path.read_text(encoding="utf-8-sig"))
            )
        except (OSError, ValueError, RecursionError):
            continue
        if asset.cleanliness_report.passed:
            yield asset


def query_domain_mechanisms(
    lab_dir: Path,
    domain: str | None = None,
    tags: Sequence[str] | None = None,
    keyword: str | None = None,
    limit: int = 3,
) -> list[DomainMechanismNode]:
    if limit <= 0:
        return []
    if domain is not None:
        safe_segment(domain)
    needle = (keyword or "").strip().casefold()
    wanted = {tag.casefold() for tag in tags or ()}
    matches = []
    for graph in _clean_assets(
        Path(lab_dir) / "domains", "*/*.json", DomainMechanismGraph
    ):
        if domain is not None and graph.domain != domain:
            continue
        for node in graph.nodes:
            if wanted - {tag.casefold() for tag in node.tags}:
                continue
            if (
                needle
                and needle
                not in canonical_json(
                    list(node.model_dump(exclude={"node_id"}).values())
                ).casefold()
            ):
                continue
            matches.append(node)
            if len(matches) == limit:
                return matches
    return matches


def query_pacing_templates(
    lab_dir: Path,
    genre_tag: str | None = None,
    limit: int = 3,
) -> list[PacingTemplate]:
    if limit <= 0:
        return []
    matches = []
    for bundle in _clean_assets(
        Path(lab_dir) / "novels", "*.json", NovelDistillationBundle
    ):
        template = bundle.pacing_template
        if genre_tag is None or genre_tag.casefold() in {
            tag.casefold() for tag in template.genre_tags
        }:
            matches.append(template)
            if len(matches) == limit:
                break
    return matches


class _WriterInput(LabContract):
    system: str
    user: str


class _TrainingPair(LabContract):
    writer_input: _WriterInput | None = None
    book_id: Text
    volume_no: Positive
    chapter_no: Positive
    scene_no: Positive
    scene_ir_json: dict[str, JsonValue]
    world_slice_summary: str
    generated_prose: str
    human_edited_prose: str | None = None
    quality_tags: list[str] = Field(default_factory=list)


def _pairs(source: Path, output: Path) -> Iterator[_TrainingPair]:
    if Path(source).resolve() == Path(output).resolve():
        raise ValueError("training input and dataset output must differ")
    with Path(source).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    raw = decode_json(line)
                    if isinstance(raw, dict) and "schema_version" in raw:
                        from novel_forge.vnext.training_archive import SkeletonProsePair

                        shard = SkeletonProsePair.model_validate(raw)
                        yield _TrainingPair.model_validate(
                            shard.model_dump(include=set(_TrainingPair.model_fields))
                        )
                    else:
                        yield _TrainingPair.model_validate(raw)
                except (ValidationError, ValueError, RecursionError):
                    raise ValueError(
                        f"invalid training pair at line {number}"
                    ) from None


def _metadata(pair: _TrainingPair) -> dict:
    return pair.model_dump(
        include={"book_id", "volume_no", "chapter_no", "scene_no", "quality_tags"}
    )


def _writer_messages(pair: _TrainingPair) -> tuple[str, str]:
    if pair.writer_input is not None:
        return pair.writer_input.system, pair.writer_input.user
    return _WRITER_SYSTEM, canonical_json(
        {
            "scene_ir": pair.scene_ir_json,
            "world_slice_summary": pair.world_slice_summary,
        }
    )


_WRITER_SYSTEM = "根据场景骨架与入场世界状态写出连续的场景正文。"


def export_sft_dataset(
    training_pairs_jsonl: Path,
    output_jsonl: Path,
    only_human_edited: bool = False,
) -> int:
    def rows():
        for pair in _pairs(training_pairs_jsonl, output_jsonl):
            edited = pair.human_edited_prose
            author_edited = edited is not None and bool(edited.strip())
            if only_human_edited and not author_edited:
                continue
            prose = edited if author_edited else pair.generated_prose
            if not prose.strip():
                continue
            system, user = _writer_messages(pair)
            yield canonical_json(
                {
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": prose},
                    ],
                    "metadata": {**_metadata(pair), "human_edited": author_edited},
                }
            )

    return atomic_lines(Path(output_jsonl), rows())


def export_dpo_dataset(training_pairs_jsonl: Path, output_jsonl: Path) -> int:
    def rows():
        for pair in _pairs(training_pairs_jsonl, output_jsonl):
            edited, generated = pair.human_edited_prose, pair.generated_prose
            if (
                not edited
                or not edited.strip()
                or not generated.strip()
                or edited.strip() == generated.strip()
            ):
                continue
            yield canonical_json(
                {
                    "prompt": "\n\n".join(_writer_messages(pair)),
                    "chosen": edited,
                    "rejected": generated,
                    "metadata": _metadata(pair),
                }
            )

    return atomic_lines(Path(output_jsonl), rows())
