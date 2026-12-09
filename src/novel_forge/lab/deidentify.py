"""SECURITY: Source-overlap and supplied-name checks run before publishing."""

import re
import unicodedata
from collections.abc import Iterator, Mapping, Sequence

from pydantic import BaseModel

from .models import (
    CleanlinessReport,
    NormalizedChapter,
    StyleMetricsProfile,
    char_count,
    han_count,
)

_ALWAYS_SKIP = {"cleanliness_report", "created_at", "source_sha256", "content_sha256"}
_METADATA = {"tags", "genre_tags", "chapter_mode", "payoff_tier", "source_format"}


def normalize_text(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKC", text).casefold()
        if char.isalnum()
    )


def _text_fields(value, include_metadata: bool) -> Iterator[str]:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if key in _ALWAYS_SKIP or str(key).endswith("sha256"):
                continue
            if not include_metadata and (
                key in _METADATA or key == "id" or str(key).endswith(("_id", "_ids"))
            ):
                continue
            yield from _text_fields(item, include_metadata)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _text_fields(item, include_metadata)


class CleanlinessViolationError(ValueError):
    def __init__(self, report: CleanlinessReport):
        self.report = report
        super().__init__(
            f"去污校验失败（最大连续重合 {report.max_ngram_overlap} 字，"
            f"{len(report.leaked_proper_nouns)} 个禁用专名）"
        )


class AntiPlagiarismGate:
    def __init__(self, ngram_size: int = 10):
        if type(ngram_size) is not int or ngram_size < 1:
            raise ValueError("ngram_size must be positive")
        self.ngram_size = ngram_size

    def check(
        self,
        asset,
        source: str | Sequence[str | NormalizedChapter],
        forbidden_names: Sequence[str] = (),
        *,
        include_metadata: bool = False,
    ) -> CleanlinessReport:
        size = self.ngram_size
        source = (source,) if isinstance(source, str) else source
        originals = tuple(
            normalize_text(text)
            for item in source
            for text in (
                (item.title, item.volume_title, item.body_text)
                if isinstance(item, NormalizedChapter)
                else (item,)
            )
            if text
        )
        grams = {
            text[i : i + size]
            for text in originals
            for i in range(len(text) - size + 1)
        }
        names = {
            name: normalized
            for name in forbidden_names
            if (normalized := normalize_text(name))
        }
        examples = set()
        spans, hits = [], set()
        longest = 0
        for value in _text_fields(asset, include_metadata):
            text = normalize_text(value)
            hits.update(name for name, needle in names.items() if needle in text)
            for i in range(len(text) - size + 1):
                gram = text[i : i + size]
                if gram not in grams:
                    continue
                if gram not in examples and len(spans) < 10:
                    examples.add(gram)
                    spans.append(gram)
                if longest < size:
                    longest = size
                # WHY: A substring of a match must also occur in an original.
                low, high = longest + 1, len(text) - i
                if low > high or not any(
                    text[i : i + low] in original for original in originals
                ):
                    continue
                while low < high:
                    mid = (low + high + 1) // 2
                    if any(text[i : i + mid] in original for original in originals):
                        low = mid
                    else:
                        high = mid - 1
                longest = low
        return CleanlinessReport(
            passed=not (spans or hits),
            ngram_size=size,
            max_ngram_overlap=longest,
            leaked_spans=spans,
            leaked_proper_nouns=sorted(hits),
        )


_SENTENCE_END = re.compile(r"[。！？!?]+")
_DIALOGUE = re.compile(r"“([^”]*)”|「([^」]*)」")
_PARAGRAPH = re.compile(r"\n[ \t]*\n+")


def compute_style_metrics(chapters: Sequence[NormalizedChapter]) -> StyleMetricsProfile:
    bodies = [chapter.body_text for chapter in chapters]
    sentences = [
        count
        for body in bodies
        for part in _SENTENCE_END.split(body)
        if (count := char_count(part))
    ]
    paragraphs = [
        count
        for body in bodies
        for part in _PARAGRAPH.split(body)
        if (count := char_count(part))
    ]
    total = sum(paragraphs)
    dialogue = sum(
        char_count(match[1] or match[2] or "")
        for body in bodies
        for match in _DIALOGUE.finditer(body)
    )
    return StyleMetricsProfile(
        chapter_count=len(chapters),
        total_han_chars=sum(han_count(body) for body in bodies),
        avg_sentence_len=sum(sentences) / len(sentences) if sentences else 0.0,
        short_sentence_ratio=sum(size <= 15 for size in sentences) / len(sentences)
        if sentences
        else 0.0,
        dialogue_ratio=dialogue / total if total else 0.0,
        paragraph_avg_chars=total / len(paragraphs) if paragraphs else 0.0,
    )
