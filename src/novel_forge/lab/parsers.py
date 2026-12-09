"""SECURITY: EPUB entries are resolved within the ZIP and are never extracted."""

import posixpath
import re
from collections.abc import Iterator
from html.parser import HTMLParser
from itertools import islice
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree
from zipfile import ZipFile

from ._io import decode_json, digest
from .models import NormalizedChapter, SourceFormat, char_count

_NUMERALS = r"零〇一二三四五六七八九十百千万0-9"
_VOLUME = re.compile(rf"^\s*(?:#{{1,3}}\s+)?第[ \t]*[{_NUMERALS}]+[ \t]*卷.*$")
_CHAPTER = re.compile(rf"^\s*(?:#{{1,3}}\s+)?第[ \t]*[{_NUMERALS}]+[ \t]*[章回节].*$")
_MARKDOWN = re.compile(r"^\s*#{1,3}\s+(.+?)\s*#*\s*$")
_WINDOW = 4000

Record = tuple[str, int, str, str]


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return data.decode(encoding, errors="strict")
        except UnicodeDecodeError:
            continue
    raise ValueError("text is neither UTF-8 nor GB18030")


def _sections(lines: list[str], *, markdown: bool) -> Iterator[tuple[str, str]]:
    title = ""
    body = []
    for line in lines:
        match = _MARKDOWN.match(line) if markdown else _CHAPTER.match(line)
        if match:
            if any(part.strip() for part in body):
                yield title, "\n".join(body).strip()
            title = (
                match[1].strip() if markdown else re.sub(r"^\s*#+\s+", "", line).strip()
            )
            body = []
        else:
            body.append(line)
    if any(part.strip() for part in body):
        yield title, "\n".join(body).strip()


def _windows(body: str) -> Iterator[str]:
    paragraphs = re.split(r"\n\s*\n", body)
    window = ""
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if window and len(window) + len(paragraph) + 2 > _WINDOW:
            yield window
            window = ""
        while len(paragraph) > _WINDOW:
            end = max(
                paragraph.rfind(mark, _WINDOW // 2, _WINDOW) for mark in "\n。！？.!?"
            )
            end = end + 1 if end >= 0 else _WINDOW
            yield paragraph[:end].strip()
            paragraph = paragraph[end:].lstrip()
        if paragraph:
            window = f"{window}\n\n{paragraph}" if window else paragraph
    if window:
        yield window


def _txt(path: Path) -> Iterator[Record]:
    volumes: list[tuple[str, list[str]]] = [("", [])]
    for line in _decode(path.read_bytes()).splitlines():
        if _VOLUME.match(line):
            volumes.append((re.sub(r"^\s*#+\s+", "", line).strip(), []))
        else:
            volumes[-1][1].append(line)
    index = 0
    for volume, lines in volumes:
        explicit = any(_CHAPTER.match(line) for line in lines)
        for title, body in _sections(lines, markdown=not explicit):
            chunks = (body,) if explicit or title else _windows(body)
            for chunk in chunks:
                index += 1
                yield volume, index, title or f"第 {index} 段", chunk


def _archive_path(base: str, name: str) -> str:
    target = urlsplit(name)
    path = unquote(target.path)
    if (
        target.scheme
        or target.netloc
        or not path
        or path.startswith("/")
        or any(char in path for char in ("\\", ":", "\x00"))
    ):
        raise ValueError("unsafe EPUB path")
    resolved = posixpath.normpath(posixpath.join(base, path))
    if resolved in {".", ".."} or resolved.startswith("../"):
        raise ValueError("EPUB path escapes the archive")
    return resolved


def _xml(archive: ZipFile, name: str):
    data = archive.read(name)
    # SECURITY: EPUB container and package metadata need no entity definitions.
    if b"<!ENTITY" in data.upper().replace(b"\x00", b""):
        raise ValueError("EPUB XML entity declarations are unsupported")
    return ElementTree.fromstring(data)


class _ChapterHTML(HTMLParser):
    _BLOCKS = {"p", "div", "section", "li", "blockquote", "pre", "h1", "h2", "h3", "h4"}
    _HIDDEN = {"script", "style", "head", "noscript"}
    _HEADINGS = {"h1", "h2", "h3", "h4"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self.heading_parts: list[str] = []
        self.hidden: list[str] = []
        self.in_title = False
        self.in_heading = False

    def handle_starttag(self, tag, attrs):
        if tag in self._HIDDEN and (not self.hidden or self.hidden[-1] == "head"):
            self.hidden.append(tag)
        if tag == "title" and (not self.hidden or self.hidden[-1] == "head"):
            self.in_title = True
        if self.hidden or tag == "title":
            return
        if tag in self._HEADINGS and not self.heading_parts:
            self.in_heading = True
        if tag in self._BLOCKS:
            self.parts.append("\n\n")
        elif tag == "br":
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
            return
        if self.hidden:
            if self.hidden[-1] == tag:
                self.hidden.pop()
            return
        if tag in self._HEADINGS:
            self.in_heading = False
        if tag in self._BLOCKS:
            self.parts.append("\n\n")

    def handle_data(self, data):
        if self.in_title and (not self.hidden or self.hidden[-1] == "head"):
            self.title_parts.append(data)
        elif not self.hidden:
            text = re.sub(r"\s+", " ", data)
            if self.in_heading:
                self.heading_parts.append(text)
            self.parts.append(text)

    def chapter(self) -> tuple[str, str]:
        heading = "".join(self.heading_parts).strip()
        title = heading or "".join(self.title_parts).strip()
        body = re.sub(r"\n(?:[ \t]*\n)+", "\n\n", "".join(self.parts)).strip()
        paragraphs = body.split("\n\n")
        if heading and paragraphs[0].strip() == heading:
            paragraphs.pop(0)
        return title, "\n\n".join(paragraphs).strip()


def _epub(path: Path) -> Iterator[Record]:
    with ZipFile(path) as archive:
        files = set()
        for member in archive.infolist():
            name = member.filename.rstrip("/")
            if _archive_path("", name) != name or name in files:
                raise ValueError("invalid or duplicate EPUB archive entry")
            files.add(name)
        container = _xml(archive, "META-INF/container.xml")
        rootfile = container.find(".//{*}rootfile")
        if rootfile is None:
            raise ValueError("EPUB container has no rootfile")
        package_path = _archive_path("", rootfile.get("full-path", ""))
        package = _xml(archive, package_path)
        volume = package.findtext("{*}metadata/{*}title", "").strip()
        manifest = {}
        for item in package.findall("{*}manifest/{*}item"):
            identity, href = item.get("id"), item.get("href")
            if not identity or not href or identity in manifest:
                raise ValueError("invalid EPUB manifest")
            manifest[identity] = href, item.get("media-type")
        index = 0
        for occurrence in package.findall("{*}spine/{*}itemref"):
            entry = manifest.get(occurrence.get("idref"))
            if entry is None:
                raise ValueError("EPUB spine refers to an unknown manifest entry")
            href, media_type = entry
            if media_type not in {"application/xhtml+xml", "text/html"}:
                continue
            item_path = _archive_path(posixpath.dirname(package_path), href)
            parser = _ChapterHTML()
            parser.feed(_decode(archive.read(item_path)))
            parser.close()
            title, body = parser.chapter()
            if body:
                index += 1
                yield volume, index, title or f"第 {index} 章", body


def _jsonl(path: Path) -> Iterator[Record]:
    previous = 0
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = decode_json(line)
                if not isinstance(row, dict):
                    raise ValueError("chapter must be an object")
                bodies = []
                for key in ("body_text", "content", "text", "body"):
                    value = row.get(key)
                    if value is None:
                        continue
                    if not isinstance(value, str):
                        raise ValueError(f"{key} must contain text")
                    if value.strip():
                        bodies.append(value.strip())
                if not bodies or any(text != bodies[0] for text in bodies[1:]):
                    raise ValueError("missing or conflicting chapter body fields")
                body = bodies[0]
                index = next(
                    (
                        row[key]
                        for key in ("chapter_no", "chapter_index", "index")
                        if key in row
                    ),
                    previous + 1,
                )
                if isinstance(index, str) and re.fullmatch(r"[0-9]+", index):
                    index = int(index)
                if type(index) is not int or index <= previous:
                    raise ValueError("chapter indices must ascend")
                title = row.get("title") or row.get("chapter_title") or f"第 {index} 章"
                volume = row.get("volume_title", "")
                if not isinstance(title, str) or not isinstance(volume, str):
                    raise ValueError("invalid chapter fields")
            except (ValueError, RecursionError) as exc:
                raise ValueError(
                    f"invalid JSONL chapter at line {line_no}: {exc}"
                ) from exc
            previous = index
            yield volume.strip(), index, title.strip(), body.strip()


def parse_corpus(
    input_path: Path,
    fmt: Literal["auto", "txt", "epub", "jsonl"] = "auto",
    work_id: str | None = None,
    start_chapter: int = 1,
    max_chapters: int | None = None,
) -> list[NormalizedChapter]:
    path = Path(input_path)
    if (
        type(start_chapter) is not int
        or start_chapter < 1
        or (
            max_chapters is not None
            and (type(max_chapters) is not int or max_chapters < 1)
        )
    ):
        raise ValueError("chapter window must use positive integers")
    source_format: SourceFormat
    if fmt == "auto":
        source_format = {".epub": "epub", ".jsonl": "jsonl", ".ndjson": "jsonl"}.get(
            path.suffix.lower(), "txt"
        )
    else:
        source_format = fmt
    parsers = {"txt": _txt, "epub": _epub, "jsonl": _jsonl}
    if source_format not in parsers:
        raise ValueError("unsupported corpus format")
    records = parsers[source_format](path)
    try:
        return [
            NormalizedChapter(
                work_id=path.stem if work_id is None else work_id,
                volume_title=volume,
                chapter_index=index,
                title=title or f"第 {index} 章",
                body_text=body,
                char_count=char_count(body),
                source_format=source_format,
                content_sha256=digest(body),
            )
            for volume, index, title, body in islice(
                (record for record in records if record[1] >= start_chapter),
                max_chapters,
            )
        ]
    finally:
        records.close()
