import json
from zipfile import ZipFile

import pytest

from novel_forge.lab import AntiPlagiarismGate, compute_style_metrics, parse_corpus


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "gb18030"])
def test_txt_recognizes_volume_and_chapter_boundaries(tmp_path, encoding):
    path = tmp_path / "卷册.txt"
    path.write_bytes(
        "第一卷 起潮\n第一章 入门\n潮表未动。\n第二回 察岸\n绳结翻了面。\n第二卷 出海\n第1节 换帆\n风从舷侧来。".encode(
            encoding
        )
    )
    chapters = parse_corpus(path)
    assert [
        (c.volume_title, c.chapter_index, c.title, c.body_text) for c in chapters
    ] == [
        ("第一卷 起潮", 1, "第一章 入门", "潮表未动。"),
        ("第一卷 起潮", 2, "第二回 察岸", "绳结翻了面。"),
        ("第二卷 出海", 3, "第1节 换帆", "风从舷侧来。"),
    ]
    assert parse_corpus(path, start_chapter=2, max_chapters=1) == [chapters[1]]
    assert parse_corpus(path, start_chapter=4) == []
    assert chapters[1].han_chars == 5 and chapters[1].char_count == 6
    assert len(chapters[1].content_sha256) == 64


def test_technical_markdown_and_plain_paragraph_windows(tmp_path):
    path = tmp_path / "专题.md"
    path.write_text("# 工序\n\n先试压。\n\n## 限流\n\n核对水位。", encoding="utf-8")
    assert [row.title for row in parse_corpus(path)] == ["工序", "限流"]
    path.write_text(("甲" * 2300 + "\n\n") * 3, encoding="utf-8")
    assert [row.char_count for row in parse_corpus(path)] == [2300, 2300, 2300]
    path.write_text("甲" * 8500, encoding="utf-8")
    assert [row.char_count for row in parse_corpus(path)] == [4000, 4000, 500]


def _write_epub(path, href="texts/b.xhtml"):
    container = """
    <container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">
      <rootfiles><rootfile full-path="OPS/book.opf" media-type="application/oebps-package+xml"/></rootfiles>
    </container>"""
    opf = f"""
    <package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="book">
      <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
        <dc:identifier id="book">urn:unit:book</dc:identifier><dc:title>试验卷</dc:title>
      </metadata>
      <manifest>
        <item id="a" href="texts/a.xhtml" media-type="application/xhtml+xml"/>
        <item id="b" href="{href}" media-type="application/xhtml+xml"/>
      </manifest>
      <spine><itemref idref="b"/><itemref idref="a"/></spine>
    </package>"""
    with ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr("META-INF/container.xml", container)
        archive.writestr("OPS/book.opf", opf)
        archive.writestr(
            "OPS/texts/a.xhtml",
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>后段</title></head><body>'
            "<p>绳扣垂落。</p></body></html>",
        )
        archive.writestr(
            "OPS/texts/b.xhtml",
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>备用</title></head><body>'
            "<h1>先段</h1><script>脚本泄露</script><style>样式泄露</style>"
            "<p>开栅&amp;试压。</p><p>关闭阀门。</p></body></html>",
        )


def test_epub_spine_title_paragraphs_and_hidden_text(tmp_path):
    path = tmp_path / "sample.epub"
    _write_epub(path)
    chapters = parse_corpus(path, work_id="test-book")
    assert [c.title for c in chapters] == ["先段", "后段"]
    assert chapters[0].body_text == "开栅&试压。\n\n关闭阀门。"
    assert chapters[0].volume_title == "试验卷"
    assert chapters[0].work_id == "test-book"
    assert (
        parse_corpus(path, start_chapter=2, max_chapters=1)[0].body_text == "绳扣垂落。"
    )


@pytest.mark.parametrize(
    "href",
    [
        "../../out.xhtml",
        "https://example.invalid/file.xhtml",
        "%2fprivate",
        "..%5c..%5cbook",
    ],
)
def test_epub_refuses_unsafe_spine_paths(tmp_path, href):
    path = tmp_path / "escape.epub"
    _write_epub(path, href)
    with pytest.raises(ValueError, match="EPUB path"):
        parse_corpus(path)


def test_jsonl_accepts_aliases_and_explicit_indices(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rows = [
        {"chapter_title": "测绘", "content": "沿石壁标记。", "chapter_no": "2"},
        {"title": "转向", "text": "退回岔路。", "chapter_index": 3},
        {"body": "河口天亮。", "index": 8},
    ]
    path.write_text(
        "\n\n" + "\n\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
        encoding="utf-8",
    )
    chapters = parse_corpus(path)
    assert [c.chapter_index for c in chapters] == [2, 3, 8]
    assert [c.title for c in chapters] == ["测绘", "转向", "第 8 章"]
    assert all(c.source_format == "jsonl" for c in chapters)
    assert parse_corpus(path, start_chapter=3, max_chapters=1) == [chapters[1]]
    with pytest.raises(ValueError, match="positive"):
        parse_corpus(path, max_chapters=0)


def test_style_metrics_are_character_based(tmp_path):
    path = tmp_path / "measure.txt"
    path.write_text("甲乙。 “丙丁”！\n\n" + "戊" * 16 + "？", encoding="utf-8")
    profile = compute_style_metrics(parse_corpus(path))
    assert profile.chapter_count == 1
    assert profile.total_han_chars == 20
    assert profile.avg_sentence_len == pytest.approx(22 / 3)
    assert profile.short_sentence_ratio == pytest.approx(2 / 3)
    assert profile.dialogue_ratio == pytest.approx(2 / 25)
    assert profile.paragraph_avg_chars == pytest.approx(12.5)


def test_gate_catches_exact_overlap_despite_whitespace_and_punctuation():
    source = "门前长桥照着河岸微明薄雾笼罩。"
    example = {"nested": [{"goal": "前长，桥照 着河岸、微明薄雾"}]}
    report = AntiPlagiarismGate().check(example, [source])
    assert not report.passed and report.ngram_size == 10
    assert report.max_ngram_overlap == 11
    assert "前长桥照着河岸微明薄" in report.leaked_spans
    assert len(report.leaked_spans) <= 10
    assert AntiPlagiarismGate().check({"obstacle": "前长桥照着河岸微明"}, source).passed


def test_gate_checks_names_and_releases_abstract_rephrasing():
    gate = AntiPlagiarismGate()
    source = "柳鸣川走过旧渡口，他须在月落之前过桥。"
    report = gate.check({"turn": "柳·鸣 川越过路障"}, source, ["柳鸣川", "雁门"])
    assert report.leaked_proper_nouns == ["柳鸣川"] and not report.passed
    ignored = {
        "node_id": "柳鸣川",
        "tags": ["柳鸣川"],
        "goal": "角色赶在限时结束前穿过狭窄通道",
    }
    assert gate.check(ignored, source, ["柳鸣川"]).passed
    assert not gate.check(ignored, source, ["柳鸣川"], include_metadata=True).passed


def test_normalized_jsonl_round_trips_through_both_distillers(tmp_path, monkeypatch):
    from novel_forge.lab import cli
    from novel_forge.v2.llm_port import FakeLLMClient
    from test_distillers_bridge_and_cli import _source, _novel_reply, _domain_reply

    source = _source(tmp_path)
    fake = FakeLLMClient(
        responses_by_stage={
            "lab_distill_domain": [_domain_reply()],
            "lab_distill_novel": [_novel_reply()],
        }
    )
    monkeypatch.setattr(cli, "_provider", lambda *_: fake)
    assert cli.main(["parse", str(source), "--output", str(tmp_path)]) == 0
    exported = tmp_path / "chapters.jsonl"
    assert parse_corpus(exported)[0].body_text == parse_corpus(source)[0].body_text
    for command, flag, value in [
        ("distill-domain", "--domain", "仓运"),
        ("distill-novel", "--genre", "经营"),
    ]:
        assert (
            cli.main([command, str(exported), flag, value, "--lab-dir", str(tmp_path)])
            == 0
        )
    assert len(fake.calls) == 2


@pytest.mark.parametrize(
    "body",
    [
        {"body_text": "甲", "body": "乙"},
        {"text": "乙", "content": "甲"},
        {"body_text": "  ", "body": ""},
        {},
    ],
)
def test_jsonl_rejects_conflicting_or_empty_body_aliases(tmp_path, body):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        parse_corpus(source)


def test_jsonl_accepts_agreeing_body_aliases(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({"content": " ", "body_text": "甲", "body": "甲"}))
    assert parse_corpus(source)[0].body_text == "甲"
