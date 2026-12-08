# V1 离线分章索引

来源提交 `574b11b5`。下列文件位于
`src/novel_forge/modules/source_import/corpus_ingestion/`。

| 格式 | 入口与切片 |
| --- | --- |
| 纯文本 | `parsers.py::_format_records` 调用 `segmentation.py::txt_segments`，由 `segment_lines` 识别章节边界。 |
| EPUB | `parsers.py::_epub_records` 使用 `epub_chapters.py::logical_records` 解释目录、片段锚点和跨文件续接。 |
| JSONL | `parsers.py::_format_records` 逐行解码，再经 `_mapped` 映射记录和定位信息。 |

`parsers.py::parse_records` 汇合格式分派和分章，依赖 Source Authority 的
`corpus_hash` 及本地 `contracts.py`。后者从 Source Authority 引入
`CorpusContract` 等业务类型，`safety.py` 则使用摄取预算和中间落盘。
EPUB 路径还依赖 Beautiful Soup 和 defusedxml。

离线实验室可由输入文件、章节边界和原始定位重新定义解析接口。
边界样例见同一提交的 `tests/unit/test_corpus_ingestion_formats.py`。
