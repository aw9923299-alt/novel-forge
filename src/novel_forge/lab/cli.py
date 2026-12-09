"""CONSTRAINT: Only explicit distillation commands instantiate a provider client."""

import argparse
import sys
from pathlib import Path
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from ._io import atomic_lines, canonical_json, decode_json
from .bridge import export_sft_dataset
from .catalog import CraftCatalog
from .deidentify import AntiPlagiarismGate
from .domain_distiller import DomainDistiller
from .novel_distiller import NovelDistiller
from .parsers import parse_corpus
from .tracing import LabTracedPort


def _provider(lab_dir: Path, max_requests: int | None = None):
    from novel_forge.v2.cli import _StageProviderClient

    # SECURITY: The V2 adapter receives only a Lab metadata sink, without a StoryStore.
    return LabTracedPort(_StageProviderClient(None), lab_dir, max_requests)


def _csv(value: str) -> list[str]:
    return list(
        dict.fromkeys(part.strip() for part in value.split(",") if part.strip())
    )


def _parse_options(parser, *, allow_start: bool = True):
    parser.add_argument("input_file", type=Path)
    if allow_start:
        parser.add_argument("--start-chapter", type=int, default=1)
    parser.add_argument("--max-chapters", type=int, default=10)


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return number


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="novel-forge-lab", description="离线语料解析、微资产蒸馏与去污复核"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    parse = commands.add_parser("parse", help="解析语料并写入离线分章 JSONL")
    _parse_options(parse)
    parse.add_argument(
        "--format", choices=("auto", "txt", "epub", "jsonl"), default="auto"
    )
    parse.add_argument("--output", type=Path, required=True)

    domain = commands.add_parser("distill-domain", help="蒸馏专业因果机制")
    _parse_options(domain, allow_start=False)
    domain.add_argument("--domain", required=True)
    domain.add_argument("--lab-dir", type=Path, required=True)
    domain.add_argument("--title")
    domain.add_argument("--forbidden-names", default="")
    domain.add_argument(
        "--max-requests", type=_positive, help="限制本次命令的 Provider 请求数"
    )

    novel = commands.add_parser("distill-novel", help="蒸馏去标识场景骨架与节奏模板")
    _parse_options(novel)
    novel.add_argument("--genre", required=True)
    novel.add_argument("--lab-dir", type=Path, required=True)
    novel.add_argument("--forbidden-names", default="")
    novel.add_argument(
        "--max-requests", type=_positive, help="限制本次命令的 Provider 请求数"
    )

    catalog = commands.add_parser("inspect-catalog", help="查看原生叙事技法目录")
    catalog.add_argument("--family")

    verify = commands.add_parser("verify-cleanliness", help="用原始语料独立复核资产")
    verify.add_argument("asset_json", type=Path)
    verify.add_argument("--source", type=Path, required=True)
    verify.add_argument("--forbidden-names", default="")

    sft = commands.add_parser("export-sft", help="从 V-Next 训练对导出 SFT JSONL")
    sft.add_argument("training_pairs_jsonl", type=Path)
    sft.add_argument("--output", type=Path, required=True)
    sft.add_argument("--only-human-edited", action="store_true")
    return parser


def _run(args) -> int:
    if args.command == "parse":
        chapters = parse_corpus(
            args.input_file,
            args.format,
            start_chapter=args.start_chapter,
            max_chapters=args.max_chapters,
        )
        output = args.output / "chapters.jsonl"
        if output.resolve() == args.input_file.resolve():
            raise ValueError("corpus input and chapter output must differ")
        count = atomic_lines(
            output, (chapter.model_dump_json() for chapter in chapters)
        )
        print(f"{count} 章 → {output}")
    elif args.command == "distill-domain":
        chapters = parse_corpus(args.input_file, max_chapters=args.max_chapters)
        graph = DomainDistiller(_provider(args.lab_dir, args.max_requests)).distill(
            chapters,
            args.domain,
            args.title or args.input_file.stem,
            args.lab_dir,
            forbidden_names=_csv(args.forbidden_names),
        )
        print(args.lab_dir / "domains" / graph.domain / f"{graph.graph_id}.json")
    elif args.command == "distill-novel":
        chapters = parse_corpus(
            args.input_file,
            start_chapter=args.start_chapter,
            max_chapters=args.max_chapters,
        )
        bundle = NovelDistiller(_provider(args.lab_dir, args.max_requests)).distill(
            chapters,
            _csv(args.genre),
            args.lab_dir,
            forbidden_names=_csv(args.forbidden_names),
        )
        print(args.lab_dir / "novels" / f"{bundle.bundle_id}.json")
    elif args.command == "inspect-catalog":
        catalog = CraftCatalog()
        if args.family:
            entries = catalog.filter_by_family(args.family)
            if not entries:
                raise ValueError("unknown craft family")
            for entry in entries:
                print(
                    f"{entry['mechanism_id']}: {entry['name']}/{entry['narrative_problem']}"
                )
        else:
            print(catalog.render_compact_index())
            print(
                f"{len(catalog.list_families())} 个家族，{len(catalog.all_ids())} 项技法"
            )
    elif args.command == "verify-cleanliness":
        chapters = parse_corpus(args.source)
        asset = decode_json(args.asset_json.read_text(encoding="utf-8-sig"))
        if not chapters or not isinstance(asset, (dict, list)) or not asset:
            raise ValueError("verification requires a nonempty corpus and asset")
        report = AntiPlagiarismGate().check(
            asset, chapters, _csv(args.forbidden_names), include_metadata=True
        )
        print(
            canonical_json(
                {
                    "passed": report.passed,
                    "ngram_size": report.ngram_size,
                    "max_ngram_overlap": report.max_ngram_overlap,
                    "leaked_spans_count": len(report.leaked_spans),
                    "leaked_proper_nouns_count": len(report.leaked_proper_nouns),
                }
            )
        )
        return 0 if report.passed else 1
    elif args.command == "export-sft":
        count = export_sft_dataset(
            args.training_pairs_jsonl, args.output, args.only_human_edited
        )
        print(f"{count} 条 → {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return _run(args)
    except (ValueError, ParseError, BadZipFile, OSError, KeyError, RuntimeError) as exc:
        print(f"novel-forge-lab: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
