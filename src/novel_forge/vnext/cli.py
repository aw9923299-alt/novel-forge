"""CONSTRAINT: The CLI uses the verified V2 blueprint and explicit PostgreSQL DSN."""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from novel_forge.v2.blueprint import (
    latest_blueprint_freeze_dir,
    verify_blueprint_freeze,
)
from novel_forge.v2.cli import _StageProviderClient
from novel_forge.v2.storage import PostgresStoryStore

from .director_gate import (
    freeze_published_chapters,
    import_manual_chapter_edit,
    lock_chapters,
)
from .lab_bridge import load_lab_advisory
from .storage import PostgresVNextStore
from .volume_compiler import VolumeCompiler


def _positive(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("需要一个正整数") from error
    if number < 1:
        raise argparse.ArgumentTypeError("需要一个正整数")
    return number


def _chapters(value: str) -> list[int]:
    return [_positive(part) for part in value.split(",")]


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="novel-forge-vnext", description="V-Next 卷级编译与渲染"
    )
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    commands = parser.add_subparsers(dest="command", required=True)
    parsed = {}
    for name in (
        "compile-volume",
        "import-edit",
        "lock",
        "render",
        "freeze-published",
        "export",
    ):
        command = commands.add_parser(name)
        command.add_argument("book")
        command.add_argument("--volume", type=_positive, required=True)
        parsed[name] = command
    parsed["compile-volume"].add_argument("--branches", type=_positive, default=3)
    parsed["compile-volume"].add_argument("--skip-pass2", action="store_true")
    parsed["compile-volume"].add_argument("--review-dir", type=Path)
    parsed["compile-volume"].add_argument("--lab-dir", type=Path)
    parsed["compile-volume"].add_argument("--domain")
    parsed["compile-volume"].add_argument("--genre")
    parsed["compile-volume"].add_argument(
        "--lab-tags",
        type=lambda value: [tag.strip() for tag in value.split(",") if tag.strip()],
    )
    parsed["import-edit"].add_argument("--chapter", type=_positive, required=True)
    parsed["import-edit"].add_argument("--file", type=Path, required=True)
    lock_targets = parsed["lock"].add_mutually_exclusive_group()
    lock_targets.add_argument("--chapters", type=_chapters)
    lock_targets.add_argument("--sliding", type=_positive)
    parsed["render"].add_argument("--chapters", type=_chapters)
    parsed["render"].add_argument("--style-anchor", type=Path)
    parsed["render"].add_argument("--no-archive-pairs", action="store_true")
    parsed["freeze-published"].add_argument("--chapters", type=_chapters, required=True)
    parsed["export"].add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        url = os.environ.get("NOVEL_FORGE_DATABASE_URL", "").strip()
        if not url:
            raise ValueError("请为独立书库设置 NOVEL_FORGE_DATABASE_URL。")
        blueprint, manifest = verify_blueprint_freeze(
            latest_blueprint_freeze_dir(args.workspace, args.book)
        )
        if blueprint.book_id != args.book:
            raise ValueError("冻结蓝图与书目不匹配。")
        v2 = PostgresStoryStore(url, args.workspace)
        vnext = PostgresVNextStore(url)
        v2.ensure_schema()
        vnext.ensure_schema()
        v2.save_frozen_blueprint(blueprint, manifest)
        llm = (
            _StageProviderClient(v2)
            if args.command in {"compile-volume", "render"}
            else None
        )
        compiler = VolumeCompiler(vnext, v2, llm, blueprint, args.workspace)
        if args.command == "compile-volume":
            advisory = (
                load_lab_advisory(
                    args.lab_dir,
                    domain=args.domain,
                    genre=args.genre,
                    tags=args.lab_tags,
                )
                if args.lab_dir is not None
                else None
            )
            result = compiler.compile_volume(
                args.volume,
                branches=args.branches,
                run_pass2=not args.skip_pass2,
                review_dir=args.review_dir,
                lab_advisory=advisory,
            )
            print(result.review_path)
        elif args.command == "render":
            result = compiler.run_pass4_render(
                args.volume,
                chapter_nos=args.chapters,
                style_anchor_path=args.style_anchor,
                archive_training_pairs=not args.no_archive_pairs,
            )
            for path in result.output_paths:
                print(path)
        elif args.command == "export":
            print(compiler.export_volume_manuscript(args.volume, args.output))
        else:
            ast = vnext.get_volume_ast(args.book, args.volume)
            if ast is None:
                raise ValueError("该卷尚未编译。")
            base = compiler.base_state_for(ast)
            if args.command == "import-edit":
                updated, report = import_manual_chapter_edit(
                    ast,
                    base,
                    args.file,
                    vnext,
                    blueprint,
                    chapter_no=args.chapter,
                )
                if not report.is_clean:
                    for violation in report.violations:
                        print(violation.model_dump_json(), file=sys.stderr)
                    return 1
                print(f"修订 {updated.ast_revision}")
            elif args.command == "lock":
                result = lock_chapters(
                    ast, base, vnext, args.chapters, args.sliding, blueprint
                )
                print(
                    f"修订 {result.volume_ast.ast_revision}，锁定章 {result.locked_chapters}"
                )
            elif args.command == "freeze-published":
                frozen = freeze_published_chapters(ast, vnext, args.chapters)
                print(f"修订 {frozen.ast_revision}")
    except (ValueError, LookupError, OSError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
