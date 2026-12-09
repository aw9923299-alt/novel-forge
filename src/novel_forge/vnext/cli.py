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
from .training_archive import export_training_pairs_jsonl
from .volume_compiler import VolumeCompiler


class _DeferredStageClient:
    """Resolve the native provider only when a cache miss needs a completion."""

    def __init__(self, store):
        self.store = store
        self.client = None

    def complete(self, system, user, **options):
        if self.client is None:
            self.client = _StageProviderClient(self.store)
        return self.client.complete(system, user, **options)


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
    training = commands.add_parser("export-training", help="按卷、章、场合并训练分片")
    training.add_argument("book")
    training.add_argument("--output", type=Path, required=True)
    parsed["compile-volume"].add_argument(
        "--resume", action="store_true", help="复用输入摘要匹配的路线和已验证章"
    )
    parsed["render"].add_argument(
        "--rebuild-exports",
        action="store_true",
        help="仅用已提交的数据库记录重建成稿、收据与训练分片",
    )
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
    parsed["lock"].add_argument(
        "--pre-audit",
        action="store_true",
        help="确定性检查通过后，复核待锁章骨架并缓存结果",
    )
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
        if args.command == "export-training":
            root = args.workspace.resolve()
            book_dir = (root / args.book).resolve()
            if book_dir.parent != root or args.book != book_dir.name:
                raise ValueError("invalid book directory")
            count = export_training_pairs_jsonl(
                book_dir / "training_shards", args.output
            )
            print(f"{count} 场 → {args.output}")
            return 0
        url = os.environ.get("NOVEL_FORGE_DATABASE_URL", "").strip()
        if not url:
            raise ValueError("请为独立书库设置 NOVEL_FORGE_DATABASE_URL。")
        v2 = PostgresStoryStore(url, args.workspace)
        vnext = PostgresVNextStore(url)
        v2.ensure_schema()
        vnext.ensure_schema()
        if args.command == "render" and args.rebuild_exports:
            frozen = v2.get_latest_frozen_blueprint(args.book)
            if frozen is None:
                raise ValueError("数据库中没有此书的冻结蓝图。")
            blueprint, _ = frozen
        else:
            blueprint, manifest = verify_blueprint_freeze(
                latest_blueprint_freeze_dir(args.workspace, args.book)
            )
            if blueprint.book_id != args.book:
                raise ValueError("冻结蓝图与书目不匹配。")
            v2.save_frozen_blueprint(blueprint, manifest)
        llm = (
            _DeferredStageClient(v2)
            if args.command == "compile-volume"
            or (args.command == "lock" and args.pre_audit)
            or (args.command == "render" and not args.rebuild_exports)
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
                resume=args.resume,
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
                rebuild_exports=args.rebuild_exports,
            )
            for path in result.output_paths:
                print(path)
        elif args.command == "export":
            print(compiler.export_volume_manuscript(args.volume, args.output))
        else:
            ast = vnext.get_volume_ast(args.book, args.volume)
            if ast is None:
                raise ValueError("该卷尚未编译。")
            compiler = compiler._for_volume(args.volume)
            base = compiler.base_state_for(ast)
            blueprint = compiler.blueprint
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
                    ast,
                    base,
                    vnext,
                    args.chapters,
                    args.sliding,
                    blueprint,
                    pre_audit=args.pre_audit,
                    story_store=v2,
                    llm=llm,
                )
                print(
                    f"修订 {result.volume_ast.ast_revision}，锁定章 {result.locked_chapters}"
                )
            elif args.command == "freeze-published":
                frozen = freeze_published_chapters(
                    ast, vnext, args.chapters, story_store=v2
                )
                print(f"修订 {frozen.ast_revision}")
    except (ValueError, LookupError, OSError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
