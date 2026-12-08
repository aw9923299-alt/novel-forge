import argparse
import importlib
import os
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from pydantic import BaseModel

from ._providers.contracts import ProviderControlLevel
from ._providers.local import RuntimeEnvironment, build_local_provider
from .blueprint import (
    BlueprintBuilder,
    _atomic_text,
    blueprint_directory,
    latest_blueprint_freeze_dir,
    prepare_blueprint_freeze,
    verify_blueprint_freeze,
)
from .llm_port import (
    ExistingProviderLLMAdapter,
    LLMClient,
    LLMResponse,
    parse_json_strict,
    provider_for_stage,
)
from .pipeline import DEFAULT_CONFIG, ChapterPipeline
from .storage import PostgresStoryStore, StoryStore
from .validator import BlueprintValidator

_MODEL_STEPS = {"plan", "skeleton", "draft", "patch-scene", "finalize", "run"}


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Novel Forge V2 chapter workflow")
    parser.add_argument(
        "--workspace", "--workspace-dir", type=Path, default=Path("workspace")
    )
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("init")
    command.add_argument("book_id")
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("brief_path", type=Path, nargs="?")
    source.add_argument("--from-blueprint", type=Path)
    command.add_argument("--style-anchor", type=Path, required=True)
    blueprint = commands.add_parser("blueprint").add_subparsers(
        dest="blueprint_command", required=True
    )
    draft = blueprint.add_parser("draft")
    draft.add_argument("book_id")
    draft.add_argument("--premise", type=Path, required=True)
    draft.add_argument("--title")
    draft.add_argument(
        "--step", choices=("theme", "outline", "arcs", "all"), default="all"
    )
    blueprint.add_parser("verify").add_argument("book_id")
    freeze = blueprint.add_parser("freeze")
    freeze.add_argument("book_id")
    freeze.add_argument("--freeze-id")
    rolling = blueprint.add_parser("roll-volume")
    rolling.add_argument("book_id")
    rolling.add_argument("--volume", required=True, type=int)
    rolling.add_argument("--freeze-id")
    for name in ("plan", "skeleton", "draft", "patch-scene", "finalize", "run"):
        command = commands.add_parser(name)
        command.add_argument("book_id")
        command.add_argument("chapter_no", type=int)
        if name == "skeleton":
            command.add_argument("--no-auto-revise", action="store_true")
        if name == "draft":
            command.add_argument("--from-scene", type=int, default=1)
            command.add_argument("--auto", action="store_true")
        if name == "patch-scene":
            command.add_argument("scene_no", type=int)
            command.add_argument("--instruction", default="")
            command.add_argument("--cascade", action="store_true")
        if name == "run":
            command.add_argument("--auto", action="store_true")
            skeleton_mode = command.add_mutually_exclusive_group()
            skeleton_mode.add_argument("--no-skeleton", action="store_true")
            skeleton_mode.add_argument("--pause-skeleton", action="store_true")
        if name in {"finalize", "run"}:
            command.add_argument(
                "--no-auto-repair", action="store_true", help="跳过连续性自动修补"
            )
            command.add_argument(
                "--enable-prose-repair",
                action="store_true",
                help="允许对连续性冲突重写整场",
            )
    command = commands.add_parser("rollback")
    command.add_argument("book_id")
    chapter = command.add_mutually_exclusive_group(required=True)
    chapter.add_argument("chapter_no", type=int, nargs="?")
    chapter.add_argument("--to-chapter", type=int)
    command = commands.add_parser("export")
    command.add_argument("book_id")
    command.add_argument("out_dir", type=Path)
    command.add_argument("--accepted-workspaces", type=Path)
    return parser


class _ProseResponse(BaseModel):
    prose: str


class _JsonTransportClient:

    def __init__(self, adapter: LLMClient) -> None:
        self._adapter = adapter
        self.provider = adapter.provider

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        json_mode: bool = False,
        stage: str = "",
    ) -> LLMResponse:
        if json_mode:
            return self._adapter.complete(
                system,
                user,
                temperature=temperature,
                json_mode=True,
                stage=stage,
            )
        response = self._adapter.complete(
            system
            + '\n传输格式为 JSON 对象。将要求的完整正文放在字符串字段 "prose" 中。',
            user,
            temperature=temperature,
            json_mode=True,
            stage=stage,
        )
        return replace(
            response, text=parse_json_strict(response.text, _ProseResponse).prose
        )


class _StageProviderClient:
    def __init__(self, store: StoryStore | None) -> None:
        self._store = store
        self._clients: dict[str, LLMClient] = {}
        self._environment = RuntimeEnvironment.current()
        self._binder = None
        self._resolve_provider = None
        reference = os.environ.get("NOVEL_FORGE_V2_REQUEST_BINDER", "").strip()
        if reference or self._environment.controlled:
            module_name, separator, attribute = reference.partition(":")
            if not separator or not module_name or not attribute:
                raise ValueError(
                    "请将 NOVEL_FORGE_V2_REQUEST_BINDER 设为外部准入绑定器 module:callable。"
                )
            module = importlib.import_module(module_name)
            self._binder = getattr(module, attribute, None)
            self._resolve_provider = getattr(module, "resolve_provider_adapter", None)
            if not callable(self._binder) or not callable(self._resolve_provider):
                raise ValueError(
                    "NOVEL_FORGE_V2_REQUEST_BINDER 所在模块必须提供可调用的绑定器及 "
                    "resolve_provider_adapter(provider)。"
                )

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        json_mode: bool = False,
        stage: str = "",
    ) -> LLMResponse:
        provider = provider_for_stage(stage)
        if provider not in {"openai", "deepseek"} and not (
            provider == "codex-cli" and self._binder is not None
        ):
            raise ValueError(
                "请将 NOVEL_FORGE_PLANNING_PROVIDER 或 NOVEL_FORGE_MODEL_PROVIDER 设为 openai 或 deepseek。"
            )
        if provider not in self._clients:
            if self._resolve_provider is None:
                self._clients[provider] = ExistingProviderLLMAdapter(
                    build_local_provider(provider), store=self._store
                )
            else:
                adapter = self._resolve_provider(provider)
                if (
                    adapter.provider != provider
                    or adapter.capability_profile.control_level
                    != ProviderControlLevel.V2_CONTROLLED
                ):
                    raise ValueError("外部 Provider 适配器必须支持受控派发并匹配阶段路由。")
                self._clients[provider] = _JsonTransportClient(
                    ExistingProviderLLMAdapter(adapter, self._binder, store=self._store)
                )
        return self._clients[provider].complete(
            system, user, temperature=temperature, json_mode=json_mode, stage=stage
        )


@dataclass(slots=True)
class _StageUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    unmeasured_calls: int = 0


def _print_llm_summary(store: StoryStore, book_id: str, chapter_no: int) -> None:
    try:
        calls = store.get_llm_calls(book_id, chapter_no)
    except Exception as error:
        print(f"本章 LLM 汇总不可用（{type(error).__name__}）。", file=sys.stderr)
        return
    by_stage: dict[str, _StageUsage] = defaultdict(_StageUsage)
    for stage, evidence in calls:
        usage = by_stage[stage]
        usage.calls += 1
        tokens_in = evidence.get("prompt_tokens")
        tokens_out = evidence.get("completion_tokens")
        usage.input_tokens += tokens_in if type(tokens_in) is int else 0
        usage.output_tokens += tokens_out if type(tokens_out) is int else 0
        if type(tokens_in) is not int or type(tokens_out) is not int:
            usage.unmeasured_calls += 1
    for stage, usage in sorted(by_stage.items()):
        print(
            f"  {stage}  {usage.calls} 次，已记 Token {usage.input_tokens + usage.output_tokens}"
            f"（输入 {usage.input_tokens}，输出 {usage.output_tokens}）"
            + (
                f"，未完整计量 {usage.unmeasured_calls} 次"
                if usage.unmeasured_calls
                else ""
            )
        )


def _blueprint_draft(
    args: argparse.Namespace, workspace: Path, llm: LLMClient | None
) -> None:
    builder = BlueprintBuilder(
        llm if llm is not None else _StageProviderClient(None),
        BlueprintValidator(),
        args.config_dir / "prompts",
        workspace,
    )
    book_id = args.book_id
    directory = blueprint_directory(workspace, book_id)
    if args.title is not None and not args.title.strip():
        raise ValueError("蓝图书名不可为空。")
    match args.step:
        case "theme" | "all":
            premise = args.premise.read_text(encoding="utf-8-sig")
            if args.step == "all":
                builder.draft_all(book_id, premise)
            else:
                builder.draft_theme_world(book_id, premise)
        case "outline":
            builder.draft_outline_cast(
                book_id, args.premise.read_text(encoding="utf-8-sig")
            )
        case "arcs":
            builder.draft_arcs(book_id)
    if args.title is not None:
        _atomic_text(directory / "title.txt", args.title.strip() + "\n")
    print(directory)


def main(
    argv: Sequence[str] | None = None,
    *,
    store: StoryStore | None = None,
    llm: LLMClient | None = None,
    input_fn: Callable[[str], str] = input,
) -> int:
    args = make_parser().parse_args(argv)
    try:
        workspace = (
            store.workspace_dir if store is not None else None
        ) or args.workspace
        if args.command == "blueprint":
            if args.blueprint_command == "draft":
                _blueprint_draft(args, workspace, llm)
                return 0
            if args.blueprint_command == "verify":
                directory = latest_blueprint_freeze_dir(workspace, args.book_id)
                blueprint, manifest = verify_blueprint_freeze(directory)
                if blueprint.book_id != args.book_id:
                    raise ValueError("冻结蓝图的 book_id 与工作区不一致。")
                print(f"{directory} {manifest.blueprint_sha256}")
                return 0
        if store is None:
            dsn = os.environ.get("NOVEL_FORGE_DATABASE_URL", "").strip()
            if not dsn:
                raise ValueError(
                    "请设置 NOVEL_FORGE_DATABASE_URL 指向 PostgreSQL。"
                    "可先设置 NOVEL_FORGE_POSTGRES_TEST_DATABASE 和 NOVEL_FORGE_QUALIFICATION_RUN_ID，"
                    "再运行 docker compose -f compose.postgres-test.yml up -d --wait，"
                    "通过 docker compose -f compose.postgres-test.yml port authority-postgres-test 5432 查看端口。"
                )
            store = PostgresStoryStore(dsn, args.workspace)
        store.ensure_schema()
        if args.command in _MODEL_STEPS and llm is None:
            llm = _StageProviderClient(store)
        pipeline = ChapterPipeline(store, llm, config_dir=args.config_dir)
        book_id = args.book_id
        enable_prose_repair = None
        if args.command in {"finalize", "run"}:
            if args.no_auto_repair:
                enable_prose_repair = False
            elif args.enable_prose_repair:
                enable_prose_repair = True
        match args.command:
            case "init":
                if args.from_blueprint is None:
                    pipeline.init_book(book_id, args.brief_path, args.style_anchor)
                else:
                    freeze_dir = args.from_blueprint
                    if freeze_dir == Path("latest"):
                        frozen = store.get_latest_frozen_blueprint(book_id)
                        freeze_dir = (
                            Path(frozen[1].blueprint_path).parent
                            if frozen is not None
                            else latest_blueprint_freeze_dir(workspace, book_id)
                        )
                    pipeline.init_book_from_blueprint(
                        book_id, freeze_dir, args.style_anchor
                    )
                print(f"{book_id} 已初始化第 0 章。")
            case "blueprint":
                if args.blueprint_command == "roll-volume":
                    builder = BlueprintBuilder(
                        llm or _StageProviderClient(store),
                        BlueprintValidator(),
                        args.config_dir / "prompts",
                        workspace,
                        store=store,
                    )
                    freeze = builder.roll_volume_arcs(
                        book_id, args.volume, args.freeze_id
                    )
                    print(
                        f"{book_id} 第 {freeze.volume_no} 卷 {freeze.freeze_id} {freeze.arcs_sha256}"
                    )
                    return 0
                directory = blueprint_directory(workspace, book_id)
                title_path = directory / "title.txt"
                if title_path.resolve() != title_path:
                    raise ValueError("蓝图书名文件不可使用链接。")
                title = (
                    title_path.read_text(encoding="utf-8-sig").strip()
                    if title_path.is_file()
                    else book_id
                )
                builder = BlueprintBuilder(
                    None, BlueprintValidator(), args.config_dir / "prompts", workspace
                )
                blueprint = builder.assemble_blueprint(book_id, title)
                directory, manifest = prepare_blueprint_freeze(
                    blueprint, workspace, args.freeze_id
                )
                store.save_frozen_blueprint(blueprint, manifest)
                print(f"{directory} {manifest.blueprint_sha256}")
            case "plan":
                plan = pipeline.plan(book_id, args.chapter_no)
                print(plan.model_dump_json(indent=2))
            case "skeleton":
                skeleton = pipeline.skeleton(
                    book_id, args.chapter_no, auto_revise=not args.no_auto_revise
                )
                print(
                    f"第 {skeleton.chapter_no} 章已保存第 {skeleton.version} 版骨架。"
                )
            case "draft":
                drafts = pipeline.draft(
                    book_id,
                    args.chapter_no,
                    reread=not args.auto,
                    from_scene_no=args.from_scene,
                )
                print(f"第 {args.chapter_no} 章已保存 {len(drafts)} 场草稿。")
            case "patch-scene":
                draft = pipeline.patch_scene(
                    book_id,
                    args.chapter_no,
                    args.scene_no,
                    args.instruction,
                    cascade=args.cascade,
                )
                print(f"第 {draft.scene_no} 场已保存第 {draft.version} 版。")
            case "finalize":
                ledger = pipeline.finalize(
                    book_id, args.chapter_no, enable_prose_repair=enable_prose_repair
                )
                print(f"第 {ledger.current_chapter} 章已入账。")
            case "run":
                existing = store.get_chapter_artifact(book_id, args.chapter_no)
                if existing is None or existing.status != "committed":
                    plan = store.get_latest_plan(book_id, args.chapter_no)
                    if plan is None:
                        plan = pipeline.plan(book_id, args.chapter_no)
                    if not args.auto:
                        mirror = store.workspace_dir or args.workspace.resolve()
                        path = mirror / book_id / f"ch{args.chapter_no:02d}_plan.json"
                        print(
                            f"第 {args.chapter_no} 章《{plan.title_candidate}》 {plan.core_conflict}"
                        )
                        for scene in plan.scenes:
                            print(
                                f"  {scene.scene_no}. {scene.goal} / {scene.obstacle} / {scene.turn}"
                            )
                        print(path)
                        input_fn(f"请检查或编辑 {path}，按回车后重读规划并开始写作。")
                    if not args.no_skeleton:

                        def review_skeleton(path: Path) -> None:
                            print(path)
                            input_fn(f"请检查或编辑 {path}，按回车后继续。")

                        pipeline.skeleton(
                            book_id,
                            args.chapter_no,
                            reread_plan=not args.auto,
                            reuse=True,
                            review=review_skeleton if args.pause_skeleton else None,
                        )
                    pipeline.draft(
                        book_id,
                        args.chapter_no,
                        reread=not args.auto and args.no_skeleton,
                        use_skeleton=not args.no_skeleton,
                    )
                ledger = pipeline.finalize(
                    book_id,
                    args.chapter_no,
                    enable_prose_repair=enable_prose_repair,
                    use_skeleton=not args.no_skeleton,
                )
                print(f"第 {ledger.current_chapter} 章已入账。")
            case "rollback":
                chapter_no = (
                    args.to_chapter if args.to_chapter is not None else args.chapter_no
                )
                pipeline.rollback(book_id, chapter_no)
                print(f"已回退到第 {chapter_no} 章。")
            case "export":
                print(
                    pipeline.export_book(
                        book_id,
                        args.out_dir,
                        accepted_workspaces=args.accepted_workspaces,
                    )
                )
        if args.command in {"run", "finalize"}:
            _print_llm_summary(store, book_id, args.chapter_no)
    except (
        ValueError,
        LookupError,
        RuntimeError,
        ImportError,
        OSError,
        EOFError,
    ) as error:
        print(f"未完成：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
