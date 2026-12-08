"""CONSTRAINT: A reconciler may return only replacements admitted by the patch sandbox."""

from pathlib import Path

from novel_forge.v2.llm_port import LLMClient
from novel_forge.v2.models import BookBlueprint

from .back_patcher import EDITABLE_LIFECYCLES
from .models import ChapterIR, Contract, ReplayViolation, VolumeAST, WorldState
from .prompting import DEFAULT_PROMPTS, parse_output, render_prompt, validation_detail


class _Reconciliation(Contract):
    chapters: list[ChapterIR]


def _boundary(chapter: ChapterIR) -> dict:
    return {
        "chapter_no": chapter.chapter_no,
        "entry": chapter.scenes[0].entry_physical_state if chapter.scenes else "",
        "exit": (
            chapter.scenes[-1].exit_physical_state or chapter.scenes[-1].exit_state
        )
        if chapter.scenes
        else "",
    }


class LLMChapterReconciler:
    def __init__(self, llm_port: LLMClient, prompts_dir: Path = DEFAULT_PROMPTS):
        self.llm_port = llm_port
        self.prompts_dir = Path(prompts_dir)

    def reconcile_chapters(
        self,
        volume_ast: VolumeAST,
        affected_chapters: list[int],
        violations: list[ReplayViolation],
        base_state: WorldState,
        blueprint: BookBlueprint | None = None,
    ) -> dict[int, ChapterIR]:
        by_no = {chapter.chapter_no: chapter for chapter in volume_ast.chapters}
        affected = set(affected_chapters)
        if (
            not 1 <= len(affected) <= 2
            or len(affected) != len(affected_chapters)
            or not affected <= by_no.keys()
            or any(
                by_no[number].lifecycle not in EDITABLE_LIFECYCLES
                for number in affected
            )
        ):
            return {}
        neighbors = {
            neighbor
            for number in affected
            for neighbor in (number - 1, number + 1)
            if neighbor in by_no and neighbor not in affected
        }
        system, initial_user = render_prompt(
            self.prompts_dir,
            "reconcile_chapter",
            {
                "chapters": [
                    by_no[number].model_dump(mode="json") for number in sorted(affected)
                ],
                "adjacent_boundaries": [
                    _boundary(by_no[number]) for number in sorted(neighbors)
                ],
                "violations": [
                    item.model_dump(mode="json")
                    for item in violations
                    if item.chapter_no in affected
                ],
            },
            events=True,
        )
        user = initial_user
        for _ in range(2):
            try:
                reply = self.llm_port.complete(
                    system,
                    user,
                    stage="vnext_reconcile",
                    json_mode=True,
                    temperature=0.25,
                )
            except RuntimeError:
                return {}
            try:
                output = parse_output(reply.text, _Reconciliation)
                result = {chapter.chapter_no: chapter for chapter in output.chapters}
                if set(result) != affected or len(result) != len(output.chapters):
                    raise ValueError("章号必须与受影响章一一对应")
                if any(
                    chapter.lifecycle != by_no[number].lifecycle
                    for number, chapter in result.items()
                ):
                    raise ValueError("必须保持受影响章原生命周期")
                return result
            except (ValueError, RecursionError) as error:
                user = (
                    initial_user
                    + f"\n校验失败：{validation_detail(error)}。仅输出修正后的 JSON。"
                )
        return {}
