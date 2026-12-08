import json
import logging
import re
from collections.abc import Sequence
from difflib import SequenceMatcher
from pathlib import Path

from .context_assembler import ContextAssembler, SceneContext, extract_tail_prose
from .llm_port import LLMClient, llm_trace_context, text_digest
from .models import (
    CLOSURE_MODES,
    AuditIssue,
    ChapterPlan,
    ChapterSkeleton,
    SceneCard,
    SceneDraft,
    SceneSkeleton,
)
from .prompts import DEFAULT_PROMPTS, render_prompt
from .tic_guard import render_dynamic_banlist
from .skeleton_builder import skeleton_alignment_errors
from .storage import SceneDraftConflictError, StoryStore

_PATCH_PREVIOUS_CHARS = 800
_PATCH_NEXT_CHARS = 300
_MIN_BOUNDARY_OVERLAP = 30
_LOGGER = logging.getLogger(__name__)


class SceneBoundaryReplayError(ValueError):
    pass


def _new_overlap(original: str, candidate: str, neighbor_head: str) -> int:
    before = "".join(original.split())
    after = "".join(candidate.split())
    opening = "".join(neighbor_head.split())
    for match in SequenceMatcher(
        None, opening, after, autojunk=False
    ).get_matching_blocks():
        if match.size >= _MIN_BOUNDARY_OVERLAP:
            phrase = opening[match.a : match.a + match.size]
            if after.count(phrase) > before.count(phrase):
                return match.size
    return 0


def chapter_boundary_replays(drafts: list[SceneDraft]) -> list[AuditIssue]:
    issues = []
    for previous, current in zip(drafts, drafts[1:]):
        overlap = _new_overlap(
            "", current.prose[:_PATCH_NEXT_CHARS], previous.prose[:_PATCH_NEXT_CHARS]
        )
        if overlap:
            _LOGGER.warning(
                "Adjacent opening overlap between scenes %s and %s (%s characters)",
                previous.scene_no,
                current.scene_no,
                overlap,
            )
            issues.append(
                AuditIssue(
                    severity="warn",
                    category="boundary_replay",
                    scene_no=current.scene_no,
                    excerpt=current.prose[:80],
                    suggestion=f"删除与第 {previous.scene_no} 场重复的过程，保留本场独有事件和既成状态。",
                )
            )
    return issues


def _blocking_excerpt(blocking: str) -> str:
    sentences = re.findall(r"[^。！？.!?\n]+[。！？.!?]*", blocking)
    return "".join(sentences[:2])[:220]


def _current_draft(drafts: Sequence[SceneDraft], scene_no: int) -> SceneDraft | None:
    return next((draft for draft in drafts if draft.scene_no == scene_no), None)


def _render_scene(
    prompts_dir: Path,
    context: SceneContext,
    plan: ChapterPlan,
    original: SceneDraft | None,
    author_instruction: str,
    locked_scene: SceneSkeleton | None = None,
    next_blocking: str = "",
) -> tuple[str, str]:
    scene_input = {
        "chapter_no": context.chapter_no,
        "scene": context.scene.model_dump(mode="json"),
        "active_characters": [
            character.model_dump(mode="json") for character in context.active_characters
        ],
        "active_info_gaps": [
            gap.model_dump(mode="json") for gap in context.active_info_gaps
        ],
        "inherited_consequence": plan.inherited_consequence,
        "core_conflict": plan.core_conflict,
        "chapter_mode": plan.chapter_mode,
    }
    if context.blueprint_slice is not None:
        scene_input["frozen_blueprint"] = context.blueprint_slice
    if context.prop_table:
        scene_input.update(context.prop_table)
    if context.continuity_slice:
        scene_input.update(context.continuity_slice)
    if locked_scene is not None:
        scene_input["locked_physical_script"] = locked_scene.model_dump(mode="json")
    boundary = ""
    if next_blocking:
        boundary = (
            "\n\n## 【严禁越界：以下属于下一场内容，本场绝不可提前写出】\n"
            "<next_scene_skeleton>\n"
            + _blocking_excerpt(next_blocking)
            + "\n</next_scene_skeleton>"
        )
    ending = (
        "\n\n## 末场悬念意图（ending_hook_final_beat）\n\n"
        + plan.ending_hook_final_beat
        if context.scene_no == plan.scenes[-1].scene_no
        else ""
    )
    if ending and plan.chapter_mode in CLOSURE_MODES:
        ending = (
            "\n\n## 收官余韵（ending_hook_final_beat）\n\n"
            + plan.ending_hook_final_beat
            + "\n写足本场承担的清算动作及其代价，止于结算后的余韵，禁止新增危机。"
        )
    physical_anchor = (
        "\n\n## 【必须无缝承接的当前物理现场】\n\n"
        "以下前场尾段记载的已发生事实优先于本场场景卡预设。\n\n"
        f"<physical_scene_anchor>\n{context.physical_scene_anchor}\n</physical_scene_anchor>"
        if context.physical_scene_anchor
        else ""
    )
    revision = (
        f"\n\n<original_scene>\n{original.prose}\n</original_scene>"
        "\n\n## 本场修订要求\n\n"
        "后场开头仅作收尾衔接参考，严禁把后场动作、对白或事件抄写进本场。\n"
        f"{author_instruction}"
        if original is not None
        else ""
    )
    prompt_name = (
        "scene_writer"
        if (prompts_dir / "scene_writer_system.md").is_file()
        else "writer"
    )
    banlist = (
        render_dynamic_banlist(context.dynamic_banlist)
        if context.dynamic_banlist
        else ""
    )
    system, user = render_prompt(
        prompts_dir,
        prompt_name,
        scene_input=json.dumps(scene_input, ensure_ascii=False, indent=2),
        style_anchor=context.style_anchor,
        previous_prose=context.prev_scene_prose,
        physical_anchor=physical_anchor,
        next_scene_head=context.next_scene_head,
        ending=ending,
        revision=revision,
        skeleton_boundary=boundary,
        dynamic_banlist=banlist,
    )
    for block in (boundary, banlist):
        if block and block not in user:
            user += block
    return system, user


class SceneRelayWriter:
    def __init__(
        self,
        store: StoryStore,
        llm: LLMClient,
        assembler: ContextAssembler,
        prompts_dir: Path = DEFAULT_PROMPTS,
    ) -> None:
        self._store = store
        self._llm = llm
        self._assembler = assembler
        self._prompts_dir = prompts_dir

    def _resolve_plan(
        self,
        book_id: str,
        chapter_no: int,
        plan: ChapterPlan | None,
    ) -> ChapterPlan:
        resolved = (
            plan
            if plan is not None
            else self._store.get_latest_plan(book_id, chapter_no)
        )
        if resolved is None:
            raise LookupError(f"第 {chapter_no} 章缺少规划。")
        if resolved.chapter_no != chapter_no:
            raise ValueError(f"plan.chapter_no 必须是 {chapter_no}。")
        scene_numbers = [scene.scene_no for scene in resolved.scenes]
        if not scene_numbers or scene_numbers != list(range(1, len(scene_numbers) + 1)):
            raise ValueError("scenes.scene_no 必须从 1 起按接力顺序连续编号。")
        return resolved

    def _resolve_skeleton(
        self,
        book_id: str,
        plan: ChapterPlan,
        *,
        use_skeleton: bool,
    ) -> ChapterSkeleton | None:
        skeleton = (
            self._store.get_latest_skeleton(book_id, plan.chapter_no)
            if use_skeleton
            else None
        )
        if skeleton is not None:
            errors = skeleton_alignment_errors(plan, skeleton)
            if errors:
                raise ValueError("\n".join(errors))
        return skeleton

    def draft_chapter(
        self,
        book_id: str,
        chapter_no: int,
        plan: ChapterPlan | None = None,
        *,
        from_scene_no: int = 1,
        use_skeleton: bool = True,
    ) -> list[SceneDraft]:
        plan = self._resolve_plan(book_id, chapter_no, plan)
        skeleton = self._resolve_skeleton(book_id, plan, use_skeleton=use_skeleton)
        if not 1 <= from_scene_no <= len(plan.scenes):
            raise ValueError("from_scene_no 必须指向本章场景。")
        stored = self._store.get_scene_drafts(book_id, chapter_no)
        written: list[SceneDraft] = []
        for scene_no in range(1, from_scene_no):
            draft = _current_draft(stored, scene_no)
            if draft is None or draft.stale:
                raise ValueError(
                    f"第 {scene_no} 场无有效草稿，无法从第 {from_scene_no} 场续写。"
                )
            written.append(draft)

        for scene in plan.scenes[from_scene_no - 1 :]:
            if written and _current_draft(stored, scene.scene_no - 1) != written[-1]:
                raise SceneDraftConflictError(
                    f"第 {scene.scene_no - 1} 场已变化，须重新装配接力上下文。"
                )
            written.append(
                self._write_scene(
                    book_id, plan, scene.scene_no, stored, skeleton=skeleton
                )
            )
            if scene.scene_no < len(plan.scenes):
                stored = self._store.get_scene_drafts(book_id, chapter_no)
        return written

    relay_chapter = draft_chapter

    def patch_scene(
        self,
        book_id: str,
        chapter_no: int,
        scene_no: int,
        author_instruction: str = "",
        *,
        plan: ChapterPlan | None = None,
        updated_scene_card: SceneCard | None = None,
        cascade: bool = False,
        preserve_following: bool = False,
        use_skeleton: bool = True,
        expected_drafts: Sequence[SceneDraft] | None = None,
    ) -> SceneDraft:
        plan = self._resolve_plan(book_id, chapter_no, plan)
        if not 1 <= scene_no <= len(plan.scenes):
            raise ValueError("scene_no 必须指向本章场景。")
        if preserve_following and cascade:
            raise ValueError("局部修补必须保留后续场景。")
        stored = self._store.get_scene_drafts(book_id, chapter_no)
        if expected_drafts is not None and stored != list(expected_drafts):
            raise SceneDraftConflictError("核查使用的场景草稿已变化。")
        original = _current_draft(stored, scene_no)
        if original is None:
            raise LookupError(f"第 {scene_no} 场缺少可重写的草稿。")
        if updated_scene_card is not None:
            if updated_scene_card.scene_no != scene_no:
                raise ValueError("updated_scene_card.scene_no 必须与重写场次一致。")
            scenes = list(plan.scenes)
            scenes[scene_no - 1] = updated_scene_card
            plan = plan.model_copy(update={"scenes": scenes})
        draft = self._write_scene(
            book_id,
            plan,
            scene_no,
            stored,
            original=original,
            author_instruction=author_instruction,
            skeleton=self._resolve_skeleton(book_id, plan, use_skeleton=use_skeleton),
            include_next=not cascade,
            invalidate_following=not preserve_following,
        )
        if cascade:
            drafts = (
                self.draft_chapter(
                    book_id,
                    chapter_no,
                    plan,
                    from_scene_no=scene_no + 1,
                    use_skeleton=use_skeleton,
                )
                if scene_no < len(plan.scenes)
                else [draft if item.scene_no == scene_no else item for item in stored]
            )
            if [item.scene_no for item in drafts] == list(
                range(1, len(plan.scenes) + 1)
            ) and not any(item.stale for item in drafts):
                self._store.save_chapter_artifact(
                    book_id,
                    chapter_no,
                    status="drafted",
                    raw_prose="\n\n".join(item.prose for item in drafts),
                    expected_drafts=drafts,
                )
        return draft

    def _write_scene(
        self,
        book_id: str,
        plan: ChapterPlan,
        scene_no: int,
        stored: list[SceneDraft],
        *,
        original: SceneDraft | None = None,
        author_instruction: str = "",
        skeleton: ChapterSkeleton | None = None,
        include_next: bool = False,
        invalidate_following: bool = True,
    ) -> SceneDraft:
        chapter_no = plan.chapter_no
        previous = _current_draft(stored, scene_no - 1)
        if scene_no > 1:
            if previous is None or previous.stale:
                raise ValueError(
                    f"第 {scene_no - 1} 场无有效草稿，无法接力写第 {scene_no} 场。"
                )
            previous_prose = (
                previous.prose[-_PATCH_PREVIOUS_CHARS:]
                if original is not None
                else previous.prose
            )
        else:
            previous_prose = (
                extract_tail_prose(
                    self._store.get_latest_working_prose(book_id, chapter_no - 1) or ""
                )
                if chapter_no > 1
                else ""
            )
        following = _current_draft(stored, scene_no + 1)
        next_head = (
            following.prose[:_PATCH_NEXT_CHARS]
            if include_next and following is not None and not following.stale
            else ""
        )
        context = self._assembler.build_scene_context(
            book_id,
            chapter_no,
            plan,
            scene_no,
            previous_prose,
            next_head,
        )
        system, user = _render_scene(
            self._prompts_dir,
            context,
            plan,
            original,
            author_instruction,
            skeleton.scenes[scene_no - 1] if skeleton is not None else None,
            skeleton.scenes[scene_no].physical_blocking
            if skeleton is not None and scene_no < len(skeleton.scenes)
            else "",
        )
        stage = "scene_patching" if original is not None else "scene_writing"
        output_ref = f"scene_drafts/{book_id}/{chapter_no}/{scene_no}"
        with llm_trace_context(
            self._store,
            book_id,
            chapter_no,
            metadata={
                "scene_no": scene_no,
                "output_contract": "SceneDraft",
                "output_ref": output_ref,
                "plan_sha256": text_digest(plan.model_dump_json()),
                "input_artifacts": {
                    "skeleton_version": skeleton.version
                    if skeleton is not None
                    else None,
                    "previous_scene_version": previous.version
                    if previous is not None
                    else None,
                    "previous_chapter_prose": chapter_no - 1
                    if scene_no == 1 and previous_prose
                    else None,
                    "original_scene_version": original.version
                    if original is not None
                    else None,
                    "next_scene_version": following.version
                    if following is not None and next_head
                    else None,
                },
            },
        ) as trace:
            response = trace.complete(
                self._llm,
                system,
                user,
                temperature=0.8 if original is not None else 0.85,
                stage=stage,
            )
            if not response.text.strip():
                trace.record_gate(
                    stage, {"status": "rejected", "reason": "empty_prose"}
                )
                raise ValueError(f"第 {scene_no} 场返回空白正文。")
            baseline = original or _current_draft(stored, scene_no)
            before = baseline.prose if baseline is not None else ""
            for neighbor in (previous, following):
                if neighbor is None or neighbor.stale:
                    continue
                candidate = (
                    response.text
                    if neighbor is following
                    else response.text[:_PATCH_NEXT_CHARS]
                )
                comparison = (
                    before if neighbor is following else before[:_PATCH_NEXT_CHARS]
                )
                overlap = _new_overlap(
                    comparison, candidate, neighbor.prose[:_PATCH_NEXT_CHARS]
                )
                if not overlap:
                    continue
                message = f"候选稿复读第 {neighbor.scene_no} 场开头，保留第 {scene_no} 场原稿。"
                _LOGGER.warning(
                    "%s/%s %s (%s characters)", book_id, chapter_no, message, overlap
                )
                trace.record_gate(
                    stage,
                    {
                        "status": "rejected",
                        "reason": "following_scene_replay"
                        if neighbor is following
                        else "preceding_scene_replay",
                        "neighbor_scene_no": neighbor.scene_no,
                        "following_scene_no": neighbor.scene_no
                        if neighbor is following
                        else None,
                        "replayed_chars": overlap,
                    },
                )
                raise SceneBoundaryReplayError(message)
            try:
                draft = self._store.save_scene_draft(
                    book_id,
                    chapter_no,
                    scene_no,
                    response.text,
                    invalidate_following=invalidate_following,
                    expected_drafts=stored,
                    expected_skeleton=skeleton,
                )
            except SceneDraftConflictError:
                trace.record_gate(
                    stage, {"status": "rejected", "reason": "draft_context_changed"}
                )
                raise
            try:
                trace.record_gate(
                    stage,
                    {
                        "status": "passed",
                        "scene_version": draft.version,
                        "output_ref": f"{output_ref}/{draft.version}",
                    },
                )
            except Exception as error:
                if invalidate_following:
                    raise
                _LOGGER.warning(
                    "Could not record gate for scene repair %s/%s/%s (%s)",
                    book_id,
                    chapter_no,
                    scene_no,
                    type(error).__name__,
                )
            return draft
