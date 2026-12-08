import re
from graphlib import CycleError, TopologicalSorter
from typing import NamedTuple

from pydantic import BaseModel

from .models import (
    CLOSURE_HOOKS,
    CLOSURE_MODES,
    BookBlueprint,
    ChapterMode,
    ChapterPlan,
    NarrativeArcSegment,
    StateLedger,
    VolumeBlueprint,
)
from .pacing import tactic_key


class ValidationResult(BaseModel):
    passed: bool
    errors: list[str]


def arcs_cover_volume(arcs: list[NarrativeArcSegment], volume: VolumeBlueprint) -> bool:
    cursor = volume.chapter_start
    for arc in sorted(arcs, key=lambda arc: arc.chapter_start):
        if arc.volume_no != volume.volume_no:
            continue
        if arc.chapter_start > cursor:
            return False
        cursor = max(cursor, arc.chapter_end + 1)
    return cursor > volume.chapter_end


class BlueprintValidator:
    @staticmethod
    def validate(
        blueprint: BookBlueprint,
        *,
        check_truth_bounds: bool = True,
        require_earlier_arcs: bool = False,
        require_first_volume_coverage: bool = True,
    ) -> ValidationResult:
        errors: list[str] = []
        theme = blueprint.theme
        if (
            len({answer.strip() for answer in theme.opposing_answers if answer.strip()})
            < 2
        ):
            errors.append("theme.opposing_answers：至少需要两个不同的非空答案。")
        if not theme.value_conflicts:
            errors.append("theme.value_conflicts：至少需要一项价值冲突。")

        if not blueprint.world_rules:
            errors.append("world_rules：至少需要一条世界规则。")
        for index, rule in enumerate(blueprint.world_rules):
            for field in ("rule", "cost"):
                if not getattr(rule, field).strip():
                    errors.append(f"world_rules[{index}].{field}：不可为空。")

        if not blueprint.volumes:
            errors.append("volumes：至少需要第 1 卷。")
        volumes = sorted(
            enumerate(blueprint.volumes), key=lambda item: item[1].volume_no
        )
        chapter_ranges: list[tuple[int, int]] = []
        for number, (index, volume) in enumerate(volumes, 1):
            field = f"volumes[{index}]"
            start, end = volume.chapter_start, volume.chapter_end
            if volume.volume_no != number:
                errors.append(f"{field}.volume_no：卷号须从 1 连续编号。")
            if not 1 <= start <= end:
                errors.append(f"{field}.chapter_start：卷章域须为正数且起止有序。")
                continue
            if chapter_ranges and start <= chapter_ranges[-1][1] + 1:
                prior_start, prior_end = chapter_ranges[-1]
                if start <= prior_end:
                    errors.append(f"{field}.chapter_start：卷章域重叠或次序倒置。")
                chapter_ranges[-1] = (min(start, prior_start), max(end, prior_end))
            else:
                chapter_ranges.append((start, end))

        for index, truth in enumerate(blueprint.ground_truths):
            start, end = truth.reveal_window_start, truth.reveal_window_end
            if not 1 <= start <= end or (
                check_truth_bounds
                and not any(
                    first <= start <= end <= last for first, last in chapter_ranges
                )
            ):
                errors.append(
                    f"ground_truths[{index}].reveal_window_start/reveal_window_end："
                    "披露窗须起止有序且完整落在全书有效章域内。"
                )

        for index, character in enumerate(blueprint.characters):
            for field in ("desire", "need", "false_belief"):
                if not getattr(character, field).strip():
                    errors.append(f"characters[{index}].{field}：不可为空。")
            if not any(anchor.strip() for anchor in character.voice_anchors):
                errors.append(
                    f"characters[{index}].voice_anchors：至少需要一条非空锚点。"
                )

        for collection, identity in (
            ("world_rules", "rule_id"),
            ("ground_truths", "truth_id"),
            ("characters", "char_id"),
            ("arcs", "arc_id"),
            ("key_props", "prop_id"),
        ):
            seen: set[str] = set()
            for index, item in enumerate(getattr(blueprint, collection)):
                value = getattr(item, identity)
                if not value.strip() or value in seen:
                    errors.append(
                        f"{collection}[{index}].{identity}：标识须非空且唯一。"
                    )
                seen.add(value)

        first_volume = next(
            (volume for volume in blueprint.volumes if volume.volume_no == 1), None
        )
        if (
            require_first_volume_coverage
            and first_volume is not None
            and not arcs_cover_volume(blueprint.arcs, first_volume)
        ):
            errors.append("arcs：叙事弧须至少覆盖第 1 卷的完整章域。")
        cast_ids = {character.char_id for character in blueprint.characters}
        for index, prop in enumerate(blueprint.key_props):
            if prop.holder_id and prop.holder_id not in cast_ids:
                errors.append(f"key_props[{index}].holder_id：须引用已有角色。")

        arc_order = {
            arc.arc_id: (arc.chapter_start, index)
            for index, arc in enumerate(blueprint.arcs)
        }
        by_volume = {volume.volume_no: volume for volume in blueprint.volumes}
        graph: TopologicalSorter[str] = TopologicalSorter()
        for index, arc in enumerate(blueprint.arcs):
            field = f"arcs[{index}]"
            volume = by_volume.get(arc.volume_no)
            if volume is None or not (
                volume.chapter_start
                <= arc.chapter_start
                <= arc.chapter_end
                <= volume.chapter_end
            ):
                errors.append(
                    f"{field}.chapter_start/chapter_end：弧章域须落在所属卷内。"
                )
            for related in arc.related_arc_ids:
                if related == arc.arc_id:
                    errors.append(
                        f"{field}.related_arc_ids：弧 {arc.arc_id!r} 不可引用自身。"
                    )
                elif related not in arc_order:
                    errors.append(f"{field}.related_arc_ids：弧 {related!r} 不存在。")
                else:
                    graph.add(arc.arc_id, related)
                    if require_earlier_arcs and arc_order[related] >= (
                        arc.chapter_start,
                        index,
                    ):
                        errors.append(
                            f"{field}.related_arc_ids：{related!r} 必须早于 {arc.arc_id!r}。"
                        )
        try:
            graph.prepare()
        except CycleError as error:
            cycle = " → ".join(error.args[1])
            errors.append(f"arcs.related_arc_ids：存在循环依赖 {cycle}。")
        return ValidationResult(passed=not errors, errors=errors)


class PreFlightValidator:
    @staticmethod
    def validate_plan(
        plan: ChapterPlan,
        ledger: StateLedger,
        expected_mode: ChapterMode | None = None,
        *,
        expected_payoffs: tuple[str, ...] | None = None,
        enforce_scene_coverage: bool = True,
    ) -> ValidationResult:
        errors: list[str] = []
        if expected_mode is not None and plan.chapter_mode != expected_mode:
            errors.append(f"chapter_mode：必须采用本章的 {expected_mode} 模式。")
        mode = expected_mode or plan.chapter_mode
        if mode in CLOSURE_MODES:
            payoffs = {
                payoff.strip() for payoff in plan.mandatory_payoffs if payoff.strip()
            }
            if expected_payoffs is None and len(payoffs) < 2:
                errors.append("mandatory_payoffs：收官章节至少需要两项不同的清算事项。")
            missing = [
                payoff for payoff in expected_payoffs or () if payoff not in payoffs
            ]
            if missing:
                errors.append(f"mandatory_payoffs：漏列冻结蓝图的收官事项 {missing}。")
            if mode == "finale" and plan.ending_hook_type != "series_finale":
                errors.append("ending_hook_type：全书终章必须使用 series_finale。")
            elif mode == "volume_climax" and plan.ending_hook_type not in CLOSURE_HOOKS:
                errors.append(
                    "ending_hook_type：收官须使用 volume_closure 或 series_finale。"
                )

        current_tactics = {tactic_key(tag) for tag in plan.tactics_used} - {""}
        last_tactics = (
            ledger.tactics_history.get(ledger.current_chapter, [])
            if (ledger.tactics_history)
            else ledger.recent_tactics
        )
        previous_tactics = {tactic_key(tag) for tag in last_tactics} - {""}
        shared = current_tactics & previous_tactics
        union = current_tactics | previous_tactics
        if union and (similarity := len(shared) / len(union)) >= 0.7:
            errors.append(
                f"tactics_used：与上一章手法的 Jaccard 相似度为 {similarity:.2f}，"
                f"达到 0.70 上限。请更换 {sorted(shared)}。"
            )
        scene_count = len(plan.scenes)
        if not 3 <= scene_count <= 4:
            errors.append(f"scenes：需要 3 到 4 个场景，当前有 {scene_count} 个。")
        goals: dict[str, int] = {}
        chapter_cast: set[str] = set()
        for index, scene in enumerate(plan.scenes):
            field = f"scenes[{index}]"
            expected_no = index + 1
            if scene.scene_no != expected_no:
                errors.append(
                    f"{field}.scene_no：场次必须从 1 连续编号，此处应为 {expected_no}，"
                    f"当前为 {scene.scene_no}。"
                )
            goal = scene.goal.strip()
            if enforce_scene_coverage and goal in goals:
                errors.append(f"{field}.goal：与 scenes[{goals[goal]}].goal 重复。")
            else:
                goals[goal] = index
            chapter_cast.update(scene.cast_ids)
            if scene.pov_char_id is not None:
                pov = ledger.characters.get(scene.pov_char_id)
                if (
                    pov is None
                    or pov.status == "dead"
                    or scene.pov_char_id not in scene.cast_ids
                ):
                    errors.append(
                        f"{field}.pov_char_id：须指向账本中仍在世且属于本场 cast_ids 的角色。"
                    )
            allowed = set(scene.allow_dead_cast_ids)
            for cast_index, char_id in enumerate(scene.cast_ids):
                character = ledger.characters.get(char_id)
                if character and character.status == "dead" and char_id not in allowed:
                    errors.append(
                        f"{field}.cast_ids[{cast_index}]：角色 {char_id!r} 已死亡。"
                        f"请移除该角色，或在回忆、验尸等场景中将其加入 {field}.allow_dead_cast_ids。"
                    )

        delta_count = len(plan.planned_deltas)
        if delta_count < 2:
            errors.append(
                f"planned_deltas：至少需要 2 条实质状态变化，当前有 {delta_count} 条。"
            )
        for index, delta in enumerate(plan.planned_deltas):
            if (
                enforce_scene_coverage
                and delta.target_id in ledger.characters
                and delta.target_id not in chapter_cast
            ):
                errors.append(
                    f"planned_deltas[{index}].target_id：角色 {delta.target_id!r} 未在本章出场。"
                )
            if delta.before.strip() == delta.after.strip():
                errors.append(
                    f"planned_deltas[{index}].after：目标 {delta.target_id!r} 的 before 和 after"
                    " 去除首尾空白后相同，请给出变化后的状态。"
                )

        consequence_length = len(plan.inherited_consequence.strip())
        if plan.chapter_no > 1 and consequence_length < 15:
            errors.append(
                "inherited_consequence：第 2 章起需写明上一章留下的具体后果，"
                f"去除首尾空白后至少 15 字，当前为 {consequence_length} 字。"
            )

        current = set(plan.conflict_tags)
        previous = set(ledger.recent_conflict_tags)
        union = current | previous
        if union:
            shared = current & previous
            similarity = len(shared) / len(union)
            if similarity >= 0.7:
                errors.append(
                    f"conflict_tags：与上一章标签的 Jaccard 相似度为 {similarity:.2f}，"
                    f"达到 0.70 上限。重复标签为 {sorted(shared)}，请调整本章冲突结构。"
                )

        return ValidationResult(passed=not errors, errors=errors)


class ClicheHit(NamedTuple):
    line_no: int
    pattern_name: str
    matched_sentence: str


class ClicheScanner:
    patterns = {
        "这一刻明白": re.compile(r"这一刻.{0,8}明白"),
        "命运的齿轮": re.compile(r"命运的齿轮"),
        "眼中闪过一丝": re.compile(r"眼(?:中|底)闪过一丝"),
        "深吸一口气": re.compile(r"深吸(?:了)?一口气"),
        "空气仿佛凝固": re.compile(r"空气(?:仿佛|像是)凝固"),
        "总而言之": re.compile(r"总而言之"),
        "这仅仅是个开始": re.compile(r"这(?:仅仅|只)是一?个开始"),
        "不由自主地": re.compile(r"不由自主地"),
        "嘴角勾起一抹": re.compile(r"嘴角(?:微微)?勾起一抹"),
        "心头一震": re.compile(r"心头(?:猛地)?一震"),
        "时间仿佛静止": re.compile(r"时间(?:仿佛|像是)静止"),
        "倒吸一口凉气": re.compile(r"倒吸(?:了)?一口凉气"),
        "说时迟那时快": re.compile(r"说时迟[，,、\s]*那时快"),
        "仿佛过了一个世纪": re.compile(r"仿佛过了一个世纪"),
    }
    _sentence = re.compile(r"[^。！？!?；;…]+[。！？!?；;…]*")

    @classmethod
    def scan(cls, prose: str) -> list[ClicheHit]:
        hits: list[ClicheHit] = []
        for line_no, line in enumerate(prose.splitlines(), start=1):
            for sentence in cls._sentence.findall(line):
                matches = []
                for name, pattern in cls.patterns.items():
                    match = pattern.search(sentence)
                    if match:
                        matches.append((match.start(), name))
                for _, name in sorted(matches):
                    hits.append(ClicheHit(line_no, name, sentence.strip()))
        return hits
