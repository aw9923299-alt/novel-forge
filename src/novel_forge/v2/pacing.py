from collections import Counter

from .models import (
    TACTICS_WINDOW,
    BookBlueprint,
    ChapterPlan,
    NarrativeArcSegment,
    PacingObservation,
    StateLedger,
)


def tactic_key(label: str) -> str:
    return "".join(label.casefold().split()).strip("，。！？、；,.!?;「」")


def arcs_for_chapter(
    blueprint: BookBlueprint, chapter_no: int
) -> list[NarrativeArcSegment]:
    return [
        arc
        for arc in blueprint.arcs
        if arc.chapter_start <= chapter_no <= arc.chapter_end
    ]


def arc_emotions(blueprint: BookBlueprint, chapter_no: int) -> dict[str, str]:
    return {
        arc.arc_id: arc.emotion_curve[
            (chapter_no - arc.chapter_start)
            * (len(arc.emotion_curve) - 1)
            // max(1, arc.chapter_end - arc.chapter_start)
        ]
        for arc in arcs_for_chapter(blueprint, chapter_no)
        if arc.emotion_curve
    }


class PacingObserver:
    def __init__(self, blueprint: BookBlueprint | None = None) -> None:
        self._blueprint = blueprint

    def observe_chapter(
        self,
        chapter_no: int,
        plan: ChapterPlan,
        ledger_after: StateLedger,
        blueprint: BookBlueprint | None = None,
    ) -> PacingObservation:
        if chapter_no != plan.chapter_no or chapter_no != ledger_after.current_chapter:
            raise ValueError("节奏观测须对应刚入账的同一章。")
        cast = sorted({char_id for scene in plan.scenes for char_id in scene.cast_ids})
        history = {item.chapter_no: item for item in ledger_after.pacing_history}
        previous = history.get(chapter_no - 1)
        streak = 0
        if len(cast) == 2:
            streak = 1 + (previous.two_person_loop_streak if previous else 0)

        guidance: list[str] = []
        if streak >= 2:
            guidance.append(
                f"已连续 {streak} 章仅双人博弈，下章须引入第三角色、外部事件或新空间压力。"
            )

        recent = [
            history[number]
            for number in (chapter_no - 2, chapter_no - 1)
            if number in history
        ]
        tags = list(dict.fromkeys(plan.conflict_tags))
        counts = Counter(tags)
        for observation in recent:
            counts.update(set(observation.conflict_tags))
        repeated = sorted(tag for tag, count in counts.items() if count >= 2)
        if repeated:
            guidance.append(
                f"近 3 章重复出现冲突标签 {'、'.join(repeated)}，下章建议更换冲突来源或解决方式。"
            )

        scene_counts = [
            *(observation.scene_count for observation in recent),
            len(plan.scenes),
        ]
        if len(scene_counts) == 3 and len(set(scene_counts)) == 1:
            guidance.append(
                f"最近 3 章均为 {scene_counts[0]} 场，下章建议调整场景密度或长短比例。"
            )

        current_tactics = ledger_after.tactics_history.get(
            chapter_no, plan.tactics_used
        )
        prior_tactics = {
            tactic_key(tag)
            for number in range(max(1, chapter_no - TACTICS_WINDOW + 1), chapter_no)
            for tag in ledger_after.tactics_history.get(number, [])
        }
        if not ledger_after.tactics_history:
            prior_tactics = {tactic_key(tag) for tag in ledger_after.recent_tactics}
        repeated_tactics = list(
            dict.fromkeys(
                tag for tag in current_tactics if tactic_key(tag) in prior_tactics
            )
        )
        if repeated_tactics:
            guidance.append(
                f"近 {TACTICS_WINDOW} 章重复使用破局手法 {'、'.join(repeated_tactics)}，下章须换招。"
            )

        bank = ledger_after.genre_facets.payoff_bank
        paid = [
            debt
            for debt in (
                *bank.values(),
                *(
                    debt
                    for entry in ledger_after.archived_chronicle
                    for debt in entry.archived_payoffs.values()
                ),
            )
            if debt.status == "paid_off" and debt.paid_chapter is not None
        ]
        last_paid = max((debt.paid_chapter for debt in paid), default=0)
        drought = chapter_no - last_paid
        if drought >= 3 and any(
            debt.status in {"planted", "building"} for debt in bank.values()
        ):
            guidance.append(
                f"已连续 {drought} 章蓄力未兑现，下章建议至少兑现 1 项 micro_win 小爽点或实质收获，避免持续憋屈。"
            )
        if chapter_no >= 15 and not any(
            debt.tier in {"mid_climax", "grand_payoff"}
            and chapter_no - 15 < debt.paid_chapter <= chapter_no
            for debt in paid
        ):
            guidance.append(
                "近 15 章未兑现 mid_climax 或 grand_payoff，下章建议安排阶段高潮并落实已有铺垫。"
            )

        absent_core_chars = {}
        blueprint = blueprint if blueprint is not None else self._blueprint
        if blueprint is not None:
            for core in blueprint.characters:
                state = ledger_after.characters.get(core.char_id)
                if state is None or state.status == "dead" or core.char_id in cast:
                    continue
                absence = chapter_no - state.last_seen_chapter
                if absence >= 3:
                    absent_core_chars[core.char_id] = absence
                    guidance.append(
                        f"核心角色{core.name}（{core.char_id}）已连续缺席 {absence} 章，"
                        "下章须安排其正面出场或直接施压，禁止只靠无名跑腿传话。"
                    )
            for arc_id, emotion in arc_emotions(blueprint, chapter_no + 1).items():
                guidance.append(f"下章弧段 {arc_id} 的建议情绪位点为「{emotion}」。")
        return PacingObservation(
            chapter_no=chapter_no,
            scene_count=len(plan.scenes),
            cast_ids=cast,
            two_person_loop_streak=streak,
            conflict_tags=tags,
            pacing_guidance=guidance,
            absent_core_chars=absent_core_chars,
            repeated_tactics=repeated_tactics,
            payoff_drought_streak=drought,
        )
