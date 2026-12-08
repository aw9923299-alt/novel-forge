import json

import pytest

from novel_forge.v2 import (
    BookBlueprint,
    ChapterSkeleton,
    CharacterBlueprint,
    NarrativeArcSegment,
    SceneSkeleton,
    StoryTruth,
    ThemeContract,
    ValueConflict,
    VolumeBlueprint,
    WorldRule,
)


@pytest.fixture
def blueprint_factory():
    def make(book_id="harbor"):
        return BookBlueprint(
            book_id=book_id,
            title="回潮",
            theme=ThemeContract(
                thematic_question="当承诺威胁整座港口，该向谁负责？",
                opposing_answers=["保守承诺", "公开账目"],
                value_conflicts=[
                    ValueConflict(
                        choice="公开账目",
                        cost="失去庇护",
                        thematic_tension="忠诚与公义",
                    )
                ],
            ),
            world_rules=[
                WorldRule(
                    rule_id="gate",
                    rule="禁止逆潮开闸",
                    cost="销蚀铜闸扣",
                    exception="持红缆可越闸",
                )
            ],
            ground_truths=[
                StoryTruth(
                    truth_id="first",
                    truth="旧账缺角是刻意留下的",
                    reveal_window_start=1,
                    reveal_window_end=1,
                ),
                StoryTruth(
                    truth_id="next",
                    truth="渔票背印着另一枚港印",
                    reveal_window_start=2,
                    reveal_window_end=2,
                ),
                StoryTruth(
                    truth_id="secret",
                    truth="引潮的铜像藏在北井底",
                    reveal_window_start=4,
                    reveal_window_end=5,
                ),
            ],
            characters=[
                CharacterBlueprint(
                    char_id=char_id,
                    name=name,
                    role="港工",
                    voice_anchors=[voice],
                    desire=f"{name}要保住泊位",
                    need=f"{name}需要学会交付信任",
                    false_belief=f"{name}相信签字就意味着投降",
                    arc_direction="愿意公开作证",
                    initial_location="北码头",
                    initial_resources=["验票钳"],
                    initial_relationships={"港务处": "欠账"},
                )
                for char_id, name, voice in (
                    ("lin", "林荷", "遇事先报水位"),
                    ("pei", "裴槐", "只用短句作答"),
                    ("fang", "方沉", "用绳结打比方"),
                )
            ],
            volumes=[
                VolumeBlueprint(
                    volume_no=1,
                    title="闸",
                    chapter_start=1,
                    chapter_end=3,
                    volume_goal="追回旧账",
                    turning_points=["闸扣断开"],
                ),
                VolumeBlueprint(
                    volume_no=2,
                    title="井",
                    chapter_start=4,
                    chapter_end=6,
                    volume_goal="验明引潮装置",
                    turning_points=["井盖移位"],
                ),
            ],
            arcs=[
                NarrativeArcSegment(
                    arc_id="dock",
                    name="断闸",
                    volume_no=1,
                    chapter_start=1,
                    chapter_end=3,
                    goal="迫港工表态",
                    emotion_curve=["迟疑", "逼迫", "短暂喘息"],
                    arc_cadence="两紧一缓",
                ),
                NarrativeArcSegment(
                    arc_id="well",
                    name="井盖",
                    volume_no=2,
                    chapter_start=4,
                    chapter_end=6,
                    goal="拿到引潮物证",
                    emotion_curve=["压迫", "反扑"],
                    arc_cadence="先紧后松",
                    related_arc_ids=["dock"],
                ),
            ],
        )

    return make


@pytest.fixture
def skeleton_factory():
    def make(chapter_no=1, *, plan=None):
        scene_count = len(plan.scenes) if plan is not None else 3
        return ChapterSkeleton(
            chapter_no=chapter_no,
            scenes=[
                SceneSkeleton(
                    scene_no=number,
                    location=plan.scenes[number - 1].location
                    if plan is not None
                    else "码头",
                    cast_ids=plan.scenes[number - 1].cast_ids
                    if plan is not None
                    else ["lin"],
                    entry_physical_state=f"铜扣停在第 {number - 1} 处木桩",
                    physical_blocking=f"独有动作【{number}】林荷移动铜扣。裴槐接住绳环。第三句细节不进入边界摘要。",
                    key_dialogue_beats=["把绳给我。", "水还没退。"],
                    exit_physical_state=f"铜扣停在第 {number} 处木桩",
                )
                for number in range(1, scene_count + 1)
            ],
        )

    return make


@pytest.fixture
def plan_replay_report():
    def render(*replays, opening_goal=None):
        if opening_goal is None:
            opening_goal = {
                "previous_status": "not_found",
                "planned_use": "new_action",
                "previous_excerpt": "",
                "planned_excerpt": "",
            }
        return json.dumps(
            {"opening_goal": opening_goal, "replays": replays}, ensure_ascii=False
        )

    return render


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "postgres: requires a disposable PostgreSQL database"
    )
