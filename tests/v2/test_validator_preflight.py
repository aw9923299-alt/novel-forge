import pytest
from pydantic import ValidationError

from novel_forge.v2.models import (
    ChapterPlan,
    CharacterState,
    SceneCard,
    StateDelta,
    StateLedger,
)
from novel_forge.v2.validator import ClicheHit, ClicheScanner, PreFlightValidator


def make_scene(number, **fields):
    return SceneCard(
        scene_no=number,
        location="渡口",
        cast_ids=["船夫"],
        goal=f"追查第 {number} 份账簿的去向",
        obstacle="验票员拒绝交出台账",
        turn="船夫拿出同一编号的两张票根",
        concrete_details=["泡皱的票根", "掉漆的木牌"],
        exit_state="验票员开了锁",
        **fields,
    )


@pytest.fixture
def plan():
    return ChapterPlan(
        chapter_no=2,
        title_candidate="重号",
        inherited_consequence="前一班船扣下账簿和两箱进城的盐货。",
        core_conflict="船夫只有封桥前这一刻钟能查账。",
        conflict_tags=["争取时间", "核对票根"],
        scenes=[make_scene(number) for number in range(1, 4)],
        planned_deltas=[
            StateDelta(
                dimension="resource",
                target_id="船夫",
                before="一张票根",
                after="两张票根",
                irreversible_reason="重号票根已交给验票员。",
            ),
            StateDelta(
                dimension="information_gap",
                target_id="账簿",
                before="下落不明",
                after="确认在上一班船上",
                irreversible_reason="验票员已在副本上签字。",
            ),
        ],
        ending_hook_type="两难抉择",
        ending_hook_final_beat="名单上最后一个名字是船夫自己。",
    )


@pytest.fixture
def ledger():
    return StateLedger(
        book_id="渡口",
        current_chapter=1,
        world_rules_summary="入夜后封桥。",
        volume_arc_goal="追查走失的货物。",
        characters={
            "船夫": CharacterState(
                char_id="船夫",
                name="程平",
                status="alive",
                location="渡口",
                current_goal="查账",
                last_seen_chapter=1,
            ),
            "旧账房": CharacterState(
                char_id="旧账房",
                name="徐和",
                status="dead",
                location="账房",
                current_goal="护住账簿",
                last_seen_chapter=1,
            ),
        },
        recent_conflict_tags=["守卫封路", "寻找帮手"],
    )


@pytest.mark.parametrize("scene_count", [3, 4])
def test_valid_plan_passes_all_five_rules(plan, ledger, scene_count):
    if scene_count == 4:
        plan.scenes.append(make_scene(4))
    result = PreFlightValidator.validate_plan(plan, ledger)
    assert result.passed is True
    assert result.errors == []
    assert plan.scenes[0].allow_dead_cast_ids == []
    assert plan.scenes[0].target_chars == 900


@pytest.mark.parametrize("scene_no", [0, 5])
def test_scene_card_number_range_is_validated(scene_no):
    with pytest.raises(ValidationError) as error:
        make_scene(scene_no)
    assert error.value.errors()[0]["loc"] == ("scene_no",)


@pytest.mark.parametrize("scene_numbers", [[1, 2], [1, 2, 3, 4, 4]])
def test_scene_count_rule_reports_actual_count(plan, ledger, scene_numbers):
    plan.scenes = [make_scene(number) for number in scene_numbers]
    result = PreFlightValidator.validate_plan(plan, ledger)
    assert result.passed is False
    assert any(
        error.startswith("scenes：") and f"当前有 {len(scene_numbers)} 个" in error
        for error in result.errors
    )


@pytest.mark.parametrize("scene_numbers", [[1, 3, 4], [1, 1, 3], [2, 1, 3]])
def test_scene_sequence_rule_reports_incorrect_field(plan, ledger, scene_numbers):
    plan.scenes = [make_scene(number) for number in scene_numbers]
    result = PreFlightValidator.validate_plan(plan, ledger)
    assert result.passed is False
    for index, number in enumerate(scene_numbers):
        if number != index + 1:
            assert any(
                f"scenes[{index}].scene_no" in error and f"应为 {index + 1}" in error
                for error in result.errors
            )


def test_delta_count_rule_requires_two_changes(plan, ledger):
    plan.planned_deltas.pop()
    result = PreFlightValidator.validate_plan(plan, ledger)
    assert result.passed is False
    assert len(result.errors) == 1
    assert "planned_deltas" in result.errors[0]
    assert "当前有 1 条" in result.errors[0]


def test_delta_value_rule_compares_trimmed_before_and_after(plan, ledger):
    delta = plan.planned_deltas[1]
    delta.after = f"  {delta.before}\n"
    result = PreFlightValidator.validate_plan(plan, ledger)
    assert result.passed is False
    assert len(result.errors) == 1
    assert "planned_deltas[1].after" in result.errors[0]
    assert "before 和 after" in result.errors[0]
    assert "账簿" in result.errors[0]


def test_dead_cast_rule_checks_whitelist_for_the_affected_scene(plan, ledger):
    plan.scenes[0].allow_dead_cast_ids = ["旧账房"]
    plan.scenes[1].cast_ids.append("旧账房")
    result = PreFlightValidator.validate_plan(plan, ledger)
    assert result.passed is False
    assert len(result.errors) == 1
    assert "scenes[1].cast_ids[1]" in result.errors[0]
    assert "旧账房" in result.errors[0] and "已死亡" in result.errors[0]

    plan.scenes[1].allow_dead_cast_ids = ["旧账房"]
    plan.scenes[2].cast_ids.append("新乘客")
    assert PreFlightValidator.validate_plan(plan, ledger).passed


@pytest.mark.parametrize(
    ("chapter_no", "length", "passed"), [(1, 0, True), (2, 14, False), (2, 15, True)]
)
def test_consequence_rule_trims_whitespace_and_exempts_first_chapter(
    plan, ledger, chapter_no, length, passed
):
    plan.chapter_no = chapter_no
    plan.inherited_consequence = f"  {'渡' * length}\n"
    result = PreFlightValidator.validate_plan(plan, ledger)
    assert result.passed is passed
    if not passed:
        assert len(result.errors) == 1
        assert "inherited_consequence" in result.errors[0]
        assert f"当前为 {length} 字" in result.errors[0]


@pytest.mark.parametrize(
    ("shared_count", "passed"), [(6, True), (7, False), (10, False)]
)
def test_conflict_rule_blocks_at_jaccard_boundary(plan, ledger, shared_count, passed):
    ledger.recent_conflict_tags = [f"冲突 {number}" for number in range(10)]
    plan.conflict_tags = ledger.recent_conflict_tags[:shared_count] + ["冲突 0"]
    result = PreFlightValidator.validate_plan(plan, ledger)
    assert result.passed is passed
    if not passed:
        assert len(result.errors) == 1
        assert "conflict_tags" in result.errors[0]
        assert f"{shared_count / 10:.2f}" in result.errors[0]
        assert "上一章" in result.errors[0]


def test_conflict_rule_allows_empty_group_and_uses_union_of_both_groups(plan, ledger):
    plan.conflict_tags = ledger.recent_conflict_tags = []
    assert PreFlightValidator.validate_plan(plan, ledger).passed

    ledger.recent_conflict_tags = ["封桥", "扣货", "换班"]
    plan.conflict_tags = ["封桥", "扣货", "换班", "抢票", "交割"]
    assert PreFlightValidator.validate_plan(plan, ledger).passed


def test_preflight_returns_all_rule_failures_for_one_retry(plan, ledger):
    plan.scenes.pop()
    plan.scenes[0].cast_ids.append("旧账房")
    plan.planned_deltas.clear()
    plan.inherited_consequence = ""
    plan.conflict_tags = ledger.recent_conflict_tags
    result = PreFlightValidator.validate_plan(plan, ledger)
    assert result.passed is False
    assert {error.split("：", 1)[0] for error in result.errors} == {
        "scenes",
        "scenes[0].cast_ids[1]",
        "planned_deltas",
        "inherited_consequence",
        "conflict_tags",
    }


@pytest.mark.parametrize(
    ("name", "sentence"),
    [
        ("这一刻明白", "这一刻他终于明白了。"),
        ("命运的齿轮", "命运的齿轮开始转动。"),
        ("眼中闪过一丝", "她眼中闪过一丝犹疑。"),
        ("深吸一口气", "船夫深吸了一口气。"),
        ("空气仿佛凝固", "空气仿佛凝固了。"),
        ("总而言之", "总而言之，渡船开不了。"),
        ("这仅仅是个开始", "这仅仅是一个开始！"),
        ("不由自主地", "他不由自主地后退。"),
        ("嘴角勾起一抹", "嘴角微微勾起一抹笑。"),
        ("心头一震", "她心头猛地一震。"),
        ("时间仿佛静止", "时间仿佛静止了。"),
        ("倒吸一口凉气", "守卫倒吸了一口凉气。"),
        ("说时迟那时快", "说时迟，那时快，船离岸了。"),
        ("仿佛过了一个世纪", "船夫等得仿佛过了一个世纪。"),
    ],
)
def test_scanner_recognizes_each_cliche_category(name, sentence):
    assert ClicheScanner.scan(f"雨滴砸在船板上。\n{sentence}") == [
        ClicheHit(2, name, sentence)
    ]


def test_scanner_preserves_exact_line_and_sentence_across_mixed_line_endings():
    prose = (
        "雨滴砸在船板上。\r\n"
        "\r\n"
        "  他把票根推过去。空气仿佛凝固了！船夫转身。\n"
        "他深吸一口气，眼中闪过一丝光。\n"
        "这一刻他开了门。明白了又能怎样？\n"
        "他吸了一口热汤，齿轮停了。"
    )
    assert ClicheScanner.scan(prose) == [
        ClicheHit(3, "空气仿佛凝固", "空气仿佛凝固了！"),
        ClicheHit(4, "深吸一口气", "他深吸一口气，眼中闪过一丝光。"),
        ClicheHit(4, "眼中闪过一丝", "他深吸一口气，眼中闪过一丝光。"),
    ]
    assert ClicheScanner.scan("") == []
