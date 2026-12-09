import pytest

from novel_forge.v2.models import AuditIssue
from novel_forge.vnext import chapter_ir_to_v2_plan_and_skeleton
from novel_forge.vnext.rendering import _normalize_audit_severity


_EXCERPT = "杂役拨了拨秤砣，说：“周执事吩咐了，先给你一半。”"
_POV_OK = "护矿杂役转述周烈指令属可听闻的外部信息，不越界；但需确认沈砚未由此推断周烈私吞动机。建议保留原句，不加任何沈砚对周烈“黑账”“私吞”的内心判断。"


def _inputs(slice2_volume):
    ast, _ = slice2_volume(3)
    chapter = ast.chapters[2]
    template = chapter.scenes[0]
    chapter.scenes.extend(
        template.model_copy(update={"scene_no": n}) for n in range(2, 5)
    )
    plan, _ = chapter_ir_to_v2_plan_and_skeleton(chapter)
    prose = {
        1: "灰炉里没有火。",
        2: _EXCERPT,
        3: "沈砚收好账册。",
        4: "杂役站在台阶下。",
    }
    return plan, prose


def _issue(**changes):
    return AuditIssue.model_validate(
        {
            "severity": "critical_continuity",
            "category": "pov_boundary",
            "scene_no": 2,
            "excerpt": _EXCERPT,
            "suggestion": _POV_OK,
            **changes,
        }
    )


def test_only_explicitly_compliant_audit_items_are_downgraded(slice2_volume):
    plan, prose = _inputs(slice2_volume)
    pov = _issue()
    payoff = _issue(
        category="收官未兑现",
        scene_no=None,
        excerpt="planned_deltas 为空，mandatory_payoffs 为空；正文四场均已落地，无跳过项。",
        suggestion="无需修订；本章无强制兑现清单，核查通过。",
    )
    other_hard = _issue(category="提前揭密")
    warn = _issue(severity="warn", category="时序")
    reconciled = _normalize_audit_severity([pov, payoff, other_hard, warn], plan, prose)
    assert [item.severity for item in reconciled] == [
        "info",
        "info",
        "critical_continuity",
        "warn",
    ]
    assert pov.severity == payoff.severity == "critical_continuity"
    assert reconciled[0].suggestion == pov.suggestion
    plan.mandatory_payoffs = ["核对缺页"]
    assert _normalize_audit_severity([payoff], plan, prose) == [payoff]


@pytest.mark.parametrize(
    ("suggestion", "scene", "scene_no"),
    [
        (_POV_OK, _EXCERPT + "沈砚认定周烈要私吞矿石。", 2),
        (_POV_OK, _EXCERPT + "周烈心里另有打算。", 2),
        (_POV_OK + "但结尾仍写了周烈的盘算，必须删去。", _EXCERPT, 2),
        ("可能不越界，需再确认。", _EXCERPT, 2),
        (_POV_OK, "杂役没说话。", 2),
        (_POV_OK, _EXCERPT, None),
    ],
)
def test_ambiguous_or_conflicting_pov_reports_keep_critical_severity(
    slice2_volume,
    suggestion,
    scene,
    scene_no,
):
    plan, prose = _inputs(slice2_volume)
    prose[2] = scene
    issue = _issue(suggestion=suggestion, scene_no=scene_no)
    assert _normalize_audit_severity([issue], plan, prose) == [issue]


def test_no_op_wording_cannot_overrule_a_real_payoff_issue(slice2_volume):
    plan, prose = _inputs(slice2_volume)
    issue = _issue(
        category="收官未兑现",
        scene_no=None,
        excerpt="正文漏掉最终对账。",
        suggestion="无需修订；本章无强制兑现清单，核查通过。",
    )
    assert _normalize_audit_severity([issue], plan, prose) == [issue]
