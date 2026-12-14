"""Failure categories of the expert evaluation: every message of the experts, in both wordings.

The experts raised Chinese messages at first and raise English ones now. A message keeps the
category the original classifier gave its Chinese wording; `CASES` holds each message with an
example of both wordings as the collector logs them. The original classifier tested its fragments
in a fixed order, so two messages sit in an earlier category than their text suggests; they are
marked below and stay there until the categories are changed on purpose.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from tools.collect.expert_eval.failure_category import failure_category

pytestmark = pytest.mark.fast

ROOT = Path(__file__).resolve().parents[3]
# Where the messages are raised; every raise of these exceptions there must be listed in RAISED.
EXPERT_SOURCES = (ROOT / "src/r2s2r/collect/experts", ROOT / "src/r2s2r/tasks")
PHASES = (
    "pregrasp",
    "approach",
    "close",
    "lift",
    "lift_hold",
    "transfer",
    "lower",
    "release",
    "retreat",
    "home",
)

IK = "IK_OR_PLAN_FAIL"
GRASP = "GRASP_MISS"
LIFT = "LIFT_OR_SLIP"
OTHER = "EXPERT_FAILURE_OTHER"

# The messages as written in the source, each computed part as {} (see _template).
RAISED = {
    "IKError": {
        "IK out of the wrist reach (wrist distance {} m > {} m)",
        "IK out of the wrist reach (wrist distance {} m)",
        "no IK solution: TCP target position {}",
    },
    "ExpertFailure": {
        # r2s2r.collect.experts.skills and .planning.trajectory
        "{} arm: {}",
        "{} arm straight path ({}): {}",
        "{} arm straight path ({}) crossed a joint configuration branch",
        "straight path: {}",
        "straight path crossed a joint configuration branch",
        # r2s2r.tasks.pick_place_basket.expert
        "All horizontal axis widths exceed the max effective gripper opening",
        "No collision-free grasp-and-place plan: {}",
        "Basket pushed beyond limit (shift {} mm, tilt {}°)",
        "No stable two-finger contact after closing; aborting early",
        "Object slipped or lagged on lift (rose {} cm, expected {} cm)",
        "Two-finger contact lost after lift; object may have slipped",
        "Basket shift over limit after lift ({} mm)",
        "No collision-free placement for the measured in-hand pose",
        "Object slipped in transfer (in-hand drift {} mm)",
        "Basket pushed in transfer (shift {} mm, tilt {}°)",
    },
    # The plan errors of both arms joined, or the fixed text when there are none.
    "LayoutInfeasible": {"{} | No feasible grasp-and-place plan"},
}

# (Chinese, English) of what kinematics raises as IKError; the experts pass the text on.
IK_ERRORS = (
    (
        "IK 超出球腕臂展（腕距 0.712 m > 0.655 m）",
        "IK out of the wrist reach (wrist distance 0.712 m > 0.655 m)",
    ),
    ("IK 超出球腕臂展（腕距 0.712 m）", "IK out of the wrist reach (wrist distance 0.712 m)"),
    (
        "IK 无解：TCP 目标位置 [0.31, -0.12, 0.05]",
        "no IK solution: TCP target position [0.31, -0.12, 0.05]",
    ),
)

# (Chinese, English) of the reasons the planner collects; the last four end its message.
PLAN_REASONS = (
    ("top 0°：指尖离桌净空不足", "top 0°: fingertip too close to table"),
    ("top 0°：掌心/相机与物体顶面干涉", "top 0°: palm/cam hits object top"),
    ("top 15°：超出球腕臂展", "top 15°: beyond wrist-sphere reach"),
    ("top 15° 翻转+180：ee_hits_basket", "top 15° flip +180: ee_hits_basket"),
    ("side_x 0°：预抓碰撞或接近碰物体", "side_x 0°: pre-grasp collision or approach hits object"),
    (
        "side_x 0° 翻转+0：抓取或预抓无 IK 解",
        "side_x 0° flip +0: no IK solution for grasp or pre-grasp",
    ),
    (
        "side_x 30° 抓取全臂碰撞(elbow_hits_basket)",
        "side_x 30° grasp: full-arm collision (elbow_hits_basket)",
    ),
    (
        "side_x 30° 预抓全臂碰撞(inter_arm_collision)",
        "side_x 30° pre-grasp: full-arm collision (inter_arm_collision)",
    ),
    (
        "side_y 0° 接近中途全臂碰撞(hits_backdrop)",
        "side_y 0° mid-approach: full-arm collision (hits_backdrop)",
    ),
    ("side_y 0°：抬升无解或碰撞", "side_y 0°: lift infeasible or collides"),
    (
        "side_y 30° 翻转+180：无可行无碰撞放置方案",
        "side_y 30° flip +180: no feasible collision-free placement",
    ),
)

TOO_WIDE = (
    "物体所有水平轴宽均超出夹爪最大有效开口",
    "All horizontal axis widths exceed the max effective gripper opening",
)


def _no_plan(reasons: tuple[tuple[str, str], ...]) -> tuple[str, str]:
    """The planner's message with these reasons, in both wordings."""
    return (
        "没有可行的无碰撞抓放方案：" + "；".join(chinese for chinese, _ in reasons),
        "No collision-free grasp-and-place plan: " + "; ".join(english for _, english in reasons),
    )


def _cases() -> list[tuple[str, str, str, str]]:
    """(name, category, Chinese reason, English reason) for every message the experts raise."""
    cases = [
        # --- r2s2r.tasks.pick_place_basket.expert, in the order of the episode
        ("object_too_wide", OTHER, *TOO_WIDE),
        (
            "no_plan_for_either_arm_object_too_wide",
            OTHER,
            f"left: {TOO_WIDE[0]}；right: {TOO_WIDE[0]}",
            f"left: {TOO_WIDE[1]}; right: {TOO_WIDE[1]}",
        ),
        ("no_plan_fixed_text", IK, "无可行抓放方案", "No feasible grasp-and-place plan"),
        (
            "basket_pushed_on_the_way_in",
            OTHER,
            "动态筐被碰动超限（位移 31.2 mm，倾角 4.5°）",
            "Basket pushed beyond limit (shift 31.2 mm, tilt 4.5°)",
        ),
        (
            "no_contact_after_closing",
            GRASP,
            "合爪未检测到双指稳定接触，提前放弃",
            "No stable two-finger contact after closing; aborting early",
        ),
        (
            "object_did_not_rise",
            LIFT,
            "抬升时物体滑落或未跟上（升了 1.2 cm，应升 8.0 cm）",
            "Object slipped or lagged on lift (rose 1.2 cm, expected 8.0 cm)",
        ),
        # As in the original: the wording names the two-finger contact, which the grasp category
        # tests before the lift category.
        (
            "contact_lost_after_lift",
            GRASP,
            "抬升后双指接触力丢失，物体可能滑落",
            "Two-finger contact lost after lift; object may have slipped",
        ),
        (
            "basket_shifted_after_lift",
            LIFT,
            "抬升后动态筐位移超限（31.2 mm）",
            "Basket shift over limit after lift (31.2 mm)",
        ),
        # As in the original: the wording names a collision, which the planning category tests
        # before the placement category. No message of the experts reaches PLACE_REPLAN_FAIL.
        (
            "no_placement_for_the_measured_pose",
            IK,
            "按实测手内位姿找不到无碰撞放置方案",
            "No collision-free placement for the measured in-hand pose",
        ),
        (
            "object_slipped_in_transfer",
            LIFT,
            "搬运途中物体滑落（手内偏移 26.0 mm）",
            "Object slipped in transfer (in-hand drift 26.0 mm)",
        ),
        (
            "basket_pushed_in_transfer",
            OTHER,
            "搬运中碰动收纳筐（位移 31.2 mm，倾角 4.5°）",
            "Basket pushed in transfer (shift 31.2 mm, tilt 4.5°)",
        ),
        # --- r2s2r.collect.experts: a straight path that jumps to another joint configuration
        (
            "path_crossed_a_branch",
            OTHER,
            "直线路径中途跨了关节构型分支",
            "straight path crossed a joint configuration branch",
        ),
    ]
    # The planner keeps its last four reasons; every reason appears in one of these messages.
    for start in range(0, len(PLAN_REASONS), 4):
        chinese, english = _no_plan(PLAN_REASONS[start : start + 4])
        cases.append((f"no_plan_reasons_{start}", IK, chinese, english))
        cases.append(
            (f"no_plan_for_one_arm_reasons_{start}", IK, f"right: {chinese}", f"right: {english}")
        )
    chinese, english = _no_plan(PLAN_REASONS[-4:])
    cases.append(
        (
            "no_plan_for_either_arm_mixed",
            IK,
            f"left: {TOO_WIDE[0]}；right: {chinese}",
            f"left: {TOO_WIDE[1]}; right: {english}",
        )
    )
    # The phase a straight path belongs to is part of its message and is not what failed.
    for phase in PHASES:
        cases.append(
            (
                f"arm_path_crossed_a_branch_{phase}",
                OTHER,
                f"left 臂直线路径（{phase}）中途跨了关节构型分支",
                f"left arm straight path ({phase}) crossed a joint configuration branch",
            )
        )
    for index, (chinese, english) in enumerate(IK_ERRORS):
        cases += [
            (f"arm_ik_{index}", IK, f"left 臂 {chinese}", f"left arm: {english}"),
            (f"path_ik_{index}", IK, f"直线路径中途 {chinese}", f"straight path: {english}"),
            (
                f"arm_path_ik_{index}",
                IK,
                f"right 臂直线路径（lift）中途 {chinese}",
                f"right arm straight path (lift): {english}",
            ),
        ]
    return cases


CASES = _cases()

# What GripperGeometry.collision returns for an expert to raise. The original classifier had no
# fragment for these, in either wording.
COLLISION_TEXTS = (
    ("第 3 个位姿 finger_neg 碰到桌面（低 +2 mm）", "pose 3 finger_neg hits the table (+2 mm low)"),
    ("第 3 个位姿 palm 碰到backdrop", "pose 3 palm hits the backdrop"),
    ("第 0 个位姿 camera 碰到object", "pose 0 camera hits the object"),
    ("第 5 个位姿 object伸进 palm", "pose 5 object reaches into palm"),
)


@pytest.mark.parametrize(
    ("category", "chinese", "english"),
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_message_keeps_the_category_of_its_original_wording(category, chinese, english):
    for kind in ("expert_failure", "layout_infeasible"):
        assert failure_category(kind, english) == category
        assert failure_category(kind, chinese) == category


@pytest.mark.parametrize(("chinese", "english"), COLLISION_TEXTS)
def test_gripper_collision_text_has_no_category_of_its_own(chinese, english):
    assert failure_category("expert_failure", english) == OTHER
    assert failure_category("expert_failure", chinese) == OTHER


@pytest.mark.parametrize(
    ("kind", "category"), [("expert_error", "EXPERT_ERROR"), ("timeout", "TIMEOUT")]
)
def test_expert_errors_and_timeouts_are_categories_whatever_the_reason(kind, category):
    reasons = ["", "ValueError: boom", "more than 900 steps"]
    reasons += [reason for case in CASES for reason in case[2:]]
    assert {failure_category(kind, reason) for reason in reasons} == {category}


def test_unknown_reasons_fall_into_the_other_category():
    assert failure_category("expert_failure", "") == OTHER
    assert failure_category("expert_failure", "the expert gave up") == OTHER
    assert failure_category("expert_failure", "displacement of the plane backdrop") == OTHER


def test_no_message_of_the_experts_reaches_the_placement_category():
    """True of the original classifier too; the category is there for other experts."""
    reached = {failure_category("expert_failure", case[3]) for case in CASES}
    assert reached == {IK, GRASP, LIFT, OTHER}
    assert failure_category("expert_failure", "no placement left") == "PLACE_REPLAN_FAIL"
    assert failure_category("expert_failure", "放置失败") == "PLACE_REPLAN_FAIL"


def _template(node: ast.expr) -> str:
    """The text an exception is raised with, every computed part written as {}."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            part.value if isinstance(part, ast.Constant) else "{}" for part in node.values
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _template(node.left) + _template(node.right)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        return " | ".join(_template(value) for value in node.values)
    return "{}"


def _raised_in_the_sources() -> dict[str, set[str]]:
    raised: dict[str, set[str]] = {name: set() for name in RAISED}
    for folder in EXPERT_SOURCES:
        for path in sorted(folder.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)):
                    continue
                function = node.exc.func
                name = getattr(function, "id", None) or getattr(function, "attr", None)
                if name in raised:
                    raised[name].add(_template(node.exc.args[0]) if node.exc.args else "")
    return raised


def test_every_message_the_experts_raise_is_listed():
    """A new or reworded message fails here until it is listed in RAISED and given a case."""
    assert _raised_in_the_sources() == RAISED


def test_every_listed_message_has_a_case():
    english = [case[3] for case in CASES]
    for name in ("ExpertFailure", "LayoutInfeasible"):
        for template in RAISED[name]:
            for alternative in template.split(" | "):
                fixed = [part for part in alternative.split("{}") if part.strip(" :")]
                assert any(all(part in reason for part in fixed) for reason in english), template
    for _, english_error in IK_ERRORS:
        assert any(english_error in reason for reason in english)


def test_metrics_takes_the_category_from_this_function():
    """metrics.py reads the scene assets on import, so it is checked as text."""
    source = (ROOT / "tools/collect/expert_eval/metrics.py").read_text(encoding="utf-8")
    assert "category = failure_category(" in source
    for category in (IK, GRASP, LIFT, OTHER, "PLACE_REPLAN_FAIL", "EXPERT_ERROR", "TIMEOUT"):
        assert f'"{category}"' not in source
