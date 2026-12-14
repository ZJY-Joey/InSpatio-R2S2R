"""Failure category of an episode, from the failure record the collector wrote for it.

This lives apart from metrics.py and imports only the standard library: metrics.py reads the scene
assets when it is imported, and the categories must be testable without them.

The categories were defined on the Chinese messages the experts raised at first. The experts in
`r2s2r.collect.experts` and `r2s2r.tasks` now raise English messages. An English message gets the
category its Chinese wording had, so that results stay comparable with earlier runs, and logs with
the Chinese wording keep the category they always had.
tests/unit/collect/test_failure_category.py lists every message in both wordings.
"""

from __future__ import annotations

import re

# The original classifier, unchanged: the first category with a fragment in the reason wins. All
# fragments are Chinese except "IK", which both wordings write the same.
_ORIGINAL_FRAGMENTS = (
    ("IK_OR_PLAN_FAIL", ("IK", "抓放方案", "可行", "无解", "碰撞")),
    ("GRASP_MISS", ("没夹到", "双指接触", "合爪")),
    ("LIFT_OR_SLIP", ("抬升", "滑", "掉", "跟上")),
    ("PLACE_REPLAN_FAIL", ("放置",)),
)

# The English wording of those fragments, in the same order, matched in the lower-cased reason.
# A pattern is no wider than the messages need: a straight-path failure names its phase, as in
# "(lift)", and "backdrop" is a wall of the scene, so neither "lift" nor "drop" may match alone.
_ENGLISH_PATTERNS = (
    ("IK_OR_PLAN_FAIL", re.compile(r"grasp-and-place plan|feasible|collision|collides")),
    ("GRASP_MISS", re.compile(r"two-finger contact|after closing")),
    ("LIFT_OR_SLIP", re.compile(r"\b(?:on|after) lift\b|slip|\bdrop|lagged")),
    ("PLACE_REPLAN_FAIL", re.compile(r"\bplacement\b")),
)


def failure_category(kind: str, reason: str) -> str:
    """The category of a failure record `{"kind": kind, "reason": reason}`.

    `kind` is what r2s2r.collect.pipeline.physics wrote: "expert_error" (the expert code itself
    failed) and "timeout" are categories of their own; for "expert_failure" and "layout_infeasible"
    the reason, the text of the expert's exception, decides.
    """
    if kind == "expert_error":
        return "EXPERT_ERROR"
    if kind == "timeout":
        return "TIMEOUT"
    for category, fragments in _ORIGINAL_FRAGMENTS:
        if any(fragment in reason for fragment in fragments):
            return category
    text = reason.lower()
    for category, pattern in _ENGLISH_PATTERNS:
        if pattern.search(text):
            return category
    return "EXPERT_FAILURE_OTHER"
