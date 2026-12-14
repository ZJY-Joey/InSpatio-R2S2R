"""Static zero-privilege audit of code-policy source files."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_PRIVILEGED_ATTRS = frozenset(
    {
        "qpos_gt",
        "gt_poses",
        "privileged_state",
        "hidden_judge",
        "scene_mjdata",
    }
)


def audit_policy_source(policy_file: Path) -> list[str]:
    """Scan a policy file's AST for obvious privileged-state leakage.

    Returns one warning per finding: a direct import of a backend module, or access to an
    attribute that only the simulator's hidden judge may read.
    """
    warnings: list[str] = []
    if not policy_file.is_file():
        return warnings
    tree = ast.parse(policy_file.read_text(encoding="utf-8"), filename=str(policy_file))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "backend" in node.module.split("."):
            warnings.append(
                f"Line {node.lineno}: policy imports backend module '{node.module}' directly"
            )
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_PRIVILEGED_ATTRS:
            warnings.append(
                f"Line {node.lineno}: suspicious privileged attribute access '.{node.attr}'"
            )
    return warnings
