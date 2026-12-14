"""Cross-check dependency registrations and attribution against the distributed sources."""

import hashlib
import runpy
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.fast


def test_image_role_packages_are_registered():
    registry = runpy.run_path(str(ROOT / "tools/repo_checks.py"))
    table = runpy.run_path(str(ROOT / "tools/image/roles.py"))["table"]()
    normalize = registry["normalize"]
    registered = {normalize(c["pip"]) for c in registry["load_third_party"]() if c.get("pip")}
    packages = list(table["editable_build_requires"])
    for role in table["roles"].values():
        packages.extend(role.get("packages", []))
    assert {normalize(Requirement(spec).name) for spec in packages} <= registered


def test_duplicate_pip_aliases_are_reported(monkeypatch):
    tool = runpy.run_path(str(ROOT / "tools/repo_checks.py"))
    check = tool["check_third_party"]
    component = dict(tool["load_third_party"]()[0], pip="one-package")
    monkeypatch.setitem(
        check.__globals__,
        "load_third_party",
        lambda: [component, dict(component, pip="One_Package")],
    )
    monkeypatch.setitem(check.__globals__, "declared_requirements", set)
    findings = check().items
    assert len(findings) == 1
    assert "duplicate pip registration for one-package" in findings[0][2]


def test_starvla_patch_context_keeps_the_pinned_license():
    import yaml

    registry = runpy.run_path(str(ROOT / "tools/repo_checks.py"))["load_third_party"]()
    starvla = next(item for item in registry if item["name"] == "StarVLA")
    upstreams = yaml.safe_load((ROOT / "requirements/upstreams.yaml").read_text())["upstreams"]
    pin = next(item["commit"] for item in upstreams if item["name"] == "starvla")
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert pin in starvla["version"] and pin in notice
    # Compare the embedded text with LICENSE at the pin, including its attribution paragraph.
    # Review both the notice and this digest when changing upstream revisions.
    start = notice.index("    MIT License\n\n    Copyright (c) StarVLA Team.")
    end = notice.index("\n    SOFTWARE\n", start) + len("\n    SOFTWARE\n")
    assert hashlib.sha256(notice[start:end].encode()).hexdigest() == (
        "6ca01970c4e66d2d5bebd0a00b55de5b4081017e0f0c97ddb415cda28e3e8ffa"
    )
