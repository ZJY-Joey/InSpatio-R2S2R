"""Mesh payloads cached by a browser from another console build are never reused."""

from __future__ import annotations

import re
from pathlib import Path

from r2s2r.deploy.robots.models import utils as robot_utils

SCENE_JS = Path(__file__).resolve().parents[5] / "src/r2s2r/deploy/ui/console/static/js/scene.js"


def test_mesh_urls_carry_the_payload_format() -> None:
    script = SCENE_JS.read_text(encoding="utf-8")
    marker = re.search(r'const MESH_FORMAT = "(\w{8})";', script)
    assert marker is not None
    # The page accepts exactly the marker the server writes.
    assert marker.group(1).encode() == robot_utils._MESH_MAGIC
    # Every mesh request goes through the URL helper, which adds the marker as a query.
    assert '"?format=" + MESH_FORMAT' in script
    assert script.count("fetch(meshUrl(file))") == 2
    assert 'fetch("/meshes/"' not in script
