"""A pre-solve mesh and joint-order preflight with a small original URDF."""

import json
from pathlib import Path

import pytest

from r2s2r.real2sim.calibration.tour import Chain, sha256_file
from r2s2r.real2sim.calibration.validate import urdf_preflight

pytestmark = pytest.mark.fast


def test_vendor_digest_and_recording_order(tmp_path):
    path = Path(__file__).resolve().parents[3] / "fixtures/piper_like_d435.urdf"
    joints = list(Chain.load(path).joints)
    session = tmp_path / "session.json"
    session.write_text(json.dumps({"joints": joints}))
    report = urdf_preflight(path, {}, [tmp_path])
    assert report["sha256"] == sha256_file(path)
    assert report["joints"] == joints
    session.write_text(json.dumps({"joints": list(reversed(joints))}))
    with pytest.raises(ValueError, match="joint order"):
        urdf_preflight(path, {}, [tmp_path])
