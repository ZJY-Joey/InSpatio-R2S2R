"""Exercise the public CLI on a synthetic mesh and a native PhysX box collider."""

import json
import os
from pathlib import Path

import pytest

from r2s2r.cli.__main__ import main

pytestmark = pytest.mark.isaac

CUBE = """#usda 1.0
(
    defaultPrim = "Product"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Product" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])
{
    float physics:mass = 0.1
    def Cube "Collision" (prepend apiSchemas = ["PhysicsCollisionAPI"])
    {
        double size = SIZE
        uniform token purpose = "guide"
    }
    def Mesh "Appearance"
    {
        uniform token subdivisionScheme = "none"
        point3f[] points = [(-.05,-.05,-.05),(.05,-.05,-.05),(.05,.05,-.05),(-.05,.05,-.05),(-.05,-.05,.05),(.05,-.05,.05),(.05,.05,.05),(-.05,.05,.05)]
        int[] faceVertexCounts = [4,4,4,4,4,4]
        int[] faceVertexIndices = [3,2,1,0,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7]
    }
}
"""


@pytest.mark.parametrize("size,expected", [(0.1, "PASS"), (0.14, "FAIL")])
def test_native_contact_surface(tmp_path, capsys, size, expected):
    product = tmp_path / "product.usda"
    product.write_text(CUBE.replace("SIZE", str(size)), encoding="utf-8")
    out = tmp_path / "review"
    args = ["world", "asset-surface", "--usd", str(product), "--out", str(out)]
    if expected == "PASS":
        assert main([*args, "--isaac-python", os.environ["R2S2R_ISAAC_PYTHON"]]) == 0
    else:
        assert main([*args, "--prepare-only"]) == 0
        job = Path(json.loads(capsys.readouterr().out)["prepared"])
        with pytest.raises(SystemExit) as error:
            main(["world", "run", str(job), "--isaac-python", os.environ["R2S2R_ISAAC_PYTHON"]])
        assert error.value.code == 2
    result = json.loads((out / "contact_surface.result.json").read_text())
    assert result["status"] == expected and result["physx_shapes"] == 1 and result["rays"] == 69120
    assert (out / result["raw"]).is_file()
    assert result["asset_rework_required"] == (expected == "FAIL")
