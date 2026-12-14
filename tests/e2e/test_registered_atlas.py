"""Round-trip a UV atlas and its appearance-only USD overlay through the CLI."""

import json
import os
import subprocess

import numpy as np
import pytest

from r2s2r.cli.__main__ import main

pytestmark = pytest.mark.isaac


def test_photo_atlas_reopens_with_observed_and_prior_texels(tmp_path):
    import cv2

    backend = os.environ.get("R2S2R_USD_PYTHON") or os.environ["R2S2R_ISAAC_PYTHON"]
    source = tmp_path / "item.usda"
    source.write_text(
        """#usda 1.0
(
    defaultPrim = "Product"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Product" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])
{
    float physics:mass = .19
    def Material "Old" {
        token outputs:surface.connect = </Product/Old/Surface.outputs:surface>
        def Shader "Surface" {
            uniform token info:id = "UsdPreviewSurface"
            float inputs:roughness = .27
            token outputs:surface
        }
    }
    def Mesh "Label" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        rel material:binding = </Product/Old>
        uniform token subdivisionScheme = "none"
        point3f[] points = [(-.1,-.1,0),(.1,-.1,0),(.1,.1,0),(-.1,.1,0)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0,1,2,3]
        texCoord2f[] primvars:st = [(0,0),(1,0),(1,1),(0,1)] (interpolation = "vertex")
    }
}
""",
        encoding="utf-8",
    )
    original = source.read_bytes()
    image = np.zeros((80, 80, 3), np.uint8)
    image[:, :, 2] = 204
    mask = np.zeros((80, 80), np.uint8)
    mask[15:65, 18:44] = 255
    assert cv2.imwrite(str(tmp_path / "p.jpg"), image) and cv2.imwrite(
        str(tmp_path / "m.png"), mask
    )
    spec = {
        "usd": source.name,
        "mesh": "/Product/Label",
        "prior_srgb": [4, 7, 13],
        "size_px": 64,
        "views": [
            {
                "photo": "p.jpg",
                "mask": "m.png",
                "K": [[100, 0, 40], [0, 100, 40], [0, 0, 1]],
                "T_optical_asset": [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0.5], [0, 0, 0, 1]],
            }
        ],
    }
    cfg = tmp_path / "views.json"
    cfg.write_text(json.dumps(spec))
    out = tmp_path / "out"
    assert (
        main(
            [
                "world",
                "photo-atlas",
                "--spec",
                str(cfg),
                "--out",
                str(out),
                "--isaac-python",
                backend,
            ]
        )
        == 0
    )
    atlas = out / "atlas"
    owners = cv2.imread(str(atlas / "source_view.png"), 0)
    color = cv2.imread(str(atlas / "base_color.png"))
    assert set(np.unique(owners)) == {0, 1} and (color[owners == 0] == [13, 7, 4]).all()
    assert np.mean(color[owners == 1, 2]) > 195 and source.read_bytes() == original
    subprocess.run(
        [
            backend,
            "-c",
            """
from pathlib import Path
import sys
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,UsdUtils
p=Path(sys.argv[1]);s=Usd.Stage.Open(str(p));root=s.GetDefaultPrim()
assert UsdGeom.GetStageMetersPerUnit(s)==1 and UsdGeom.GetStageUpAxis(s)=='Z'
assert abs(UsdPhysics.MassAPI(root).GetMassAttr().Get()-.19)<1e-5
mat=UsdShade.MaterialBindingAPI(s.GetPrimAtPath('/Product/Label')).ComputeBoundMaterial()[0]
shader=mat.ComputeSurfaceSource()[0];assert abs(shader.GetInput('roughness').Get()-.27)<1e-5
tex=UsdShade.Shader(shader.GetInput('diffuseColor').GetConnectedSource()[0].GetPrim())
assert Path(tex.GetInput('file').Get().resolvedPath)==p.parent/'base_color.png'
assert not UsdUtils.ComputeAllDependencies(str(p))[2]
""",
            str(atlas / "appearance.usda"),
        ],
        check=True,
    )
