"""Visual STL outward-normal auditor and MuJoCo asset loadability checker."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from r2s2r.code_policy.contract import load_contract, resolve_task_path


@dataclass
class StlAuditResult:
    name: str
    path: Path
    triangles: int
    signed_vol_cm3: float
    outward_frac: float
    top_up_frac: float
    is_hollow: bool
    passed: bool
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": str(self.path),
            "triangles": self.triangles,
            "signed_vol_cm3": round(self.signed_vol_cm3, 4),
            "outward_frac": round(self.outward_frac, 4),
            "top_up_frac": round(self.top_up_frac, 4),
            "is_hollow": self.is_hollow,
            "passed": self.passed,
            "reasons": list(self.reasons),
        }


def _parse_ascii_stl(text: str) -> np.ndarray:
    verts: list[list[float]] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) == 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(verts) < 3 or len(verts) % 3 != 0:
        raise ValueError("Invalid ASCII STL vertex count")
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)


def read_stl_triangles(path: Path) -> np.ndarray:
    """Read binary or ASCII STL into `(M, 3, 3)` float64 triangle vertex coordinates."""
    raw = path.read_bytes()
    if len(raw) >= 84:
        n_tris = struct.unpack("<I", raw[80:84])[0]
        expected = 84 + n_tris * 50
        if len(raw) == expected and n_tris > 0:
            dt = np.dtype([("n", "<3f4"), ("v", "<3f4", (3,)), ("attr", "<u2")])
            arr = np.frombuffer(raw[84:expected], dtype=dt)
            return arr["v"].astype(np.float64)
    # Fallback to ASCII STL
    text = raw.decode("utf-8", errors="ignore")
    if "facet normal" in text and "vertex" in text:
        return _parse_ascii_stl(text)
    raise ValueError(f"{path.name}: unrecognized or truncated STL file ({len(raw)} bytes)")


def audit_stl_file(
    path: Path,
    *,
    is_hollow: bool = False,
    min_outward: float = 0.75,
    min_top_up: float = 0.50,
) -> StlAuditResult:
    """Audit triangle winding, signed volume, and top-surface normal orientation."""
    vt = read_stl_triangles(path)
    if vt.shape[0] == 0:
        raise ValueError(f"{path.name}: 0 triangles")

    centers = vt.mean(axis=1)
    mesh_ctr = vt.reshape(-1, 3).mean(axis=0)
    f_normals = np.cross(vt[:, 1] - vt[:, 0], vt[:, 2] - vt[:, 0])
    signed_vol_m3 = float(
        np.sum(
            np.einsum(
                "ij,ij->i", vt[:, 0] - mesh_ctr, np.cross(vt[:, 1] - mesh_ctr, vt[:, 2] - mesh_ctr)
            )
        )
        / 6.0
    )
    outward_frac = float(np.mean(np.einsum("ij,ij->i", centers - mesh_ctr, f_normals) > 0.0))

    z_min, z_max = float(vt[:, :, 2].min()), float(vt[:, :, 2].max())
    top_mask = centers[:, 2] > (z_min + 0.75 * (z_max - z_min))
    top_up_frac = float(np.mean(f_normals[top_mask, 2] > 0.0)) if np.any(top_mask) else 1.0

    reasons: list[str] = []
    if signed_vol_m3 <= 0.0:
        reasons.append("negative_or_zero_signed_volume")
    if (not is_hollow) and outward_frac < min_outward:
        reasons.append(f"outward_frac={outward_frac:.2f}<{min_outward:.2f}")
    if (not is_hollow) and top_up_frac < min_top_up:
        reasons.append(f"top_up_frac={top_up_frac:.2f}<{min_top_up:.2f}")

    return StlAuditResult(
        name=path.name,
        path=path,
        triangles=int(vt.shape[0]),
        signed_vol_cm3=signed_vol_m3 * 1e6,
        outward_frac=outward_frac,
        top_up_frac=top_up_frac,
        is_hollow=is_hollow,
        passed=len(reasons) == 0,
        reasons=reasons,
    )


def audit_task_assets(task_dir: Path, *, check_mujoco_load: bool = True) -> dict[str, Any]:
    """Audit all STL meshes and MuJoCo XML model declared in `task_contract.yaml`."""
    task_dir = task_dir.resolve()
    contract, _ = load_contract(task_dir)
    assets = contract.get("assets", {})
    mesh_dir = resolve_task_path(task_dir, assets.get("mesh_dir"))
    hollow_patterns = [
        p.lower() for p in assets.get("hollow_mesh_patterns", ["bin", "basket", "tray", "bowl"])
    ]
    min_outward = float(assets.get("min_outward_normal_frac", 0.75))

    stl_results: list[StlAuditResult] = []
    if mesh_dir is not None and mesh_dir.is_dir():
        for stl in sorted(mesh_dir.rglob("*.stl")):
            is_hollow = any(pat in stl.name.lower() for pat in hollow_patterns)
            stl_results.append(audit_stl_file(stl, is_hollow=is_hollow, min_outward=min_outward))

    mujoco_check: dict[str, Any] = {"checked": False, "passed": True, "detail": "skipped"}
    model_path = resolve_task_path(task_dir, contract.get("robot", {}).get("model_path"))
    if (
        check_mujoco_load
        and model_path is not None
        and model_path.suffix.lower() in (".xml", ".mjcf")
    ):
        try:
            import mujoco

            m = mujoco.MjModel.from_xml_path(str(model_path))
            mujoco_check = {
                "checked": True,
                "passed": True,
                "detail": f"Loaded MJCF: nq={m.nq}, nv={m.nv}, nu={m.nu}, ngeom={m.ngeom}, ncam={m.ncam}",
            }
        except ImportError:
            mujoco_check = {
                "checked": False,
                "passed": True,
                "detail": "mujoco package not installed",
            }
        except Exception as exc:
            mujoco_check = {"checked": True, "passed": False, "detail": f"MJCF load failed: {exc}"}

    all_passed = all(r.passed for r in stl_results) and bool(mujoco_check["passed"])
    return {
        "task_dir": str(task_dir),
        "stl_count": len(stl_results),
        "stl_results": [r.to_dict() for r in stl_results],
        "mujoco_check": mujoco_check,
        "passed": all_passed,
    }
