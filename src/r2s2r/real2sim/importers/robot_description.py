"""A robot arm for world assembly, read from its description (URDF) and a simulation config.

Nothing here names a joint or a link: the arm's joints are the movable joints on the path from
the base link to the wrist link, the fingers are the movable joints below the wrist link, and the
simulation config (``r2s2r.station_simulation/v0``, for example
``stations/piper_dual/simulation.json``) says how a gripper opening maps to finger joint targets
and which position-drive gains the simulated joints get. The description itself is never altered in place: ``import_urdf`` validates mesh references first,
stages sanitized copies of any COLLADA meshes missing names or normal bindings inside the output
folder, and hands the description to Isaac Sim's URDF importer.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIMULATION_SPEC = "r2s2r.station_simulation/v0"
MOVABLE = ("revolute", "continuous", "prismatic")
# What the importer is told, beyond its defaults: a fixed base, every link of the description
# kept, and force drives with position targets (the drive gains are force-drive gains).
IMPORT_OVERRIDES = {
    "merge_fixed_joints": False,
    "fix_base": True,
    "joint_drive_type": "force",
    "joint_target_type": "position",
}


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray  # parent_from_joint, 4x4
    axis: np.ndarray
    limits: tuple[float, float] | None = None
    effort: float | None = None
    velocity: float | None = None


def _frame(element) -> np.ndarray:
    xyz = [
        float(v) for v in (element.get("xyz", "0 0 0") if element is not None else "0 0 0").split()
    ]
    r, p, y = (
        float(v) for v in (element.get("rpy", "0 0 0") if element is not None else "0 0 0").split()
    )
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rz @ ry @ rx, xyz
    return out


def _rotmat_to_rpy(rot: np.ndarray) -> tuple[float, float, float]:
    """Inverse of ``Rz(yaw) @ Ry(pitch) @ Rx(roll)`` (URDF extrinsic XYZ Euler angles)."""
    r = np.asarray(rot, float)
    sp = float(np.clip(-r[2, 0], -1.0, 1.0))
    pitch = float(np.arcsin(sp))
    if np.cos(pitch) > 1e-8:
        roll = float(np.arctan2(r[2, 1], r[2, 2]))
        yaw = float(np.arctan2(r[1, 0], r[0, 0]))
    else:
        roll = 0.0
        yaw = float(np.arctan2(-r[0, 1], r[1, 1]))
    return (roll, pitch, yaw)


def _stl_triangles(path: Path) -> np.ndarray:
    """Triangles (M, 3, 3) of a binary or ASCII STL file."""
    data = path.read_bytes()
    if data[:5].lower() == b"solid" and b"facet" in data[:400]:
        lines = data.decode(errors="ignore").splitlines()
        points = [
            [float(x) for x in ln.split()[1:4]] for ln in lines if ln.strip().startswith("vertex")
        ]
        return np.array(points, float).reshape(-1, 3, 3)
    count = struct.unpack("<I", data[80:84])[0]
    record = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")])
    return (
        np.frombuffer(data[84 : 84 + 50 * count], dtype=record)["v"].reshape(-1, 3, 3).astype(float)
    )


_BOX_FACES = (
    (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
    (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
)  # fmt: skip


class Description:
    """Kinematics and collision geometry of one robot description file."""

    def __init__(self, path: str | Path, packages: dict[str, str | Path] | None = None):
        self.path = Path(path)
        self.packages = {k: Path(v).resolve() for k, v in (packages or {}).items()}
        root = ET.parse(self.path).getroot()
        self.joints: dict[str, Joint] = {}  # by child link
        for j in root.findall("joint"):
            axis = j.find("axis")
            limit = j.find("limit")
            limits = None
            effort = None
            velocity = None
            if limit is not None:
                if limit.get("lower") is not None and limit.get("upper") is not None:
                    limits = (float(limit.get("lower")), float(limit.get("upper")))
                if limit.get("effort") is not None:
                    effort = float(limit.get("effort"))
                if limit.get("velocity") is not None:
                    velocity = float(limit.get("velocity"))
            self.joints[j.find("child").get("link")] = Joint(
                j.get("name"),
                j.get("type"),
                j.find("parent").get("link"),
                j.find("child").get("link"),
                _frame(j.find("origin")),
                np.array(
                    [float(v) for v in (axis.get("xyz") if axis is not None else "1 0 0").split()]
                ),
                limits=limits,
                effort=effort,
                velocity=velocity,
            )
        self.links = {link.get("name"): link for link in root.findall("link")}
        self.root = next(name for name in self.links if name not in self.joints)

    def path_to(self, link: str, start: str | None = None) -> list[Joint]:
        """The joints from ``start`` (default: the root link) down to ``link``."""
        out, start = [], start or self.root
        while link != start:
            if link not in self.joints:
                raise ValueError(f"{self.path.name}: link {link} is not below {start}")
            out.append(self.joints[link])
            link = self.joints[link].parent
        return out[::-1]

    def movable_below(self, link: str) -> list[Joint]:
        """Movable joints in the subtree under ``link``, in file order."""
        return [
            j
            for j in self.joints.values()
            if j.kind in MOVABLE and any(step.parent == link for step in self.path_to(j.child))
        ]

    def pose(self, link: str, values: dict[str, np.ndarray], count: int) -> np.ndarray:
        """Root-from-link poses (count, 4, 4); ``values`` maps joint names to (count,) positions
        (joints not listed stay at zero)."""
        out = np.broadcast_to(np.eye(4), (count, 4, 4))
        for joint in self.path_to(link):
            out = out @ joint.origin
            q = values.get(joint.name)
            if q is None or joint.kind not in MOVABLE:
                continue
            motion = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
            if joint.kind == "prismatic":
                motion[:, :3, 3] = np.asarray(q, float)[:, None] * joint.axis
            else:
                a = joint.axis / np.linalg.norm(joint.axis)
                k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                q = np.asarray(q, float)[:, None, None]
                motion[:, :3, :3] = np.eye(3) + np.sin(q) * k + (1 - np.cos(q)) * (k @ k)
            out = out @ motion
        return out

    def subtree_links(self, start: str) -> list[str]:
        """``start`` and every link below it, parent before child."""
        if start not in self.links:
            raise ValueError(f"{self.path.name}: unknown link {start!r}")
        children: dict[str, list[str]] = {}
        for joint in self.joints.values():
            children.setdefault(joint.parent, []).append(joint.child)
        out, stack = [], [start]
        while stack:
            current = stack.pop(0)
            out.append(current)
            stack.extend(children.get(current, ()))
        return out

    def export_kinematics_urdf(
        self, path: str | Path, robot_name: str, root_link: str | None = None
    ) -> Path:
        """Write a pure-kinematics URDF (no meshes or inertials) rooted at ``root_link``."""
        start = root_link or self.root
        links = self.subtree_links(start)
        kept = set(links)
        robot = ET.Element("robot", name=robot_name)
        for name in links:
            ET.SubElement(robot, "link", name=name)
        for name in links[1:]:
            joint = self.joints[name]
            if joint.parent not in kept:
                continue
            element = ET.SubElement(robot, "joint", name=joint.name, type=joint.kind)
            ET.SubElement(element, "parent", link=joint.parent)
            ET.SubElement(element, "child", link=joint.child)
            rpy = _rotmat_to_rpy(joint.origin[:3, :3])
            ET.SubElement(
                element,
                "origin",
                xyz=" ".join(repr(float(v)) for v in joint.origin[:3, 3]),
                rpy=" ".join(repr(float(v)) for v in rpy),
            )
            if joint.kind in MOVABLE:
                axis = np.where(np.abs(joint.axis) < 1e-12, 0.0, joint.axis)
                ET.SubElement(element, "axis", xyz=" ".join(repr(float(v)) for v in axis))
                if joint.limits is not None:
                    ET.SubElement(
                        element,
                        "limit",
                        lower=repr(float(joint.limits[0])),
                        upper=repr(float(joint.limits[1])),
                        effort=repr(float(joint.effort if joint.effort is not None else 100.0)),
                        velocity=repr(float(joint.velocity if joint.velocity is not None else 5.0)),
                    )
        ET.indent(robot)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        ET.ElementTree(robot).write(out, encoding="utf-8", xml_declaration=True)
        return out

    def _resolve(self, filename: str) -> Path:
        if filename.startswith("package://"):
            package, _, rest = filename[len("package://") :].partition("/")
            if package in self.packages:
                candidate = self.packages[package] / rest
                if candidate.is_file():
                    return candidate
            for folder in self.path.resolve().parents:
                home = folder if folder.name == package else folder / package
                if (home / rest).is_file():
                    return home / rest
            raise FileNotFoundError(
                f"{self.path.name}: cannot find {filename} above the description"
            )
        return self.path.parent / filename.removeprefix("file://")

    def visual_meshes(self, link: str):
        """Yield each visual mesh in link coordinates for a static inspection."""
        import trimesh

        for visual in self.links[link].findall("visual"):
            ref = visual.find("geometry/mesh")
            if ref is None:
                raise ValueError(f"{link}: static preview requires mesh visuals")
            scene = trimesh.load_scene(self._resolve(ref.get("filename")))
            scale = np.diag([*map(float, ref.get("scale", "1 1 1").split()), 1])
            origin = _frame(visual.find("origin")) @ scale
            for node in scene.graph.nodes_geometry:
                local, key = scene.graph[node]
                mesh = scene.geometry[key].copy()
                mesh.apply_transform(origin @ local)
                yield mesh

    def collision_triangles(self, link: str) -> np.ndarray:
        """The link's collision geometry as triangles (M, 3, 3) in the link frame (STL meshes and
        boxes)."""
        out = []
        for collision in self.links[link].findall("collision"):
            origin = _frame(collision.find("origin"))
            mesh, box = collision.find("geometry/mesh"), collision.find("geometry/box")
            if mesh is not None and mesh.get("filename").lower().endswith(".stl"):
                scale = [float(v) for v in mesh.get("scale", "1 1 1").split()]
                triangles = _stl_triangles(self._resolve(mesh.get("filename"))) * scale
            elif box is not None:
                half = np.array([float(v) for v in box.get("size").split()]) / 2
                corners = (
                    np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * half
                )
                triangles = corners[np.array(_BOX_FACES)]
            else:
                raise ValueError(
                    f"{self.path.name}: collision of {link} is neither an STL mesh nor a box"
                )
            points = np.c_[triangles.reshape(-1, 3), np.ones(3 * len(triangles))] @ origin.T
            out.append(points[:, :3].reshape(-1, 3, 3))
        if not out:
            raise ValueError(f"{self.path.name}: link {link} has no collision geometry")
        return np.concatenate(out)


class Arm:
    """One arm of a station: where its links are for a recorded row of joint values.

    A row is the arm's joint positions, base joint first, followed by the gripper opening in
    metres: the layout of one arm's state and action in the datasets.
    """

    def __init__(self, description: Description, world_from_base, binding: dict):
        self.description = description
        self.base_link, self.wrist_link = binding["base_link"], binding["wrist_link"]
        chain = [
            j for j in description.path_to(self.wrist_link, self.base_link) if j.kind in MOVABLE
        ]
        self.joints = tuple(j.name for j in chain)
        fingers = {j.name: j.child for j in description.movable_below(self.wrist_link)}
        if set(fingers) != set(binding["fingers"]):
            raise ValueError(
                f"{description.path.name}: the movable joints below {self.wrist_link} are "
                f"{sorted(fingers)}, but the simulation config maps {sorted(binding['fingers'])}"
            )
        self.fingers = {name: float(binding["fingers"][name]) for name in fingers}
        self.finger_links = tuple(fingers.values())
        self.tool_link = binding["tool_link"]
        self.tool_point = np.array(binding["tool_point_m"], float)
        base = description.pose(self.base_link, {}, 1)[0]
        self.world_from_root = np.asarray(world_from_base, float) @ np.linalg.inv(base)
        self._triangles: dict[str, np.ndarray] | None = None  # read on first use

    @property
    def dof_names(self) -> tuple[str, ...]:
        """The simulated joints a row drives: the arm's joints, then the finger joints."""
        return (*self.joints, *self.fingers)

    def targets(self, rows) -> np.ndarray:
        """Joint targets (N, len(dof_names)) of rows (N, joints + 1): each finger joint at its
        factor times the gripper opening."""
        rows = np.atleast_2d(np.asarray(rows, float))
        if rows.shape[1] != len(self.joints) + 1:
            raise ValueError(f"{len(self.joints) + 1} values per row expected, not {rows.shape[1]}")
        opening = rows[:, -1:]
        return np.c_[rows[:, :-1], opening * np.array(list(self.fingers.values()))]

    def opening(self, positions) -> np.ndarray:
        """The gripper opening (N,) that finger joint positions (N, fingers) amount to."""
        factors = np.array(list(self.fingers.values()))
        return np.atleast_2d(positions) @ factors / float(factors @ factors)

    def link(self, name: str, rows) -> np.ndarray:
        """World-from-link poses (N, 4, 4) for rows (N, joints + 1)."""
        targets = self.targets(rows)
        values = dict(zip(self.dof_names, targets.T, strict=True))
        return self.world_from_root @ self.description.pose(name, values, len(targets))

    def tool(self, rows) -> np.ndarray:
        """The tool point (N, 3) in the world: the point between the fingertips the config names.
        Used for time windows and for the audit, never to place an object."""
        pose = self.link(self.tool_link, rows)
        return pose[:, :3, :3] @ self.tool_point + pose[:, :3, 3]

    def finger_triangles(self, row, frame: str | None = None) -> np.ndarray:
        """The fingers' collision triangles (M, 3, 3) for one row, in the world or in the frame
        of the link ``frame``."""
        to_frame = np.eye(4) if frame is None else np.linalg.inv(self.link(frame, row)[0])
        if self._triangles is None:  # a station record needs no mesh files; masks and audits do
            read = self.description.collision_triangles
            self._triangles = {link: read(link) for link in self.finger_links}
        out = []
        for link, triangles in self._triangles.items():
            pose = to_frame @ self.link(link, row)[0]
            points = np.c_[triangles.reshape(-1, 3), np.ones(3 * len(triangles))] @ pose.T
            out.append(points[:, :3].reshape(-1, 3, 3))
        return np.concatenate(out)


def load_simulation(path: str | Path) -> dict:
    """A station's simulation config, checked for the fields world assembly reads."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("spec") != SIMULATION_SPEC:
        raise ValueError(f"{path}: expected spec {SIMULATION_SPEC}, found {data.get('spec')!r}")
    robot = data["robot"]
    for key in ("base_link", "gripper", "drives"):
        if key not in robot:
            raise ValueError(f"{path}: robot.{key} is missing")
    for key in ("tool_link", "tool_point_m", "fingers"):
        if key not in robot["gripper"]:
            raise ValueError(f"{path}: robot.gripper.{key} is missing")
    return data


def _xml_local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml_ns(tag: str) -> str:
    if tag.startswith("{") and "}" in tag:
        return tag[1 : tag.index("}")]
    return ""


def _child_by_local(element: ET.Element, name: str) -> ET.Element | None:
    for child in element:
        if _xml_local(child.tag) == name:
            return child
    return None


def _children_by_local(element: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in element if _xml_local(child.tag) == name]


def _resolve_mesh_uri(
    urdf_path: Path, filename: str, packages: dict[str, Path] | None = None
) -> tuple[Path | None, str | None, Path | None, Path | None]:
    """Resolve one URDF ``<mesh filename="...">`` URI.

    Returns ``(resolved_file, package_name, package_root, rel_in_package)``.
    """
    if filename.startswith("package://"):
        pkg, _, rest = filename[len("package://") :].partition("/")
        rel = Path(rest)
        if packages and pkg in packages:
            pkg_root = packages[pkg].resolve()
            candidate = pkg_root / rel
            return (candidate if candidate.is_file() else None, pkg, pkg_root, rel)
        for folder in urdf_path.resolve().parents:
            home = folder if folder.name == pkg else folder / pkg
            candidate = home / rel
            if candidate.is_file():
                return (candidate, pkg, home.resolve(), rel)
        return (None, pkg, None, rel)
    raw = filename.removeprefix("file://")
    candidate = Path(raw) if Path(raw).is_absolute() else (urdf_path.resolve().parent / raw)
    return (candidate.resolve() if candidate.is_file() else None, None, None, None)


def _source_vectors(source: ET.Element) -> tuple[int, int, np.ndarray | None]:
    """Return ``(accessor_count, stride, float_vectors)`` for a COLLADA ``<source>``."""
    tech = _child_by_local(source, "technique_common")
    accessor = _child_by_local(tech, "accessor") if tech is not None else None
    if accessor is None:
        return (0, 0, None)
    count = int(accessor.get("count") or 0)
    stride = int(accessor.get("stride") or 1)
    array_id = (accessor.get("source") or "").lstrip("#")
    float_arr = None
    for child in source:
        if _xml_local(child.tag) == "float_array" and (not array_id or child.get("id") == array_id):
            float_arr = child
            break
    if float_arr is None or not (float_arr.text and float_arr.text.strip()) or stride <= 0:
        return (count, stride, None)
    raw = np.fromstring(float_arr.text, sep=" ", dtype=float)
    if raw.size < count * stride:
        return (count, stride, None)
    return (count, stride, raw[: count * stride].reshape(count, stride))


def _is_unit_normals(vectors: np.ndarray) -> bool:
    if vectors.ndim != 2 or vectors.shape[1] != 3 or len(vectors) == 0:
        return False
    norms = np.linalg.norm(vectors, axis=1)
    nonzero = norms > 1e-6
    if float(np.mean(nonzero)) < 0.9:
        return False
    median_norm = float(np.median(norms[nonzero]))
    return 0.95 <= median_norm <= 1.05 and float(np.max(norms)) <= 1.15


def _score_normal_alignment(
    positions: np.ndarray | None,
    normals: np.ndarray,
    primitive: ET.Element,
    stride: int,
    v_offset: int,
) -> float:
    """Median ``|dot(vertex_normal, face_normal)|`` on triangle primitives for tie-breaking."""
    if positions is None or _xml_local(primitive.tag) != "triangles":
        return 0.0
    p_el = _child_by_local(primitive, "p")
    if p_el is None or not (p_el.text and p_el.text.strip()):
        return 0.0
    idx = np.fromstring(p_el.text, sep=" ", dtype=int)
    if stride <= 0 or idx.size < 3 * stride:
        return 0.0
    v_idx = idx[v_offset::stride]
    tris = v_idx[: (v_idx.size // 3) * 3].reshape(-1, 3)
    if len(tris) == 0 or int(tris.max()) >= min(len(positions), len(normals)):
        return 0.0
    p0, p1, p2 = positions[tris[:, 0]], positions[tris[:, 1]], positions[tris[:, 2]]
    face = np.cross(p1 - p0, p2 - p0)
    face_norm = np.linalg.norm(face, axis=1)
    valid = face_norm > 1e-12
    if not np.any(valid):
        return 0.0
    face_unit = face[valid] / face_norm[valid, None]
    v_norm = normals[tris[valid]]
    dots = np.abs(np.einsum("ijk,ik->ij", v_norm, face_unit))
    return float(np.median(dots))


def _process_collada_root(root: ET.Element, *, mutate: bool) -> dict:
    """Inspect (and optionally patch in memory) COLLADA quirks that break USD URDF importers.

    Handles three common CAD-exporter issues without touching vertex arrays or index buffers:
    1. ``<material>`` elements missing a ``name`` attribute (causes ``NameCache`` ``TypeError``).
    2. ``<geometry>`` elements missing a ``name`` attribute.
    3. ``<triangles>``/``<polylist>``/``<polygons>`` missing a ``NORMAL`` ``<input>`` while the
       parent ``<mesh>`` carries an unbound per-vertex unit-normal ``<source>``.
    """
    materials_named: list[dict] = []
    geometries_named: list[dict] = []
    normals_bound: list[dict] = []

    for lib in _children_by_local(root, "library_materials"):
        for mat in _children_by_local(lib, "material"):
            if not (mat.get("name") or "").strip():
                name = (mat.get("id") or "").strip() or f"Material_{len(materials_named)}"
                materials_named.append({"id": mat.get("id"), "name": name})
                if mutate:
                    mat.set("name", name)

    for lib in _children_by_local(root, "library_geometries"):
        for geom in _children_by_local(lib, "geometry"):
            if not (geom.get("name") or "").strip():
                name = (geom.get("id") or "").strip() or f"Geometry_{len(geometries_named)}"
                geometries_named.append({"id": geom.get("id"), "name": name})
                if mutate:
                    geom.set("name", name)
            mesh = _child_by_local(geom, "mesh")
            if mesh is None:
                continue
            verts = _child_by_local(mesh, "vertices")
            if verts is None:
                continue
            verts_id = verts.get("id")
            vert_inputs = _children_by_local(verts, "input")
            if any(inp.get("semantic") == "NORMAL" for inp in vert_inputs):
                continue
            pos_input = next((i for i in vert_inputs if i.get("semantic") == "POSITION"), None)
            pos_src_id = (
                (pos_input.get("source") or "").lstrip("#") if pos_input is not None else ""
            )
            if not verts_id or not pos_src_id:
                continue

            primitives = [
                child
                for child in mesh
                if _xml_local(child.tag) in ("triangles", "polylist", "polygons")
            ]
            unbound: list[tuple[ET.Element, int, int, int]] = []
            referenced = {(i.get("source") or "").lstrip("#") for i in vert_inputs}
            for prim in primitives:
                inputs = _children_by_local(prim, "input")
                for inp in inputs:
                    referenced.add((inp.get("source") or "").lstrip("#"))
                if any(inp.get("semantic") == "NORMAL" for inp in inputs):
                    continue
                v_pair = next(
                    (
                        (idx, inp)
                        for idx, inp in enumerate(inputs)
                        if inp.get("semantic") == "VERTEX"
                        and (inp.get("source") or "").lstrip("#") == verts_id
                    ),
                    None,
                )
                if v_pair is None:
                    continue
                v_pos, v_inp = v_pair
                v_offset = int(v_inp.get("offset") or 0)
                max_offset = max(int(i.get("offset") or 0) for i in inputs)
                unbound.append((prim, v_pos, v_offset, max_offset + 1))

            if not unbound:
                continue

            sources = {
                src.get("id"): src for src in _children_by_local(mesh, "source") if src.get("id")
            }
            if pos_src_id not in sources:
                continue
            pos_count, _, pos_vecs = _source_vectors(sources[pos_src_id])
            if pos_count <= 0:
                continue

            candidates: list[tuple[str, np.ndarray]] = []
            for sid, src_el in sources.items():
                if sid in referenced:
                    continue
                count, stride, vecs = _source_vectors(src_el)
                if (
                    stride == 3
                    and count == pos_count
                    and vecs is not None
                    and _is_unit_normals(vecs)
                ):
                    candidates.append((sid, vecs))
            if not candidates:
                continue

            geom_label = geom.get("id") or geom.get("name") or ""
            for prim, v_pos, v_offset, stride in unbound:
                if len(candidates) == 1:
                    chosen_sid = candidates[0][0]
                else:
                    chosen_sid = max(
                        candidates,
                        key=lambda item: _score_normal_alignment(
                            pos_vecs, item[1], prim, stride, v_offset
                        ),
                    )[0]
                normals_bound.append(
                    {
                        "geometry": geom_label,
                        "primitive": _xml_local(prim.tag),
                        "normal_source": chosen_sid,
                        "offset": v_offset,
                    }
                )
                if mutate:
                    ns = _xml_ns(prim.tag)
                    tag = f"{{{ns}}}input" if ns else "input"
                    norm_el = ET.Element(
                        tag,
                        {"offset": str(v_offset), "semantic": "NORMAL", "source": f"#{chosen_sid}"},
                    )
                    prim.insert(v_pos + 1, norm_el)

    return {
        "changed": bool(materials_named or geometries_named or normals_bound),
        "materials_named": materials_named,
        "geometries_named": geometries_named,
        "normals_bound": normals_bound,
    }


def inspect_collada(path: str | Path) -> dict:
    """Inspect a COLLADA (``.dae``) file read-only for importer compatibility quirks."""
    src = Path(path)
    try:
        root = ET.parse(src).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"{src}: invalid COLLADA XML: {exc}") from exc
    summary = _process_collada_root(root, mutate=False)
    return {
        "file": str(src),
        "needs_sanitization": summary["changed"],
        "missing_material_names": len(summary["materials_named"]),
        "missing_geometry_names": len(summary["geometries_named"]),
        "unbound_normal_primitives": len(summary["normals_bound"]),
    }


def sanitize_collada(src: str | Path, dst: str | Path) -> dict:
    """Write a sanitized copy of a COLLADA file to ``dst`` without modifying ``src``."""
    src_path, dst_path = Path(src), Path(dst)
    try:
        tree = ET.parse(src_path)
    except ET.ParseError as exc:
        raise ValueError(f"{src_path}: invalid COLLADA XML: {exc}") from exc
    root = tree.getroot()
    summary = _process_collada_root(root, mutate=True)
    if summary["changed"]:
        ns = _xml_ns(root.tag)
        if ns:
            ET.register_namespace("", ns)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tree.write(dst_path, encoding="utf-8", xml_declaration=True)
    return {
        "source": str(src_path),
        "output": str(dst_path) if summary["changed"] else None,
        "changed": summary["changed"],
        "materials_named": len(summary["materials_named"]),
        "geometries_named": len(summary["geometries_named"]),
        "normals_bound": len(summary["normals_bound"]),
    }


def audit_urdf_assets(urdf: str | Path, packages: dict[str, str | Path] | None = None) -> dict:
    """Verify every ``<mesh filename>`` in ``urdf`` resolves and inspect referenced COLLADA files.

    Raises ``FileNotFoundError`` naming every missing URI before Isaac Sim is started.
    """
    urdf_path = Path(urdf).resolve()
    pkg_map = {k: Path(v).resolve() for k, v in (packages or {}).items()}
    root = ET.parse(urdf_path).getroot()
    seen: list[str] = []
    seen_set: set[str] = set()
    for mesh in root.iter("mesh"):
        filename = mesh.get("filename")
        if filename and filename not in seen_set:
            seen_set.add(filename)
            seen.append(filename)

    missing: list[dict] = []
    resolved: dict[str, tuple[Path, str | None, Path | None, Path | None]] = {}
    for uri in seen:
        path, pkg, pkg_root, rel = _resolve_mesh_uri(urdf_path, uri, pkg_map)
        if path is None:
            hint = f"pass --package {pkg}=<dir>" if pkg else "check the path relative to the URDF"
            missing.append({"uri": uri, "package": pkg, "hint": hint})
        else:
            resolved[uri] = (path, pkg, pkg_root, rel)

    if missing:
        lines = [f"  - {item['uri']} ({item['hint']})" for item in missing]
        raise FileNotFoundError(
            f"{urdf_path.name}: {len(missing)} mesh file(s) not found:\n" + "\n".join(lines)
        )

    dae_checked: set[Path] = set()
    collada_issues: list[dict] = []
    for path, _, _, _ in resolved.values():
        if path.suffix.lower() != ".dae" or path in dae_checked:
            continue
        dae_checked.add(path)
        issue = inspect_collada(path)
        if issue["needs_sanitization"]:
            collada_issues.append(issue)

    return {
        "urdf": str(urdf_path),
        "meshes_checked": len(seen),
        "collada_files_checked": len(dae_checked),
        "collada_issues": collada_issues,
    }


def _stage_package(src_root: Path, dst_root: Path, sanitize_rels: set[Path]) -> list[dict]:
    """Mirror ``src_root`` into ``dst_root`` via symlinks, sanitizing ``sanitize_rels`` copies."""
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)
    reports: list[dict] = []
    for walk_root, dirs, files in os.walk(src_root):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
        rel_dir = Path(walk_root).relative_to(src_root)
        target_dir = dst_root / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in files:
            rel_file = rel_dir / name
            src_file = Path(walk_root) / name
            dst_file = target_dir / name
            if rel_file in sanitize_rels:
                reports.append(sanitize_collada(src_file, dst_file))
            else:
                try:
                    dst_file.symlink_to(src_file.resolve())
                except OSError:
                    shutil.copy2(src_file, dst_file)
    return reports


def prepare_urdf_import(
    urdf: str | Path,
    out_dir: str | Path,
    packages: dict[str, str | Path] | None = None,
) -> tuple[Path, dict[str, str], dict]:
    """Validate URDF meshes and stage sanitized copies of any problematic COLLADA files.

    Original URDF and vendor package files are never modified. When all COLLADA files are clean,
    returns the original ``urdf`` and ``packages`` without creating a staging folder.
    """
    urdf_path = Path(urdf).resolve()
    out_path = Path(out_dir).resolve()
    pkg_map = {k: Path(v).resolve() for k, v in (packages or {}).items()}
    audit = audit_urdf_assets(urdf_path, pkg_map)
    effective_packages = {k: str(v) for k, v in pkg_map.items()}
    if not audit["collada_issues"]:
        return (urdf_path, effective_packages, {"audit": audit, "sanitized": []})

    bad_files = {Path(item["file"]).resolve() for item in audit["collada_issues"]}
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    pkg_targets: dict[str, tuple[Path, set[Path]]] = {}
    direct_targets: dict[str, Path] = {}
    for mesh in root.iter("mesh"):
        uri = mesh.get("filename")
        if not uri:
            continue
        resolved, pkg, pkg_root, rel = _resolve_mesh_uri(urdf_path, uri, pkg_map)
        if resolved is None or resolved.resolve() not in bad_files:
            continue
        if pkg is not None and pkg_root is not None and rel is not None:
            entry = pkg_targets.setdefault(pkg, (pkg_root, set()))
            entry[1].add(rel)
        else:
            direct_targets[uri] = resolved.resolve()

    staging_root = out_path / "_sanitized_packages"
    sanitized_reports: list[dict] = []
    for pkg, (pkg_root, rels) in sorted(pkg_targets.items()):
        staged_pkg = staging_root / pkg
        sanitized_reports.extend(_stage_package(pkg_root, staged_pkg, rels))
        effective_packages[pkg] = str(staged_pkg)

    effective_urdf = urdf_path
    if direct_targets:
        mesh_stage = staging_root / "_meshes"
        rewritten: dict[str, Path] = {}
        for idx, (uri, src_file) in enumerate(sorted(direct_targets.items())):
            dst_file = mesh_stage / f"{idx}_{src_file.name}"
            sanitized_reports.append(sanitize_collada(src_file, dst_file))
            rewritten[uri] = dst_file
        for mesh in root.iter("mesh"):
            uri = mesh.get("filename")
            if not uri:
                continue
            if uri in rewritten:
                mesh.set("filename", str(rewritten[uri]))
            elif not uri.startswith("package://"):
                resolved, _, _, _ = _resolve_mesh_uri(urdf_path, uri, pkg_map)
                if resolved is not None:
                    mesh.set("filename", str(resolved))
        effective_urdf = staging_root / urdf_path.name
        effective_urdf.parent.mkdir(parents=True, exist_ok=True)
        tree.write(effective_urdf, encoding="utf-8", xml_declaration=True)

    return (effective_urdf, effective_packages, {"audit": audit, "sanitized": sanitized_reports})


def import_urdf(urdf: str, out_dir: str, packages: dict[str, str] | None = None) -> dict:
    """Import a robot description into USD with Isaac Sim's URDF importer (runs inside Isaac
    Sim). The importer's defaults apply except ``IMPORT_OVERRIDES``; ``packages`` maps the
    ``package://`` names the description uses to folders. Mesh references are validated first and
    any COLLADA mesh missing names or normal bindings is sanitized into a staged copy inside
    ``out_dir`` without altering source files. The record's ``usd`` is relative to ``out_dir``."""
    import dataclasses

    effective_urdf, effective_packages, prep = prepare_urdf_import(urdf, out_dir, packages)
    urdf_arg = str(effective_urdf) if prep["sanitized"] else str(urdf)

    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    manager.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    config = URDFImporterConfig(urdf_path=urdf_arg, usd_path=str(out_dir))
    for key, value in IMPORT_OVERRIDES.items():
        setattr(config, key, value)
    if effective_packages:
        config.ros_package_paths = [
            {"name": k, "path": str(v)} for k, v in effective_packages.items()
        ]
    usd = URDFImporter(config).import_urdf()
    settings = {f.name: str(getattr(config, f.name)) for f in dataclasses.fields(config)}
    record = {
        "usd": Path(os.path.relpath(Path(usd).resolve(), Path(out_dir).resolve())).as_posix(),
        "urdf": str(urdf),
        "overrides": IMPORT_OVERRIDES,
        "settings": settings,
        "asset_audit": prep["audit"],
        "sanitized_collada": prep["sanitized"],
    }
    Path(out_dir, "import.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record
