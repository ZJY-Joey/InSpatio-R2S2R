# SPDX-FileCopyrightText: 2026 InSpatio
# SPDX-License-Identifier: Apache-2.0 OR GPL-3.0-or-later

"""Blender worker for inspecting an embedded metric GLB from four fixed cameras.

Run via the reconstruction command so its camera width and input are tied to the
order. Only the worker process imports Blender modules.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path


def geometry(meshes):
    """Fingerprint oriented world-space triangles independent of mesh/material groups.

    glTF exports may split a vertex at a material or UV boundary. Canonicalize the
    transformed positions to micrometres and preserve the winding of each triangle.
    """
    triangles = []
    bounds = []
    for obj in meshes:
        mesh = obj.data
        mesh.calc_loop_triangles()
        points = [obj.matrix_world @ vertex.co for vertex in mesh.vertices]
        bounds.extend(points)
        quantized = [tuple(round(axis * 1_000_000) for axis in point) for point in points]
        for triangle in mesh.loop_triangles:
            a, b, c = (quantized[i] for i in triangle.vertices)
            triangles.append(min((a, b, c), (b, c, a), (c, a, b)))
    if not triangles:
        raise ValueError("The GLB contains no renderable triangles")
    fingerprint = hashlib.sha256()
    for corners in sorted(triangles):
        for point in corners:
            fingerprint.update(struct.pack("<3q", *point))
    lo = [min(p[axis] for p in bounds) for axis in range(3)]
    hi = [max(p[axis] for p in bounds) for axis in range(3)]
    return (
        [(a + b) * 0.5 for a, b in zip(hi, lo, strict=True)],
        [(a - b) * 1000 for a, b in zip(hi, lo, strict=True)],
        fingerprint.hexdigest(),
    )


def render(model: Path, phase: str, width: float, out: Path):
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(model))
    meshes = [
        obj for obj in bpy.context.scene.objects if obj.type == "MESH" and not obj.hide_render
    ]
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    center, dims, fingerprint = geometry(meshes)
    if not all(math.isfinite(d) and d > 0 for d in dims):
        raise ValueError("Expected a three-dimensional mesh")
    center = Vector(center)
    if phase == "material":
        for obj in meshes:
            for index in {face.material_index for face in obj.data.polygons}:
                if index >= len(obj.material_slots) or not obj.material_slots[index].material:
                    raise ValueError(f"Missing material on {obj.name}")
    else:
        clay = bpy.data.materials.new("Whitebox")
        clay.diffuse_color = (0.65, 0.65, 0.65, 1)
        for obj in meshes:
            obj.data.materials.clear()
            obj.data.materials.append(clay)
    # Lighting and cameras are part of the inspection rig, never taken from the asset.
    for obj in list(scene.objects):
        if obj.type in {"CAMERA", "LIGHT"}:
            bpy.data.objects.remove(obj, do_unlink=True)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 12
    scene.cycles.seed = 7
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.world = bpy.data.worlds.new("Inspection world")
    scene.world.color = (0.3, 0.3, 0.3)
    for offset, energy in [
        ((-1.3, -1.9, 2.5), 110),
        ((1.7, 0.84, 1.6), 65),
        ((-0.4, 1.8, 1.7), 40),
    ]:
        bpy.ops.object.light_add(type="AREA", location=center + Vector(offset) * width)
        lamp = bpy.context.object
        lamp.rotation_euler = (center - lamp.location).to_track_quat("-Z", "Y").to_euler()
        lamp.data.size = width * 1.5
        lamp.data.energy = width**2 * energy
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = width
    camera.data.clip_start = width / 100
    camera.data.clip_end = width * 12
    views = {}
    for name, offset in {
        "front": (0, -1, 0),
        "side": (1, 0, 0),
        "top": (0, 0, 1),
        "beauty": (1, -2, 1),
    }.items():
        camera.location = center + Vector(offset).normalized() * width * 4
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        views[name] = name + ".png"
        scene.render.filepath = str(out / views[name])
        bpy.ops.render.render(write_still=True)
    report = {
        "blender_version": bpy.app.version_string,
        "dimensions_mm": dims,
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "geometry_sha256": fingerprint,
        "views": views,
    }
    (out / "studio.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("phase", choices=["whitebox", "material"])
    parser.add_argument("width", type=float)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    render(args.model, args.phase, args.width, args.out)
