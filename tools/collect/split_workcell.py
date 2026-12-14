"""Split a flattened workcell USD into a robot file and a scene file.

    assets/robots/piper_dual/robot.usdc     default prim /Robot: both arms (with wrist cameras), the
                                            head camera and its pole, and their materials
    assets/scenes/workcell_sh/scene.usdc    default prim /World: table, partitions, backdrop, lights,
                                            observer cameras

The two files do not reference each other. The mount file that installs the robot in the scene is
built by tools/collect/build_mount.py from mounts.json in the scene folder.
The split only moves prims and changes no value; the one relationship allowed across the boundary is
"table and bases do not collide", which belongs to neither side and is printed for mounts.json.

Run after importing and flattening the scene from upstream:
    tools/collect/isaac.sh tools/collect/split_workcell.py <flattened workcell.usdc>
"""

import argparse
import json
from pathlib import Path

from pxr import Sdf

from r2s2r.simulators.isaac.assets.registry import ROBOT_PRIM, ROOT

SOURCE_ROOT = "/World"
ROBOT_ROOT = f"/{ROBOT_PRIM}"
# Top-level prims that belong to the robot; the rest belong to the scene. Register new top-level
# prims here.
ROBOT_PRIMS = (
    "LeftRobot",
    "RightRobot",
    "PickbinTaskMaterials",
    "top_Mount",
    "GlobalD435",
    "GlobalCameraSupport",
    "ModelMaterials",
)
SCENE_PRIMS = (
    "RestoredAppearance",
    "Looks",
    "Table",
    "TaskMaterials",
    "OverviewMount",
    "Lights",
    "TableSurface",
    "TableDetails",
    "Backdrop",
    "LeftWall",
)
ROBOT_USD = ROOT / "assets/robots/piper_dual/robot.usdc"
SCENE_USD = ROOT / "assets/scenes/workcell_sh/scene.usdc"


def _specs(spec):
    yield spec
    for child in spec.nameChildren:
        yield from _specs(child)


def dangling_targets(layer) -> list:
    """Relationships and connections of a layer that target missing prims: [(property, target)]."""
    found = []
    for prim in _specs(layer.pseudoRoot):
        if prim == layer.pseudoRoot:
            continue
        for prop in prim.properties:
            paths = (
                prop.targetPathList
                if isinstance(prop, Sdf.RelationshipSpec)
                else prop.connectionPathList
            )
            for target in paths.GetAddedOrExplicitItems():
                if layer.GetPrimAtPath(target.GetPrimPath()) is None:
                    found.append((str(prop.path), str(target)))
    return found


def extract(source, keep, root: str, path: Path, note: str, keep_root_data: bool):
    """Copy /World of `source` as the root prim of a new file, keeping only the children in `keep`.
    Whole subtrees are copied, so relationships between prims are renamed with them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    layer = Sdf.Layer.CreateNew(str(path))
    for key in ("metersPerUnit", "upAxis"):
        layer.pseudoRoot.SetInfo(key, source.pseudoRoot.GetInfo(key))
    layer.documentation = note
    Sdf.CopySpec(source, SOURCE_ROOT, layer, root)
    layer.defaultPrim = root.lstrip("/")
    top = layer.GetPrimAtPath(root)
    if not keep_root_data:
        top.ClearInfo("customData")
    for name in [child.name for child in top.nameChildren]:
        if name not in keep:
            del top.nameChildren[name]
    return layer


def split(
    source_path: Path,
    robot_usd: Path = ROBOT_USD,
    scene_usd: Path = SCENE_USD,
    robot_root: str = ROBOT_ROOT,
) -> dict:
    source = Sdf.Layer.FindOrOpen(str(source_path))
    world = source.GetPrimAtPath(SOURCE_ROOT)
    order = [child.name for child in world.nameChildren]
    unknown = sorted(set(order) - set(ROBOT_PRIMS) - set(SCENE_PRIMS))
    missing = sorted((set(ROBOT_PRIMS) | set(SCENE_PRIMS)) - set(order))
    if unknown or missing:
        raise ValueError(
            f"top-level prims do not match the registered split: unregistered {unknown}, registered but missing {missing}"
        )
    if world.properties:
        raise ValueError(
            f"{SOURCE_ROOT} has its own properties {[p.name for p in world.properties]}, lost by the split"
        )
    origin = "Split from a flattened workcell by tools/collect/split_workcell.py."
    robot = extract(
        source,
        ROBOT_PRIMS,
        robot_root,
        robot_usd,
        "Dual-arm PiPER robot with wrist cameras, head camera and mast. " + origin,
        False,
    )
    scene = extract(
        source,
        SCENE_PRIMS,
        SOURCE_ROOT,
        scene_usd,
        "Workcell with table, partitions, backdrop, lights and observer cameras. " + origin,
        True,
    )

    if dangling_targets(robot):
        raise ValueError(
            f"the robot file has relationships into the scene: {dangling_targets(robot)[:5]}"
        )
    # The only relationship from the scene into the robot: the table's collision filter against both
    # bases. It leaves the scene and goes to the mount file.
    no_collision = []
    for prop_path, target in dangling_targets(scene):
        prop = scene.GetPropertyAtPath(prop_path)
        if prop.name != "physics:filteredPairs":
            raise ValueError(
                f"the scene file has a relationship into the robot: {prop_path} -> {target}"
            )
        no_collision.append(
            [str(prop.path.GetPrimPath())[len(SOURCE_ROOT) + 1 :], target[len(SOURCE_ROOT) + 1 :]]
        )
        prop.targetPathList.Erase(Sdf.Path(target))
    for prop_path in {
        f"{SOURCE_ROOT}/{scene_prim}.physics:filteredPairs" for scene_prim, _ in no_collision
    }:
        prop = scene.GetPropertyAtPath(prop_path)
        if not prop.targetPathList.GetAddedOrExplicitItems():
            del prop.owner.properties[prop.name]
    robot.Save()
    scene.Save()
    leftovers = [prim.name for prim in source.rootPrims if prim.name != SOURCE_ROOT.lstrip("/")]
    return {
        "prim_order": order,
        "no_collision": no_collision,
        "dropped_root_prims": len(leftovers),
        "robot_usd": str(robot_usd),
        "scene_usd": str(scene_usd),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="the flattened workcell USD")
    result = split(parser.parse_args().source)
    print("SPLIT", json.dumps(result, ensure_ascii=False, indent=1))
    print(
        "Write the order of the top-level prims (prim_order) and the collision-free pairs (no_collision) into mounts.json of the scene folder, then run tools/collect/build_mount.py."
    )


if __name__ == "__main__":
    main()
