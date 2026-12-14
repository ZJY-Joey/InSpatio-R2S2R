"""Compare two fully composed USD files prim by prim and attribute by attribute; values must be
exactly equal. Read-only.

It confirms that splitting and recomposing changed nothing:
    tools/collect/isaac.sh tools/collect/compare_stages.py <flattened workcell.usdc before the split> assets/scenes/workcell_sh/mount_piper_dual.usda \
        --moved /World/Robot=/World
--moved NEW=OLD: prims under NEW in the second file correspond to the prims of the same name under OLD
in the first (the robot got an extra root prim).
Compared: each prim's type, active state, metadata and child order; each attribute's type, value,
time samples and connections; each relationship's targets.
Known harmless differences are listed apart: apiSchemas are compared as sets, not in order; the
added root prim itself.
"""

import argparse

from pxr import Sdf, Usd

SKIP_METADATA = {"documentation"}


def plain(value):
    if isinstance(value, Sdf.AssetPath):
        return ("asset", value.path)
    return value


def snapshot(path, rename):
    """{prim path (as the first file names it): record}. `rename` maps paths to the first file's names."""
    stage = Usd.Stage.Open(str(path))
    table = {}
    for prim in Usd.PrimRange.AllPrims(stage.GetDefaultPrim()):
        metadata = {
            key: value
            for key, value in prim.GetAllAuthoredMetadata().items()
            if key not in SKIP_METADATA
        }
        schemas = metadata.pop("apiSchemas", None)
        record = {
            "type": prim.GetTypeName(),
            "active": prim.IsActive(),
            "metadata": metadata,
            "schemas": sorted(prim.GetAppliedSchemas()) if schemas is not None else [],
            "children": [child.GetName() for child in prim.GetAllChildren()],
            "attributes": {},
            "relationships": {},
        }
        for attribute in prim.GetAuthoredAttributes():
            samples = attribute.GetTimeSamples()
            record["attributes"][attribute.GetName()] = {
                "type": str(attribute.GetTypeName()),
                "value": plain(attribute.Get()),
                "samples": [(time, plain(attribute.Get(time))) for time in samples],
                "connections": [rename(str(target)) for target in attribute.GetConnections()],
                "metadata": {
                    key: value
                    for key, value in attribute.GetAllAuthoredMetadata().items()
                    if key
                    not in (
                        "default",
                        "timeSamples",
                        "connectionPaths",
                        "typeName",
                        "documentation",
                    )
                },
            }
        for relationship in prim.GetAuthoredRelationships():
            record["relationships"][relationship.GetName()] = [
                rename(str(target)) for target in relationship.GetTargets()
            ]
        table[str(prim.GetPath())] = record
    return table


def differences(a: dict, b: dict, path: str) -> list:
    found = []
    for field in ("type", "active", "metadata", "schemas"):
        if a[field] != b[field]:
            found.append(f"{path} [{field}]: {a[field]} -> {b[field]}")
    for kind in ("attributes", "relationships"):
        for name in sorted(set(a[kind]) | set(b[kind])):
            if name not in a[kind] or name not in b[kind]:
                found.append(
                    f"{path}.{name}: only in the {'first' if name in a[kind] else 'second'} file"
                )
            elif a[kind][name] != b[kind][name]:
                found.append(f"{path}.{name}: values differ")
    return found


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--moved", default="", help="NEW=OLD, for example /World/Robot=/World")
    args = parser.parse_args()
    new_root, old_root = args.moved.split("=") if args.moved else ("", "")

    def rename(path: str) -> str:
        if new_root and (path == new_root or path.startswith((new_root + "/", new_root + "."))):
            return old_root + path[len(new_root) :]
        return path

    first = snapshot(args.first, lambda path: path)
    raw = snapshot(args.second, rename)
    second, wrapper = {}, raw.pop(new_root, None) if new_root else None
    for path, record in raw.items():
        second[rename(path)] = record
    if len(second) != len(raw):
        raise SystemExit("prim paths collide after renaming: --moved is wrong")

    only_first, only_second = sorted(set(first) - set(second)), sorted(set(second) - set(first))
    found = []
    for path in sorted(set(first) & set(second)):
        a, b = first[path], second[path]
        if path == old_root and wrapper is not None:
            # The children of the default prim were split: those left in place and those moved under
            # the new root. Each group must keep its order.
            moved = wrapper["children"]
            stayed = [name for name in b["children"] if name != new_root.rsplit("/", 1)[-1]]
            if [name for name in a["children"] if name in moved] != moved:
                found.append(f"children of {new_root} are in another order: {moved}")
            if [name for name in a["children"] if name not in moved] != stayed:
                found.append(f"children of {old_root} are in another order: {stayed}")
            print(f"children of {old_root} before: {a['children']}")
            print(f"children of {old_root} now: {b['children']}")
            print(f"children of {new_root}: {moved}")
        elif a["children"] != b["children"]:
            found.append(
                f"children of {path} are in another order: {a['children']} -> {b['children']}"
            )
        found += differences(a, b, path)
    attributes = sum(len(record["attributes"]) for record in first.values())
    relationships = sum(len(record["relationships"]) for record in first.values())
    print(
        f"first file: {len(first)} prims, {attributes} attributes, {relationships} relationships; second file: {len(raw) + (wrapper is not None)} prims"
    )
    if wrapper is not None:
        print(
            f"added root prim {new_root}: type {wrapper['type']}, attributes {sorted(wrapper['attributes'])}, "
            f"values {[item['value'] for item in wrapper['attributes'].values()]}"
        )
    print(f"{len(only_first)} prims only in the first file: {only_first[:10]}")
    print(f"{len(only_second)} prims only in the second file: {only_second[:10]}")
    print(f"{len(set(first) & set(second))} common prims, {len(found)} differences")
    for line in found[:40]:
        print("  differs", line)
    raise SystemExit(1 if found or only_first or only_second else 0)


if __name__ == "__main__":
    main()
