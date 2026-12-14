"""Publish the composed product as one USDC layer, with portable external resources."""

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from r2s2r.real2sim.importers.station_rig import sha256_file as digest
from r2s2r.real2sim.qc import reconstruction_glass as glass
from r2s2r.real2sim.qc.reconstruction_composition import require_physics_units

# Exact copies emitted by the supported Kit converter use the host's material library.
KIT_MODULES = {
    "OmniGlass.mdl": glass.MODULE_SHA256,
    "OmniPBR.mdl": "d384fc800f120e3cad1b7ca8837f9c554f9c34343d194813fca27caa493001f2",
    "gltf/pbr.mdl": "eeed10b53c18d789f94a24a3a6b996c49668ae2d5b6a909bae3420f2beb16fc8",
}
_MDL_TOKENS = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\w+|::|\S', re.DOTALL)
_STANDARD_IMPORT = re.compile(r"::(anno|base|debug|df|limits|math|scene|state|tex)::(\w+|\*)")
_RESOURCE_TYPES = {
    "texture_2d",
    "texture_3d",
    "texture_cube",
    "texture_ptex",
    "light_profile",
    "bsdf_measurement",
}


def _mdl_resources(module):
    """Inventory a single text MDL with standard imports and literal relative resource constructors.

    Reject other imports, indirect resource expressions and unclassified strings
    (including file annotations). This checks dependencies, not MDL syntax or shader compilation.
    """
    for name, fingerprint in KIT_MODULES.items():
        if module.as_posix().endswith("/" + name) and digest(module) == fingerprint:
            return set()
    tokens = [
        token
        for token in _MDL_TOKENS.findall(module.read_text(encoding="utf-8-sig"))
        if not token.startswith(("//", "/*"))
    ]
    resources = set()
    resource_literals = set()
    for i, token in enumerate(tokens):
        if token == "import":
            if ";" not in tokens[i + 1 :]:
                raise ValueError(f"Unterminated MDL import in {module}")
            end = tokens.index(";", i)
            imports = "".join(tokens[i + 1 : end]).split(",")
            if not all(_STANDARD_IMPORT.fullmatch(name) for name in imports):
                raise ValueError(f"Unsupported MDL import in {module}: {', '.join(imports)}")
        elif token == "using":
            raise ValueError(f"Unsupported MDL using declaration in {module}")
        elif token in _RESOURCE_TYPES and tokens[i + 1 : i + 2] == ["("]:
            if tokens[i + 2 : i + 3] == [")"]:
                continue
            if (
                i + 3 >= len(tokens)
                or not tokens[i + 2].startswith('"')
                or tokens[i + 3] not in {",", ")"}
            ):
                raise ValueError(f"Expected a literal relative MDL resource in {module}: {token}")
            name = tokens[i + 2][1:-1]
            if not re.fullmatch(r"[\w./ -]+", name) or name.startswith("/"):
                raise ValueError(f"Unsupported MDL resource path in {module}: {name}")
            file = (module.parent / name).resolve()
            if not file.is_file():
                raise ValueError(f"Missing MDL resource in {module}: {name}")
            resources.add(file)
            resource_literals.add(i + 2)
        elif token.startswith('"') and i not in resource_literals:
            raise ValueError(f"Unsupported MDL string outside a resource constructor in {module}")
    return resources


def _host_module(path):
    """Recover a portable module identifier when Kit resolves its own material library."""
    normalized = Path(path).as_posix()
    for module, fingerprint in KIT_MODULES.items():
        # A local package may contain the same directory names with a custom shader.
        if (
            any(normalized.endswith(f"/kit/mdl/core/{lib}/{module}") for lib in ("mdl", "Base"))
            and path.is_file()
            and digest(path) == fingerprint
        ):
            return module
    return None


def dependencies(entry):
    from pxr import UsdUtils

    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(entry.resolve()))
    if not layers or set(missing) - KIT_MODULES.keys():
        raise ValueError(f"Unresolved USD inputs for {entry}: {missing}")
    # Some resolvers find the built-in shader library, others return its module
    # names as unresolved. The host supplies those modules in both environments.
    layers = {Path(x.realPath).resolve() for x in layers}
    assets = {Path(x).resolve() for x in assets}
    installed = {module: path for path in assets if (module := _host_module(path))}
    if installed:
        # Kit can prefer its installed MDL over an identically named asset next to
        # the declaring layer. Standalone OpenUSD uses the packaged file.
        for layer in layers:
            _, references, _ = UsdUtils.ExtractExternalReferences(str(layer))
            for module in installed.keys() & set(references):
                bundled = (layer.parent / module).resolve()
                if bundled.is_file():
                    if digest(bundled) != digest(installed[module]):
                        raise ValueError(f"Bundled material differs from Kit's resolved {module}")
                    assets.add(bundled)
    assets -= set(installed.values())
    for module in [path for path in assets if path.suffix.lower() == ".mdl"]:
        assets.update(_mdl_resources(module))
    return layers, assets


def resource(name, owner):
    path = (owner / name).resolve()
    module = _host_module(path)
    if module:
        return module
    if path.is_file():
        return path
    if name in KIT_MODULES:
        return name
    raise ValueError(f"Unresolved resource {name} relative to {owner}")


def signature(entry: Path, *, legacy_overlay=False) -> str:
    """Compare the complete active composed scene, independently of file layout."""
    from pxr import Usd, UsdUtils

    stage = Usd.Stage.Open(str(entry.resolve()))
    if not stage or not stage.GetDefaultPrim():
        raise ValueError(f"USD entry has no default prim: {entry}")
    flat = stage.Flatten(False)
    if legacy_overlay:
        glass.clean_legacy_overlay(flat)
    hashes = {}

    def normalized(name):
        path = resource(name, entry.parent)
        if isinstance(path, str):
            return path
        if path not in hashes:
            hashes[path] = digest(path)
            if path.suffix.lower() == ".mdl":
                resources = _mdl_resources(path)
                if resources:
                    files = {
                        os.path.relpath(file, path.parent).replace(os.sep, "/"): digest(file)
                        for file in resources
                    }
                    payload = json.dumps([hashes[path], files], sort_keys=True)
                    hashes[path] = hashlib.sha256(payload.encode()).hexdigest()
        return hashes[path]

    UsdUtils.ModifyAssetPaths(flat, normalized)
    return hashlib.sha256(flat.ExportToString().encode()).hexdigest()


def compile_layer(entry, dest, targets):
    """Rebase assets using the declaring layer, preserving an already portable crate byte for byte."""
    from pxr import Sdf, Usd, UsdUtils

    entry = entry.resolve(strict=True)
    layers, assets = dependencies(entry)
    if assets - targets.keys():
        raise ValueError(f"Undeclared USD resources: {sorted(assets - targets.keys())}")
    stage = Usd.Stage.Open(str(entry))
    root = stage.GetRootLayer()
    composed = bool(root.GetCompositionAssetDependencies())
    changed = False

    def remap(name, owner):
        nonlocal changed
        path = resource(name, owner)
        if isinstance(path, str):
            changed |= path != name
            return path
        relative = os.path.relpath(targets[path], dest.parent).replace(os.sep, "/")
        if Path(name).as_posix() == relative and not Path(name).is_absolute():
            return name
        changed = True
        return relative

    if composed:
        flat = UsdUtils.FlattenLayerStack(stage)
        if flat.GetCompositionAssetDependencies():
            if any(p.HasVariantSets() for p in stage.TraverseAll()):
                raise ValueError(
                    "Select and export a product state before collapsing external USD variants."
                )
            flat = stage.Flatten(False)
    else:
        flat = Sdf.Layer.OpenAsAnonymous(str(entry))
    UsdUtils.ModifyAssetPaths(flat, lambda name: remap(name, entry.parent))
    removed = glass.clean_legacy_overlay(flat) if composed and entry.name == "isaac.usda" else []
    dest.parent.mkdir(parents=True, exist_ok=True)
    with entry.open("rb") as stream:
        crate = stream.read(8) == b"PXR-USDC"
    if not composed and not changed and crate:
        shutil.copyfile(entry, dest)
    else:
        # Layer-stack flattening can create equivalent specs in process-dependent order.
        # Reparse ordered USDA specs before writing a crate that is hashed in delivery receipts.
        canonical = Sdf.Layer.CreateAnonymous("canonical.usda")
        if not canonical.ImportFromString(flat.ExportToString()) or not canonical.Export(str(dest)):
            raise ValueError(f"Cannot write binary USD: {dest}")
    return {
        "composed_sha256": signature(entry, legacy_overlay=bool(removed)),
        "source_layers": len(layers),
        "merged": composed,
        # Older receipts used a count for unrestricted MaterialX removal, which remains invalid.
        "redundant_mtlx_outputs": 0,
        "removed_legacy_dielectrics": removed,
        "usd_sha256": digest(dest),
    }


def verify(entry, receipt):
    if receipt.get("redundant_mtlx_outputs", 0) != 0:
        raise ValueError(
            "This delivery removed MaterialX outputs. Republish the original USD in a new revision."
        )
    layers, _ = dependencies(entry)
    if glass.verify_file(entry, receipt.get("glass_parts")) != receipt.get("glass_parts"):
        raise ValueError("Missing glass declaration in the delivery receipt")
    with entry.open("rb") as stream:
        crate = stream.read(8) == b"PXR-USDC"
    if (
        not crate
        or layers != {entry.resolve()}
        or digest(entry) != receipt["usd_sha256"]
        or signature(entry) != receipt["composed_sha256"]
    ):
        raise ValueError(f"Single-layer USD does not match its tested composed scene: {entry}")


def publish(source, destination, root=None, *, expected_files=None, glass_parts=None):
    """Write an isolated, relocatable product directory or verify an identical existing one."""
    source = Path(source)
    destination = Path(destination)
    if source.is_dir():
        choices = [
            source / name for name in ("isaac.usda", "model.usdc", "asset.usdc", "model.usda")
        ]
        source = next((f for f in choices if f.is_file()), None)
        if source is None:
            raise ValueError("Specify the tested USD entry.")
    source = source.resolve(strict=True)
    if source.name == "model.usdc" and (source.parent / "isaac.usda").is_file():
        from pxr import Sdf

        overlay = Sdf.Layer.FindOrOpen(str(source.parent / "isaac.usda"))
        if any((source.parent / name).resolve() == source for name in overlay.subLayerPaths):
            raise ValueError(
                "Use isaac.usda or the product directory to include its material overlay"
            )
    glass_parts = glass.verify_file(source, glass_parts)
    root = Path(root or source.parent).resolve(strict=True)
    source.relative_to(root)
    destination = destination.resolve()
    if destination == root or source.is_relative_to(destination):
        raise ValueError("Select a separate destination for the unified USD.")
    layers, assets = dependencies(source)
    sources = {p.relative_to(root).as_posix(): digest(p) for p in sorted(layers | assets)}
    if expected_files is not None:
        observed = {
            os.path.relpath(root / name, source.parent).replace(os.sep, "/"): digest
            for name, digest in sources.items()
        }
        if observed != expected_files:
            raise ValueError(
                "Engineering USD or its dependencies differ from the approved submission"
            )
    source_key = source.relative_to(root).as_posix()
    if destination.exists():
        receipt = destination / "usd-merge.json"
        if receipt.is_file():
            prior = json.loads(receipt.read_bytes())
            expected = {p.relative_to(root).as_posix() for p in assets}
            found = {
                p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()
            }
            if (
                prior.get("source_entry") == source_key
                and prior.get("glass_parts") == glass_parts
                and prior.get("source_files") == sources
                and found == expected | {"model.usdc", "usd-merge.json"}
                and all(digest(destination / key) == sources[key] for key in expected)
            ):
                verify(destination / "model.usdc", prior)
                if (
                    signature(source, legacy_overlay=bool(prior.get("removed_legacy_dielectrics")))
                    == prior["composed_sha256"]
                ):
                    return prior
        raise ValueError("Destination differs. Select a new revision directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "product"
        staged.mkdir()
        targets = {p: staged / p.relative_to(root) for p in assets}
        for file, target in targets.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
        entry = staged / "model.usdc"
        receipt = compile_layer(source, entry, targets)
        if glass_parts is not None:
            receipt["glass_parts"] = glass_parts
        verify(entry, receipt)
        if any(digest(root / name) != expected for name, expected in sources.items()):
            raise ValueError("Source changed during delivery")
        receipt.update(source_entry=source_key, source_files=sources)
        (staged / "usd-merge.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
        if not destination.exists():
            try:
                staged.rename(destination)
                return receipt
            except OSError:
                if not destination.is_dir():
                    raise

        def inventory(folder):
            return {p.relative_to(folder): digest(p) for p in folder.rglob("*") if p.is_file()}

        if not destination.is_dir() or inventory(staged) != inventory(destination):
            raise ValueError("Destination differs. Select a new revision directory.")
    return receipt


def input_files(usd):
    """Hash every composed layer and external resource, keyed relative to the entry."""
    entry = Path(usd).resolve(strict=True)
    layers, assets = dependencies(entry)
    return {
        os.path.relpath(p, entry.parent).replace(os.sep, "/"): digest(p)
        for p in sorted(layers | assets)
    }


def visual_branch(stage, mount):
    """Find the branch engineering can replace without removing physics."""
    from pxr import Sdf, Usd, UsdPhysics

    root = stage.GetDefaultPrim()
    path = Sdf.Path(mount)
    old = stage.GetPrimAtPath(path)
    if not (
        root
        and root.HasAPI(UsdPhysics.RigidBodyAPI)
        and old
        and path != root.GetPath()
        and path.HasPrefix(root.GetPath())
    ):
        raise ValueError("Specify the rigid asset's dedicated visual branch.")
    for prim in Usd.PrimRange(old, Usd.TraverseInstanceProxies()):
        if any(
            "Physics" in name or "Physx" in name for name in prim.GetAppliedSchemas()
        ) or prim.IsA(UsdPhysics.Joint):
            raise ValueError(f"Visual replacement would remove physics at {prim.GetPath()}")
    return old


def collider_budget(usd, *, visual_prim=None):
    """Count active collision shapes, optionally previewing a visual branch replacement."""
    from pxr import Usd, UsdGeom, UsdPhysics

    # Use a private session layer even if the caller has an active stage cache.
    with Usd.StageCacheContext(Usd.BlockStageCaches):
        stage = Usd.Stage.Open(str(usd))
    if not stage or not stage.GetDefaultPrim():
        raise ValueError("Collision verification requires a composed USD default prim.")
    if visual_prim is not None:
        require_physics_units(stage)
        old = visual_branch(stage, visual_prim)
        # Preview the same deactivation as engineering without editing the source USD.
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            old.SetActive(False)
    count = 0
    root = stage.GetDefaultPrim().GetPath()
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.PointInstancer):
            prototypes = UsdGeom.PointInstancer(prim).GetPrototypesRel().GetForwardedTargets()
            for path in prototypes:
                target = stage.GetPrimAtPath(path)
                if target and any(
                    p.HasAPI(UsdPhysics.CollisionAPI)
                    for p in Usd.PrimRange(target, Usd.TraverseInstanceProxies())
                ):
                    raise ValueError(
                        f"Unverified cooked collision count on USD point instancer {prim.GetPath()}"
                    )
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        if not prim.GetPath().HasPrefix(root):
            raise ValueError(f"Active collision outside the product default prim: {prim.GetPath()}")
        if prim.IsA(UsdGeom.Mesh):
            approx = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            if approx != UsdPhysics.Tokens.convexHull:
                raise ValueError(
                    f"Collision mesh {prim.GetPath()} needs an explicit convex hull; found {approx!r}."
                )
        elif not any(
            prim.IsA(schema)
            for schema in (
                UsdGeom.Cube,
                UsdGeom.Sphere,
                UsdGeom.Capsule,
                UsdGeom.Cylinder,
                UsdGeom.Cone,
            )
        ):
            raise ValueError(f"Unverified collision shape {prim.GetPath()} ({prim.GetTypeName()}).")
        count += 1
    if not 1 <= count <= 20:
        raise ValueError(f"Expected 1 to 20 enabled shapes for one product; found {count}")
    return {"count": count, "limit": 20}
