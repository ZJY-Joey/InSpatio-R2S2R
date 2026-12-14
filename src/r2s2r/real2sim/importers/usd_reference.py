"""Mount product references without discarding their external shading networks."""


def _external_links(branch):
    """Find properties for which USD's reference namespace would discard a target."""
    from pxr import Usd

    for prim in Usd.PrimRange(branch, Usd.TraverseInstanceProxies()):
        for prop in prim.GetAuthoredProperties():
            relationship = isinstance(prop, Usd.Relationship)
            targets = prop.GetTargets() if relationship else prop.GetConnections()
            external = [path for path in targets if not path.HasPrefix(branch.GetPath())]
            if external:
                if prim.IsInstanceProxy():
                    raise ValueError(f"Move dependencies of {prop.GetPath()} inside its instance.")
                yield prop, relationship, targets, external


def _check_shading_scope(scope):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    for node in Usd.PrimRange(scope, Usd.TraverseInstanceProxies()):
        if node.HasAPI(UsdPhysics.CollisionAPI) or node.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(
                f"External material scope {scope.GetPath()} contains physics at {node.GetPath()}"
            )
        if node.GetTypeName() and not any(
            node.IsA(schema) for schema in (UsdGeom.Scope, UsdShade.NodeGraph, UsdShade.Shader)
        ):
            raise ValueError(
                f"External shading network shares {scope.GetPath()} with {node.GetPath()} "
                f"({node.GetTypeName()}). Place it inside the model or in a dedicated top-level material scope."
            )


def reference_model(source, destination, asset_path):
    """Mount the selected prim and the sibling shading scopes on which it depends."""
    from pxr import Sdf, UsdGeom

    stage = destination.GetStage()
    model = source.GetPath()
    resources = destination.GetPath().AppendChild("ModelResources")

    def mapped(path):
        if path.HasPrefix(model):
            return path.ReplacePrefix(model, destination.GetPath())
        return path.ReplacePrefix(Sdf.Path.absoluteRootPath, resources)

    branches = [source]
    known = {model}
    rewires = []
    for branch in branches:
        for prop, relationship, targets, external in _external_links(branch):
            rewires.append(
                (mapped(prop.GetPath()), relationship, [mapped(path) for path in targets])
            )
            for path in external:
                if not source.GetStage().GetObjectAtPath(path):
                    raise ValueError(f"Missing external target {path} on {prop.GetPath()}")
                root = path.GetPrefixes()[0]
                if path.HasPrefix(model) or root in known:
                    continue
                dependency = source.GetStage().GetPrimAtPath(root)
                _check_shading_scope(dependency)
                branches.append(dependency)
                known.add(root)

    if len(branches) > 1:
        if source.IsInstance():
            raise ValueError(f"External material dependencies must be inside instance {model}.")
        if source.GetChild("ModelResources") or stage.GetPrimAtPath(resources):
            raise ValueError(f"Reserved material mount already exists: {resources}")
        UsdGeom.Scope.Define(stage, resources)
    for branch in branches:
        prim = stage.OverridePrim(mapped(branch.GetPath()))
        prim.GetReferences().AddReference(asset_path, branch.GetPath())
        if not prim.IsDefined():
            raise ValueError(f"Cannot mount {asset_path} {branch.GetPath()} at {prim.GetPath()}")
    for path, relationship, targets in rewires:
        prop = stage.GetPropertyAtPath(path)
        if relationship:
            prop.SetTargets(targets)
        else:
            prop.SetConnections(targets)


def mount_object(stage, path: str, source_stage, asset_path: str):
    """Mount a single object, preserving a geometric default prim and its bindings."""
    from pxr import UsdGeom

    source = source_stage.GetDefaultPrim()
    if not source or source_stage.GetCompositionErrors():
        raise ValueError(f"{asset_path}: invalid source asset or unresolved composition")
    # A local Xform type opinion would override a referenced Cube or Mesh.
    # Only non-transformable grouping prims need an explicit pose carrier.
    prim = stage.DefinePrim(path, "" if source.IsA(UsdGeom.Xformable) else "Xform")
    reference_model(source, prim, asset_path)
    if source.IsA(UsdGeom.Gprim) and prim.GetTypeName() != source.GetTypeName():
        raise ValueError(f"{asset_path}: lost root geometry at {path}")
    return prim
