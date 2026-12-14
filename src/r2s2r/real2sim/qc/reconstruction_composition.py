"""USD units and reference handling for the reconstruction stations."""

from r2s2r.real2sim.importers.usd_reference import reference_model as reference_model


def require_physics_units(stage):
    """Rigid bodies and station fixtures share the native PhysX coordinate system."""
    from pxr import UsdGeom, UsdPhysics

    meters = UsdGeom.GetStageMetersPerUnit(stage)
    up = UsdGeom.GetStageUpAxis(stage)
    kilograms = UsdPhysics.GetStageKilogramsPerUnit(stage)
    if (meters, up, kilograms) != (1, "Z", 1):
        raise ValueError(
            f"{stage.GetRootLayer().identifier}: native physics references require "
            f"metersPerUnit=1, upAxis=Z and kilogramsPerUnit=1 (found {meters}, {up}, {kilograms})"
        )
