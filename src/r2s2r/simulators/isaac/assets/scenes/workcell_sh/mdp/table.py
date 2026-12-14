"""Contact material of the table.

The table collider of scene.usdc binds no physics material, so on its own it gets the simulator's
default (static 0.5, dynamic 0.5, restitution 0), a value nobody chose. bind_table_material binds
the material of scene_cfg.TABLE_CONTACT once, when the environment is built and before physics
starts. A scene file that binds a physics material to the table itself keeps it: the asset wins.

Tasks register it in their own EventsCfg:
    table_contact = scene_mdp.table_contact_term()
The values are in the term's parameters, so they are part of the task's config snapshot. The
material in effect and where it came from are in every episode's record under "table_contact".
The table's friction is fixed, not randomized.
"""

import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg

from r2s2r.simulators.isaac.assets.scenes.workcell_sh.scene_cfg import (
    TABLE_COLLIDER,
    TABLE_CONTACT,
)
from r2s2r.simulators.isaac.common.mdp.events.base import report_fixed, workcell_roots

TABLE_MATERIAL = "/Looks/TablePhysics"  # the material this event creates, under the scene root


def table_contact_term(**overrides) -> EventTermCfg:
    """The event term that gives the table its contact material. overrides replace single values of
    scene_cfg.TABLE_CONTACT (static_friction, dynamic_friction, restitution)."""
    unknown = set(overrides) - set(TABLE_CONTACT)
    if unknown:
        raise TypeError(f"table_contact_term has no value {sorted(unknown)}")
    return EventTermCfg(
        func=bind_table_material, mode="prestartup", params={**TABLE_CONTACT, **overrides}
    )


def bind_table_material(env, env_ids, static_friction, dynamic_friction, restitution):
    """Bind a physics material to the table collider of every environment, unless the scene file
    already binds one."""
    import omni.usd
    from pxr import UsdPhysics, UsdShade

    stage = omni.usd.get_context().get_stage()
    rows = []
    for _, root in workcell_roots(env, None):
        table = stage.GetPrimAtPath(root + TABLE_COLLIDER)
        if not table.IsValid():
            raise RuntimeError(f"the scene has no table collider {root + TABLE_COLLIDER}")
        # The material PhysX resolves for the collider: a binding for the physics purpose, else the
        # all-purpose binding, when that material carries physics values.
        bound, _ = UsdShade.MaterialBindingAPI(table).ComputeBoundMaterial("physics")
        if bound and bound.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            api = UsdPhysics.MaterialAPI(bound.GetPrim())
            rows.append(
                {
                    "static_friction": round(float(api.GetStaticFrictionAttr().Get()), 6),
                    "dynamic_friction": round(float(api.GetDynamicFrictionAttr().Get()), 6),
                    "restitution": round(float(api.GetRestitutionAttr().Get() or 0.0), 6),
                    "source": "scene file",
                }
            )
            continue
        cfg = sim_utils.RigidBodyMaterialCfg(
            static_friction=static_friction,
            dynamic_friction=dynamic_friction,
            restitution=restitution,
        )
        cfg.func(root + TABLE_MATERIAL, cfg)
        sim_utils.bind_physics_material(root + TABLE_COLLIDER, root + TABLE_MATERIAL)
        rows.append(
            {
                "static_friction": float(static_friction),
                "dynamic_friction": float(dynamic_friction),
                "restitution": float(restitution),
                "source": "scene config",
            }
        )
    report_fixed(env, "table_contact", rows)
