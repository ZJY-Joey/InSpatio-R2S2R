"""Physics randomization: per-entity builders for mass, center-of-mass and friction event terms.

Tasks write them in their own EventsCfg, e.g.:
    mass = mass_term("target", scale=(0.9, 1.1))
    contact = contact_term("contact", "target", friction_scale=(0.7, 1.4), restitution=(0.0, 0.15))
Mass, inertia, center of mass and friction all start from the values the asset authored, so every
object keeps its own values at the centre of its range.
Mass and center of mass use Isaac Lab native terms directly: once registered they sample on every
reset regardless of active_terms; to disable, do not register them.
"""

import torch
import warp as wp
from isaaclab.envs import mdp as native
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

from .base import report, rng_for


def mass_term(entity: str, scale: tuple = (0.9, 1.1)) -> EventTermCfg:
    """Multiply mass by a factor within the scale range; inertia is scaled proportionally."""
    return EventTermCfg(
        func=native.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(entity),
            "mass_distribution_params": scale,
            "operation": "scale",
            "recompute_inertia": True,
        },
    )


def com_term(entity: str, offset_m: float = 0.001) -> EventTermCfg:
    """Offset the center of mass by +/-offset_m on each of the three axes."""
    return EventTermCfg(
        func=native.randomize_rigid_body_com,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(entity),
            "com_range": dict.fromkeys("xyz", (-offset_m, offset_m)),
        },
    )


def contact_term(term: str, entity: str, friction_scale: tuple, restitution: tuple) -> EventTermCfg:
    """Friction and restitution of one entity.

    friction_scale: range of the factor on the static and dynamic friction the asset authored.
    restitution: range of the restitution itself. An absolute range, because assets may author 0.
    term must equal this term's field name in EventsCfg; the event uses it to find itself in
    active_terms and to name its random stream and its record.
    """
    return EventTermCfg(
        func=ContactRandomization,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(entity),
            "friction_scale": friction_scale,
            "restitution_range": restitution,
            "term": term,
        },
    )


class ContactRandomization(ManagerTermBase):
    """Contact material of one entity, scaled from the values the asset authored.

    Each reset draws one friction factor and one restitution per environment from the term's own
    random stream (seed, episode, term name), multiplies the authored static and dynamic friction by
    the factor and writes the result to every collision shape of the entity: the whole body has one
    material, and static and dynamic friction keep the ratio the asset gave them. The draw is
    recorded under the term's name. When the term is not enabled, the authored values are written
    back.

    Isaac Lab's native material term is not used: it samples absolute values, ignoring the asset's
    own, and gives every collision shape of a body a different material.
    Verified only on the PhysX backend.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if env.sim.physics_manager.__name__ != "PhysxManager":
            raise RuntimeError(
                "ContactRandomization is only verified on the Isaac Sim PhysX backend"
            )
        term = cfg.params["term"]
        if getattr(env.cfg.events, term, None) is None:
            raise ValueError(
                f"friction randomization term={term!r} is not a field name in EventsCfg; "
                "they must match"
            )
        low, high = cfg.params["friction_scale"]
        if not 0.0 < low <= high:
            raise ValueError(f"{term}: friction_scale must be 0 < low <= high, got {(low, high)}")
        low, high = cfg.params["restitution_range"]
        if not 0.0 <= low <= high <= 1.0:
            raise ValueError(
                f"{term}: restitution_range must be 0 <= low <= high <= 1, got {(low, high)}"
            )
        self.asset = env.scene[cfg.params["asset_cfg"].name]
        # (environments, shapes, 3): static friction, dynamic friction, restitution.
        self._authored = wp.to_torch(self.asset.root_view.get_material_properties()).clone()

    def __call__(self, env, env_ids, asset_cfg, friction_scale, restitution_range, term):
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(env.num_envs, dtype=torch.int32)
        else:
            ids = env_ids.cpu().to(torch.int32)
        materials = self._authored.clone()
        if term in env.cfg.dr.active_terms:
            rows = []
            for index in ids.tolist():
                rng = rng_for(env, term, index)
                scale = rng.uniform(*friction_scale)
                restitution = rng.uniform(*restitution_range)
                materials[index, :, :2] *= scale
                # PhysX stores the stiffness of a compliant contact as a negative restitution;
                # such shapes keep it.
                authored = self._authored[index, :, 2]
                materials[index, :, 2] = torch.where(
                    authored < 0.0, authored, torch.full_like(authored, restitution)
                )
                rows.append({"friction_scale": scale, "restitution": restitution})
            report(env, term, rows)
        self.asset.root_view.set_material_properties(
            wp.from_torch(materials, dtype=wp.float32), wp.from_torch(ids, dtype=wp.int32)
        )
