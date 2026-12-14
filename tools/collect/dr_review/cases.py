"""Review cases: each case is "which randomization terms are on + which env.cfg.dr fields change".
No simulator.

The original 41 review groups use the fixed seed 6900.
Added: camera-sweep, which turns on the camera extrinsics perturbation for several episode indices
to check that no image is blocked.
The sampled values of each group are compared item by item with reference/sampled_values.json; see
compare.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SEED = 6900
ITEM = "Capture_RI_023"
TEXTURES = (
    "gray_laminate",
    "natural_maple",
    "sand_composite",
    "pale_slate",
    "soft_gray",
    "white_oak",
)
LIGHTS = ("original", "neutral", "warm_left", "cool_right")
ALL_TERMS = ("layout", "appearance", "camera", "sensor", "mass", "contact", "com")
PHYSICS_TERMS = ("mass", "contact", "com")


@dataclass(frozen=True)
class Case:
    id: str
    title: str
    terms: tuple = ()
    settings: dict = field(default_factory=dict)
    episode: int = 0
    repeat_of: str = ""  # same-seed repeat: the result must equal this case exactly


def partner_cases() -> list[Case]:
    cases = [Case("baseline", "fixed wood grain / original calibration")]
    for name in TEXTURES:
        cases.append(
            Case(
                f"texture-{name}",
                f"table {name}",
                ("appearance",),
                {"appearance_parts": ("texture",), "texture": name},
            )
        )
    for name in LIGHTS:
        cases.append(
            Case(
                f"light-{name}",
                f"lighting {name}",
                ("appearance",),
                {"appearance_parts": ("light",), "lighting": name},
            )
        )
    for count in range(4):
        cases.append(
            Case(
                f"decor-{count}",
                f"{count} background props",
                ("appearance",),
                {"appearance_parts": ("decor",), "decor_count": count},
            )
        )
    cases += [
        Case(
            "strong-light",
            "strong lighting",
            ("appearance",),
            {"appearance_parts": ("light", "strong_light")},
        ),
        Case(
            "strong-surface",
            "strong table / walls",
            ("appearance",),
            {"appearance_parts": ("texture", "surface")},
        ),
        Case(
            "strong-combined",
            "strong lighting + strong surfaces",
            ("appearance",),
            {"appearance_parts": ("texture", "light", "strong_light", "surface")},
        ),
        Case("sensor-main", "exposure / white balance / noise", ("sensor",)),
    ]
    for index in range(10):  # wide-area layouts: one group for each of 10 episode indices
        cases.append(
            Case(f"layout-{index}", f"wide-area layout {index}", ("layout",), episode=index)
        )
    cases += [
        Case(
            "camera-extrinsics",
            "camera extrinsics error",
            ("camera",),
            {"camera_components": ("extrinsics",)},
        ),
        Case(
            "camera-intrinsics",
            "camera focal length / principal point error",
            ("camera",),
            {"camera_components": ("intrinsics",)},
        ),
        Case("sensor-extra", "light blur / JPEG", ("sensor",), {"sensor_additional": True}),
        Case("mass", "object mass / proportional inertia", ("mass",)),
        Case("contact", "object friction / restitution", ("contact",)),
        Case("com", "object centre-of-mass offset", ("com",)),
        Case(
            "combined",
            "all terms combined",
            ALL_TERMS,
            {"sensor_additional": True, "camera_components": ("extrinsics",)},
        ),
        Case("baseline-repeat", "restored after turning everything off", repeat_of="baseline"),
    ]
    by_id = {case.id: case for case in cases}
    for name in ("mass", "contact", "com", "camera-extrinsics"):
        source = by_id[name]
        cases.append(
            Case(
                f"{name}-repeat",
                source.title + " / same-seed repeat",
                source.terms,
                dict(source.settings),
                repeat_of=name,
            )
        )
    return cases


def camera_sweep(count: int) -> list[Case]:
    """Camera intrinsics and extrinsics perturbation for `count` episode indices: are all three
    images fine?"""
    return [
        Case(
            f"camera-sweep-{episode:03d}",
            f"camera perturbation spot check, episode {episode}",
            ("camera",),
            {"camera_components": ("extrinsics", "intrinsics")},
            episode=episode,
        )
        for episode in range(count)
    ]


QUICK = ("baseline", "combined", "baseline-repeat")
