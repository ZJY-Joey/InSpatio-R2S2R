"""Camera imaging perturbation: exposure, white-balance gain, noise, blur, JPEG.

The reset event only samples a recipe per camera; pixels are actually changed by transform_rgb,
which the render phase calls before writing images. State, actions, and timestamps are unaffected.
Ranges live in robot_cfg.CameraRandomizationCfg; tasks may override them.

On 2026-12-02 the RNG
stream names left over from the old code were switched to the unified naming; distributions are
unchanged, but the concrete exposure, gain, blur, and JPEG quality values drawn for a given seed
differ from before.
"""

from io import BytesIO

import numpy as np

from r2s2r.simulators.isaac.assets.robots.piper_dual.robot_cfg import CAMERAS
from r2s2r.simulators.isaac.common.mdp.events.base import report, rng_for, seed_for

# Exposure and gain act on linear intensity, but images are gamma-encoded, so the factors are
# applied raised to the power 1/2.2.
SENSOR_GAMMA = 2.2


def sample_sensor(env, env_ids):
    """Reset event: draw one imaging recipe per camera and store it in env.sensor_profiles.

    Each camera has its own RNG stream "sensor:<camera name>", drawing exposure then the three
    channel gains; when sensor_additional is on, blur and JPEG quality are drawn as well.
    """
    dr = env.cfg.dr
    if "sensor" not in dr.active_terms:
        env.sensor_profiles = {}
        report(env, "sensor", {})
        return
    noise_seed = seed_for(dr.seed, dr.episode, "sensor")  # per-frame noise seed; see sensor_frame
    profiles = {}
    for index, name in enumerate(CAMERAS):
        rng = rng_for(env, "sensor:" + name)
        profiles[name] = {
            "seed": noise_seed,
            "stream": index,
            "ev": rng.uniform(-dr.sensor_ev, dr.sensor_ev),
            "gain_rgb": [rng.uniform(1 - dr.sensor_gain, 1 + dr.sensor_gain) for _ in range(3)],
            "noise_dn": dr.sensor_noise_dn,
            "model": "bounded_synthetic_rgb_stress",
            "blur_sigma_px": rng.uniform(*dr.blur_sigma_px) if dr.sensor_additional else 0.0,
            "jpeg_quality": rng.randint(*dr.jpeg_quality) if dr.sensor_additional else 100,
        }
    env.sensor_profiles = profiles
    report(env, "sensor", profiles)


def transform_rgb(rgb: np.ndarray, profile: dict, frame: int) -> np.ndarray:
    """Apply this camera's imaging recipe to one uint8 RGB frame; frame sets its noise seed."""
    from PIL import Image, ImageFilter

    image = Image.fromarray(sensor_frame(rgb, profile, frame))
    if profile.get("blur_sigma_px", 0):
        image = image.filter(ImageFilter.GaussianBlur(profile["blur_sigma_px"]))
    if profile.get("jpeg_quality", 100) < 100:
        stream = BytesIO()
        image.save(stream, format="JPEG", quality=profile["jpeg_quality"])
        stream.seek(0)
        image = Image.open(stream)
        image.load()
    return np.asarray(image).copy()


def sensor_frame(rgb: np.ndarray, profile: dict, frame: int) -> np.ndarray:
    """Apply exposure, per-channel gain, and Gaussian noise to one uint8 RGB frame. Noise is keyed
    by (seed, camera index, frame index): different per frame and reproducible."""
    gain = np.asarray(profile["gain_rgb"], dtype=np.float32) * 2.0 ** profile["ev"]
    levels = np.arange(256, dtype=np.float32)[:, None] / 255.0
    lut = np.minimum(levels * gain ** (1 / SENSOR_GAMMA), 1.0) * 255.0
    image = lut[rgb, np.arange(3)]
    rng = np.random.default_rng(np.random.SeedSequence([profile["seed"], profile["stream"], frame]))
    noise = rng.standard_normal(image.shape, dtype=np.float32) * profile["noise_dn"]
    return np.clip(image + noise, 0, 255).astype(np.uint8)
