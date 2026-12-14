"""Domain randomization review: enable the randomization terms group by group in simulation, render
the three cameras, read the physics back, then run the checks of compare.py.

    tools/collect/isaac.sh tools/collect/dr_review/review.py [--out runs/dr_review] [--quick] [--sweep 20] [--only CASE_ID ...]
    tools/collect/isaac.sh tools/collect/dr_review/review.py --update-reference   # after an intended randomization change: rewrite the reference

No expert and no physics stepping: each group resets once and renders the scene at rest after reset.
Output (runs/dr_review/ by default, not in git):
    images/<case>-<camera>.jpg   the three camera images of each group (image perturbations applied)
    sheet.jpg                    thumbnails of all cases, one row per group: head | left wrist | right wrist
    review.json                  per group: settings, sampled randomization values, physics readback, image statistics
    checks.json                  the results of compare.py
Exit code 0 when every check passes, else 1. See docs/collect/maintenance.md.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # the repository root, for tools.collect.dr_review

WARMUP_RENDERS = 16  # renders after reset before reading images, so lighting and denoising settle


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=Path("runs/dr_review"))
    parser.add_argument(
        "--quick",
        action="store_true",
        help="run only the baseline, combined and baseline-repeat cases",
    )
    parser.add_argument(
        "--sweep",
        type=int,
        default=20,
        help="number of camera perturbation spot checks; 0 for none",
    )
    parser.add_argument(
        "--only", nargs="*", default=[], help="run only these cases (baseline always runs)"
    )
    parser.add_argument(
        "--update-reference",
        action="store_true",
        help="rewrite the reference reference/sampled_values.json with this run; after an intended randomization change, with all cases",
    )
    return parser.parse_args()


def plain(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (tuple, set)):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot write to JSON: {type(value)}")


def select_cases(args):
    from tools.collect.dr_review.cases import QUICK, camera_sweep, partner_cases

    cases = partner_cases()
    if args.quick:
        cases = [case for case in cases if case.id in QUICK]
    if args.only:
        wanted = set(args.only) | {"baseline"}
        for case in cases:
            if case.repeat_of and case.id in wanted:
                wanted.add(case.repeat_of)
        cases = [case for case in cases if case.id in wanted]
    return cases + ([] if args.quick or args.only else camera_sweep(args.sweep))


def run(args) -> int:
    if args.update_reference and (args.quick or args.only):
        raise SystemExit(
            "--update-reference needs every case; it cannot be combined with --quick or --only"
        )
    import numpy as np
    from PIL import Image, ImageDraw
    from tools.collect.dr_review import compare
    from tools.collect.dr_review.cases import ITEM, SEED

    from r2s2r.collect.pipeline.physics import build_env
    from r2s2r.collect.pipeline.render import capture
    from r2s2r.simulators.isaac.assets.robots.piper_dual.mdp import transform_rgb
    from r2s2r.simulators.isaac.common.mdp import state
    from r2s2r.tasks.registry import get_task

    out = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    cases = select_cases(args)
    env = build_env(get_task("pick_place_basket_train"), {"sku": ITEM}, "render")
    defaults = copy.deepcopy(env.cfg.dr)
    native = {
        name: env.event_manager.get_term_cfg(name)
        for name in ("mass", "com")
        if name in env.event_manager.active_terms.get("reset", [])
    }
    native_defaults = {name: copy.deepcopy(term.params) for name, term in native.items()}
    records, baseline_images, sheet_rows = [], {}, []
    started = time.monotonic()
    try:
        for index, case in enumerate(cases):
            env.cfg.dr = copy.deepcopy(defaults)
            dr = env.cfg.dr
            dr.seed, dr.episode, dr.attempt = SEED, case.episode, 0
            dr.active_terms = tuple(case.terms)
            for key, value in case.settings.items():
                if not hasattr(dr, key):
                    raise AttributeError(
                        f"case {case.id}: the task's randomization config (env.cfg.dr) has no field {key}"
                    )
                setattr(dr, key, value)
            # Mass and centre of mass are native Isaac Lab terms without an active_terms switch: when
            # disabled, their ranges collapse to the identity.
            if "mass" in native:
                native["mass"].params = dict(native_defaults["mass"])
                if "mass" not in case.terms:
                    native["mass"].params["mass_distribution_params"] = (1.0, 1.0)
            if "com" in native:
                native["com"].params = dict(native_defaults["com"])
                if "com" not in case.terms:
                    native["com"].params["com_range"] = dict.fromkeys("xyz", (0.0, 0.0))
            env.dr_report = {}
            env.reset(seed=SEED)
            physics = state.object_physics(env, "target")
            images = capture(env, WARMUP_RENDERS)
            profiles = getattr(env, "sensor_profiles", {}) or {}
            stats, mae, files = {}, {}, {}
            for name, rgb in images.items():
                if name in profiles:
                    rgb = transform_rgb(rgb, profiles[name], 0)
                if case.id == "baseline":
                    baseline_images[name] = rgb.astype(np.float32)
                stats[name] = float(rgb.std())
                mae[name] = float(np.abs(rgb.astype(np.float32) - baseline_images[name]).mean())
                files[name] = f"images/{case.id}-{name}.jpg"
                Image.fromarray(rgb).save(out / files[name], quality=88)
                images[name] = rgb
            row = np.hstack(
                [images[name][::4, ::4] for name in ("top", "left_wrist", "right_wrist")]
            )
            tile = Image.fromarray(np.ascontiguousarray(row))
            ImageDraw.Draw(tile).text((4, 2), case.id, fill=(255, 255, 0))
            sheet_rows.append(np.asarray(tile))
            report = {
                key: env.dr_report.get(key) for key in ("layout", "appearance", "camera", "sensor")
            }
            records.append(
                {
                    "id": case.id,
                    "title": case.title,
                    "terms": list(case.terms),
                    "settings": case.settings,
                    "episode": case.episode,
                    "repeat_of": case.repeat_of,
                    "report": report,
                    "physics": physics,
                    "image_std": stats,
                    "pixel_mae": mae,
                    "images": files,
                }
            )
            print(
                f"[review] {index + 1}/{len(cases)} {case.id}  std={ {k: round(v, 1) for k, v in stats.items()} }"
                f"  mae={ {k: round(v, 1) for k, v in mae.items()} }",
                flush=True,
            )
    finally:
        env.cfg.dr = defaults
    Image.fromarray(np.vstack(sheet_rows)).save(out / "sheet.jpg", quality=85)
    payload = {
        "seed": SEED,
        "item": ITEM,
        "isaac": {"sim": _isaac_version()},
        "wall_s": time.monotonic() - started,
        "cases": records,
    }
    (out / "review.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1, default=plain) + "\n"
    )
    print(
        f"[review] {len(records)} groups in {payload['wall_s']:.0f} s; output in {out}", flush=True
    )
    if args.update_reference:
        # First only the self-consistency checks (images, ranges, repeats, restore). If any fails the
        # reference is left alone, so a bad result never becomes the future baseline.
        results = compare.run_checks(json.loads((out / "review.json").read_text()), None)
        failed = compare.summarize(results)
        if failed:
            (out / "checks.json").write_text(
                json.dumps(results, ensure_ascii=False, indent=1) + "\n"
            )
            print(
                "[review] the self-consistency checks did not all pass; the reference was not updated",
                flush=True,
            )
            return failed
        compare.write_reference(out)
    return compare.main(out)


def _isaac_version() -> str:
    try:
        return Path("/isaac-sim/VERSION").read_text().strip()
    except OSError:
        return ""


def main() -> None:
    args = parse_args()
    from isaaclab.app import AppLauncher

    _app = AppLauncher(enable_cameras=True).app
    try:
        failed = run(args)
    except BaseException:
        traceback.print_exc()
        failed = 1
    # Closing the simulation app ends the process and swallows the exit code, so print first and
    # then exit with the result.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1 if failed else 0)


if __name__ == "__main__":
    main()
