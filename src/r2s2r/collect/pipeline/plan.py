"""Expand "which task, how many episodes" into a fixed list of episode specs. The collection
processes only execute the list; they decide nothing."""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import subprocess
from pathlib import Path

from r2s2r.collect.experts.context import EpisodeSpec
from r2s2r.simulators.isaac.assets.registry import asset_root, manifest_path

from .store import RunStore, write_json

# The git state is read from the folder of the code.
CODE_DIR = Path(__file__).resolve().parent


def config_snapshot(cfg) -> dict:
    """A serializable snapshot of the task config. Asset paths in the config are under the asset
    root; the snapshot drops that prefix, so another machine gives the same content. The root is the
    one the registry uses now (``asset_root()``), the one the paths in ``cfg`` were built from."""
    text = json.dumps(cfg.to_dict(), sort_keys=True, default=str, ensure_ascii=False)
    snapshot = json.loads(text.replace(str(asset_root()) + "/", ""))
    # The asset manifest holds the hash of every asset file: when a scene or object file changes, the
    # config hash changes too, so an old run never mixes in new assets.
    snapshot["asset_manifest_sha256"] = hashlib.sha256(manifest_path().read_bytes()).hexdigest()
    return snapshot


def config_hash(cfg) -> str:
    """Fingerprint of the task config. When the config changes (ranges, rates, success parameters
    and so on) a new run folder should be used."""
    text = json.dumps(config_snapshot(cfg), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def spec_seed(task: str, base_seed: int, index: int) -> int:
    digest = hashlib.sha256(f"{task}:{base_seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def variant_grid(variation: dict, only: dict) -> list[dict]:
    """Every combination of the variant values; `only` restricts some keys to the given values."""
    choices = {}
    for key, values in variation.items():
        allowed = tuple(values)
        if key in only:
            unknown = set(only[key]) - set(allowed)
            if unknown:
                raise ValueError(
                    f"variant {key} has no value {sorted(map(str, unknown))}; choose from {allowed}"
                )
            allowed = tuple(v for v in allowed if v in only[key])
        choices[key] = allowed
    unknown_keys = set(only) - set(variation)
    if unknown_keys:
        raise ValueError(
            f"the task has no variant key {sorted(unknown_keys)}; choose from {sorted(variation)}"
        )
    return [
        dict(zip(choices, combo, strict=False)) for combo in itertools.product(*choices.values())
    ]


def make_specs(
    task_cls: type, count: int, seed: int = 0, only: dict | None = None
) -> tuple[list[EpisodeSpec], str]:
    """Take `count` specs evenly from the variant combinations: shuffle all combinations, then cycle
    through them, so the counts of any two combinations differ by at most 1.

    task_cls is the task config class: the entry point looks it up in the registry by name and passes
    it in; the task name is task_cls.task_name.
    """
    task = task_cls.task_name
    cfg = task_cls()
    grid = variant_grid(cfg.variation, only or {})
    random.Random(f"{task}:{seed}:grid").shuffle(grid)
    digest = config_hash(cfg)
    specs = [
        EpisodeSpec(
            episode_id=f"ep_{index:06d}",
            task=task,
            seed=spec_seed(task, seed, index),
            variant=grid[index % len(grid)],
            config_hash=digest,
        )
        for index in range(count)
    ]
    return specs, digest


def parse_only(items: list[str], variation: dict) -> dict:
    """key=v1,v2 from the command line -> {key: (v1, v2)}, converted to the type of that key's values."""
    only = {}
    for item in items or []:
        key, _, text = item.partition("=")
        if key not in variation or not text:
            raise ValueError(
                f"write --only as key=value1,value2; available keys: {sorted(variation)}"
            )
        kind = type(variation[key][0])
        only[key] = tuple(kind(value) for value in text.split(","))
    return only


def _git_state(root: Path) -> dict:
    """The current commit, and whether the working tree has uncommitted changes (then the commit does
    not fully describe the code of this collection)."""

    def git(*args):
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    status = git("status", "--porcelain")
    return {
        "code_commit": git("rev-parse", "HEAD") or "",
        "code_dirty": bool(status) if status is not None else None,
    }


def plan(run_dir: Path, task_cls: type, count: int, seed: int, only_items: list[str]) -> None:
    store = RunStore(run_dir)
    if store.plan_path.exists():
        raise FileExistsError(
            f"{run_dir} already has a plan. Use a new run folder for another config or count"
        )
    task = task_cls.task_name
    cfg = task_cls()
    only = parse_only(only_items, cfg.variation)
    specs, digest = make_specs(task_cls, count, seed, only)
    run_dir.mkdir(parents=True, exist_ok=True)
    store.specs_path.write_text("".join(spec.to_json() + "\n" for spec in specs), encoding="utf-8")
    write_json(
        store.plan_path,
        dict(
            task=task,
            count=count,
            seed=seed,
            only={k: list(v) for k, v in only.items()},
            config_hash=digest,
            control_hz=cfg.control_hz,
            physics_hz=cfg.physics_hz,
            interp_hz=cfg.interp_hz,
            **_git_state(CODE_DIR),
            config=config_snapshot(cfg),
        ),
    )
    print(f"wrote {len(specs)} episode specs: {store.specs_path} (config hash {digest})")


def assert_same_config(plan_record: dict, task_cls: type) -> None:
    """The task config at collection time must equal the one at planning time, or one run would mix
    data of two configs."""
    current = config_hash(task_cls())
    if current != plan_record["config_hash"]:
        raise RuntimeError(
            f"the task config changed after planning (planned with {plan_record['config_hash']}, now {current}). "
            "Plan again in a new run folder for the new config"
        )
