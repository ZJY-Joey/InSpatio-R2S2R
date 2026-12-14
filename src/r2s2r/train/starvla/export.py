"""Turn the checkpoints of a StarVLA training run into policy packages
(``r2s2r.policies.starvla.package``).

With ``for_sharing=True`` the exporter writes a separate package for review. It omits the run
metadata and tokenizer, limits the config and statistics to serving inputs and hashes the weights.

``export`` picks checkpoints of a run (``select``) and writes one package for each, next to
the run in ``<run>.packages/<run>-s<step>`` (``<run>-final`` for the final model). A package
already there for the same checkpoint is left as it is, so exporting again only adds the
checkpoints saved since. ``export_package`` writes one package; ``add_digest`` adds the weights'
SHA-256 to the card of an existing package.

For an internal package, the weights of a ``.safetensors`` checkpoint are not rewritten: the package's
``checkpoints/model.safetensors`` is a hard link to the checkpoint file, so a package costs no
space for its weights and deleting either name leaves the other intact; across file systems it is
a copy. A ``.pt`` checkpoint is loaded by StarVLA and written as safetensors. The card records how
the training examples were built (``training_setup``) and where the policy comes from: the
dataset of the view, the checkpoint, its step and the versions of this package and of StarVLA.
Computing the SHA-256 of the weights reads all of them (about a minute for π0.5 on network
storage), so it is done only on request (``digest=True``). torch, safetensors and StarVLA are
imported only inside ``starvla_to_safetensors``, PyYAML only inside the functions that read a
run's configuration.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import r2s2r
from r2s2r.policies.starvla import data_config, package
from r2s2r.train.sharing import check_settings, check_tensor_name, check_vector, sharing_model_id
from r2s2r.train.starvla import view

log = logging.getLogger(__name__)
# What StarVLA's LeRobot loader does when the training config does not say (at the pinned
# commit): it resizes every image to 224 x 224 and gives the model no state.
DEFAULT_IMAGE_SIZE = 224
DEFAULT_INCLUDE_STATE = False
# The files of a run that StarVLA's trainer writes (at the pinned commit), by save_format.
STEP_CHECKPOINT = re.compile(r"steps_(\d+)_(?:model\.safetensors|pytorch_model\.pt)")
FINAL_CHECKPOINTS = ("final_model/model.safetensors", "final_model/pytorch_model.pt")
FINAL = "final"
PACKAGES_SUFFIX = ".packages"


def starvla_to_safetensors(checkpoint: Path, destination: Path) -> tuple[str, int]:
    """Load ``checkpoint`` (``.pt`` or ``.safetensors`` inside a StarVLA run) with StarVLA and
    write its weights to ``destination``. Returns the framework name of the run and the number
    of steps its model predicts per chunk."""
    from safetensors.torch import save_file
    from starVLA.model.framework.base_framework import baseframework

    data_config.register()
    model = baseframework.from_pretrained(str(checkpoint))
    tensors = {
        key: value.detach().contiguous().clone() for key, value in model.state_dict().items()
    }
    save_file(tensors, str(destination), metadata={"format": "pt"})
    return type(model).__name__, int(model.action_horizon)


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate field in safetensors header")
    return fields


def _check_shared_tensors(header: dict[str, Any], payload_size: int) -> int:
    """Validate tensor descriptors and exact payload coverage without loading the weights."""
    if not isinstance(header, dict):
        raise ValueError("invalid safetensors header")
    if header.get("__metadata__", {}) not in ({}, {"format": "pt"}):
        raise ValueError("--for-sharing refuses extra safetensors metadata. Review it separately.")
    widths = {
        4: ("F4",),
        6: ("F6_E2M3", "F6_E3M2"),
        8: ("BOOL", "U8", "I8", "F8_E4M3", "F8_E5M2", "F8_E8M0", "F8_E4M3FNUZ", "F8_E5M2FNUZ"),
        16: ("U16", "I16", "F16", "BF16"),
        32: ("U32", "I32", "F32"),
        64: ("U64", "I64", "F64", "C64"),
    }
    bits = {dtype: width for width, dtypes in widths.items() for dtype in dtypes}
    ranges = []
    for name, descriptor in header.items():
        if name == "__metadata__":
            continue
        check_tensor_name(name)
        if not isinstance(descriptor, dict) or set(descriptor) != {
            "dtype",
            "shape",
            "data_offsets",
        }:
            raise ValueError("unexpected safetensors descriptor fields")
        shape, dtype, offsets = descriptor["shape"], descriptor["dtype"], descriptor["data_offsets"]
        if (
            not isinstance(dtype, str)
            or dtype not in bits
            or not isinstance(shape, list)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(n) is not int or n < 0 for n in (*shape, *offsets))
        ):
            raise ValueError("invalid safetensors dtype, shape or offsets")
        start, end = offsets
        if (end - start) * 8 != math.prod(shape) * bits[dtype]:
            raise ValueError("safetensors shape and dtype do not match the stored length")
        ranges.append((start, end))
    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            raise ValueError("safetensors payload contains a gap or overlap")
        cursor = end
    if not ranges or cursor != payload_size:
        raise ValueError("safetensors payload is missing, truncated or has trailing data")
    return len(ranges)


def check_safetensors(path: Path, *, for_sharing: bool = False) -> int:
    """The number of tensors in a safetensors file, read from its header alone. Raises
    ValueError for a file that is not safetensors or holds no tensor (a partly written file)."""
    try:
        with path.open("rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            if length > (100_000_000 if for_sharing else 100 * 2**20):
                raise ValueError("header too large")
            raw = stream.read(length)
            if for_sharing:
                if not raw.startswith(b"{") or len(raw) != length:
                    raise ValueError("invalid safetensors header")
                header = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
            else:
                header = json.loads(raw)
        size = path.stat().st_size
    except (OSError, struct.error, ValueError) as error:
        raise ValueError(f"{path} is not a readable safetensors file: {error}") from error
    if for_sharing:
        return _check_shared_tensors(header, size - 8 - length)
    tensors = {key: value for key, value in header.items() if key != "__metadata__"}
    end = max((int(value["data_offsets"][1]) for value in tensors.values()), default=0)
    if not tensors or size < 8 + length + end:
        raise ValueError(f"{path} holds no tensors or is shorter than its header says")
    return len(tensors)


def check_run(run: Path) -> dict[str, Any]:
    """Raise ValueError unless ``run`` is a training run on the dual-PiPER data mix; returns its
    ``config.yaml``.

    StarVLA records the mix in the run's ``config.yaml`` (``datasets.vla_data.data_mix``), where
    its own normalisation looks it up. ``dataset_statistics.json`` cannot tell: its entries are
    named after the embodiment tag (``new_embodiment`` for this data config), not after the data
    config. The policy server takes the entry without being told its name, so there must be one.
    """
    import yaml

    for name in (package.CONFIG_FILE, package.STATISTICS_FILE):
        if not (run / name).is_file():
            raise FileNotFoundError(f"{run / name} is missing: is {run} a StarVLA run?")
    try:
        config = yaml.safe_load((run / package.CONFIG_FILE).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{run / package.CONFIG_FILE} is not valid YAML: {error}") from error
    try:
        data_mix = config["datasets"]["vla_data"]["data_mix"]
    except (KeyError, TypeError):
        data_mix = None
    if data_mix != data_config.ROBOT_TYPE:
        raise ValueError(
            f"{run.name} was not trained on {data_config.ROBOT_TYPE}: "
            f"datasets.vla_data.data_mix in its {package.CONFIG_FILE} is {data_mix!r}"
        )
    statistics = json.loads((run / package.STATISTICS_FILE).read_text(encoding="utf-8"))
    if not isinstance(statistics, dict) or len(statistics) != 1:
        found = sorted(statistics) if isinstance(statistics, dict) else type(statistics).__name__
        raise ValueError(
            f"{run.name}: {package.STATISTICS_FILE} must hold the statistics of one embodiment, "
            f"found {found}"
        )
    return config


def _get(config: dict[str, Any], dotted: str) -> Any:
    value: Any = config
    for key in dotted.split("."):
        value = value.get(key) if isinstance(value, dict) else None
    return value


def framework_and_horizon(config: dict[str, Any]) -> tuple[str, int | None]:
    """The framework a run trained and the chunk length its model predicts, from its
    ``config.yaml``. Each StarVLA framework reads the chunk length under its own name (at the
    pinned commit): π0 and π0.5 ``framework.action_horizon``, ACT ``framework.chunk_size``, the
    others ``framework.action_model.action_horizon`` (``r2s2r.train.starvla.cli.HORIZON_KEYS``).
    ``None`` when the config does not say. The policy server checks the chunk length of the model
    it builds against the card again."""
    name = _get(config, "framework.name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"{package.CONFIG_FILE} names no framework (framework.name)")
    if name.upper() in {"PI0", "PI05"}:
        key = "framework.action_horizon"
    elif name.upper() == "ACT":
        key = "framework.chunk_size"
    else:
        key = "framework.action_model.action_horizon"
    horizon = _get(config, key)
    return name, horizon if type(horizon) is int else None


def tokenizer_of(config: dict[str, Any]) -> Path | None:
    """The tokenizer file a run's ``config.yaml`` names (π0 and π0.5 have one), if it is on this
    machine. Without it the package still names the training machine's path, and the server
    needs ``--config-override`` wherever that path does not exist."""
    value = _get(config, package.TOKENIZER_KEY)
    if not value:
        return None
    path = Path(str(value))
    if not path.is_file():
        log.warning(
            "the tokenizer %s is not on this machine: the package will not hold it; serve it "
            "with --config-override %s=<path>",
            path,
            package.TOKENIZER_KEY,
        )
        return None
    return path


def training_setup(run: Path) -> dict[str, Any]:
    """How the data loader of ``run`` built the training examples, for ``package.make_card``:
    ``image_size`` (width, height), ``include_state``, and ``view_root``, the folder the run read
    its data from. All are ``None`` when the run has no ``config.full.yaml``.

    The run's ``config.yaml`` cannot tell: StarVLA writes there only the settings its main
    process read, and these are read by the data-loader workers. ``config.full.yaml`` is the
    whole configuration, written once when training starts.
    """
    import yaml

    path = run / package.FULL_CONFIG_FILE
    setup: dict[str, Any] = {"image_size": None, "include_state": None, "view_root": None}
    if not path.is_file():
        log.warning(
            "%s has no %s: the card will not say what image size the policy was trained on or "
            "whether it takes the state, and the server will not check requests against them",
            run,
            package.FULL_CONFIG_FILE,
        )
        return setup
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))["datasets"]["vla_data"]
        size = data.get("image_size", DEFAULT_IMAGE_SIZE)
        width, height = (size, size) if isinstance(size, int) else size
        setup["image_size"] = (int(width), int(height))
    except (yaml.YAMLError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"{path}: cannot read datasets.vla_data.image_size: {error}") from error
    # StarVLA's own test: anything but false or "False" turns the state on.
    setup["include_state"] = data.get("include_state", DEFAULT_INCLUDE_STATE) not in (
        "False",
        False,
    )
    if data.get("data_root_dir"):
        setup["view_root"] = Path(str(data["data_root_dir"]))
    return setup


def dataset_of(view_root: Path | None) -> dict[str, Any] | None:
    """The dataset a run was trained on, as the marker of its view describes it (path, episodes,
    frames, task texts), or ``None`` when the view is gone or was not built by this package."""
    if view_root is None:
        return None
    try:
        marker = json.loads(
            (view_root / data_config.DATASET_NAME / view.MARKER_FILE).read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    if not isinstance(marker, dict) or "source" not in marker:
        return None
    return {"path" if key == "source" else key: value for key, value in marker.items()}


def git_commit(folder: Path | None) -> str | None:
    """The commit checked out in ``folder``, or ``None`` when it is not a Git checkout."""
    if folder is None or not (folder / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(folder), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", commit) else None


def code_versions() -> dict[str, Any]:
    """The version of this package and, when they are Git checkouts, the commits of this
    repository and of the StarVLA source that is installed."""
    versions: dict[str, Any] = {"r2s2r_version": r2s2r.__version__}
    try:
        spec = importlib.util.find_spec("starVLA")
    except (ImportError, ValueError):
        spec = None
    starvla = next(iter(spec.submodule_search_locations or []), None) if spec else None
    checkouts = {
        "r2s2r_commit": Path(r2s2r.__file__).resolve().parents[2],
        "starvla_commit": Path(starvla).resolve().parent if starvla else None,
    }
    for name, folder in checkouts.items():
        commit = git_commit(folder)
        if commit:
            versions[name] = commit
    return versions


def _serving_config(config: dict[str, Any]) -> dict[str, Any]:
    """Select the options the pinned ACT and PI0/PI05 loaders and normalizer read."""
    model = config["framework"]
    family = model["name"].upper()
    fields = {"name", "action_dim", "image_keys"}
    if family == "ACT":
        fields.update(
            {"chunk_size", "state_dim", "n_obs_steps", "image_size", "pretrained_backbone_weights"}
        )
    elif family in {"PI0", "PI05"}:
        fields.update(
            {
                "precision",
                "action_horizon",
                "max_state_dim",
                "discrete_state_input",
                "max_token_len",
                "num_inference_steps",
                "image_resolution",
                "paligemma_config",
                "action_expert_config",
            }
        )
        if _get(model, "paligemma.model_name_or_path"):
            raise ValueError("--for-sharing requires a self-contained PaliGemma backbone")
    else:
        raise ValueError("--for-sharing supports ACT, PI0 and PI05")
    framework = {key: value for key, value in model.items() if key in fields}
    if family in {"PI0", "PI05"}:
        dims = {"width", "depth", "mlp_dim", "num_heads", "num_kv_heads", "head_dim"}
        for key in ("paligemma_config", "action_expert_config"):
            if key in framework:
                framework[key] = {k: v for k, v in framework[key].items() if k in dims}
        # The caller supplies the file at deployment through the server's config override.
        tokenizer = {"model_path": ""}
        pad = _get(model, "tokenizer.pad_state_value")
        if pad is not None:
            tokenizer["pad_state_value"] = pad
        framework["tokenizer"] = tokenizer
    data = config["datasets"]["vla_data"]
    loader = {key: data[key] for key in ("data_mix", "state_action_transform") if key in data}
    result = {
        "framework": framework,
        "datasets": {"vla_data": loader},
        # StarVLA's baseframework.from_pretrained sets this member during loading.
        "trainer": {"pretrained_checkpoint": None},
    }
    check_settings(result)
    return result


def _serving_statistics(run: Path) -> dict[str, Any]:
    """Omit dataset counts and provenance. Only the state/action vectors are used at runtime."""
    stats = json.loads((run / package.STATISTICS_FILE).read_text(encoding="utf-8"))
    tag, entry = next(iter(stats.items()))
    if tag not in {"new_embodiment", data_config.ROBOT_TYPE}:
        raise ValueError("--for-sharing requires a recognized dual-PiPER statistics entry")
    selected = {}
    for modality, width in (("action", data_config.ACTION_DIM), ("state", data_config.STATE_DIM)):
        fields = {}
        raw = entry.get(modality) if isinstance(entry, dict) else None
        if not isinstance(raw, dict) or not {"q01", "q99"} <= raw.keys():
            raise ValueError(f"missing q01 or q99 normalization statistics for {modality}")
        for key in ("min", "max", "mean", "std", "q01", "q99", "mask"):
            if key in raw:
                values = raw[key]
                check_vector(f"{modality}.{key}", values, width, mask=key == "mask")
                fields[key] = values
        if any(low > high for low, high in zip(fields["q01"], fields["q99"], strict=True)):
            raise ValueError(f"{modality}.q01 cannot exceed q99")
        selected[modality] = fields
    return {tag: selected}


# --- choosing checkpoints and naming packages ---


def checkpoints_of(run: Path) -> dict[str, Path]:
    """The checkpoints of a run by label: ``s<step>`` in step order, then ``final``."""
    found: dict[int, Path] = {}
    folder = run / "checkpoints"
    for path in sorted(folder.iterdir()) if folder.is_dir() else []:
        match = STEP_CHECKPOINT.fullmatch(path.name)
        if match:
            found.setdefault(int(match[1]), path)
    labels = {f"s{step}": found[step] for step in sorted(found)}
    for name in FINAL_CHECKPOINTS:
        if (run / name).is_file():
            labels[FINAL] = run / name
            break
    return labels


def select(run: Path, steps: str | None) -> dict[str, Path]:
    """The checkpoints of ``run`` that ``steps`` names, by label. ``steps``: ``final`` (the
    default), ``latest`` (the final model, else the checkpoint of the highest step), ``all``, or a
    comma-separated list of step numbers and ``final``."""
    available = checkpoints_of(run)
    if not available:
        raise ValueError(f"{run} holds no checkpoint (checkpoints/steps_*, final_model/)")
    shown = ", ".join(available)
    wanted = (steps or FINAL).strip()
    if wanted == "all":
        return available
    if wanted == "latest":
        label = FINAL if FINAL in available else list(available)[-1]
        return {label: available[label]}
    chosen: dict[str, Path] = {}
    for item in (part.strip() for part in wanted.split(",")):
        label = item if item == FINAL else f"s{item}" if item.isdigit() else None
        if label is None:
            raise ValueError(f"--steps takes final, latest, all or step numbers, not {item!r}")
        if label not in available:
            hint = " (training may still run: use --steps latest)" if label == FINAL else ""
            raise ValueError(f"{run.name} has no checkpoint {label}{hint}; it has {shown}")
        chosen[label] = available[label]
    return chosen


def run_of(checkpoint: Path) -> tuple[Path, str]:
    """The run a checkpoint file belongs to and its label."""
    checkpoint = checkpoint.resolve()
    run = checkpoint.parents[1]
    for label, path in checkpoints_of(run).items():
        if path.resolve() == checkpoint:
            return run, label
    raise ValueError(
        f"{checkpoint} is not a checkpoint of a StarVLA run (expected <run>/checkpoints/"
        "steps_<N>_model.safetensors or <run>/final_model/model.safetensors, or .pt)"
    )


def packages_folder(run: Path) -> Path:
    """Where the packages of a run go by default: ``<run>.packages`` next to the run, so that
    deleting the run leaves them in place."""
    return run.with_name(run.name + PACKAGES_SUFFIX)


# --- writing packages ---


@dataclass(frozen=True)
class Result:
    """What exporting one checkpoint did. ``action``: ``exported``, ``kept`` (the package was
    already there) or ``hashed`` (it was there and got its SHA-256). ``weights``: ``linked``,
    ``copied`` or ``converted``, for an exported package."""

    package: Path
    checkpoint: Path
    action: str
    weights: str = ""
    digest: str | None = None


def _place_weights(
    checkpoint: Path,
    destination: Path,
    convert: Callable[[Path, Path], tuple[str, int]],
    *,
    for_sharing: bool,
) -> tuple[str, int | None, str | None]:
    """Put the weights of ``checkpoint`` at ``destination``; returns how (``linked``, ``copied``,
    ``converted``) and, for a converted one, the framework and chunk length of the model."""
    if checkpoint.suffix == ".safetensors":
        check_safetensors(checkpoint, for_sharing=for_sharing)
        if for_sharing:
            shutil.copyfile(checkpoint, destination)
            check_safetensors(destination, for_sharing=True)
            return "copied", None, None
        try:
            os.link(checkpoint, destination)
            return "linked", None, None
        except OSError as error:  # another file system, or one without hard links
            log.info("cannot hard-link %s (%s); copying it", checkpoint, error)
            shutil.copyfile(checkpoint, destination)
            return "copied", None, None
    framework, horizon = convert(checkpoint, destination)
    if for_sharing:
        check_safetensors(destination, for_sharing=True)
    return "converted", horizon, framework


def _same_export(existing: Path, run: Path, checkpoint: Path) -> bool:
    """Whether the package at ``existing`` was exported from ``checkpoint`` of ``run``."""
    try:
        card = json.loads((existing / package.CARD_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    source = card.get("source") or {}
    relative = checkpoint.relative_to(run).as_posix()
    return source.get("run") == run.name and source.get("checkpoint") in (relative, checkpoint.name)


def export_package(
    checkpoint: str | Path,
    out: str | Path,
    *,
    model_id: str | None = None,
    digest: bool = False,
    for_sharing: bool = False,
    convert: Callable[[Path, Path], tuple[str, int]] = starvla_to_safetensors,
) -> Result:
    """Write a checkpoint package to ``out``. Sharing requires a new output and explicit model ID.
    For internal packages ``model_id`` defaults to the name of ``out``. A package at ``out``
    exported from the same checkpoint is kept (and gets
    its SHA-256 with ``digest``); anything else there is refused. A model whose chunk length is
    not the data config's is refused: it was trained on chunks that StarVLA padded with zeros or
    cut (``r2s2r.train.starvla.cli.HORIZON_KEYS``). ``convert(checkpoint, weights_path) ->
    (framework, chunk length)`` writes the weights of a ``.pt`` checkpoint."""
    if for_sharing:
        model_id = sharing_model_id(model_id)
        digest = True
    checkpoint, out = Path(checkpoint).resolve(), Path(out)
    run, label = run_of(checkpoint)
    if for_sharing and (out.exists() or out.is_symlink()):
        raise FileExistsError("--for-sharing requires a new package directory")
    out = out.resolve()
    if out.exists():
        if for_sharing or not _same_export(out, run, checkpoint):
            raise FileExistsError(f"{out} exists and was not exported from {checkpoint}")
        card = json.loads((out / package.CARD_FILE).read_text(encoding="utf-8"))
        if model_id and card.get("model_id") != model_id:
            raise FileExistsError(f"{out} exists with model_id {card.get('model_id')!r}")
        if digest and not (card.get("weights") or {}).get("sha256"):
            return Result(out, checkpoint, "hashed", digest=add_digest(out))
        return Result(out, checkpoint, "kept", digest=(card.get("weights") or {}).get("sha256"))
    model_id = model_id or out.name
    config = check_run(run)
    framework, horizon = framework_and_horizon(config)
    if for_sharing:
        config = _serving_config(config)
        stats = _serving_statistics(run)
    else:
        log.warning(
            "Internal export can include dataset paths, tasks, training configs and a "
            "tokenizer. For external review use --for-sharing."
        )
    setup = training_setup(run)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as temp:
        work = Path(temp) / "package"
        weights = work / package.WEIGHTS_FILE
        weights.parent.mkdir(parents=True)
        how, converted_horizon, converted_framework = _place_weights(
            checkpoint, weights, convert, for_sharing=for_sharing
        )
        if converted_horizon is not None:  # a .pt checkpoint: StarVLA built its model
            framework, horizon = converted_framework or framework, converted_horizon
        if horizon is None:
            raise ValueError(
                f"{run / package.CONFIG_FILE} does not say how many steps {framework} predicts "
                "per chunk (see r2s2r.train.starvla.cli.HORIZON_KEYS)"
            )
        if horizon != data_config.ACTION_HORIZON:
            raise ValueError(
                f"{checkpoint.name} predicts {horizon} steps per chunk, but the chunks of "
                f"{data_config.ROBOT_TYPE} hold {data_config.ACTION_HORIZON}: train it with the "
                "chunk length of the data config (r2s2r.train.starvla.cli train sets it)"
            )
        if for_sharing:
            import yaml

            (work / package.CONFIG_FILE).write_text(yaml.safe_dump(config), encoding="utf-8")
            (work / package.STATISTICS_FILE).write_text(
                json.dumps(stats, allow_nan=False) + "\n", encoding="utf-8"
            )
            source: dict[str, Any] = {"r2s2r_version": r2s2r.__version__}
        else:
            for name in (package.CONFIG_FILE, package.STATISTICS_FILE, package.FULL_CONFIG_FILE):
                if (run / name).is_file():
                    shutil.copyfile(run / name, work / name)
            tokenizer = tokenizer_of(config)
            if tokenizer is not None:
                shutil.copyfile(tokenizer, work / package.TOKENIZER_FILE)
            source = {"run": run.name, "checkpoint": checkpoint.relative_to(run).as_posix()}
            if label == FINAL:
                source["final"] = True
            else:
                source["step"] = int(label[1:])
            dataset = dataset_of(setup["view_root"])
            if dataset:
                source["dataset"] = dataset
            source |= code_versions()
        sha = package.sha256(weights) if digest else None
        if (
            for_sharing
            and checkpoint.suffix == ".safetensors"
            and package.sha256(checkpoint) != sha
        ):
            raise ValueError("the copied weights differ from the source checkpoint")
        card = package.make_card(
            work,
            model_id=model_id,
            framework=framework,
            action_horizon=horizon,
            source=source,
            image_size=setup["image_size"],
            include_state=setup["include_state"],
            digest=sha,
        )
        if for_sharing and framework.upper() in {"PI0", "PI05"}:
            card["starvla"]["required_tokenizer_override"] = package.TOKENIZER_KEY
            log.warning(
                "The package omits the tokenizer. Supply an authorized copy with "
                "--config-override %s=<path> before serving.",
                package.TOKENIZER_KEY,
            )
        (work / package.CARD_FILE).write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
        package.load_package(work, verify=False)
        work.rename(out)
    return Result(out, checkpoint, "exported", how, sha)


def add_digest(folder: str | Path) -> str:
    """Write the SHA-256 of a package's weights into its card (if it has none) and return it.
    Reads all of the weights."""
    folder = Path(folder)
    card_path = folder / package.CARD_FILE
    card = json.loads(card_path.read_text(encoding="utf-8"))
    weights = card.get("weights") or {}
    if weights.get("sha256"):
        return weights["sha256"]
    weights["sha256"] = package.sha256(folder / weights["file"])
    card["weights"] = weights
    temporary = card_path.with_name(f".{card_path.name}.writing")
    temporary.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    temporary.replace(card_path)
    package.load_package(folder, verify=False)
    return weights["sha256"]


def export(
    source: str | Path,
    *,
    steps: str | None = None,
    to: str | Path | None = None,
    model_id: str | None = None,
    digest: bool = False,
    for_sharing: bool = False,
    convert: Callable[[Path, Path], tuple[str, int]] = starvla_to_safetensors,
) -> list[Result]:
    """Export what ``source`` names, the way ``r2s2r train starvla export`` does: a checkpoint
    file, a run folder with the checkpoints ``steps`` selects (``select``), or with ``digest`` a
    package that gets its SHA-256. Packages go to ``to`` (default ``<run>.packages``), each named
    ``<run>-<label>``. ``model_id`` is allowed only when one package is written.
    For sharing, the single package goes to ``<to>/<model_id>`` with both names required."""
    source = Path(source).resolve()
    if (source / package.CARD_FILE).is_file():
        if not digest or steps or to or model_id or for_sharing:
            raise ValueError(f"{source} is a package: only --hash applies to it")
        log.warning("--hash leaves all package metadata and any bundled tokenizer in place.")
        weights = source / json.loads((source / package.CARD_FILE).read_text())["weights"]["file"]
        had = bool(package.load_package(source, verify=False)[0].weights.sha256)
        return [Result(source, weights, "kept" if had else "hashed", digest=add_digest(source))]
    if source.is_file():
        if steps:
            raise ValueError("--steps applies to a run folder, not to a checkpoint file")
        run, label = run_of(source)
        chosen = {label: source}
    elif source.is_dir():
        run = source
        chosen = select(run, steps)
    else:
        raise FileNotFoundError(f"{source} does not exist")
    if model_id and len(chosen) > 1:
        raise ValueError("--model-id names one package; it does not apply to several")
    if for_sharing:
        model_id = sharing_model_id(model_id)
        if not to:
            raise ValueError("--for-sharing requires --to for the new package")
    folder = Path(to).resolve() if to else packages_folder(run)
    return [
        export_package(
            checkpoint,
            folder / model_id if for_sharing else folder / f"{run.name}-{label}",
            model_id=model_id,
            digest=digest,
            for_sharing=for_sharing,
            convert=convert,
        )
        for label, checkpoint in chosen.items()
    ]
