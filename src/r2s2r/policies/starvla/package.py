"""A StarVLA policy package: what the training export writes and the policy server reads.

    <package>/
    ├── card.json                   r2s2r.contracts.policy.PolicyCard, policy_type "starvla"
    ├── config.yaml                 StarVLA's training config of the run (what the model reads)
    ├── config.full.yaml            optional: the complete training config, for people
    ├── dataset_statistics.json     StarVLA's normalisation statistics of the run
    ├── tokenizer.model             optional: the SentencePiece tokenizer of a π0 or π0.5 policy
    └── checkpoints/model.safetensors   often a hard link to the training checkpoint

StarVLA finds ``config.yaml`` and ``dataset_statistics.json`` two folders above the weights, so
the package is laid out like a StarVLA run folder. Weights are safetensors only, and a package
holding a pickle file is refused (AGENTS.md rules 10 and 12).

The ``starvla`` section of the card records how the training examples were built, so that the
server can ask the model the same way: ``image_size`` (the width and height of the images) and
``include_state`` (whether the examples held the robot state). StarVLA's ``config.yaml`` holds
neither: it lists only the settings the main training process read, and these two are read by
the data-loader workers. Cards written before these fields existed do not have them.

``config.yaml`` names the tokenizer by its path on the training machine. A package that holds
``tokenizer.model`` is served with that file instead, so it runs wherever it is copied to.

The card's ``weights.sha256`` is optional. A package with it is checked against it every time it
is loaded; a package without it loads with a warning and its weights go unchecked. Add the digest
before a package leaves the machine it was exported on or is registered in ``manifests/``
(``r2s2r train starvla export <package> --hash``).
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

from r2s2r.contracts.policy import CARD_FILE, PolicyCard, validate_card
from r2s2r.policies.starvla import data_config

POLICY_TYPE = "starvla"
WEIGHTS_FILE = "checkpoints/model.safetensors"
CONFIG_FILE = "config.yaml"
FULL_CONFIG_FILE = "config.full.yaml"
STATISTICS_FILE = "dataset_statistics.json"
TOKENIZER_FILE = "tokenizer.model"
TOKENIZER_KEY = "framework.tokenizer.model_path"  # where StarVLA's π0 and π0.5 read its path
PICKLE_SUFFIXES = (".pkl", ".pickle")
log = logging.getLogger(__name__)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def make_card(
    package: str | Path,
    *,
    model_id: str,
    framework: str,
    action_horizon: int = data_config.ACTION_HORIZON,
    source: dict[str, Any] | None = None,
    image_size: tuple[int, int] | None = None,
    include_state: bool | None = None,
    digest: str | None = None,
) -> dict[str, Any]:
    """The card of a package. ``digest`` is the SHA-256 of its weights, or ``None`` to leave the
    weights unchecked. ``image_size`` is the (width, height) of the training images; it and
    ``include_state`` are left out of the card when they are not known."""
    training: dict[str, Any] = {}
    if image_size is not None:
        training["image_size"] = {"width": int(image_size[0]), "height": int(image_size[1])}
    if include_state is not None:
        training["include_state"] = bool(include_state)
    return {
        "policy_type": POLICY_TYPE,
        "model_id": model_id,
        "weights": {"file": WEIGHTS_FILE, "sha256": digest},
        "observation_dim": data_config.STATE_DIM,
        "action_dim": data_config.ACTION_DIM,
        "control_hz": float(data_config.CONTROL_HZ),
        "action": {
            "semantics": "absolute_qpos",
            "chunk_size": int(action_horizon),
            "order": list(data_config.SPLITS),
            "units": {"joints": "rad", "gripper": "m"},
        },
        "starvla": {
            "framework": framework,
            "robot_type": data_config.ROBOT_TYPE,
            "cameras": list(data_config.VIDEO_NAMES),
            **training,
        },
        "source": source or {},
    }


def request_layout(card: PolicyCard) -> tuple[tuple[int, int] | None, bool | None]:
    """How the model of ``card`` was trained to be asked: the (height, width) of its images, as
    the shape of a request image starts, and whether it takes the robot state. Each is ``None``
    when the card does not record it. Raises ValueError for a malformed record."""
    section = (card.model_extra or {}).get("starvla") or {}
    size, include_state = section.get("image_size"), section.get("include_state")
    shape = None
    if size is not None:
        try:
            shape = (size["height"], size["width"])
        except (KeyError, TypeError):
            shape = (None, None)
        if not all(type(value) is int and value > 0 for value in shape):
            raise ValueError(f"starvla.image_size must hold a positive width and height: {size!r}")
    if include_state is not None and type(include_state) is not bool:
        raise ValueError(f"starvla.include_state must be true or false: {include_state!r}")
    return shape, include_state


def load_package(package: str | Path, *, verify: bool = True) -> tuple[PolicyCard, Path]:
    """Validate a package and return its card and weights path. Raises ValueError when the card
    is not a StarVLA dual-PiPER card, a file is missing, the weights are not safetensors or do not
    match the card's sha256, or the package holds a pickle file. A card without a sha256 is
    accepted with a warning. ``verify=False`` leaves the weights' digest alone: the caller has
    just written it, or is about to."""
    package = Path(package)
    pickles = sorted(
        str(path.relative_to(package))
        for path in package.rglob("*")
        if path.suffix.lower() in PICKLE_SUFFIXES
    )
    if pickles:
        raise ValueError(f"{package} holds pickle files, refused: {pickles}")
    card = validate_card(package / CARD_FILE)
    if card.policy_type != POLICY_TYPE:
        raise ValueError(f"{package}: policy_type is {card.policy_type!r}, not {POLICY_TYPE!r}")
    if not card.weights.file.endswith(".safetensors"):
        raise ValueError(f"{package}: weights must be safetensors, not {card.weights.file}")
    expected = (data_config.STATE_DIM, data_config.ACTION_DIM, float(data_config.CONTROL_HZ))
    if (card.observation_dim, card.action_dim, card.rate_hz) != expected:
        raise ValueError(
            f"{package}: observation_dim, action_dim and control_hz must be {expected}, got "
            f"{(card.observation_dim, card.action_dim, card.rate_hz)}"
        )
    weights = package / card.weights.file
    if weights.parent.parent != package:
        raise ValueError(f"{package}: StarVLA needs the weights one folder below the package")
    for name in (CONFIG_FILE, STATISTICS_FILE):
        if not (package / name).is_file():
            raise ValueError(f"{package}: {name} is missing")
    request_layout(card)
    if not verify:
        return card, weights
    if card.weights.sha256 is None:
        log.warning(
            "%s: the card has no sha256, so its weights are not checked; add one with "
            "`r2s2r train starvla export %s --hash` before the package is shared or registered",
            package,
            package,
        )
    else:
        card.verify_weights(package)
    return card, weights


__all__ = [
    "CARD_FILE",
    "CONFIG_FILE",
    "FULL_CONFIG_FILE",
    "POLICY_TYPE",
    "STATISTICS_FILE",
    "TOKENIZER_FILE",
    "TOKENIZER_KEY",
    "WEIGHTS_FILE",
    "load_package",
    "make_card",
    "request_layout",
    "sha256",
]
