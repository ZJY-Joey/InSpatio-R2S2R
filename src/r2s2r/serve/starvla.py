"""StarVLA policy server for the dual-arm PiPER (route A: π0.5, eager inference).

    r2s2r serve starvla PACKAGE_DIR [--port 10093] [--host 0.0.0.0]
        [--seed 42] [--no-bf16] [--cuda-graph] [--config-override key=value ...]

Serves one StarVLA policy package (``r2s2r.policies.starvla.package``) over StarVLA's WebSocket +
msgpack deployment server. A request holds three RGB uint8 views (head, left wrist, right wrist,
at the training resolution, for example (480, 640, 3)), the task text and the raw 14-value state:
left joints (rad), left gripper (m), right joints (rad), right gripper (m), aligned with the
images. When the package's card records the training image size, images of another size are
refused; when it records that the policy was trained without the state, the state is checked but
not given to the model. The server fingerprints all weights at startup. A card without a digest
has no reference to check against (``r2s2r train starvla export PACKAGE --hash`` adds it).
The server applies the saved q99 normalisation and returns absolute targets
``actions`` [B, H, 14] in the same order and units; H is the training chunk length and each step
lasts one frame period of the training data (50 ms at 20 Hz). Camera capture, action scheduling
and arm control stay on the station. Expose the server only on trusted networks.

Moved from the Piper example of ``requirements/patches/starvla-0001-piper-deployment.patch``
(``examples/realRobots/Piper/eval_files/piper_policy_server.py``). ``--cuda-graph`` needs the
optional patch ``requirements/patches/optional/starvla-0002-pi05-cuda-graph-inference.patch``;
eager is the default. torch and StarVLA are imported only when the server starts, and
all of them then, so that a missing part stops the start and not the first request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from r2s2r.policies.starvla import data_config
from r2s2r.policies.starvla.package import (
    CONFIG_FILE,
    STATISTICS_FILE,
    TOKENIZER_FILE,
    TOKENIZER_KEY,
    load_package,
    request_layout,
    sha256,
)

log = logging.getLogger(__name__)


def check_example(example: dict, image_shape: tuple[int, int] | None = None) -> np.ndarray:
    """Validate one request example; returns its state as a (1, 14) float32 array. With
    ``image_shape``, the (height, width) the policy was trained on, other sizes are refused: the
    model would resize them itself, to a picture unlike those it learned from."""
    images = example.get("image")
    if images is None or len(images) != len(data_config.VIDEO_NAMES):
        raise ValueError("expected head, left wrist and right wrist images")
    for image in images:
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(f"images must be RGB uint8 (H, W, 3), got {image.shape} {image.dtype}")
        if image_shape is not None and image.shape[:2] != image_shape:
            raise ValueError(
                f"the policy was trained on images of height {image_shape[0]} and width "
                f"{image_shape[1]}, got {image.shape[0]} x {image.shape[1]}"
            )
    state = np.atleast_2d(np.asarray(example.get("state"), dtype=np.float32))
    if state.shape != (1, data_config.STATE_DIM) or not np.isfinite(state).all():
        raise ValueError(f"state must be {data_config.STATE_DIM} finite values")
    return state


def apply_saved_state_transform(processor, state: np.ndarray) -> np.ndarray:
    """Apply the checkpoint's state transform to its ordered slices of physical state."""
    state = np.asarray(state, dtype=np.float32)
    widths = [processor.state_key_dims[key] for key in processor.state_keys]
    if state.ndim != 2 or state.shape[1] != sum(widths) or not np.isfinite(state).all():
        raise ValueError("Physical state shape or finite-value check failed")
    offset = 0
    fields = {}
    for key, width in zip(processor.state_keys, widths, strict=True):
        fields[key] = state[:, offset : offset + width].copy()
        offset += width
    transformed = processor.transform.apply(fields)
    return np.concatenate(
        [np.asarray(transformed[key].detach().cpu()) for key in processor.state_keys], axis=-1
    )


def enable_r2s2r_logging() -> None:
    """Turn this package's loggers back on. Importing StarVLA's deployment code configures
    logging with ``disable_existing_loggers`` (at the pinned commit), which silences every logger
    created before it, so the server's own warnings (a package without a weights digest, for
    example) would otherwise never show."""
    for name, logger in logging.root.manager.loggerDict.items():
        if (name == "r2s2r" or name.startswith("r2s2r.")) and isinstance(logger, logging.Logger):
            logger.disabled = False


def _tokenizer_digest(package: Path, overrides: list[str]) -> str | None:
    """Use the last explicit tokenizer override, then the bundled copy, then the run config."""
    tokenizer = package / TOKENIZER_FILE
    for override in reversed(overrides):
        key, _, value = override.partition("=")
        if key == TOKENIZER_KEY:
            tokenizer = Path(value)
            break
    else:
        if not tokenizer.is_file():
            import yaml

            value = yaml.safe_load((package / CONFIG_FILE).read_text(encoding="utf-8"))
            for key in TOKENIZER_KEY.split("."):
                value = value.get(key) if isinstance(value, dict) else None
            if not isinstance(value, str):
                return None
            tokenizer = Path(value)
    return sha256(tokenizer) if tokenizer.is_file() else None


class PiperPolicy:
    """A StarVLA model with its normalisation, answering ``predict_action`` requests."""

    def __init__(self, package: Path, config_overrides, use_bf16: bool, cuda_graph: bool = False):
        import torch
        from deployment.model_server.policy_norm_processor import PolicyNormProcessor
        from starVLA.model.framework.base_framework import baseframework

        enable_r2s2r_logging()
        data_config.register()
        package = Path(package)
        self.card, weights = load_package(package)
        self.image_shape, include_state = request_layout(self.card)
        # A card without the record is from before it existed: such policies get the state.
        self.include_state = include_state is not False
        chunk = (self.card.action or {}).get("chunk_size")
        if type(chunk) is not int or chunk != data_config.ACTION_HORIZON:
            raise ValueError(
                f"{package}: expected a {data_config.ACTION_HORIZON}-step PiPER chunk, got {chunk!r}"
            )
        # load_package already verified a declared digest. Compute it once for legacy cards.
        self.weights_sha256 = self.card.weights.sha256 or sha256(weights)
        # Hash the caller's settings before injecting the local path of a packaged tokenizer.
        config_overrides = list(config_overrides or ())
        inputs = {
            "config": sha256(package / CONFIG_FILE),
            "statistics": sha256(package / STATISTICS_FILE),
            "tokenizer": _tokenizer_digest(package, config_overrides),
            "overrides": config_overrides,
            "image_shape": self.image_shape,
            "include_state": self.include_state,
            "bf16": use_bf16,
            "cuda_graph": cuda_graph,
        }
        self.inference_sha256 = hashlib.sha256(
            json.dumps(inputs, sort_keys=True).encode()
        ).hexdigest()
        self.normalise_state = apply_saved_state_transform
        tokenizer = package.resolve() / TOKENIZER_FILE
        if tokenizer.is_file():
            # The package's config.yaml names the tokenizer's path on the training machine. The
            # caller's own overrides come later and win.
            config_overrides = [f"{TOKENIZER_KEY}={tokenizer}", *config_overrides]
        self.model = baseframework.from_pretrained(str(weights), config_overrides=config_overrides)
        # The station plays every step it receives, so the model must predict the chunk length
        # of the card. A model built with more steps than its training chunks held was trained
        # on chunks padded with zeros, and it returns that padding as joint targets.
        horizon = self.model.action_horizon
        if not isinstance(horizon, (int, np.integer)) or horizon != chunk:
            raise ValueError(
                f"{package}: the model predicts {self.model.action_horizon} steps per chunk, "
                f"its card says {chunk}"
            )
        if cuda_graph:
            from starVLA.model.framework.VLM4A.PI05 import PI05

            if not isinstance(self.model, PI05) or not hasattr(self.model, "cuda_graph_enabled"):
                raise RuntimeError("--cuda-graph needs a PI05 model and the optional StarVLA patch")
            if not use_bf16:
                raise ValueError("--cuda-graph requires bf16; remove --no-bf16")
            if self.model.num_inference_steps <= 0:
                raise ValueError("--cuda-graph requires positive num_inference_steps")
            self.model.cuda_graph_enabled = True
        if use_bf16:
            self.model.to(torch.bfloat16)
        self.model.cuda().eval()
        self.processor = PolicyNormProcessor(str(weights))
        dims = self.processor.action_key_dims
        self.action_width = sum(dims[key] for key in self.processor.action_keys)
        if self.action_width != data_config.ACTION_DIM:
            raise ValueError(f"the model predicts {self.action_width} values per step, not 14")

    def warmup(self, height: int = 480, width: int = 640) -> None:
        """Capture the CUDA graph before serving (only when it is enabled), with images of the
        card's training size when it records one."""
        import torch

        if not getattr(self.model, "cuda_graph_enabled", False):
            return
        height, width = self.image_shape or (height, width)
        example = {
            "image": [np.zeros((height, width, 3), np.uint8) for _ in data_config.VIDEO_NAMES],
            "state": np.zeros(data_config.STATE_DIM, np.float32),
            "lang": "warmup",
        }
        shape = (1, self.model.action_horizon, self.model.action_dim)
        self.predict_action([example], noise=torch.zeros(shape, device="cuda"))
        log.info("PI05 CUDA Graph ready")

    def predict_action(self, examples, unnorm_key=None, **kwargs) -> dict:
        if unnorm_key is not None and unnorm_key != self.processor.unnorm_key:
            raise ValueError(f"unknown dataset key {unnorm_key!r}")
        if isinstance(examples, dict):
            examples = [examples]
        prepared = []
        for example in examples:
            state = check_example(example, self.image_shape)
            if self.include_state:
                prepared.append({**example, "state": self.normalise_state(self.processor, state)})
            else:  # trained without the state: StarVLA then fills in the same padding as it did
                prepared.append({key: value for key, value in example.items() if key != "state"})
        output = self.model.predict_action(prepared, **kwargs)["normalized_actions"]
        shape = np.shape(output)
        expected = (len(prepared), data_config.ACTION_HORIZON)
        if len(shape) != 3 or shape[:2] != expected or shape[2] < self.action_width:
            raise ValueError(
                f"expected normalized actions for {expected[0]} examples, "
                f"{expected[1]} steps and at least {self.action_width} values, got {shape}"
            )
        chunks = [self.processor.unapply_actions(chunk[:, : self.action_width]) for chunk in output]
        return {"actions": np.stack(chunks)}


def metadata(policy: PiperPolicy, seed: int) -> dict:
    processor = policy.processor
    return {
        "server_name": "starvla",
        "model_id": policy.card.model_id,
        "weights_sha256": policy.weights_sha256,
        "inference_sha256": policy.inference_sha256,
        "action_chunk_size": policy.model.action_horizon,
        "action_keys": processor.action_keys,
        "state_keys": processor.state_keys,
        "default_unnorm_key": processor.unnorm_key,
        "available_unnorm_keys": processor.available_unnorm_keys,
        # The package's control rate; the station client compares it with its model file.
        "control_hz": policy.card.rate_hz,
        "seed": seed,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="r2s2r serve starvla", description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "package", type=Path, help="a package written by r2s2r train starvla export"
    )
    parser.add_argument(  # trusted networks only (see above)
        "--host", default="0.0.0.0", help="address to listen on; 127.0.0.1 for this machine only"
    )
    parser.add_argument("--port", type=int, default=10093, help="port to listen on")
    parser.add_argument("--seed", type=int, default=42, help="random seed of the action noise")
    parser.add_argument("--no-bf16", action="store_true", help="run in float32 (slower)")
    parser.add_argument("--cuda-graph", action="store_true", help="needs the optional patch")
    parser.add_argument(
        "--config-override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="change one setting of the package's config.yaml; repeatable",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    logging.basicConfig(level=logging.INFO)

    from deployment.model_server.seed_utils import set_seed_everywhere
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer

    set_seed_everywhere(args.seed)
    policy = PiperPolicy(args.package, args.config_override, not args.no_bf16, args.cuda_graph)
    policy.warmup()
    server = WebsocketPolicyServer(
        policy=policy, host=args.host, port=args.port, metadata=metadata(policy, args.seed)
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
