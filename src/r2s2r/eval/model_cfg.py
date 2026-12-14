"""Model config: everything needed to evaluate one model, in one JSON file. Another model is another
file, not another code change. Templates are in configs/ next to this file.

A model served by a policy server (e.g. StarVLA π0.5) uses the station's own client and
model file of r2s2r::

    {
      "name": "starvla_pi05_20hz",               part of the result folder: runs/eval/<task>/<name>
      "note": "What this model is ...",          local free text, omitted from eval.json
      "policy": "r2s2r",                         optional; r2s2r.eval.policies.POLICIES key
      "r2s2r_config": "deploy/runtime/configs/piper/models/pi05_basket_20hz.py",
                                                 station model file, relative to the r2s2r package
                                                 (or an absolute path)
      "backend_options": {},                     optional; overrides policy.backend_options
      "server": {                                optional; how `r2s2r eval launch` starts the server
        "command": ["r2s2r", "serve", "starvla", "<PACKAGE_DIR>", "--port", "{port}"],
        "cwd": "...", "env": {"KEY": "value"},   optional
        "startup_timeout_s": 900                 optional; longest wait for the handshake
      },
      "data": {"source": "simulation", "dataset": "<DATASET_DIR>", "only": {"sku": ["..."]}}
                                                 optional; the training data, for the record and
                                                 for the rate check (its fps)
    }

``{port}`` in the command becomes the port of the server. ``<UPPER_CASE>`` words are placeholders
of the templates: replace them before running (``ModelCfg.check_resolved``).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
PLACEHOLDER = re.compile(r"<[A-Z][A-Z0-9_]*>")
KEYS = {"name", "note", "policy", "r2s2r_config", "backend_options", "server", "data"}
SERVER_KEYS = {"command", "cwd", "env", "startup_timeout_s"}


@dataclass(frozen=True)
class ServerCfg:
    """How to start the policy server of one model."""

    command: tuple[str, ...]
    cwd: str | None = None
    env: dict = field(default_factory=dict)
    startup_timeout_s: float = 900.0

    def argv(self, port: int) -> list[str]:
        return [part.replace("{port}", str(port)) for part in self.command]


def record_data(data: dict) -> dict:
    """Keep only the data category and public selection labels, including for legacy reports."""
    public = {}
    source = data.get("source")
    if source in ("simulation", "real", "real_robot", "real-robot", "mixed", "synthetic"):
        public["source"] = source
    only = data.get("only")
    if isinstance(only, dict):
        labels = {}
        for key in ("sku", "visual_mode"):
            values = only.get(key)
            if isinstance(values, list) and all(
                isinstance(value, str) and NAME.fullmatch(value) for value in values
            ):
                labels[key] = values
        if labels:
            public["only"] = labels
    return public


@dataclass(frozen=True)
class ModelCfg:
    """One model to evaluate: its policy adapter, the adapter's options and its server."""

    name: str
    policy: str  # key of r2s2r.eval.policies.POLICIES
    client: dict  # keyword arguments of the policy adapter
    server: ServerCfg | None = None
    data: dict = field(default_factory=dict)
    note: str = ""
    path: str = ""

    def record(self) -> dict:
        """Fingerprint the effective config without serializing private launch settings.

        Hash all options together so resuming still distinguishes packages, environment
        overrides and dataset selections. A local note or a moved JSON file does not count.
        """
        server = None
        if self.server is not None:
            server = {
                "command": self.server.command,
                "cwd": self.server.cwd,
                "env": self.server.env,
            }
        config = {"server": server, "client": self.client, "data": self.data}
        payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        return {
            "name": self.name,
            "policy": self.policy,
            "config_sha256": hashlib.sha256(payload).hexdigest(),
            "data": record_data(self.data),
        }

    def placeholders(self, server: bool = True) -> list[str]:
        """Template placeholders still in the server settings (if `server`) and data.dataset."""
        texts = [str(self.data.get("dataset", ""))]
        if server and self.server is not None:
            texts += [
                *self.server.command,
                self.server.cwd or "",
                *map(str, self.server.env.values()),
            ]
        return sorted({match for text in texts for match in PLACEHOLDER.findall(text)})

    def check_resolved(self, server: bool = True) -> None:
        """Raise ValueError when a template placeholder was not replaced."""
        found = self.placeholders(server)
        if found:
            raise ValueError(
                f"{self.path or self.name}: replace the placeholders {', '.join(found)} "
                "(server.command, server.cwd, server.env, data.dataset); remove data.dataset when "
                "the training dataset is not at hand"
            )


def load_model(path: str | Path) -> ModelCfg:
    """Read and check a model config (see the module docstring)."""
    from r2s2r.eval.policies import POLICIES

    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: a model config is a JSON object")
    unknown = sorted(set(raw) - KEYS)
    if unknown:
        raise ValueError(f"{path}: unknown keys {unknown}; allowed: {sorted(KEYS)}")
    name = raw.get("name")
    if not isinstance(name, str) or not NAME.match(name):
        raise ValueError(f"{path}: name must be a folder name ([A-Za-z0-9._-]), got {name!r}")
    policy = raw.get("policy", "r2s2r")
    if policy not in POLICIES:
        raise ValueError(f"{path}: unknown policy {policy!r}; available: {sorted(POLICIES)}")
    if policy == "r2s2r":
        if not isinstance(raw.get("r2s2r_config"), str):
            raise ValueError(f"{path}: an r2s2r model needs r2s2r_config (a station model file)")
        options = raw.get("backend_options", {})
        if not isinstance(options, dict):
            raise ValueError(f"{path}: backend_options must be an object")
        client = {"config": raw["r2s2r_config"], "backend_options": dict(options)}
    else:
        client = {}
    server = None
    if raw.get("server") is not None:
        server = _server(path, raw["server"])
    data = raw.get("data", {})
    if not isinstance(data, dict):
        raise ValueError(f"{path}: data must be an object")
    return ModelCfg(
        name=name,
        policy=policy,
        client=client,
        server=server,
        data=dict(data),
        note=str(raw.get("note", "")),
        path=str(path),
    )


def _server(path: Path, raw) -> ServerCfg:
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: server must be an object")
    unknown = sorted(set(raw) - SERVER_KEYS)
    if unknown:
        raise ValueError(f"{path}: unknown server keys {unknown}; allowed: {sorted(SERVER_KEYS)}")
    command = raw.get("command")
    if not command or not all(isinstance(part, str) for part in command):
        raise ValueError(f"{path}: server.command must be a non-empty list of strings")
    if not any("{port}" in part for part in command):
        raise ValueError(f"{path}: server.command must pass the port as {{port}}")
    env = raw.get("env", {})
    if not isinstance(env, dict) or not all(isinstance(v, str) for v in env.values()):
        raise ValueError(f"{path}: server.env must map names to strings")
    timeout = float(raw.get("startup_timeout_s", 900.0))
    if not timeout > 0:
        raise ValueError(f"{path}: server.startup_timeout_s must be positive")
    return ServerCfg(
        command=tuple(command), cwd=raw.get("cwd"), env=dict(env), startup_timeout_s=timeout
    )
