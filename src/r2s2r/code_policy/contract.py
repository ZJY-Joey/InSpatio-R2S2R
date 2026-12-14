"""Task contract loading, schema validation, and SHA-256 binding against tampering."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REQUIRED_SECTIONS = (
    "project",
    "robot",
    "assets",
    "sensors",
    "task",
    "policy_io",
    "evaluation",
    "acceptance_criteria",
    "hardware",
)


@dataclass
class ContractValidationReport:
    task_dir: Path
    contract_path: Path
    contract_sha256: str
    backend_sha256: str
    errors: list[str]
    warnings: list[str]

    @property
    def valid(self) -> bool:
        return len(self.errors) == 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_canonical_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def resolve_task_path(task_dir: Path, raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    return p if p.is_absolute() else (task_dir / p).resolve()


def load_contract(task_dir: Path) -> tuple[dict[str, Any], Path]:
    task_dir = task_dir.resolve()
    contract_path = task_dir / "task_contract.yaml"
    if not contract_path.is_file():
        raise FileNotFoundError(f"Missing task_contract.yaml in {task_dir}")
    data = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{contract_path} must deserialize to a YAML mapping")
    return data, contract_path


def _resolve_backend_file(task_dir: Path, backend_spec: str) -> Path | None:
    file_part = backend_spec.split(":", 1)[0].strip()
    if not file_part:
        return None
    p = resolve_task_path(task_dir, file_part)
    if p is not None and p.is_file():
        return p
    return None


def validate_contract(task_dir: Path) -> tuple[dict[str, Any], ContractValidationReport]:
    task_dir = task_dir.resolve()
    contract, contract_path = load_contract(task_dir)
    errors: list[str] = []
    warnings: list[str] = []

    for sec in REQUIRED_SECTIONS:
        if sec not in contract or not isinstance(contract[sec], dict):
            errors.append(f"Missing or invalid required section: '{sec}'")

    # Robot checks
    robot = contract.get("robot", {}) if isinstance(contract.get("robot"), dict) else {}
    sides = robot.get("sides", [])
    if not isinstance(sides, list) or not sides:
        errors.append("robot.sides must be a non-empty list (e.g. ['left', 'right'] or ['right'])")
    dof = robot.get("dof_per_arm", 0)
    if not isinstance(dof, int) or dof <= 0:
        errors.append("robot.dof_per_arm must be a positive integer")
    park_q = robot.get("park_rest_q_deg", [])
    if not isinstance(park_q, list) or (isinstance(dof, int) and dof > 0 and len(park_q) != dof):
        errors.append(f"robot.park_rest_q_deg must have length equal to robot.dof_per_arm ({dof})")
    startup_q = robot.get("startup_q_deg")
    if startup_q is not None and (
        not isinstance(startup_q, list)
        or (isinstance(dof, int) and dof > 0 and len(startup_q) != dof)
    ):
        errors.append(
            f"robot.startup_q_deg (when provided) must have length equal to robot.dof_per_arm ({dof})"
        )
    model_path = resolve_task_path(task_dir, robot.get("model_path"))
    if model_path is None:
        errors.append("robot.model_path is required")
    elif not model_path.exists():
        errors.append(f"robot.model_path does not exist: {model_path}")

    max_vel = robot.get("max_joint_vel_rad_s", 0)
    if not isinstance(max_vel, (int, float)) or float(max_vel) <= 0:
        errors.append("robot.max_joint_vel_rad_s must be > 0")

    # Assets checks
    assets = contract.get("assets", {}) if isinstance(contract.get("assets"), dict) else {}
    mesh_dir = resolve_task_path(task_dir, assets.get("mesh_dir"))
    if mesh_dir is not None and not mesh_dir.exists():
        errors.append(f"assets.mesh_dir does not exist: {mesh_dir}")

    # Sensors checks
    sensors = contract.get("sensors", {}) if isinstance(contract.get("sensors"), dict) else {}
    cams = sensors.get("cameras", [])
    if not isinstance(cams, list) or not cams:
        warnings.append("sensors.cameras is empty; verify whether task is purely proprioceptive")

    # Policy IO checks
    pio = contract.get("policy_io", {}) if isinstance(contract.get("policy_io"), dict) else {}
    hz = pio.get("control_hz", 0)
    if not isinstance(hz, (int, float)) or float(hz) <= 0:
        errors.append("policy_io.control_hz must be > 0")
    if not pio.get("observation_interface"):
        errors.append("policy_io.observation_interface is required")
    if not pio.get("action_interface"):
        errors.append("policy_io.action_interface is required")

    # Evaluation & sealed partition disjointness checks
    ev = contract.get("evaluation", {}) if isinstance(contract.get("evaluation"), dict) else {}
    backend_spec = str(ev.get("backend", "")).strip()
    backend_file = _resolve_backend_file(task_dir, backend_spec)
    if not backend_spec:
        errors.append("evaluation.backend is required (format: 'backend.py:BackendClass')")
    elif backend_file is None:
        errors.append(f"evaluation.backend file not found: {backend_spec}")

    dev_regimes = ev.get("dev_regimes", {})
    sealed_regimes = ev.get("sealed_regimes", {})
    if not isinstance(dev_regimes, dict) or not dev_regimes:
        errors.append("evaluation.dev_regimes must define at least one regime and seed list")
    if not isinstance(sealed_regimes, dict) or not sealed_regimes:
        errors.append(
            "evaluation.sealed_regimes must define sealed held-out regimes and seed lists"
        )
    if isinstance(dev_regimes, dict) and isinstance(sealed_regimes, dict):
        dev_pairs = {(r, int(s)) for r, seeds in dev_regimes.items() for s in (seeds or [])}
        sealed_pairs = {(r, int(s)) for r, seeds in sealed_regimes.items() for s in (seeds or [])}
        overlap = dev_pairs & sealed_pairs
        if overlap:
            errors.append(
                f"Anti-overfitting violation: dev_regimes and sealed_regimes share (regime, seed) pairs: "
                f"{sorted(overlap)[:5]}"
            )

    # Optional staged progression config (`evaluation.stages`) for Stage-1 -> Stage-2 without editing/rebinding contract
    stages = ev.get("stages")
    if stages is not None:
        if not isinstance(stages, dict):
            errors.append(
                "evaluation.stages (when provided) must be a mapping of stage_name -> stage config"
            )
        else:
            dev_names = set(dev_regimes.keys()) if isinstance(dev_regimes, dict) else set()
            for st_name, st_cfg in stages.items():
                if not isinstance(st_cfg, dict):
                    errors.append(f"evaluation.stages.{st_name} must be a mapping")
                    continue
                st_regs = st_cfg.get("regimes")
                if not isinstance(st_regs, list) or not st_regs:
                    errors.append(
                        f"evaluation.stages.{st_name}.regimes must be a non-empty list of dev regime names"
                    )
                else:
                    missing_regs = [str(r) for r in st_regs if str(r) not in dev_names]
                    if missing_regs:
                        errors.append(
                            f"evaluation.stages.{st_name}.regimes references unknown dev regime(s): {missing_regs}"
                        )
                for rk in (
                    "min_episode_pass_rate",
                    "min_regime_pass_rate",
                    "min_subgoal_rate",
                    "required_safety_rate",
                ):
                    if rk in st_cfg:
                        rv = st_cfg[rk]
                        if not isinstance(rv, (int, float)) or not (0.0 <= float(rv) <= 1.0):
                            errors.append(
                                f"evaluation.stages.{st_name}.{rk} must be a float in [0.0, 1.0]"
                            )

    # Acceptance criteria checks
    ac = (
        contract.get("acceptance_criteria", {})
        if isinstance(contract.get("acceptance_criteria"), dict)
        else {}
    )
    for rate_key in (
        "min_episode_pass_rate",
        "min_regime_pass_rate",
        "min_subgoal_rate",
        "required_safety_rate",
    ):
        val = ac.get(rate_key)
        if not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
            errors.append(f"acceptance_criteria.{rate_key} must be a float in [0.0, 1.0]")
    max_lat = ac.get("max_step_latency_ms")
    if max_lat is not None and (not isinstance(max_lat, (int, float)) or float(max_lat) <= 0):
        errors.append("acceptance_criteria.max_step_latency_ms must be > 0")

    # Small-sample discrete threshold advisory: warn when a regime with few seeds silently collapses <100% into 100%
    min_reg_rate = ac.get("min_regime_pass_rate")
    reg_overrides = (
        ac.get("regime_min_pass_rates", {})
        if isinstance(ac.get("regime_min_pass_rates"), dict)
        else {}
    )
    if isinstance(min_reg_rate, (int, float)) and 0.0 < float(min_reg_rate) < 1.0:
        for split_label, reg_dict in (
            ("dev_regimes", dev_regimes),
            ("sealed_regimes", sealed_regimes),
        ):
            if not isinstance(reg_dict, dict):
                continue
            collapsed: list[str] = []
            for r_name, r_seeds in reg_dict.items():
                n_s = len(r_seeds) if isinstance(r_seeds, list) else 0
                if n_s <= 0:
                    continue
                eff_rate = float(reg_overrides.get(r_name, min_reg_rate))
                if 0.0 < eff_rate < 1.0 and math.ceil(eff_rate * n_s - 1e-12) >= n_s:
                    collapsed.append(
                        f"{r_name}({n_s} seeds -> requires {n_s}/{n_s}=100% for >={eff_rate * 100:.0f}%)"
                    )
            if collapsed:
                warnings.append(
                    f"Small-sample discrete gate in {split_label}: "
                    + ", ".join(collapsed)
                    + ". Consider >=10 seeds/regime in sealed_regimes or adjusting min_regime_pass_rate if 1-episode margin is intended."
                )

    # Hardware safety checks (hardware protocol is optional: supports sim_only / protocol_doc_readonly / agent_readonly_discovery)
    hw = contract.get("hardware", {}) if isinstance(contract.get("hardware"), dict) else {}
    hw_mode = str(hw.get("mode", "sim_only")).strip()
    valid_hw_modes = ("sim_only", "protocol_doc_readonly", "agent_readonly_discovery")
    if hw_mode not in valid_hw_modes:
        errors.append(f"hardware.mode must be one of {valid_hw_modes}, got {hw_mode!r}")
    if hw.get("auto_execute_on_real_hardware", False):
        errors.append(
            "hardware.auto_execute_on_real_hardware MUST be false (human-in-the-loop safety rule)"
        )
    if not hw.get("require_check_only_before_execute", True):
        warnings.append(
            "hardware.require_check_only_before_execute should be true for safe commissioning"
        )

    contract_digest = sha256_file(contract_path)
    backend_digest = sha256_file(backend_file) if backend_file is not None else ""
    report = ContractValidationReport(
        task_dir=task_dir,
        contract_path=contract_path,
        contract_sha256=contract_digest,
        backend_sha256=backend_digest,
        errors=errors,
        warnings=warnings,
    )
    return contract, report


def resolve_stage_config(contract: dict[str, Any], stage_name: str) -> dict[str, Any]:
    """Resolve an optional named progression stage under `evaluation.stages` (e.g. `stage1`)."""
    stages = contract.get("evaluation", {}).get("stages")
    if not isinstance(stages, dict) or stage_name not in stages:
        avail = sorted(stages.keys()) if isinstance(stages, dict) else []
        raise ValueError(
            f"Unknown evaluation stage {stage_name!r}. Available stages in task_contract.yaml: {avail}"
        )
    cfg = dict(stages[stage_name])
    cfg["name"] = stage_name
    cfg["regimes"] = [str(r) for r in cfg.get("regimes", [])]
    return cfg


def binding_path(task_dir: Path) -> Path:
    return task_dir.resolve() / "runs" / "binding.json"


def write_binding(report: ContractValidationReport, contract: dict[str, Any]) -> Path:
    if not report.valid:
        raise ValueError("Cannot write binding for invalid task contract")
    bp = binding_path(report.task_dir)
    bp.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "sim2real_station_binding_v1",
        "bound_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_name": contract["project"].get("name", report.task_dir.name),
        "contract_path": str(report.contract_path.relative_to(report.task_dir)),
        "contract_sha256": report.contract_sha256,
        "backend_sha256": report.backend_sha256,
        "acceptance_criteria_sha256": sha256_canonical_json(contract["acceptance_criteria"]),
        "sealed_regimes_sha256": sha256_canonical_json(contract["evaluation"]["sealed_regimes"]),
    }
    bp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return bp


def verify_binding(
    task_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], ContractValidationReport]:
    """Ensure task_contract.yaml and backend.py have NOT been tampered with since binding."""
    contract, report = validate_contract(task_dir)
    if not report.valid:
        raise ValueError("Task contract validation failed:\n  - " + "\n  - ".join(report.errors))
    bp = binding_path(task_dir)
    if not bp.is_file():
        raise FileNotFoundError(
            f"No binding.json found at {bp}. Run `r2s2r code-policy validate {task_dir}` first."
        )
    binding = json.loads(bp.read_text(encoding="utf-8"))
    mismatches: list[str] = []
    if binding.get("contract_sha256") != report.contract_sha256:
        mismatches.append("task_contract.yaml hash changed since binding")
    if binding.get("backend_sha256") != report.backend_sha256:
        mismatches.append("evaluation backend file hash changed since binding")
    if binding.get("acceptance_criteria_sha256") != sha256_canonical_json(
        contract["acceptance_criteria"]
    ):
        mismatches.append("acceptance_criteria modified since binding")
    if binding.get("sealed_regimes_sha256") != sha256_canonical_json(
        contract["evaluation"]["sealed_regimes"]
    ):
        mismatches.append("sealed_regimes modified since binding")
    if mismatches:
        raise ValueError(
            "Anti-reward-hacking binding integrity failure:\n  - "
            + "\n  - ".join(mismatches)
            + "\nIf requirements intentionally changed, run `r2s2r code-policy validate --rebind`."
        )
    return contract, binding, report
