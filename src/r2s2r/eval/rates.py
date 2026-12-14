"""Control-rate agreement before an evaluation: the simulation task, the station model file, the
policy server's handshake and the training dataset must all run at one rate.

A policy trained at 20 Hz and stepped at 17 Hz (or the reverse) still moves, only too slowly or
too fast, so a mismatch shows up as a lower success rate and not as an error. Every source that
states a rate is listed; any two that differ by more than RATE_TOLERANCE_HZ stop the evaluation,
unless the caller allows the mismatch on purpose (an ablation). The result is kept in eval.json
and report.md as ``rate_check``.
"""

from __future__ import annotations

RATE_TOLERANCE_HZ = 1e-2

TASK = "task_cfg.control_hz"
PUBLISH_RATE = "model_config.inference_cfg.publish_rate"
CONFIG_PERIOD = "model_config.backend_options.period_s"
CONFIG_EXPECTED = "model_config.backend_options.expected_control_hz"
SERVER_PERIOD = "server_handshake.period_s"
SERVER_RATE = "server_handshake.control_hz"
DATASET = "dataset.fps"


class RateMismatchError(RuntimeError):
    """Two sources state control rates further apart than the tolerance."""


def config_rates(cfg) -> dict[str, float]:
    """The rates a station model file states: the main loop's publish rate, and the client's
    period_s or expected_control_hz when its backend options have them."""
    rates = {}
    publish = (cfg.get("inference_cfg") or {}).get("publish_rate")
    if publish:
        rates[PUBLISH_RATE] = float(publish)
    options = (cfg.get("policy") or {}).get("backend_options") or {}
    if options.get("period_s"):
        rates[CONFIG_PERIOD] = 1.0 / float(options["period_s"])
    if options.get("expected_control_hz"):
        rates[CONFIG_EXPECTED] = float(options["expected_control_hz"])
    return rates


def handshake_rates(metadata: dict | None) -> dict[str, float]:
    """Read the control frequency in Hz or convert the reported period in seconds."""
    metadata = metadata or {}
    rates = {}
    if metadata.get("period_s"):
        rates[SERVER_PERIOD] = 1.0 / float(metadata["period_s"])
    if metadata.get("control_hz"):
        rates[SERVER_RATE] = float(metadata["control_hz"])
    return rates


def rate_sources(
    task_hz: float | None,
    model_rates: dict[str, float] | None = None,
    handshake: dict | None = None,
    dataset_fps: float | None = None,
) -> dict[str, float]:
    """Every stated rate, by source name, in Hz."""
    sources = {}
    if task_hz:
        sources[TASK] = float(task_hz)
    sources.update(model_rates or {})
    sources.update(handshake_rates(handshake))
    if dataset_fps:
        sources[DATASET] = float(dataset_fps)
    return sources


def check_rates(
    sources: dict[str, float],
    allow_mismatch: bool = False,
    tolerance_hz: float = RATE_TOLERANCE_HZ,
) -> dict:
    """Compare every stated rate; returns the record kept as rate_check.

    Raises RateMismatchError when two rates differ by more than `tolerance_hz`, unless
    `allow_mismatch`; the record then says the mismatch was allowed.
    """
    values = {name: float(value) for name, value in sources.items()}
    spread = max(values.values()) - min(values.values()) if values else 0.0
    ok = spread <= tolerance_hz + 1e-12
    record = {
        "ok": ok,
        "allowed_mismatch": bool(allow_mismatch and not ok),
        "tolerance_hz": tolerance_hz,
        "spread_hz": spread,
        "sources_hz": values,
    }
    if not ok and not allow_mismatch:
        raise RateMismatchError(describe(record))
    return record


def describe(record: dict) -> str:
    """The rate check as text: the verdict and every source."""
    lines = [
        f"control rates differ by {record['spread_hz']:.4f} Hz "
        f"(tolerance {record['tolerance_hz']:g} Hz):"
        if not record["ok"]
        else f"control rates agree within {record['tolerance_hz']:g} Hz:"
    ]
    lines += [f"  {name}: {value:.4f} Hz" for name, value in record["sources_hz"].items()]
    if not record["ok"] and not record["allowed_mismatch"]:
        lines.append(
            "Use the station model file trained at the task's rate (for 20 Hz data the *_20hz.py "
            "files), or pass --allow-rate-mismatch to evaluate anyway (an ablation)"
        )
    elif record["allowed_mismatch"]:
        lines.append("--allow-rate-mismatch: evaluating anyway, recorded in eval.json")
    return "\n".join(lines)
