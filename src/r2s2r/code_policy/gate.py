"""Machine-checked hard acceptance gate over dev or sealed scorecards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class GateReport:
    passed: bool
    split: str
    checks: list[dict[str, Any]]
    failures: list[str]
    summary: dict[str, Any]
    stage: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "passed": self.passed,
            "split": self.split,
            "checks": self.checks,
            "failures": self.failures,
            "summary": self.summary,
        }
        if self.stage:
            out["stage"] = self.stage
        return out


def evaluate_gate(
    contract: dict[str, Any],
    scorecard: dict[str, Any],
    *,
    require_sealed: bool = False,
    stage: str | None = None,
) -> GateReport:
    """Evaluate all numeric acceptance criteria defined in `task_contract.yaml`.

    When `stage` is specified on a `dev` scorecard, optional per-stage thresholds under
    `evaluation.stages.<stage>` are applied so teams can qualify Stage-1 hardware trials
    without mutating `acceptance_criteria` or rebinding `binding.json`. Sealed gates ALWAYS
    enforce the full immutable `acceptance_criteria`.
    """
    ac = dict(contract["acceptance_criteria"])
    eff_stage: str | None = None
    if stage and not require_sealed:
        stages = contract.get("evaluation", {}).get("stages", {})
        if isinstance(stages, dict) and stage in stages:
            st_cfg = stages[stage]
            eff_stage = stage
            for rk in (
                "min_episode_pass_rate",
                "min_regime_pass_rate",
                "min_subgoal_rate",
                "required_safety_rate",
            ):
                if rk in st_cfg:
                    ac[rk] = st_cfg[rk]
    split = str(scorecard.get("split", "unknown"))
    summary = scorecard.get("summary", {})
    by_regime = scorecard.get("by_regime", {})

    checks: list[dict[str, Any]] = []
    failures: list[str] = []

    def _record(name: str, actual: Any, target: Any, ok: bool, detail: str = "") -> None:
        checks.append(
            {"check": name, "actual": actual, "target": target, "passed": ok, "detail": detail}
        )
        if not ok:
            failures.append(
                f"{name}: actual={actual} vs target={target}" + (f" ({detail})" if detail else "")
            )

    if require_sealed:
        _record("split_is_sealed", split, "sealed", split == "sealed")

    ep_rate = float(summary.get("episode_pass_rate", 0.0))
    _record(
        "aggregate_episode_pass_rate",
        round(ep_rate, 4),
        f">= {ac['min_episode_pass_rate']}",
        ep_rate >= float(ac["min_episode_pass_rate"]),
    )

    sub_rate = float(summary.get("subgoal_rate", 0.0))
    _record(
        "aggregate_subgoal_rate",
        round(sub_rate, 4),
        f">= {ac['min_subgoal_rate']}",
        sub_rate >= float(ac["min_subgoal_rate"]),
    )

    safety_rate = float(summary.get("safety_rate", 0.0))
    _record(
        "safety_invariant_rate",
        round(safety_rate, 4),
        f">= {ac['required_safety_rate']}",
        safety_rate >= float(ac["required_safety_rate"]),
    )

    min_regime_rate = float(ac["min_regime_pass_rate"])
    regime_overrides = ac.get("regime_min_pass_rates", {}) or {}
    for regime, stats in sorted(by_regime.items()):
        r_target = float(regime_overrides.get(regime, min_regime_rate))
        r_rate = float(stats.get("episode_pass_rate", 0.0))
        _record(
            f"regime:{regime}",
            round(r_rate, 4),
            f">= {r_target}",
            r_rate >= r_target,
            detail=f"{stats.get('successes', 0)}/{stats.get('episodes', 0)}",
        )

    max_lat = ac.get("max_step_latency_ms")
    if max_lat is not None:
        p95_ms = float(summary.get("p95_step_ms", 0.0))
        _record(
            "p95_step_latency_ms",
            round(p95_ms, 3),
            f"<= {max_lat}",
            p95_ms <= float(max_lat),
        )

    # Custom metric bounds: {"metric_name": {"min": X, "max": Y}}
    agg_metrics = summary.get("mean_metrics", {})
    for m_name, bounds in sorted((ac.get("metric_bounds", {}) or {}).items()):
        if m_name not in agg_metrics:
            _record(f"metric:{m_name}", None, bounds, False, detail="metric missing from scorecard")
            continue
        val = float(agg_metrics[m_name])
        if "min" in bounds:
            _record(
                f"metric:{m_name}:min",
                round(val, 4),
                f">= {bounds['min']}",
                val >= float(bounds["min"]),
            )
        if "max" in bounds:
            _record(
                f"metric:{m_name}:max",
                round(val, 4),
                f"<= {bounds['max']}",
                val <= float(bounds["max"]),
            )

    return GateReport(
        passed=len(failures) == 0,
        split=split,
        checks=checks,
        failures=failures,
        summary=summary,
        stage=eff_stage,
    )
