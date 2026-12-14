"""Console inference strategy selection tests."""

from __future__ import annotations

import json
from typing import cast

from r2s2r.deploy.robots.models.base import Robot
from r2s2r.deploy.runtime.app.state import RuntimeState, SessionMode, SessionState
from r2s2r.deploy.runtime.config import ConfigDict
from r2s2r.deploy.runtime.transport.base import TransportBridge
from r2s2r.deploy.station import run as app
from r2s2r.deploy.ui.console.server import _ensure_ckpt_order


def _config_with_strategies(strategies):
    return ConfigDict(inference_strategies=strategies)


def _runtime_and_session() -> tuple[RuntimeState, SessionState]:
    runtime = RuntimeState(
        robot=cast(Robot, object()),
        transport=cast(TransportBridge, object()),
    )
    session = SessionState(selected_task="push black block", mode=SessionMode.REAL)
    return runtime, session


def test_console_autoselects_the_only_inference_strategy():
    config = _config_with_strategies(
        {"sync": {"type": "BaseInferStrategy", "args": {"execute_horizon": 5}}}
    )
    runtime, session = _runtime_and_session()

    assert app._select_only_inference_strategy_if_needed(config, runtime, session)
    assert runtime.selected_inference_strategy_key == "sync"
    assert runtime.infer_strategy is not None


def test_console_setup_uses_only_inference_strategy(monkeypatch):
    config = _config_with_strategies(
        {"sync": {"type": "BaseInferStrategy", "args": {"execute_horizon": 5}}}
    )
    runtime, session = _runtime_and_session()
    calls = []

    def fake_run_setup(config, runtime, session, fail_fast=False):
        calls.append(fail_fast)
        return True

    monkeypatch.setattr(app, "run_setup", fake_run_setup)

    app._handle_web_command("web:setup", config, runtime, session)

    assert runtime.selected_inference_strategy_key == "sync"
    assert calls == [True]


def test_console_setup_keeps_multi_strategy_choice_explicit(monkeypatch):
    config = _config_with_strategies(
        {
            "sync": {"type": "BaseInferStrategy", "args": {}},
            "rtc": {"type": "RtcInferStrategy", "args": {}},
        }
    )
    runtime, session = _runtime_and_session()

    def fail_run_setup(*args, **kwargs):
        raise AssertionError("run_setup should not run without an explicit strategy")

    monkeypatch.setattr(app, "run_setup", fail_run_setup)

    app._handle_web_command("web:setup", config, runtime, session)

    assert runtime.selected_inference_strategy_key is None
    assert session.last_error == "Select inference strategy first: 1.sync  2.rtc"


def test_eval_ssh_start_requires_explicit_ssh_fields():
    ckpt = cast(ConfigDict, object())
    eval_cfg = ConfigDict(checkpoints=(ckpt,))

    assert not app._should_start_eval_ssh(eval_cfg)

    eval_cfg = ConfigDict(
        checkpoints=(ckpt,),
        enable_ssh_forward=True,
        ssh=ConfigDict(host="127.0.0.1", user="remote-user", port=8000),
    )

    assert app._should_start_eval_ssh(eval_cfg)


def test_eval_bootstrap_uses_default_ckpt_slot(monkeypatch):
    ckpt_config = ConfigDict(policy=ConfigDict(port=9080))
    ckpt = ConfigDict(
        name="local_policy",
        host="127.0.0.1",
        port=9080,
        config=ckpt_config,
    )
    eval_cfg = ConfigDict(
        checkpoints=(ckpt,),
        inference_strategy="sync",
        shuffle_ckpts=False,
        cli_mode="real",
    )
    config = ConfigDict(eval=eval_cfg, eval_cfg=eval_cfg)
    runtime, session = _runtime_and_session()
    runtime.ckpt_order = [0]
    connected_ports = []

    def fake_connect_policy(config, runtime, session, **kwargs):
        connected_ports.append(config.policy.port)
        return True

    monkeypatch.setattr(app, "connect_policy", fake_connect_policy)
    monkeypatch.setattr(app, "select_mode", lambda *args, **kwargs: None)
    monkeypatch.setattr(app, "select_inference_strategy", lambda *args, **kwargs: None)
    monkeypatch.setattr(app, "rebuild_eval_episode_logger", lambda *args, **kwargs: None)

    _ensure_ckpt_order(config, runtime)
    app._handle_web_command("web:bootstrap", config, runtime, session)

    assert runtime.ckpt_order == [0]
    assert runtime.active_ckpt_slot == 0
    assert runtime.active_config is not None
    assert runtime.active_config.policy.port == 9080
    assert connected_ports == [9080]


def test_emptied_strategy_field_goes_back_to_the_default_instead_of_the_last_value():
    config = ConfigDict(
        inference_cfg=dict(inference_rate=3.0, publish_rate=30),
        inference_strategies={"async": {"type": "AsyncLinearOverlapInferStrategy", "args": {}}},
    )
    runtime, session = _runtime_and_session()
    app._handle_web_command("web:select_strategy:async", config, runtime, session)

    def update(rate, args):
        payload = json.dumps({"inference_rate": rate, "strategies": {"async": args}})
        # The main loop hands the previously patched config back in, as it does live.
        app._handle_web_command(
            "web:update_infer_params:" + payload, runtime.active_config or config, runtime, session
        )
        return runtime.infer_strategy

    strategy = update(8, {"execute_horizon": 20})
    assert (strategy.execute_horizon, strategy.inference_rate) == (20, 8.0)
    strategy = update(3, {"execute_horizon": None, "latency_k": None})
    assert (strategy.execute_horizon, strategy.inference_rate) == (None, 3.0)


def test_fixed_params_cannot_be_changed_from_the_page():
    config = ConfigDict(
        inference_cfg=dict(
            inference_rate=3.0,
            publish_rate=1 / 0.06,
            fixed_params=("publish_rate", "execute_horizon"),
        ),
        inference_strategies={
            "serial": {"type": "BaseInferStrategy", "args": {"execute_horizon": 16}}
        },
    )
    runtime, session = _runtime_and_session()
    app._handle_web_command("web:select_strategy:serial", config, runtime, session)
    payload = {"publish_rate": 10, "strategies": {"serial": {"execute_horizon": 14}}}
    app._handle_web_command(
        "web:update_infer_params:" + json.dumps(payload), config, runtime, session
    )
    assert runtime.active_config.inference_cfg.publish_rate == 1 / 0.06
    assert runtime.infer_strategy.execute_horizon == 16
    assert "execute_horizon, publish_rate" in session.last_error


class _TimedPolicy:
    """A test client that tracks its own step clock."""

    def __init__(self) -> None:
        self.timing: list[tuple[float, int | None]] = []

    def set_timing(self, period_s: float, execute_steps: int | None) -> None:
        self.timing.append((round(period_s, 6), execute_steps))


def test_page_changes_reach_a_policy_client_that_keeps_its_own_clock():
    config = ConfigDict(
        inference_cfg=dict(inference_rate=3.0, publish_rate=1 / 0.06),
        inference_strategies={
            "serial": {"type": "BaseInferStrategy", "args": {"execute_horizon": 16}}
        },
    )
    runtime, session = _runtime_and_session()
    runtime.policy = cast("object", _TimedPolicy())
    app._handle_web_command("web:select_strategy:serial", config, runtime, session)
    assert runtime.policy.timing == [(0.06, 16)]

    payload = {"publish_rate": 10, "strategies": {"serial": {"execute_horizon": 8}}}
    app._handle_web_command(
        "web:update_infer_params:" + json.dumps(payload), config, runtime, session
    )
    assert runtime.infer_strategy.execute_horizon == 8
    assert runtime.active_config.inference_cfg.publish_rate == 10
    assert runtime.policy.timing[-1] == (0.1, 8)

    payload = {"publish_rate": 10, "strategies": {"serial": {"execute_horizon": None}}}
    app._handle_web_command(
        "web:update_infer_params:" + json.dumps(payload), config, runtime, session
    )
    assert runtime.policy.timing[-1] == (0.1, None)  # exec steps emptied: the whole chunk


def test_a_policy_client_without_its_own_clock_is_left_alone():
    config = ConfigDict(
        inference_cfg=dict(inference_rate=3.0, publish_rate=30),
        inference_strategies={
            "serial": {"type": "BaseInferStrategy", "args": {"execute_horizon": 16}}
        },
    )
    runtime, session = _runtime_and_session()
    runtime.policy = cast("object", object())
    app._handle_web_command("web:select_strategy:serial", config, runtime, session)
    payload = {"publish_rate": 10, "strategies": {"serial": {"execute_horizon": 8}}}
    app._handle_web_command(
        "web:update_infer_params:" + json.dumps(payload), config, runtime, session
    )
    assert runtime.infer_strategy.execute_horizon == 8
