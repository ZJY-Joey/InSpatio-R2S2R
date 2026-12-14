"""The station-client policy adapter of `r2s2r eval`, against stand-in policy servers: chunked
execution, early stop on success, episode resets, and client errors."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import r2s2r
from r2s2r.deploy.core import msgpack_numpy
from r2s2r.deploy.runtime.policy_client.base import PolicyRequestError
from r2s2r.eval.model_cfg import load_model
from r2s2r.eval.policies import make_policy
from r2s2r.eval.policies.r2s2r_client import R2s2rPolicy
from r2s2r.eval.rates import CONFIG_EXPECTED, PUBLISH_RATE

pytestmark = pytest.mark.fast

MODELS = "deploy/runtime/configs/piper/models"
HOME = np.array([0, 0, 0, 0, 0, 0, 0.09] * 2, np.float32)
CONFIG = f"{MODELS}/pi05_basket_20hz.py"


class StarVlaServer:
    """Record msgpack requests and mark each action with its row index."""

    def __init__(self) -> None:
        self.requests = []
        self.handshake = {"control_hz": 20.0, "action_chunk_size": 30}
        self.fail = False

    def send(self, data) -> None:
        self.requests.append(msgpack_numpy.unpackb(data))

    def recv(self):
        if self.fail:
            return "server error"
        actions = np.zeros((1, 30, 14), np.float32)
        actions[0, :, 0] = np.arange(30) / 100
        return msgpack_numpy.packb({"status": "ok", "data": {"actions": actions}})

    def close(self) -> None:
        pass


@pytest.fixture
def server(monkeypatch):
    stub = StarVlaServer()
    monkeypatch.setattr(
        "r2s2r.deploy.runtime.policy_client._ws.connect_ws",
        lambda *a, **k: (stub, stub.handshake),
    )
    return stub


class Ctx:
    """The parts of the simulation context the adapter reads."""

    instruction = "Pick up the object and place it in the basket."

    def __init__(self) -> None:
        self.steps = 0
        self.solved_at: int | None = None
        self.env = SimpleNamespace()  # no imaging recipes: images go through unchanged
        self.image_reads = []

    def success(self):
        return SimpleNamespace(success=self.solved_at is not None and self.steps >= self.solved_at)

    def images(self):
        self.image_reads.append(self.steps)
        return {
            name: SimpleNamespace(rgb=np.full((480, 640, 3), 90, np.uint8))
            for name in ("top", "left_wrist", "right_wrist")
        }


def play(policy, ctx: Ctx, rows: int) -> list:
    """Execute up to `rows` rows as reactive() and ctx.step do; returns the actions."""
    actions = []
    policy.reset(ctx)
    obs = SimpleNamespace(qpos=HOME)
    while len(actions) < rows:
        action = policy.act(obs, None)
        if action is None:
            break
        actions.append(action)
        ctx.steps += 1
    return actions


def test_starvla_runs_15_rows_of_each_30_step_chunk(server):
    policy = make_policy("r2s2r", config=CONFIG, host="127.0.0.1", port=1)
    assert policy.execute_steps == 15 and policy.handshake["control_hz"] == 20.0
    assert policy.config_rates == {PUBLISH_RATE: 20.0, CONFIG_EXPECTED: 20.0}
    ctx = Ctx()
    actions = play(policy, ctx, 31)
    assert len(actions) == 31
    assert ctx.image_reads == [0, 15, 30] and len(server.requests) == 3
    np.testing.assert_allclose([a[0] for a in actions[:16]], [*np.arange(15) / 100, 0.0])
    example = server.requests[0]["payload"]["examples"][0]
    assert len(example["image"]) == 3 and example["lang"] == Ctx.instruction
    np.testing.assert_array_equal(example["state"], HOME)
    assert policy.deployment() == {"client": {"config": CONFIG}, "execute_steps": 15}


def test_template_requires_a_matching_server(server):
    template = Path(r2s2r.__file__).parent / "eval/configs/starvla_pi05_20hz.json"
    model = load_model(template)
    assert model.client["config"] == CONFIG
    server.handshake["control_hz"] = 17.0
    with pytest.raises(PolicyRequestError, match=r"17 Hz.*20 Hz"):
        make_policy(model.policy, **model.client, port=10093)

    server.handshake["control_hz"] = 20.0
    policy = make_policy(model.policy, **model.client, port=10093)
    assert policy.execute_steps == 15
    assert len(play(policy, Ctx(), 30)) == 30
    assert len(server.requests) == 2


def test_a_new_episode_discards_the_previous_queue(server):
    policy = R2s2rPolicy(CONFIG, port=1)
    play(policy, Ctx(), 20)  # ends in the middle of the second chunk
    ctx = Ctx()
    actions = play(policy, ctx, 5)
    assert len(server.requests) == 3 and ctx.image_reads == [0]
    np.testing.assert_allclose([a[0] for a in actions], np.arange(5) / 100)


def test_success_ends_the_episode_at_a_chunk_boundary(server):
    policy = R2s2rPolicy(CONFIG, port=1)
    ctx = Ctx()
    ctx.solved_at = 10
    assert len(play(policy, ctx, 100)) == 15
    assert len(server.requests) == 1


def test_backend_options_reach_the_client(server):
    policy = R2s2rPolicy(CONFIG, {"unnorm_key": "basket"}, port=1)
    play(policy, Ctx(), 1)
    assert server.requests[0]["payload"]["unnorm_key"] == "basket"


def test_a_server_at_another_rate_is_refused(server):
    server.handshake["control_hz"] = 25
    with pytest.raises(PolicyRequestError, match="25 Hz"):
        R2s2rPolicy(CONFIG, port=1)


def test_client_errors_are_kept_as_fatal(server):
    policy = R2s2rPolicy(CONFIG, port=1)
    server.fail = True
    with pytest.raises(PolicyRequestError):
        play(policy, Ctx(), 1)
    assert isinstance(policy.fatal, PolicyRequestError)


def test_execute_steps_must_match_the_synchronous_strategy(monkeypatch):
    monkeypatch.setattr(
        "r2s2r.deploy.runtime.policy_client._ws.connect_ws",
        lambda *a, **k: pytest.fail("unexpected connection"),
    )
    with pytest.raises(ValueError, match="must agree"):
        R2s2rPolicy(CONFIG, {"execute_steps": 8}, port=1)
