"""starVLA client: the handshake's control rate against the model file's expected rate."""

from __future__ import annotations

import pytest

from r2s2r.deploy.runtime.config import ConfigDict
from r2s2r.deploy.runtime.policy_client import starvla
from r2s2r.deploy.runtime.policy_client.base import PolicyBuildContext, PolicyRequestError


class _Connection:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def handshake(monkeypatch):
    """Set the metadata the fake server sends; returns the list of opened connections."""
    state = {"metadata": {}, "connections": []}

    def fake_connect(*_args, **_kwargs):
        connection = _Connection()
        state["connections"].append(connection)
        return connection, dict(state["metadata"])

    monkeypatch.setattr("r2s2r.deploy.runtime.policy_client._ws.connect_ws", fake_connect)
    return state


@pytest.mark.parametrize(
    ("served", "expected"),
    [(20.0, 20.0), (20.004, 20.0), (None, 20.0), (17.0, None), (None, None)],
)
def test_matching_or_unreported_rates_are_accepted(handshake, served, expected):
    if served is not None:
        handshake["metadata"]["control_hz"] = served
    client = starvla.StarVlaPolicyClient("127.0.0.1", 1, expected_control_hz=expected)
    assert client.metadata.get("control_hz") == served


def test_a_server_at_another_rate_is_refused_and_closed(handshake):
    handshake["metadata"]["control_hz"] = 20.0
    with pytest.raises(
        PolicyRequestError, match=r"trained at 20 Hz; this model file expects 17 Hz"
    ):
        starvla.StarVlaPolicyClient("127.0.0.1", 1, expected_control_hz=17.0)
    assert handshake["connections"][0].closed


def test_from_config_reads_the_expected_rate(handshake):
    handshake["metadata"]["control_hz"] = 17.0
    config = ConfigDict(
        host="127.0.0.1",
        port=1,
        backend_options=dict(camera_keys=["cam_high"], expected_control_hz=20),
    )
    with pytest.raises(PolicyRequestError, match="expected_control_hz"):
        starvla.StarVlaPolicyClient.from_config(config, PolicyBuildContext())
