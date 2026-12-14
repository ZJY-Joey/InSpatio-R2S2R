"""Which POST requests the console accepts: not from other web sites, and not of any size."""

from __future__ import annotations

import http.client

import pytest
from _harness import console_config, serve_console

from r2s2r.deploy.station import run

pytestmark = pytest.mark.fast

MIB = 1024 * 1024


@pytest.fixture
def console():
    with serve_console(console_config()) as harness:
        yield harness


def _post(console, headers: dict, body: bytes = b"{}") -> int:
    connection = http.client.HTTPConnection("127.0.0.1", console.port, timeout=10)
    try:
        connection.putrequest("POST", "/api/disconnect", skip_host="Host" in headers)
        for name, value in {"Content-Length": str(len(body)), **headers}.items():
            connection.putheader(name, value)
        connection.endheaders(body)
        return connection.getresponse().status
    finally:
        connection.close()


def _queued(console) -> int:
    return console.runtime.command_queue.qsize()


def test_the_console_page_and_scripts_can_post(console):
    own = {"Origin": f"http://127.0.0.1:{console.port}"}
    assert _post(console, {}) == 200  # curl and Python clients send no Origin
    assert _post(console, own) == 200
    # The page opened by another address of the station, as from an operator's laptop.
    for host in ("192.0.2.7:8090", "Station.local:8090", "[2001:db8::7]:8090"):
        assert _post(console, {"Host": host, "Origin": f"http://{host.lower()}"}) == 200
    assert _queued(console) == 5


@pytest.mark.parametrize("origin", ["http://example.com", "null", "http://127.0.0.1:1", "http://["])
def test_another_site_cannot_post(console, origin):
    assert _post(console, {"Origin": origin}) == 403
    assert _queued(console) == 0


@pytest.mark.parametrize(
    ("length", "status"), [(str(4 * MIB + 1), 413), ("-1", 400), ("many", 400)]
)
def test_a_body_of_a_wrong_size_is_refused_unread(console, length, status):
    assert _post(console, {"Content-Length": length}) == status
    assert _queued(console) == 0
    assert console.get("/api/status").status == 200  # the console goes on


def test_the_console_address_can_be_chosen(monkeypatch):
    chosen = {}
    monkeypatch.setattr(run, "load_config", lambda _path: console_config())
    monkeypatch.setattr(run, "run", lambda _config, **options: chosen.update(options))
    monkeypatch.setattr(run.signal, "signal", lambda *_: None)
    run.main(["--config", "c.py"])
    assert chosen["web_host"] == "0.0.0.0"  # the operator's laptop opens the page by default
    run.main(["--config", "c.py", "--web-host", "127.0.0.1"])
    assert chosen["web_host"] == "127.0.0.1"
