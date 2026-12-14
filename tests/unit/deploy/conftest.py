"""Markers for the deployment tests.

Every test below this directory runs on a CPU without a simulator, a network or a robot
(hardware and policy servers are faked in-process), so each one gets the ``fast`` marker.

The web tests import their shared helper ``_harness`` by name. Pytest runs in importlib
mode here and does not put test directories on ``sys.path``, so this file adds that one.

The tests in the subdirectories need the ``runtime`` and ``piper`` extras.
"""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "integration" / "web"))


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if HERE in item.path.parents:
            item.add_marker(pytest.mark.fast)
