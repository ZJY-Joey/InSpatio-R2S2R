"""Pytest configuration shared by all tests.

Every test carries at least one environment marker, so CI can select what it runs.
See CONTRIBUTING.md, "Tests".
"""

import pytest

ENVIRONMENT_MARKERS = ("fast", "mujoco", "isaac", "gpu", "real")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    unmarked = [
        item.nodeid
        for item in items
        if not any(item.get_closest_marker(name) for name in ENVIRONMENT_MARKERS)
    ]
    if unmarked:
        markers = ", ".join(ENVIRONMENT_MARKERS)
        listing = "\n  ".join(unmarked)
        raise pytest.UsageError(f"Tests without an environment marker ({markers}):\n  {listing}")
