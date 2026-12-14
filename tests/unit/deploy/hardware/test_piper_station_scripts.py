"""The station scripts find the repository, the driver's settings and the modules they start."""

from __future__ import annotations

import importlib.util
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
STATION = REPO / "stations/piper_dual"
SCRIPTS = ("start_station_ros2.sh", "setup_ros2_env.sh")


def _shell_value(script: str, name: str) -> str:
    """What the script assigns to ``name``, evaluated by bash with the script's own location."""
    text = (STATION / script).read_text(encoding="utf-8")
    lines = []
    for line in text.splitlines():
        if re.match(r"^[A-Z_]+=", line):
            lines.append(line)
        if line.startswith(f"{name}="):
            break
    else:
        raise AssertionError(f"{script} does not assign {name}")
    program = "\n".join(lines) + f'\nprintf %s "${name}"'
    result = subprocess.run(
        ["bash", "-c", program, str(STATION / script)], capture_output=True, text=True, check=True
    )
    return result.stdout


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_parses(script: str) -> None:
    subprocess.run(["bash", "-n", str(STATION / script)], check=True)


@pytest.mark.parametrize(
    ("script", "name"), [(SCRIPTS[0], "REPO_DIR"), (SCRIPTS[1], "PIPER_REPO_DIR")]
)
def test_script_finds_the_repository_root(script: str, name: str) -> None:
    root = Path(_shell_value(script, name))
    assert root == REPO
    assert (root / "pyproject.toml").is_file()
    assert (root / "requirements/station.txt").is_file()


def test_start_script_finds_the_driver_settings() -> None:
    settings = Path(_shell_value(SCRIPTS[0], "SETTINGS"))
    assert settings.name == "four_arm.local.yaml"
    assert (settings.parent / "four_arm.yaml").is_file()
    assert (settings.parent / "camera_bindings.yaml").is_file()


def test_start_script_starts_modules_that_exist() -> None:
    text = (STATION / SCRIPTS[0]).read_text(encoding="utf-8")
    modules = set(re.findall(r'"\$PYTHON" -m ([\w.]+)', text))
    assert len(modules) >= 4
    for module in modules:
        relative = Path("src", *module.split(".")).with_suffix(".py")
        assert (REPO / relative).is_file(), module
    assert importlib.util.find_spec("r2s2r.deploy.station.run") is not None


def _matches(pattern: str, command_line: str) -> bool:
    """Whether ``grep -Eq`` finds the pattern, as the script runs it on a process's arguments."""
    result = subprocess.run(["grep", "-Eq", pattern], input=command_line, text=True, check=False)
    return result.returncode == 0


def test_start_script_clears_a_leftover_console_of_this_version() -> None:
    """The console the script starts is the one it recognises when one still holds the port."""
    text = (STATION / SCRIPTS[0]).read_text(encoding="utf-8")
    (console,) = re.findall(r'^start inspatio "\$PYTHON" -m ([\w.]+)', text, re.MULTILINE)
    (pattern,) = re.findall(r"""ps -o args= -p "\$HOLDER" .*\| grep -Eq '([^']+)'""", text)

    assert console == "r2s2r.deploy.station.run"
    assert _matches(pattern, f"/venv/bin/python -m {console} --config cfg.py --web-port 8090")
    # A console left by a checkout from before the entry point moved.
    assert _matches(pattern, "python -m r2s2r.deploy.runtime.main --config cfg.py")
    # Anything else that holds the port is not killed.
    assert not _matches(pattern, "python -m http.server 8090")
    assert not _matches(pattern, f"python -m {console.replace('.', '_')}")
    assert not _matches(pattern, "python -m r2s2r.deploy.station.station_check cfg.py")


@pytest.mark.parametrize("log_viewer", ["running", "exited", "not started"])
def test_stopping_the_station_always_reaches_the_driver(tmp_path: Path, log_viewer: str) -> None:
    """The script's own clean-up, run on sleeping processes: the arm driver must be stopped even
    when the ``tail`` that shows the key lines has gone first."""
    text = (STATION / SCRIPTS[0]).read_text(encoding="utf-8")
    (stop_all,) = re.findall(r"^stop_all\(\) \{\n.*?^\}\n", text, re.MULTILINE | re.DOTALL)
    viewer = {
        "running": "sleep 60 >/dev/null 2>&1 & TAIL_PID=$!",
        "exited": "true & TAIL_PID=$!; wait $TAIL_PID",
        "not started": "TAIL_PID=",
    }[log_viewer]
    program = f"""set -euo pipefail
RUN_DIR={tmp_path}
sleep 60 >/dev/null 2>&1 & NAMES=(adapter) PIDS=("$!")
echo "driver=${{PIDS[0]}}"
{viewer}
{stop_all}
trap stop_all EXIT
exit 3
"""
    result = subprocess.run(
        ["bash", "-c", program], capture_output=True, text=True, check=False, timeout=30
    )
    (driver,) = re.findall(r"driver=(\d+)", result.stdout)
    running = subprocess.run(["kill", "-0", driver], capture_output=True, check=False)
    if running.returncode == 0:
        subprocess.run(["kill", "-KILL", driver], check=False)
    assert running.returncode != 0, "the driver was left running"
    assert "logs: " in result.stdout
    assert result.returncode == 3
