"""Install the station image environment and optional native workstation roles from `roles.toml`.
Run from the repository root using the system Python 3.12.

  roles.py install ROLE...         the environment of each ROLE with its dependencies, without the
                                   repository (an image layer that code changes leave alone)
  roles.py finish [--revision REV] the repository, editable, into every installed environment; the
                                   role commands, the image record and each environment's freeze;
                                   then every role's probe, which fails the build if one fails
  roles.py probe ROLE...           imports, forbidden modules, lowest versions, a single OpenCV
  roles.py selftest [--out DIR] [--skip-tests] [--strict]
                                   every role's probe and tests, then the checks across roles
  roles.py lock ROLE... [--dest DIR]
                                   lock-ROLE.txt from the environment's freeze: the next build
                                   installs exactly these versions

R2S2R_VENVS and R2S2R_IMAGE_DIR put the environments and the image directory elsewhere: that is
how the native workstation roles are installed on a host.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VENVS = Path(os.environ.get("R2S2R_VENVS", "/opt/venvs"))
IMAGE = Path(os.environ.get("R2S2R_IMAGE_DIR", "/opt/r2s2r-image"))
ROS_SETUP = Path("/opt/ros/jazzy/setup.bash")
SYSTEM_PYTHON = "/usr/bin/python3"
ACTIVATE = "r2s2r-role.sh"
# What ROS 2's setup.bash adds to an environment; a role without ROS 2 drops it.
ROS_PREFIX = "/opt/ros/"
ROS_ONLY = (
    "PYTHONPATH",
    "AMENT_PREFIX_PATH",
    "CMAKE_PREFIX_PATH",
    "COLCON_PREFIX_PATH",
    "ROS_VERSION",
    "ROS_PYTHON_VERSION",
)
OPENCV = {
    "opencv-python",
    "opencv-python-headless",
    "opencv-contrib-python",
    "opencv-contrib-python-headless",
}


def read_toml(path: Path) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib

    with path.open("rb") as stream:
        return tomllib.load(stream)


def table() -> dict:
    return read_toml(HERE / "roles.toml")


def spec(role: str) -> dict:
    roles = table()["roles"]
    if role not in roles:
        raise SystemExit(f"unknown role {role!r}; roles.toml has {', '.join(roles)}")
    return roles[role]


def installed() -> list[str]:
    """The roles of this image, in the order of roles.toml."""
    return [role for role in table()["roles"] if (VENVS / role / ACTIVATE).is_file()]


def python(role: str) -> Path:
    return VENVS / role / "bin" / "python"


def run(argv: list, **kwargs) -> None:
    argv = [str(arg) for arg in argv]
    print("+", shlex.join(argv), flush=True)
    subprocess.run(argv, check=True, **kwargs)


def activation(role: str, role_spec: dict) -> str:
    """The shell lines that make ``role`` the active environment (entrypoint, role commands)."""
    venv = VENVS / role
    lines = [
        f"# The {role} environment of the r2s2r image (written by tools/image/roles.py).",
        f"export R2S2R_ROLE={role}",
    ]
    if role_spec.get("ros"):
        lines += ["set +u", f"source {ROS_SETUP}"]
    else:
        lines.append(f"unset {' '.join(ROS_ONLY)}  # ROS 2 is for the ROS roles only")
        for key in ("PATH", "LD_LIBRARY_PATH"):
            lines.append(
                f"{key}=$(printf '%s' \"${{{key}:-}}\" | tr ':' '\\n'"
                f" | grep -v '^{ROS_PREFIX}' | paste -sd: -)"
            )
        lines.append("[[ -n $LD_LIBRARY_PATH ]] || unset LD_LIBRARY_PATH")
    lines += [f"export VIRTUAL_ENV={venv}", f'export PATH="{venv}/bin:$PATH"']
    lines += [f"export {key}={shlex.quote(str(value))}" for key, value in env_of(role_spec).items()]
    return "\n".join(lines) + "\n"


def env_of(role_spec: dict) -> dict[str, str]:
    env = role_spec.get("env", {})
    return {key: str(value).replace("{image}", str(IMAGE)) for key, value in env.items()}


def install(role: str) -> None:
    role_spec = spec(role)
    gate = role_spec.get("eula")
    if gate and os.environ.get(gate) != "yes":
        raise SystemExit(f"installing {role} accepts its license (roles.toml): set {gate}=yes")
    venv = VENVS / role
    env = {
        **os.environ,
        **{key: str(value) for key, value in role_spec.get("build_env", {}).items()},
    }
    create = ["uv", "venv", "--python", SYSTEM_PYTHON]
    if role_spec.get("ros"):
        create.append("--system-site-packages")
    run([*create, venv], env=env)
    project = read_toml(ROOT / "pyproject.toml")
    requirements = ["-r", "pyproject.toml"]
    for extra in role_spec.get("extras", []):
        requirements += ["--extra", extra]
    # finish() performs an editable build without build isolation.
    packages = [
        *project["build-system"]["requires"],
        *table()["editable_build_requires"],
        *role_spec.get("packages", []),
    ]
    options = []
    for path in role_spec.get("constraints", []):
        options += ["-c", path]
    lock_file = HERE / f"lock-{role}.txt"
    if lock_file.is_file():
        options += ["-c", lock_file]
    if "overrides" in role_spec:
        options += ["--overrides", role_spec["overrides"]]
    for url in role_spec.get("indexes", []):
        options += ["--extra-index-url", url]
    if "index_strategy" in role_spec:
        options += ["--index-strategy", role_spec["index_strategy"]]
    run(
        ["uv", "pip", "install", "--python", python(role), *requirements, *packages, *options],
        cwd=ROOT,
        env=env,
    )
    (venv / ACTIVATE).write_text(activation(role, role_spec), encoding="utf-8")


def freeze(role: str) -> str:
    done = subprocess.run(
        ["uv", "pip", "freeze", "--python", str(python(role))],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


def check_runtime_consent(roles: list[str]) -> None:
    """Check before writing files or starting a probe that hides the interactive prompt."""
    consent = os.environ.get("OMNI_KIT_ACCEPT_EULA", "").lower()
    if "isaacsim" in roles and consent not in {"yes", "y", "1"}:
        raise SystemExit(
            "Isaac Sim probes require explicit license acceptance. Review tools/image/README.md "
            "and set OMNI_KIT_ACCEPT_EULA=YES only if you accept the NVIDIA Omniverse license."
        )


def finish(revision: str) -> None:
    roles = installed()
    if not roles:
        raise SystemExit(f"no role environments in {VENVS}")
    check_runtime_consent(roles)
    bin_dir, freezes = IMAGE / "bin", IMAGE / "freeze"
    bin_dir.mkdir(parents=True, exist_ok=True)
    freezes.mkdir(parents=True, exist_ok=True)
    for role in roles:
        role_spec = spec(role)
        editable = ["--no-deps", "--no-build-isolation", "-e", ROOT]
        run(["uv", "pip", "install", "--python", python(role), *editable])
        command = bin_dir / f"r2s2r-{role}"
        command.write_text(
            f'#!/usr/bin/env bash\nsource {VENVS / role / ACTIVATE}\nexec r2s2r "$@"\n',
            encoding="utf-8",
        )
        command.chmod(0o755)
        if "launcher" in role_spec:  # e.g. isaaclab.sh -p SCRIPT, as Isaac Lab's launcher takes it
            launcher = bin_dir / role_spec["launcher"]
            launcher.write_text(
                "#!/usr/bin/env bash\n"
                f"# Runs the {role} environment's Python, as Isaac Lab's isaaclab.sh -p does.\n"
                f"source {VENVS / role / ACTIVATE}\n"
                '[[ "${1:-}" == "-p" ]] && shift\n'
                f'exec {python(role)} "$@"\n',
                encoding="utf-8",
            )
            launcher.chmod(0o755)
        (freezes / f"{role}.txt").write_text(freeze(role), encoding="utf-8")
    places = f"R2S2R_VENVS={VENVS} R2S2R_IMAGE_DIR={IMAGE}"
    scripts = {
        "r2s2r-env": (
            "# r2s2r-env ROLE COMMAND...: run COMMAND in the environment of ROLE.\n"
            f'source {VENVS}/"$1"/{ACTIVATE} || exit 2\nshift\nexec "$@"\n'
        ),
        "r2s2r-selftest": f'{places} exec {SYSTEM_PYTHON} {HERE / "roles.py"} selftest "$@"\n',
    }
    for name, body in scripts.items():
        (bin_dir / name).write_text(f"#!/usr/bin/env bash\n{body}", encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    record = {
        "revision": revision,
        "roles": roles,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (IMAGE / "info.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    failed = {}
    for role in roles:
        report = probe(role)
        print(json.dumps(report), flush=True)
        if report["problems"]:
            failed[role] = report["problems"]
    if failed:
        raise SystemExit(f"role probes failed: {json.dumps(failed)}")


@functools.cache
def ros_environment() -> dict[str, str]:
    done = subprocess.run(
        ["bash", "-c", f"set +u; source {ROS_SETUP} >/dev/null && env -0"],
        capture_output=True,
        check=True,
    )
    pairs = (item.split("=", 1) for item in done.stdout.decode().split("\0") if "=" in item)
    return dict(pairs)


def without_ros(env: dict[str, str]) -> dict[str, str]:
    env = {key: value for key, value in env.items() if key not in ROS_ONLY}
    for key in ("PATH", "LD_LIBRARY_PATH"):
        kept = [p for p in env.get(key, "").split(":") if p and not p.startswith(ROS_PREFIX)]
        if kept:
            env[key] = ":".join(kept)
        else:
            env.pop(key, None)
    return env


def environment(role: str) -> dict[str, str]:
    """The process environment of ``role``, as its activation script sets it."""
    role_spec = spec(role)
    env = dict(ros_environment()) if role_spec.get("ros") else without_ros(dict(os.environ))
    venv = VENVS / role
    env.update(R2S2R_ROLE=role, VIRTUAL_ENV=str(venv))
    env["PATH"] = f"{venv}/bin:{env.get('PATH', os.defpath)}"
    env.update(env_of(role_spec))
    return env


def version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


def probe_argv(role: str) -> list[str]:
    """``_probe`` under the role's interpreter; the role's table goes along as JSON."""
    return [str(python(role)), str(HERE / "roles.py"), "_probe", role, json.dumps(spec(role))]


def probe(role: str) -> dict:
    """Run ``_probe`` inside the role's environment; its report."""
    check_runtime_consent([role])
    done = subprocess.run(
        probe_argv(role),
        capture_output=True,
        text=True,
        env=environment(role),
        cwd=ROOT,
        check=False,
    )
    lines = done.stdout.strip().splitlines()
    if lines:
        try:
            report = json.loads(lines[-1])
            if isinstance(report, dict) and "problems" in report:
                return report
        except json.JSONDecodeError:
            pass
    if done.returncode != 0 or not lines:
        return {"role": role, "problems": [f"probe exited {done.returncode}: {done.stderr[-500:]}"]}
    return json.loads(lines[-1])


def probe_here(role: str, role_spec: dict) -> dict:
    """The checks of ``probe``, run by the role's own interpreter."""
    import importlib
    import importlib.metadata
    import importlib.util

    problems: list[str] = []
    versions: dict[str, str | None] = {}
    for module in role_spec.get("imports", []):
        try:
            imported = importlib.import_module(module)
        except Exception as exc:
            problems.append(f"import {module}: {exc!r}")
            continue
        versions[module] = getattr(imported, "__version__", None)
    for module in role_spec.get("forbid", []):
        if importlib.util.find_spec(module) is not None:
            problems.append(f"{module} is installed")
    for module, lowest in role_spec.get("min_versions", {}).items():
        found = versions.get(module) or "0"
        if version_tuple(str(found)) < version_tuple(lowest):
            problems.append(f"{module} {found} is older than {lowest}")
    opencv = sorted(
        {name for dist in importlib.metadata.distributions() if (name := dist.metadata["Name"])}
        & OPENCV
    )
    if len(opencv) > 1:
        problems.append(f"several OpenCV distributions overwrite each other's cv2: {opencv}")
    if role_spec.get("ros"):
        try:  # a ROS 2 message with an array field, filled and read with this numpy
            from sensor_msgs.msg import CameraInfo

            CameraInfo().k = [1.0] * 9
        except Exception as exc:
            problems.append(f"ROS 2 message with an array field: {exc!r}")
    return {
        "role": role,
        "python": sys.version.split()[0],
        "versions": versions,
        "opencv": opencv,
        "problems": problems,
    }


def selftest(out: Path, skip_tests: bool, strict: bool) -> int:
    roles = installed()
    check_runtime_consent(roles)
    out.mkdir(parents=True, exist_ok=True)
    summary = out / "summary.txt"
    record_path = IMAGE / "info.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
    lines = [f"image {record.get('revision', '?')} roles {' '.join(roles)}"]
    print(lines[0], flush=True)
    failures = 0

    def step(name: str, role: str, argv: list[str], optional: bool = False) -> None:
        nonlocal failures
        start = time.monotonic()
        with (out / f"{name}.log").open("w", encoding="utf-8") as log:
            code = subprocess.run(
                argv, cwd=ROOT, env=environment(role), stdout=log, stderr=subprocess.STDOUT
            ).returncode
        text = (out / f"{name}.log").read_text(encoding="utf-8", errors="replace")
        last = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), "")
        status = "ok" if code == 0 else ("unavailable" if optional and not strict else "FAILED")
        if code != 0 and status == "FAILED":
            failures += 1
        line = f"{name:<18} {status:<11} {time.monotonic() - start:6.0f}s  {last[:100]}"
        lines.append(line)
        print(line, flush=True)

    for role in roles:
        step(f"probe_{role}", role, probe_argv(role))
        tests = spec(role).get("tests")
        if tests and not skip_tests:
            pytest = [str(python(role)), "-m", "pytest", "-q", "-p", "no:cacheprovider"]
            step(f"test_{role}", role, [*pytest, *tests])
    for check in table().get("checks", []):
        if not set(check["needs"]) <= set(roles):
            continue
        argv = [arg.replace("{out}", str(out)) for arg in check["run"]]
        step(check["name"], check["role"], argv, optional=check.get("optional", False))
    lines.append(f"result {'PASS' if failures == 0 else f'FAIL ({failures})'}")
    print(lines[-1], flush=True)
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if failures == 0 else 1


def lock(roles: list[str], dest: Path) -> None:
    record_path = IMAGE / "info.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
    revision = record.get("revision", "?")
    for role in roles:
        keep = [
            line
            for line in freeze(role).splitlines()
            if line and not line.startswith(("-e ", "#")) and " @ " not in line
        ]
        header = (
            f"# Lock of the {role} environment: the versions of a verified image ({revision}).\n"
            f"# tools/image/roles.py applies it after the role's constraints. To refresh it,\n"
            f"# delete it, rebuild, run the self-test and `roles.py lock {role}` again.\n"
        )
        path = dest / f"lock-{role}.txt"
        path.write_text(header + "\n".join(keep) + "\n", encoding="utf-8")
        print(f"{path}: {len(keep)} packages")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("install").add_argument("roles", nargs="+")
    finish_parser = commands.add_parser("finish")
    finish_parser.add_argument("--revision", default="unknown")
    commands.add_parser("probe").add_argument("roles", nargs="+")
    probe_parser = commands.add_parser("_probe")
    probe_parser.add_argument("role")
    probe_parser.add_argument("spec", help="the role's table as JSON")
    self_test = commands.add_parser("selftest")
    self_test.add_argument("--out", type=Path, default=Path("/tmp/r2s2r-selftest"))
    self_test.add_argument("--skip-tests", action="store_true")
    self_test.add_argument(
        "--strict", action="store_true", help="optional checks count (e.g. with a GPU passed in)"
    )
    lock_parser = commands.add_parser("lock")
    lock_parser.add_argument("roles", nargs="+")
    lock_parser.add_argument("--dest", type=Path, default=HERE)
    args = parser.parse_args()
    if args.command == "install":
        for role in args.roles:
            install(role)
    elif args.command == "finish":
        finish(args.revision)
    elif args.command == "probe":
        reports = [probe(role) for role in args.roles]
        print(json.dumps(reports, indent=2))
        sys.exit(1 if any(report["problems"] for report in reports) else 0)
    elif args.command == "_probe":
        report = probe_here(args.role, json.loads(args.spec))
        print(json.dumps(report))
        sys.exit(1 if report["problems"] else 0)
    elif args.command == "selftest":
        sys.exit(selftest(args.out, args.skip_tests, args.strict))
    elif args.command == "lock":
        lock(args.roles, args.dest)


if __name__ == "__main__":
    main()
