"""Repository convention checks for InSpatio-R2S2R.

Run from the repository root:

    python tools/repo_checks.py all                     # everything; CI runs this
    python tools/repo_checks.py layout                  # READMEs, names, sizes, pickles
    python tools/repo_checks.py scope                   # public source and fixture boundaries
    python tools/repo_checks.py hygiene                 # secrets, internal links, paths
    python tools/repo_checks.py links                   # Markdown links and anchors
    python tools/repo_checks.py archive SOURCE.zip      # compare the release with a clean checkout
    python tools/repo_checks.py third-party --check-md  # third_party.yaml, THIRD_PARTY.md
    python tools/repo_checks.py third-party --write-md  # regenerate THIRD_PARTY.md

See the directory conventions linked from AGENTS.md. The script uses the standard library
and reads third_party.yaml with PyYAML when PyYAML is installed.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SELF = "tools/repo_checks.py"

README_SECTIONS = (
    "## Purpose",
    "## Put here",
    "## Do not put here",
    "## Rules",
    "## Imports",
    "## Status",
)
PROJECT_ROOTS = {
    "src",
    "skills",
    "examples",
    "manifests",
    "stations",
    "requirements",
    "docs",
    "tools",
    "tests",
}
README_EXEMPT_DIRS = {"src"}
README_EXEMPT_PREFIXES = ("tests/unit/", "tests/e2e/", "tests/fixtures/", "docs/assets/")
# Resource directories hold files that code reads (configs, web assets, robot descriptions), not
# modules: neither they nor the directories below them need a README, an __init__.py or a
# package-style name.
RESOURCE_DIR_NAMES = {"configs", "static", "assets", "__pycache__"}
# An `assets` directory that is a Python package (it has an __init__.py, for example
# src/r2s2r/simulators/isaac/assets/) holds code, not resources: it and its packages are checked
# like any other directory. Template folders inside resources (no __init__.py) stay exempt.
FORBIDDEN_TOP_LEVEL = {"agents", "benchmarks", "docker", "environments", "qc"}
TECHNICAL_REPORT = "docs/InSpatio-R2S2R.pdf"
STATION_ASSETS = "stations/piper_dual/assets/"
STATION_ROBOT = STATION_ASSETS + "robots/piper_dual/robot.usdc"
STATION_MANIFEST = STATION_ASSETS + "asset_manifest.json"
STATION_SHA256 = "aabf4b873c45e7de749ce6b8b6cee9ecc02fe66666206822313c2c3e625e3182"
# Public examples and fixtures are reviewed by path. An arbitrary file in tests/ is not exempt.
FIXTURE_MESHES = "tests/fixtures/code_policy_dual_arm/assets/meshes"
PUBLIC_MODELS = {
    "examples/01_desktop_quickstart/code_policy_6dof/assets/arm_6dof_robot.xml",
    "examples/01_desktop_quickstart/code_policy_6dof/assets/arm_6dof_scene.xml",
    "src/r2s2r/real2sim/qc/reconstruction_table.usda",
    "tests/fixtures/code_policy_dual_arm/assets/dual_arm_scene.xml",
    "tests/fixtures/instanced_hand.usda",
    "tests/fixtures/piper_like_d435.urdf",
    "tests/fixtures/two_finger_arm.urdf",
    *(
        f"{FIXTURE_MESHES}/{name}_vis.stl"
        for name in ("bar_flat", "bin_shallow", "box_carton", "box_long", "can_tall")
    ),
}
EXTERNAL_FILE = re.compile(
    r"\.(?:usd|usda|usdc|usdz|urdf|xacro|xml|mjcf|sdf|stl|obj|mtl|ply|pcd|glb|gltf|dae|fbx|blend"
    r"|mesh|mdl|exr|hdr|tex|dds|tiff?|bmp|pdf|safetensors|pt|pth|ckpt|bin|onnx|gguf|engine|weights"
    r"|pkl|pickle|h5|hdf5|jsonl|parquet|arrow|npy|npz|bag|mcap|db3|mp4|avi|mkv|mov|webm"
    r"|zip|tar|gz|tgz|bz2|xz|zst|rar|7z|whl|bundle)\Z",
    re.IGNORECASE,
)
DOC_IMAGES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")
# Direct children at policy registration points. Adding a family requires a release review.
POLICY_ENTRIES = {
    "src/r2s2r/policies": {"starvla", "code_policy"},
    "src/r2s2r/train": {"starvla", "sharing.py"},
    "src/r2s2r/serve": {"starvla.py"},
    "src/r2s2r/deploy/runtime/policy_client": {"base.py", "_ws.py", "openpi.py", "starvla.py"},
    "src/r2s2r/eval/configs": {"starvla_pi05_20hz.json"},
    "src/r2s2r/deploy/runtime/configs/piper/models": {
        "pi05_basket_17hz.py",
        "pi05_basket_20hz.py",
        "pi05_qpos.py",
    },
}
SIZE_LIMITS = (
    ("tests/fixtures/", 5 * 2**20),
    ("docs/assets/", 2 * 2**20),
    ("", 1 * 2**20),
)
REQUIREMENT_ROLES = {"desktop", "real2sim", "train", "rl", "station", "server", "dev"}

# Pin the descriptions through their manifest. A clean checkout contains no station originals.
REFERENCE_ASSETS = "manifests/reference_assets.sha256"
REFERENCE_ASSETS_SHA256 = "b205aa6796720b7f295a3503697c2c5351f8ca2e107b64b82744660d06ba2de4"
RETAIL = "examples/02_piper_workcell/code_policy_piper_retail"

TASK_ID = re.compile(r"^(_[a-z][a-z0-9_]*|[a-z][a-z0-9_]*[a-z])$")
EXAMPLE_FOLDER = re.compile(r"^\d{2}_[a-z][a-z0-9_]*$")
STATION_FOLDER = re.compile(r"^[a-z][a-z0-9]*_[a-z][a-z0-9_]*$")
PACKAGE_DIR = re.compile(r"^_?[a-z][a-z0-9_]*$")

BINARY_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".mp4", ".zip")
HYGIENE_PATTERNS = (
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("GitHub token", re.compile(r"\b(?:gh[opsur]_[A-Za-z0-9]{30,}|github_pat_\w{40,})")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("API key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    (
        "internal document link",
        re.compile(r"[a-z0-9-]+\.(?:feishu\.cn|larksuite\.com|larkoffice\.com)"),
    ),
    ("local home path", re.compile(r"(?:/Users/|/home/)[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\")),
    (
        "private IP address",
        re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
            r"|192\.168\.\d{1,3}\.\d{1,3}"
            r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    ("e-mail address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
)
EMAIL_ALLOWED = ("@users.noreply.github.com", "@example.com", "@example.org", "git@github.com")

THIRD_PARTY_FIELDS = ("name", "kind", "license", "source", "version", "usage")
THIRD_PARTY_KINDS = {"code", "weights", "data", "asset", "tool"}
THIRD_PARTY_USAGES = {"default", "optional", "dev", "user-installed"}
SIMPLE_YAML_ITEM = re.compile(r'^  - ([a-z_]+): "([^"]*)"$')
SIMPLE_YAML_FIELD = re.compile(r'^    ([a-z_]+): "([^"]*)"$')


class Findings:
    """Collects problems for one check and prints them, with GitHub annotations in CI."""

    def __init__(self, check: str) -> None:
        self.check = check
        self.items: list[tuple[str, int, str]] = []

    def add(self, path: str, message: str, line: int = 0) -> None:
        # Other checks may quote a broken link or a component name containing a secret.
        for _, pattern in HYGIENE_PATTERNS:
            message = pattern.sub("[redacted]", message)
            path = pattern.sub("[redacted]", path)
        self.items.append((path, line, message))

    def report(self) -> int:
        annotate = os.environ.get("GITHUB_ACTIONS") == "true"
        for path, line, message in self.items:
            location = f"{path}:{line}" if line else path
            print(f"{location}: {message}")
            if annotate:
                print(f"::error file={path},line={line or 1}::{message}")
        status = f"{len(self.items)} problem(s)" if self.items else "ok"
        print(f"[{self.check}] {status}")
        return len(self.items)


def tracked_files() -> list[str]:
    output = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    paths = (path for path in output.decode("utf-8").split("\0") if path)
    return sorted(path for path in paths if (ROOT / path).exists())


def tracked_dirs(files: list[str]) -> set[str]:
    dirs: set[str] = set()
    for path in files:
        parts = path.split("/")[:-1]
        for depth in range(1, len(parts) + 1):
            dirs.add("/".join(parts[:depth]))
    return dirs


def read_text(path: str) -> str | None:
    if path.endswith(BINARY_SUFFIXES):
        return None
    try:
        return (ROOT / path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def is_resource_dir(directory: str, packages: frozenset[str] = frozenset()) -> bool:
    """`packages` are the tracked directories with an __init__.py."""
    parts = directory.split("/")
    for index, part in enumerate(parts):
        if part not in RESOURCE_DIR_NAMES:
            continue
        if part == "assets" and "/".join(parts[: index + 1]) in packages and directory in packages:
            continue
        return True
    return False


def needs_no_readme(directory: str, packages: frozenset[str] = frozenset()) -> bool:
    return (
        directory in README_EXEMPT_DIRS
        or is_resource_dir(directory, packages)
        or any(directory.startswith(prefix) for prefix in README_EXEMPT_PREFIXES)
    )


def check_name(findings: Findings, directory: str) -> None:
    parent, _, name = directory.rpartition("/")
    rules = []
    if parent == "src/r2s2r/tasks":
        rules.append((TASK_ID, "task ids are snake_case words that do not end with a digit"))
    if parent == "examples":
        rules.append((EXAMPLE_FOLDER, "example folders are <two-digit level>_<level name>"))
    if parent == "stations":
        rules.append((STATION_FOLDER, "station folders are <robot>_<arrangement>"))
    if directory.startswith("src/"):
        rules.append((PACKAGE_DIR, "package directories are lowercase snake_case"))
    for pattern, message in rules:
        if not pattern.match(name):
            findings.add(directory, f"bad name: {message} (SKILL.md section 8)")


def check_requirements_file(findings: Findings, path: str) -> None:
    name = path.split("/", 1)[1]
    if "/" in name or name in {"README.md", "upstreams.yaml"}:
        return
    role, _, suffix = name.partition(".")
    if suffix != "txt" or role not in REQUIREMENT_ROLES:
        roles = ", ".join(sorted(REQUIREMENT_ROLES))
        findings.add(path, f"requirements files are <role>.txt with role in: {roles}")


def check_layout(files: list[str]) -> Findings:
    findings = Findings("layout")
    file_set = set(files)
    packages = frozenset(path.rpartition("/")[0] for path in files if path.endswith("/__init__.py"))
    for directory in sorted(tracked_dirs(files)):
        top = directory.split("/")[0]
        if directory in FORBIDDEN_TOP_LEVEL:
            findings.add(directory, "top-level directory that is never created (SKILL.md 3)")
        if top not in PROJECT_ROOTS:
            continue
        if is_resource_dir(directory, packages):
            continue
        check_name(findings, directory)
        if directory.startswith("src/r2s2r") and f"{directory}/__init__.py" not in file_set:
            findings.add(directory, "package directory without __init__.py")
        if needs_no_readme(directory, packages):
            continue
        readme = f"{directory}/README.md"
        if readme not in file_set:
            findings.add(directory, "project directory without README.md (SKILL.md section 3)")
            continue
        text = (ROOT / readme).read_text(encoding="utf-8")
        missing = [section for section in README_SECTIONS if section not in text]
        if missing:
            findings.add(readme, f"missing README sections: {', '.join(missing)}")
    for path in files:
        if path.endswith((".pkl", ".pickle")):
            findings.add(path, "pickle files are never committed (AGENTS.md rule 10)")
        size = (ROOT / path).stat().st_size
        if path == TECHNICAL_REPORT:
            limit = 25 * 2**20
        elif path == STATION_ROBOT:
            limit = 27 * 2**20
        elif path.startswith(STATION_ASSETS + "textures/") and path.endswith(".png"):
            limit = 9 * 2**20
        else:
            limit = next(cap for prefix, cap in SIZE_LIMITS if path.startswith(prefix))
        if size > limit:
            findings.add(
                path,
                f"{size / 2**20:.1f} MiB is over the {limit / 2**20:.0f} MiB limit; "
                "upload it and register it in manifests/",
            )
        if path.startswith("requirements/"):
            check_requirements_file(findings, path)
    return findings


def check_release_file(path: str, data: bytes, findings: Findings) -> None:
    """Apply the same public release boundary to tracked files and source ZIP members."""
    name = path.lower()
    if data.startswith(b"version https://git-lfs.github.com/spec/"):
        findings.add(path, "unresolved Git LFS pointer")
    if data.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PXR-USDC", b"PAR1", b"\x1f\x8b")):
        findings.add(path, "archive or external data in the source release")
    if path == TECHNICAL_REPORT:
        if not data.startswith(b"%PDF-"):
            findings.add(path, "invalid technical report header")
        return
    if path in PUBLIC_MODELS:
        return
    if Path(name).name in {"items_catalog.json", "cases_220_dev.json", "asset_manifest.json"}:
        findings.add(path, "reference metadata belongs outside the source release")
    if name.endswith(DOC_IMAGES):
        if Path(path).parent.as_posix() != "docs/assets":
            findings.add(path, "only documentation images in docs/assets may ship")
    elif EXTERNAL_FILE.search(path) or b"\0" in data:
        findings.add(path, "external asset, data or binary file in the source release")

    for directory, allowed in POLICY_ENTRIES.items():
        if path.startswith(directory + "/"):
            entry = path[len(directory) + 1 :].split("/", 1)[0]
            if entry not in allowed and entry not in {"README.md", "__init__.py"}:
                findings.add(path, "unreviewed policy entry in the source release")
    if path in {"src/r2s2r/cli/train.py", "src/r2s2r/cli/serve.py"}:
        # Parse the policy argument without importing code from the proposed release.
        try:
            choices = [
                ast.literal_eval(keyword.value)
                for call in ast.walk(ast.parse(data))
                if isinstance(call, ast.Call)
                and call.args
                and isinstance(call.args[0], ast.Constant)
                and call.args[0].value == "policy"
                for keyword in call.keywords
                if keyword.arg == "choices"
            ]
        except (SyntaxError, ValueError):
            choices = []
        if len(choices) != 1 or choices[0] not in (("starvla",), ["starvla"]):
            findings.add(path, "policy CLI choices differ from the reviewed release")


def _station_files(files: list[str], findings: Findings) -> set[str]:
    """Allow only the complete reviewed PiPER workcell, including its exact manifest."""
    present = {name for name in files if name.startswith(STATION_ASSETS)}
    if not present:
        return set()
    path = ROOT / STATION_MANIFEST
    if STATION_MANIFEST not in present or path.is_symlink() or not path.is_file():
        findings.add(STATION_MANIFEST, "missing PiPER workcell manifest")
        return set()
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != STATION_SHA256:
        findings.add(STATION_MANIFEST, "unreviewed PiPER workcell manifest")
        return set()
    pins = {
        f"stations/piper_dual/{item['path']}": item["sha256"] for item in json.loads(raw)["files"]
    }
    required = {*pins, STATION_MANIFEST}
    for name in sorted(required ^ present):
        findings.add(name, "PiPER workcell file set differs from the reviewed manifest")
    for name in sorted(present & pins.keys()):
        file = ROOT / name
        if (
            file.is_symlink()
            or not file.is_file()
            or hashlib.sha256(file.read_bytes()).hexdigest() != pins[name]
        ):
            findings.add(name, "PiPER workcell SHA-256 mismatch")
    return required


def check_scope(files: list[str]) -> Findings:
    findings = Findings("scope")
    station = _station_files(files, findings)
    for name in files:
        if name in station:
            continue
        path = ROOT / name
        if path.is_symlink():
            findings.add(name, "links are not allowed in the source release")
            continue
        with path.open("rb") as stream:
            check_release_file(name, stream.read(1 << 20), findings)
    return findings


def check_reference_assets(files: list[str], findings: Findings) -> None:
    """Check the published pins, any installed originals and the Git distribution boundary."""
    manifest = ROOT / REFERENCE_ASSETS
    if (
        not manifest.is_file()
        or hashlib.sha256(manifest.read_bytes()).hexdigest() != REFERENCE_ASSETS_SHA256
    ):
        findings.add(REFERENCE_ASSETS, "missing or changed reference asset checksums")
        return

    # Use only the repository's ignore rules. Developer-specific global excludes must not affect CI.
    result = subprocess.run(
        ["git", "ls-files", "-ci", "--exclude-per-directory=.gitignore", "-z"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    ignored = result.stdout.decode("utf-8").split("\0")
    for path in sorted(set(files).intersection(ignored)):
        findings.add(path, "tracked file conflicts with the repository's .gitignore rules")

    pins = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        pins[name] = digest
    # Preserve the identity check for checkouts that still have the original replay metadata.
    pins["tests/fixtures/agilex_dataset/meta/info.json"] = (
        "af86896388b14fc5d160cb77ba74d476cc9844daa22b2ac7db9392ad5f29df86"
    )
    for name, digest in pins.items():
        path = ROOT / name
        if path.exists() and (
            not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            findings.add(name, "installed reference file differs from its recorded SHA-256")

    # Catch byte-for-byte copies under other names, even outside ignored directories.
    external = set(pins.values())
    for lock in (f"{RETAIL}/assets.sha256", "tools/collect/assets.sha256"):
        if not (ROOT / lock).is_file():
            findings.add(lock, "missing asset manifest")
            continue
        for line in (ROOT / lock).read_text(encoding="utf-8").splitlines():
            external.add(line.split("  ", 1)[0])
    # The pinned station shares its original table textures with the collection lock.
    # Only the exact reviewed files in that directory may also appear in this release.
    station = _station_files(files, findings)
    for name in files:
        if name in pins or name in station:
            continue
        path = ROOT / name
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() in external:
            findings.add(name, "copy of an external reference asset")


def check_hygiene(files: list[str]) -> Findings:
    findings = Findings("hygiene")
    check_reference_assets(files, findings)
    for path in files:
        if path == SELF:
            continue
        text = read_text(path)
        if text is None:
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            for label, pattern in HYGIENE_PATTERNS:
                for match in pattern.finditer(line):
                    found = match.group(0)
                    if label == "e-mail address" and found.endswith(EMAIL_ALLOWED):
                        continue
                    findings.add(path, label, number)
    return findings


def github_anchor(heading: str) -> str:
    text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return text.replace(" ", "-")


def anchors_of(path: Path) -> set[str]:
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    return {github_anchor(heading) for heading in re.findall(r"^#{1,6} (.+)$", text, re.M)}


def check_links(files: list[str]) -> Findings:
    findings = Findings("links")
    for path in files:
        if not path.endswith(".md"):
            continue
        source = ROOT / path
        text = re.sub(r"```.*?```", "", source.read_text(encoding="utf-8"), flags=re.DOTALL)
        links = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'href="([^"]+)"', text)
        for link in links:
            if link.startswith(("http://", "https://", "mailto:")):
                continue
            target, _, fragment = link.partition("#")
            resolved = (source.parent / target).resolve() if target else source
            if not resolved.exists():
                findings.add(path, f"broken link: {link}")
            elif fragment and resolved.suffix == ".md" and fragment not in anchors_of(resolved):
                findings.add(path, f"broken anchor: {link}")
    return findings


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_simple_yaml(text: str) -> list[dict[str, str]]:
    """Strict fallback parser for third_party.yaml when PyYAML is not installed."""
    components: list[dict[str, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#") or line == "components:":
            continue
        if match := SIMPLE_YAML_ITEM.match(line):
            components.append({match[1]: match[2]})
        elif (match := SIMPLE_YAML_FIELD.match(line)) and components:
            components[-1][match[1]] = match[2]
        else:
            sys.exit(f"third_party.yaml:{number}: unsupported syntax here; install PyYAML")
    return components


def load_third_party() -> list[dict[str, str]]:
    text = (ROOT / "third_party.yaml").read_text(encoding="utf-8")
    try:
        import yaml
    except ImportError:
        return parse_simple_yaml(text)
    data = yaml.safe_load(text) or {}
    return list(data.get("components") or [])


def declared_requirements() -> set[str]:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data.get("project", {})
    specs = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        specs.extend(extra)
    specs.extend(data.get("build-system", {}).get("requires", []))
    names = set()
    for spec in specs:
        match = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", spec)
        if match:
            names.add(normalize(match.group(0)))
    return names


def render_third_party_md(components: list[dict[str, str]]) -> str:
    lines = [
        "# Third-party components",
        "",
        "<!-- Generated from third_party.yaml by `python tools/repo_checks.py third-party"
        " --write-md`. Do not edit by hand. -->",
        "",
        "The license of this repository does not cover the components below; each keeps its own"
        " terms. Components marked `user-installed` are never bundled or redistributed.",
        "",
        "| Component | Kind | License | Version | Usage | Source | Notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for component in components:
        cells = [
            component.get("name", ""),
            component.get("kind", ""),
            component.get("license", ""),
            component.get("version", ""),
            component.get("usage", ""),
            f"<{component.get('source', '')}>",
            component.get("notes", ""),
        ]
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
    return "\n".join(lines) + "\n"


def check_third_party(write_md: bool = False, check_md: bool = False) -> Findings:
    findings = Findings("third-party")
    components = load_third_party()
    registered = set()
    for index, component in enumerate(components, start=1):
        label = component.get("name") or f"entry {index}"
        missing = [field for field in THIRD_PARTY_FIELDS if not component.get(field)]
        if missing:
            findings.add("third_party.yaml", f"{label}: missing {', '.join(missing)}")
        if component.get("kind") not in THIRD_PARTY_KINDS:
            findings.add("third_party.yaml", f"{label}: kind must be one of {THIRD_PARTY_KINDS}")
        if component.get("usage") not in THIRD_PARTY_USAGES:
            findings.add("third_party.yaml", f"{label}: usage must be one of {THIRD_PARTY_USAGES}")
        if component.get("pip"):
            name = normalize(component["pip"])
            if name in registered:
                findings.add("third_party.yaml", f"{label}: duplicate pip registration for {name}")
            registered.add(name)
    for name in sorted(declared_requirements() - registered):
        findings.add("pyproject.toml", f"dependency '{name}' is not registered in third_party.yaml")
    rendered = render_third_party_md(components)
    target = ROOT / "THIRD_PARTY.md"
    if write_md:
        target.write_text(rendered, encoding="utf-8")
        print("wrote THIRD_PARTY.md")
    elif check_md and (not target.exists() or target.read_text(encoding="utf-8") != rendered):
        findings.add("THIRD_PARTY.md", "stale; run: tools/repo_checks.py third-party --write-md")
    return findings


def check_archive(archive: Path, files: list[str]) -> Findings:
    """Check the ZIP against the checked-out files, including the report and citation."""
    findings = Findings("archive")
    station = _station_files(files, findings)
    prefix = archive.stem + "/"
    expected = set(files)
    required = {TECHNICAL_REPORT, "CITATION.cff", "CHANGELOG.md", "LICENSE", "NOTICE"}
    for missing in sorted(required - expected):
        findings.add(missing, "required release file missing from checkout")
    with zipfile.ZipFile(archive) as source:
        if source.comment:
            findings.add(archive.name, "use the Git tree, not the commit, as the archive source")
        seen = set()
        for entry in source.infolist():
            name = entry.filename
            if name in seen or not name.startswith(prefix) or ".." in Path(name).parts:
                findings.add(archive.name, "duplicate or invalid archive entry")
                continue
            seen.add(name)
            if entry.is_dir():
                continue
            relative = name.removeprefix(prefix)
            if relative not in expected:
                findings.add(archive.name, "unexpected file in source archive")
                continue
            expected.remove(relative)
            path = ROOT / relative
            if path.is_symlink() or entry.file_size != path.stat().st_size:
                findings.add(relative, "unexpected link or file size")
                continue
            data = source.read(entry)
            if data != path.read_bytes():
                findings.add(relative, "archive bytes differ from the checkout")
            if relative not in station:
                check_release_file(relative, data, findings)
            if relative == "CITATION.cff" and TECHNICAL_REPORT.encode() not in data:
                findings.add(relative, "missing technical report reference")
        for missing in sorted(expected):
            findings.add(missing, "missing from source archive")
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Repository convention checks.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("all", "precommit", "layout", "scope", "hygiene", "links"):
        commands.add_parser(name)
    commands.add_parser("archive").add_argument("zip", type=Path)
    third_party = commands.add_parser("third-party")
    third_party.add_argument("--write-md", action="store_true", help="regenerate THIRD_PARTY.md")
    third_party.add_argument("--check-md", action="store_true", help="fail if the file is stale")
    args = parser.parse_args(argv)

    if args.command == "third-party":
        return 1 if check_third_party(args.write_md, args.check_md).report() else 0

    files = tracked_files()
    if args.command == "archive":
        return int(bool(check_archive(args.zip, files).report()))
    checks = {
        "layout": lambda: check_layout(files),
        "scope": lambda: check_scope(files),
        "hygiene": lambda: check_hygiene(files),
        "links": lambda: check_links(files),
        "third-party": lambda: check_third_party(check_md=True),
    }
    selected = {
        "all": ("layout", "scope", "hygiene", "links", "third-party"),
        "precommit": ("layout", "scope", "hygiene", "links"),
    }.get(args.command, (args.command,))
    problems = sum(checks[name]().report() for name in selected)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
