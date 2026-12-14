"""A local, writable view of a LeRobot v2.1 dataset for StarVLA (AGENTS.md rule 11).

StarVLA reads ``meta/modality.json`` and writes ``meta/stats_gr00t.json`` and
``meta/steps_data_index.pkl`` next to the data, and loads that ``.pkl`` with ``pickle.load``
when it is there. So training never points StarVLA at a dataset; it points it at a view:

    <view_root>/piper_dual/
    ├── meta/      a real folder: modality.json (generated here), one link per whitelisted
    │              metadata file of the source, and StarVLA's own caches
    ├── data   ->  <source>/data       one link for the whole folder
    └── videos ->  <source>/videos     one link for the whole folder

``meta/`` is a real folder because that is where StarVLA writes, and the only place it reads a
pickle from; the source's own ``meta/`` is never reachable through the view.
Security item V8: StarVLA never unpickles a file it did not write in this run.
- Pickle files in the source (typically a ``meta/steps_data_index.pkl`` that StarVLA left there
  when it was once pointed at the dataset itself) are never linked: the whitelist matches no
  pickle. They are skipped with a warning that names them.
- A view that holds a pickle other than StarVLA's own step cache is refused; that cache is
  deleted before every run.

``data`` and ``videos`` are linked as whole folders, so that a view of any size is two links and
takes a few folder listings to build or to check; a link per file costs several requests per
file on a network file system, for every machine of a run at every start. A folder is linked
whole only while everything in it is whitelisted (``data/chunk-*/episode_*.parquet``,
``videos/chunk-*/<key>/episode_*.mp4``). StarVLA computes its statistics from every parquet
file it finds under ``data/``, so when a folder holds anything else (a note, a pickle, a stray
parquet file, a link to another folder) the view falls back to one link per whitelisted file
for that folder, and nothing else of the source is visible. This is checked again at every
start. A view that already holds a real ``data`` or ``videos`` folder keeps its links per file;
delete the view to have it built anew.

Use one view root per training run: the caches in ``meta/`` belong to the run that wrote them,
and every start deletes them.
Nothing is ever written into the source.

Every node of a multi-node run builds the same view before it starts its training processes, so
``build_view`` is safe to run at the same time on several nodes: a link that another node made
in the meantime is accepted, the generated files are replaced atomically, and the marker is the
first file written, so that a node which meets a half-built view can tell it is one.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import time
from pathlib import Path

from r2s2r.contracts.dataset import DatasetInfo, validate_meta, validate_tasks
from r2s2r.datasets import schema
from r2s2r.policies.starvla import data_config

MODALITY_FILE = "meta/modality.json"
MARKER_FILE = "meta/r2s2r_view.json"
STEPS_CACHE = "meta/steps_data_index.pkl"  # written by StarVLA inside the view
STATS_CACHE = "meta/stats_gr00t.json"
PICKLE_SUFFIXES = (".pkl", ".pickle")
MARKER_WAIT_S = 5.0  # how long to wait for the marker of a view another node is creating
LINKED_FOLDERS = ("data", "videos")  # linked whole while all they hold is whitelisted
log = logging.getLogger(__name__)
WHITELIST = (
    re.compile(r"meta/(info\.json|episodes\.jsonl|tasks\.jsonl|episodes_stats\.jsonl|stats\.json)"),
    re.compile(r"data/chunk-\d{3}/episode_\d{6}\.parquet"),
    re.compile(r"videos/chunk-\d{3}/observation\.images\.[A-Za-z0-9_]+/episode_\d{6}\.mp4"),
)


class ViewError(ValueError):
    """The source or the view cannot be used safely."""


def modality() -> dict:
    """The content of ``meta/modality.json``: how StarVLA slices the columns. It holds no
    statistics, so every dataset with this layout has the same file; StarVLA requires it (with
    the video resolution and fps of ``info.json``) to be identical across a mixture."""

    def split(column: str) -> dict:
        return {
            name: {
                "original_key": column,
                "start": start,
                "end": end,
                "absolute": True,
                "dtype": "float32",
            }
            for name, (start, end) in data_config.SPLITS.items()
        }

    return {
        "state": split(schema.STATE),
        "action": split(schema.ACTION),
        "video": {
            name: {"original_key": schema.image_key(cam)} for cam, name in schema.CAMERAS.items()
        },
        "annotation": {"human.action.task_description": {"original_key": "task_index"}},
    }


def _entries(root: Path, *, follow_links: bool) -> dict[str, str]:
    """Everything below ``root`` as ``{relative path: kind}``, from one listing per folder and no
    call per file. Kinds: ``"dir"`` (a real folder; entered), ``"file"``, ``"link"`` and
    ``"other"``. With ``follow_links``, a link to a file counts as ``"file"`` (the files of a
    dataset in the Hugging Face cache are links to blobs) and any other link as ``"other"``;
    without it every link is ``"link"``. A linked folder is never entered."""
    found: dict[str, str] = {}
    pending = [("", root)]
    while pending:
        prefix, folder = pending.pop()
        with os.scandir(folder) as listing:
            for entry in listing:
                name = prefix + entry.name
                if entry.is_symlink():
                    if not follow_links:
                        found[name] = "link"
                    else:
                        found[name] = "file" if entry.is_file() else "other"
                elif entry.is_dir(follow_symlinks=False):
                    found[name] = "dir"
                    pending.append((name + "/", Path(entry.path)))
                else:
                    found[name] = "file" if entry.is_file(follow_symlinks=False) else "other"
    return found


def _pickles(entries: dict[str, str]) -> list[str]:
    return sorted(name for name in entries if Path(name).suffix.lower() in PICKLE_SUFFIXES)


def _is_whitelisted(name: str) -> bool:
    return any(rule.fullmatch(name) for rule in WHITELIST)


def _whitelisted(entries: dict[str, str]) -> list[str]:
    return sorted(
        name for name, kind in entries.items() if kind == "file" and _is_whitelisted(name)
    )


def whitelisted(source: Path) -> list[str]:
    """The source files a view makes visible, as paths relative to ``source``."""
    return _whitelisted(_entries(Path(source), follow_links=True))


def _whole_folders(entries: dict[str, str], wanted: list[str]) -> set[str]:
    """The ``LINKED_FOLDERS`` of a source that can be linked whole: real folders in which every
    file is whitelisted and every folder leads to a whitelisted file."""
    leading = {parent.as_posix() for name in wanted for parent in Path(name).parents}
    whole = {folder for folder in LINKED_FOLDERS if entries.get(folder) == "dir"}
    for name, kind in entries.items():
        top = name.split("/", 1)[0]
        if top in whole and name != top:
            clean = name in leading if kind == "dir" else kind == "file" and _is_whitelisted(name)
            if not clean:
                whole.discard(top)
    return whole


def check_source(source: Path, entries: dict[str, str] | None = None) -> DatasetInfo:
    """Refuse a source with invalid metadata or another state/action/camera layout; returns its
    ``info.json``. Pickle files in it are never made visible in the view (the whitelist matches
    none, and a folder that holds one is not linked whole); they are reported. ``entries`` is
    the listing of the source when the caller already has it."""
    if entries is None:
        entries = _entries(source, follow_links=True)
    pickles = _pickles(entries)
    if pickles:
        if any(_is_whitelisted(name) for name in pickles):
            raise ViewError(f"{source}: a whitelisted path is a pickle file: {pickles}")
        log.warning(
            "%s holds pickle files; they are not linked into the view and never loaded: %s. "
            "They are usually a StarVLA cache from training on the dataset directly; "
            "deleting them is safe.",
            source,
            pickles,
        )
    info = validate_meta(source)
    features = info.features
    for key in (schema.STATE, schema.ACTION):
        if key not in features or features[key].shape != [data_config.STATE_DIM]:
            raise ViewError(f"{source}: {key} must be a {data_config.STATE_DIM}-vector")
    missing = {schema.image_key(cam) for cam in schema.CAMERAS} - set(info.video_keys)
    if missing:
        raise ViewError(f"{source}: missing video features {sorted(missing)}")
    if abs(info.fps - data_config.CONTROL_HZ) > 1e-9:
        raise ViewError(f"{source}: fps is {info.fps}, {data_config.ROBOT_TYPE} needs 20")
    return info


def describe(source: Path, info: DatasetInfo) -> dict:
    """The content of the marker file: the dataset this is a view of. ``export`` copies it into
    the card of a policy trained on the view."""
    tasks = [record.task for record in validate_tasks(source / "meta" / "tasks.jsonl")]
    return {
        "source": str(source),
        "episodes": info.total_episodes,
        "frames": info.total_frames,
        "tasks": tasks,
    }


def _write_atomic(path: Path, text: str) -> None:
    """Write ``path`` so that a concurrent reader sees the old or the new content, never a part."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        Path(temporary).chmod(0o644)
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _marker_appears(marker: Path) -> bool:
    """Whether ``marker`` is there, waiting ``MARKER_WAIT_S`` for a node that is creating the
    view right now. Listing the folder first makes an NFS client forget that it once looked the
    file up in vain; without it the client answers "no such file" for another 30 s."""
    deadline = time.monotonic() + MARKER_WAIT_S
    while True:
        if marker.parent.is_dir():
            list(marker.parent.iterdir())
        if marker.is_file():
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)


def _link(link: Path, target: Path) -> None:
    """Make ``link`` point at ``target``; a link that already does is accepted."""
    try:
        link.symlink_to(target)
    except FileExistsError:
        # Made by an earlier build, or by another node a moment ago. What counts is the link's
        # own target, not where it finally leads: the files of a downloaded dataset are often
        # links themselves (the Hugging Face cache).
        if not (link.is_symlink() and link.readlink() == target):
            raise ViewError(f"{link} exists and does not link to the source") from None


def build_view(source: str | Path, view_root: str | Path) -> Path:
    """Create or refresh the view of ``source`` at ``<view_root>/piper_dual`` and return it.

    An existing folder there is reused only if it is a view of the same source (its marker file
    says so); anything else is refused, so a dataset is never mistaken for a view."""
    source = Path(source).resolve()
    view = Path(view_root).resolve() / data_config.DATASET_NAME
    if view == source or view.is_relative_to(source) or source.is_relative_to(view):
        raise ViewError("the view and the source must not contain each other")
    entries = _entries(source, follow_links=True)
    info = check_source(source, entries)
    wanted = _whitelisted(entries)
    whole = _whole_folders(entries, wanted)
    marker = view / MARKER_FILE
    present: dict[str, str] = {}
    if view.exists():
        if view.is_symlink() or (view / "meta").is_symlink():
            raise ViewError(f"{view} and its meta directory must be local directories")
        if not _marker_appears(marker):
            raise ViewError(f"{view} exists and is not an r2s2r view; choose another view root")
        if json.loads(marker.read_text(encoding="utf-8")).get("source") != str(source):
            raise ViewError(f"{view} is a view of another dataset; choose another view root")
        (view / STEPS_CACHE).unlink(missing_ok=True)
        (view / STATS_CACHE).unlink(missing_ok=True)
        present = _entries(view, follow_links=False)
        foreign = _pickles(present)
        if foreign:
            raise ViewError(f"{view} holds pickle files it did not create: {foreign}")
        # A view built with one link per file keeps that form.
        whole -= {folder for folder in LINKED_FOLDERS if present.get(folder) == "dir"}
        # Drop our own links to what the source no longer offers: a file that is gone, and a
        # whole folder that now holds something outside the whitelist or is gone itself.
        keep = set(wanted) | whole
        for name, kind in list(present.items()):
            ours = name in LINKED_FOLDERS or _is_whitelisted(name)
            if kind == "link" and ours and name not in keep:
                link = view / name
                try:
                    if link.readlink() == source / name:
                        link.unlink()
                except OSError:  # another node of the run dropped or replaced it already
                    continue
                del present[name]
    marker.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(marker, json.dumps(describe(source, info), indent=1) + "\n")
    for folder in sorted(whole):
        _link(view / folder, source / folder)
    made = {view / "meta"}
    for name in wanted:
        if name.split("/", 1)[0] in whole:
            continue
        link = view / name
        if present.get(name) == "link":  # there already: one request to check where it points
            if link.readlink() != source / name:
                raise ViewError(f"{link} exists and does not link to the source")
            continue
        if link.parent not in made:
            link.parent.mkdir(parents=True, exist_ok=True)
            made.add(link.parent)
        _link(link, source / name)
    _write_atomic(view / MODALITY_FILE, json.dumps(modality(), indent=2) + "\n")
    return view
