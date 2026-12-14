"""`r2s2r.train.starvla`: the whitelisted local view, the training command and the export layout.
StarVLA is not installed here; nothing below imports it."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from r2s2r.datasets import schema
from r2s2r.policies.starvla import data_config, package
from r2s2r.train.starvla import cli, export, view

pytestmark = pytest.mark.fast

REFERENCE = Path(__file__).parent / "data/modality_reference.json"


def test_modality_matches_the_existing_inspatio_datasets():
    """StarVLA refuses a mixture whose modality descriptions differ, so the generated file must be
    identical to the one of the datasets it already trains on."""
    generated = view.modality()
    assert generated == json.loads(REFERENCE.read_text())
    features = schema.features(20)
    for group in ("state", "action"):
        for item in generated[group].values():
            assert features[item["original_key"]]["shape"] == [14]
    assert {item["original_key"] for item in generated["video"].values()} == {
        schema.image_key(camera) for camera in schema.CAMERAS
    }


def make_source(root: Path) -> Path:
    meta = root / "meta"
    meta.mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "robot_type": schema.ROBOT_TYPE,
        "total_episodes": 1,
        "total_frames": 2,
        "total_tasks": 1,
        "total_videos": 3,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 20,
        "splits": {"train": "0:1"},
        "data_path": schema.DATA_PATH,
        "video_path": schema.VIDEO_PATH,
        "features": schema.features(20),
    }
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "episodes.jsonl").write_text('{"episode_index": 0, "tasks": ["t"], "length": 2}\n')
    (meta / "tasks.jsonl").write_text('{"task_index": 0, "task": "t"}\n')
    (meta / "stats.json").write_text("{}")
    (meta / "modality.json").write_text('{"foreign": true}')  # never linked: generated instead
    (meta / schema.EXTRA_PATH.split("/")[1]).write_text("{}\n")
    data = root / schema.DATA_PATH.format(**schema.paths_for(0))
    data.parent.mkdir(parents=True)
    data.write_bytes(b"PAR1")
    (data.parent / "notes.txt").write_text("not whitelisted")
    for camera in schema.CAMERAS:
        key = schema.image_key(camera)
        video = root / schema.VIDEO_PATH.format(**schema.paths_for(0, video_key=key))
        video.parent.mkdir(parents=True)
        video.write_bytes(b"mp4")
    return root


def links(built: Path) -> list[str]:
    """The links of a view, as paths relative to it. A linked folder is one link, not entered."""
    found = []
    for folder, folders, files in os.walk(built):
        found += [Path(folder, name) for name in folders + files if Path(folder, name).is_symlink()]
    return sorted(path.relative_to(built).as_posix() for path in found)


def view_links(source: Path, whole: tuple[str, ...] = ("videos",)) -> list[str]:
    """The links a view of ``source`` must hold: the folders in ``whole`` as one link each, a
    link per whitelisted file for the rest. ``make_source`` puts a note next to the data, so by
    default only ``videos`` is whole."""
    files = [name for name in view.whitelisted(source) if name.split("/")[0] not in whole]
    return sorted([*files, *whole])


def snapshot(root: Path) -> dict:
    return {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_view_links_only_whitelisted_files_and_never_writes_the_source(tmp_path):
    source = make_source(tmp_path / "dataset")
    before = snapshot(source)
    built = view.build_view(source, tmp_path / "views")
    assert built == (tmp_path / "views" / data_config.DATASET_NAME).resolve()
    linked = links(built)
    assert linked == view_links(source)
    assert "meta/modality.json" not in linked and not any("notes" in name for name in linked)
    # The note keeps `data` from being linked whole, so it is not visible; every whitelisted
    # file is, through a link of its own or through the link of its folder.
    assert not (built / "data").is_symlink() and (built / "videos").is_symlink()
    assert not (built / "data/chunk-000/notes.txt").exists()
    for name in view.whitelisted(source):
        assert (built / name).read_bytes() == (source / name).read_bytes()
    assert json.loads((built / view.MODALITY_FILE).read_text()) == view.modality()
    assert not (built / view.MODALITY_FILE).is_symlink() and (built / "meta").is_dir()
    # The marker says which dataset this is a view of; export copies it into the policy card.
    assert json.loads((built / view.MARKER_FILE).read_text()) == {
        "source": str(source.resolve()),
        "episodes": 1,
        "frames": 2,
        "tasks": ["t"],
    }
    # StarVLA's caches land in the view, never in the source
    (built / view.STEPS_CACHE).write_bytes(b"\x80\x04.")
    assert view.build_view(source, tmp_path / "views") == built
    assert not (built / view.STEPS_CACHE).exists()
    assert snapshot(source) == before


def test_view_of_a_source_made_of_links_can_be_refreshed(tmp_path):
    """A downloaded dataset in the Hugging Face cache: every file is a link to a blob."""
    files = make_source(tmp_path / "files")
    source = tmp_path / "cache" / "snapshots" / "revision"
    for path in sorted(p for p in files.rglob("*") if p.is_file()):
        link = source / path.relative_to(files)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(path)

    built = view.build_view(source, tmp_path / "views")
    linked = links(built)
    assert linked == view_links(source)
    assert all((built / name).readlink() == source / name for name in linked)
    before = snapshot(files)

    assert view.build_view(source, tmp_path / "views") == built  # the refresh before every run
    assert snapshot(files) == before
    # A link that leads elsewhere is still refused.
    (built / linked[0]).unlink()
    (built / linked[0]).symlink_to(files / linked[0])
    with pytest.raises(view.ViewError, match="does not link to the source"):
        view.build_view(source, tmp_path / "views")


def test_folders_that_hold_only_whitelisted_files_are_linked_whole(tmp_path):
    """Two links for a dataset of any size: a link per file costs several requests per file on a
    network file system, on every machine of a run at every start."""
    source = make_source(tmp_path / "dataset")
    (source / "data/chunk-000/notes.txt").unlink()
    before = snapshot(source)
    built = view.build_view(source, tmp_path / "views")
    assert links(built) == view_links(source, whole=("data", "videos"))
    assert (built / "data").readlink() == source.resolve() / "data"
    assert (built / "meta").is_dir() and not (built / "meta").is_symlink()  # StarVLA writes here
    for name in view.whitelisted(source):
        assert (built / name).read_bytes() == (source / name).read_bytes()
    (built / view.STEPS_CACHE).write_bytes(b"\x80\x04.")
    assert view.build_view(source, tmp_path / "views") == built  # the refresh before every run
    assert links(built) == view_links(source, whole=("data", "videos"))
    assert not (built / view.STEPS_CACHE).exists() and snapshot(source) == before
    # A folder link that leads elsewhere is refused, like a file link that does.
    other = make_source(tmp_path / "other")
    (built / "videos").unlink()
    (built / "videos").symlink_to(other / "videos")
    with pytest.raises(view.ViewError, match="does not link to the source"):
        view.build_view(source, tmp_path / "views")


def add_file(source: Path) -> str:
    (source / "videos/chunk-000/notes.txt").write_text("not whitelisted")
    return "videos/chunk-000/notes.txt"


def add_parquet(source: Path) -> str:
    """StarVLA computes its statistics from every parquet file it finds under data/."""
    (source / "data/chunk-000/notes.txt").unlink()
    (source / "data/chunk-000/copy_of_episode.parquet").write_bytes(b"PAR1")
    return "data/chunk-000/copy_of_episode.parquet"


def add_empty_folder(source: Path) -> str:
    (source / "videos/chunk-001").mkdir()
    return "videos/chunk-001"


def add_linked_folder(source: Path) -> str:
    (source.parent / "elsewhere").mkdir()
    (source / "videos/chunk-000/elsewhere").symlink_to(source.parent / "elsewhere")
    return "videos/chunk-000/elsewhere"


@pytest.mark.parametrize("add", [add_file, add_parquet, add_empty_folder, add_linked_folder])
def test_a_folder_that_holds_anything_else_is_linked_file_by_file(tmp_path, add):
    source = make_source(tmp_path / "dataset")
    stray = add(source)
    top = stray.split("/")[0]
    built = view.build_view(source, tmp_path / "views")
    assert (built / top).is_dir() and not (built / top).is_symlink()
    assert not (built / stray).exists() and not (built / stray).is_symlink()
    # `make_source` puts a note next to the data, so `data` is per file in every case but one.
    whole = ("videos",) if top == "data" else ()
    assert links(built) == view_links(source, whole=whole)


def test_refresh_replaces_a_folder_link_when_the_source_gains_another_file(tmp_path):
    source = make_source(tmp_path / "dataset")
    (source / "data/chunk-000/notes.txt").unlink()
    built = view.build_view(source, tmp_path / "views")
    assert (built / "data").is_symlink()
    stray = source / "data/chunk-000/copy_of_episode.parquet"
    stray.write_bytes(b"PAR1")
    view.build_view(source, tmp_path / "views")
    assert (built / "data").is_dir() and not (built / "data").is_symlink()
    assert not (built / "data/chunk-000/copy_of_episode.parquet").exists()
    assert links(built) == view_links(source, whole=("videos",))
    # A view that holds a real folder keeps its links per file; a new view is linked whole.
    stray.unlink()
    view.build_view(source, tmp_path / "views")
    assert links(built) == view_links(source, whole=("videos",))
    assert links(view.build_view(source, tmp_path / "new")) == view_links(
        source, ("data", "videos")
    )


def test_refresh_drops_stale_stats_and_links_to_removed_episodes(tmp_path):
    source = make_source(tmp_path / "dataset")
    extra = schema.DATA_PATH.format(**schema.paths_for(1))
    (source / extra).write_bytes(b"old episode")
    built = view.build_view(source, tmp_path / "views")
    assert (built / extra).is_symlink()
    (source / extra).unlink()
    (built / view.STATS_CACHE).write_text('{"old": true}')

    before = snapshot(source)
    view.build_view(source, tmp_path / "views")
    assert not (built / view.STATS_CACHE).exists()
    assert not (built / extra).is_symlink()
    linked = links(built)
    assert linked == view_links(source)
    assert snapshot(source) == before


def test_view_skips_source_pickles_and_refuses_foreign_view_pickles(tmp_path, caplog):
    source = make_source(tmp_path / "dataset")
    stale = ("meta/steps_data_index.pkl", "data/x.pickle")
    for name in stale:
        (source / name).write_bytes(b"\x80\x04.")
    before = snapshot(source)
    with caplog.at_level("WARNING", logger=view.__name__):
        built = view.build_view(source, tmp_path / "views")
    assert all(name in caplog.text for name in stale)
    assert not any((built / name).exists() or (built / name).is_symlink() for name in stale)
    assert not [p for p in built.rglob("*") if p.suffix in view.PICKLE_SUFFIXES]
    assert snapshot(source) == before  # the source pickles are left alone
    for name in stale:
        (source / name).unlink()
    (built / "meta" / "stats_cache.pkl").write_bytes(b"\x80\x04.")
    with pytest.raises(view.ViewError, match="did not create"):
        view.build_view(source, tmp_path / "views")


def test_view_refuses_folders_that_are_not_its_views(tmp_path, monkeypatch):
    monkeypatch.setattr(view, "MARKER_WAIT_S", 0.0)
    source = make_source(tmp_path / "dataset")
    (tmp_path / "views" / data_config.DATASET_NAME).mkdir(parents=True)
    with pytest.raises(view.ViewError, match="not an r2s2r view"):
        view.build_view(source, tmp_path / "views")
    other = make_source(tmp_path / "other")
    view.build_view(other, tmp_path / "views2")
    with pytest.raises(view.ViewError, match="another dataset"):
        view.build_view(source, tmp_path / "views2")
    with pytest.raises(view.ViewError, match="contain each other"):
        view.build_view(source, source)


def test_view_can_be_built_by_several_nodes_at_once(tmp_path):
    """Every node of a multi-node run builds the same view before it starts training."""
    source = make_source(tmp_path / "dataset")
    barrier = threading.Barrier(8)

    def build(_):
        barrier.wait()
        return view.build_view(source, tmp_path / "views")

    with ThreadPoolExecutor(8) as pool:
        built = set(pool.map(build, range(8)))
    (built,) = built
    linked = links(built)
    assert linked == view_links(source)
    files = sorted(p.name for p in (built / "meta").iterdir() if not p.is_symlink())
    assert files == ["modality.json", "r2s2r_view.json"]  # no temporary file is left behind
    # The same with both folders linked whole.
    (source / "data/chunk-000/notes.txt").unlink()
    with ThreadPoolExecutor(8) as pool:
        (built,) = set(pool.map(lambda _: view.build_view(source, tmp_path / "views2"), range(8)))
    assert links(built) == view_links(source, whole=("data", "videos"))


def test_view_accepts_a_link_another_node_made_first(tmp_path, monkeypatch):
    source = make_source(tmp_path / "dataset")
    other = make_source(tmp_path / "other")
    make_link = Path.symlink_to

    def lose_the_race(target):
        def symlink_to(self, wanted, *args, **kwargs):
            make_link(self, target(self, wanted))  # the other node, between check and call
            return make_link(self, wanted, *args, **kwargs)  # raises FileExistsError

        return symlink_to

    monkeypatch.setattr(Path, "symlink_to", lose_the_race(lambda link, wanted: wanted))
    built = view.build_view(source, tmp_path / "views")
    linked = links(built)
    assert linked == view_links(source)
    monkeypatch.setattr(Path, "symlink_to", lose_the_race(lambda link, wanted: other / "meta"))
    with pytest.raises(view.ViewError, match="does not link to the source"):
        view.build_view(source, tmp_path / "views2")


def test_view_waits_for_the_marker_of_a_view_being_created(tmp_path):
    """Another node made the folder a moment ago; its marker is the first file it writes."""
    source = make_source(tmp_path / "dataset")
    meta = tmp_path / "views" / data_config.DATASET_NAME / "meta"
    meta.mkdir(parents=True)
    marker = json.dumps({"source": str(source.resolve())})
    timer = threading.Timer(0.3, lambda: (meta / "r2s2r_view.json").write_text(marker))
    timer.start()
    try:
        built = view.build_view(source, tmp_path / "views")
    finally:
        timer.join()
    assert json.loads((built / view.MARKER_FILE).read_text())["source"] == str(source.resolve())
    assert (built / view.MODALITY_FILE).is_file()


def test_view_refuses_another_layout(tmp_path):
    source = make_source(tmp_path / "dataset")
    info = json.loads((source / "meta/info.json").read_text())
    info["fps"] = 30
    (source / "meta/info.json").write_text(json.dumps(info))
    with pytest.raises(view.ViewError, match="fps"):
        view.build_view(source, tmp_path / "views")


@pytest.fixture
def starvla_source(tmp_path, monkeypatch):
    """A folder that looks like the installed StarVLA to ``cli.deepspeed_config``."""
    settings = tmp_path / "upstream" / "starVLA" / cli.DEEPSPEED_CONFIG
    settings.parent.mkdir(parents=True)
    settings.write_text("{}")
    (tmp_path / "upstream" / "starVLA" / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path / "upstream"))
    return settings


def test_train_dry_run_builds_the_view_and_the_command(tmp_path, capsys, starvla_source):
    source = make_source(tmp_path / "dataset")
    config = tmp_path / "pi05.yaml"
    config.write_text("framework: {name: PI05}\n")
    argv = ["train", "--dataset", str(source), "--view-root", str(tmp_path / "views")]
    argv += ["--config-yaml", str(config), "--num-processes", "2", "--dry-run"]
    assert cli.main([*argv, "--", "--trainer.max_train_steps", "10"]) == 0
    printed = capsys.readouterr().out
    assert "-m r2s2r.train.starvla.entry" in printed
    assert f"--datasets.vla_data.data_mix {data_config.ROBOT_TYPE}" in printed
    # The 30 steps of the data config, under the name each framework reads: π0 and π0.5, ACT, and
    # the frameworks with an action_model section. π0.5 does not read the third name.
    for key in (
        "framework.action_horizon",
        "framework.chunk_size",
        "framework.action_model.action_horizon",
    ):
        assert f"--{key} 30 " in printed
    assert printed.rstrip().endswith("--trainer.max_train_steps 10")
    assert (tmp_path / "views" / data_config.DATASET_NAME / view.MODALITY_FILE).is_file()
    # Without an accelerate config, the launcher sets DeepSpeed up from StarVLA's own settings:
    # StarVLA's trainer always builds a DeepSpeed plugin, which otherwise looks for MPI.
    launcher = printed.split(" -m ")[0].split()
    assert launcher == [
        *["accelerate", "launch", "--num_processes", "2"],
        *["--use_deepspeed", "--deepspeed_config_file", str(starvla_source)],
        *["--deepspeed_multinode_launcher", "standard"],
    ]


def test_train_command_with_an_accelerate_config_leaves_deepspeed_to_it(tmp_path):
    command = cli.train_command(tmp_path, tmp_path / "c.yaml", accelerate_config=tmp_path / "a")
    start = ["accelerate", "launch", "--num_processes", "1"]
    assert command[: command.index("-m")] == [*start, "--config_file", str(tmp_path / "a")]
    command = cli.train_command(tmp_path, tmp_path / "c.yaml", main_process_port=29501)
    assert command[4:6] == ["--main_process_port", "29501"]


def test_train_command_on_one_machine_of_several(tmp_path, capsys, starvla_source):
    """Every machine runs the same command with its own rank; no per-machine config file."""
    source = make_source(tmp_path / "dataset")
    config = tmp_path / "pi05.yaml"
    config.write_text("framework: {name: PI05}\n")
    argv = ["train", "--dataset", str(source), "--view-root", str(tmp_path / "views")]
    argv += ["--config-yaml", str(config), "--num-processes", "16", "--dry-run"]
    machines = ["--num-machines", "2", "--machine-rank", "1", "--main-process-ip", "machine-0"]
    assert cli.main([*argv, *machines, "--main-process-port", "29500"]) == 0
    launcher = capsys.readouterr().out.split(" -m ")[0].split()
    assert launcher == [
        *["accelerate", "launch", "--num_processes", "16"],
        *["--num_machines", "2", "--machine_rank", "1"],
        *["--main_process_ip", "machine-0", "--same_network", "--main_process_port", "29500"],
        *["--use_deepspeed", "--deepspeed_config_file", str(starvla_source)],
        *["--deepspeed_multinode_launcher", "standard"],
    ]
    # An accelerate config of the user's still gets the launcher every machine can use.
    command = cli.train_command(
        tmp_path,
        config,
        num_processes=16,
        accelerate_config=tmp_path / "a.yaml",
        num_machines=2,
        main_process_ip="machine-0",
        main_process_port=29500,
    )
    assert "--use_deepspeed" not in command
    assert command[command.index("--deepspeed_multinode_launcher") + 1] == "standard"
    for wrong in (
        ["--num-machines", "2", "--machine-rank", "0"],  # no address of machine 0
        [*machines, "--main-process-port", "29500", "--num-processes", "15"],
        ["--num-machines", "2", "--machine-rank", "2", "--main-process-ip", "h"],
        ["--main-process-port", "0"],  # the training processes would wait on port 0 forever
    ):
        with pytest.raises(SystemExit):
            cli.main([*argv, *wrong])
        capsys.readouterr()


def test_train_without_starvla_or_accelerate_config_says_what_is_missing(tmp_path, capsys):
    source = make_source(tmp_path / "dataset")
    argv = ["train", "--dataset", str(source), "--view-root", str(tmp_path / "views")]
    with pytest.raises(SystemExit):
        cli.main([*argv, "--config-yaml", str(tmp_path / "c.yaml"), "--dry-run"])
    assert "pass --accelerate-config" in capsys.readouterr().err
    assert not (tmp_path / "views").exists()


def test_the_shipped_pi05_config_agrees_with_the_recipe():
    """The template in ``configs/``: what must match the data config and the station does, and
    every machine-specific value is a placeholder."""
    yaml = pytest.importorskip("yaml")
    path = Path(cli.__file__).parent / "configs" / "pi05_piper_dual_qpos_20hz_h30.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    framework, loader = config["framework"], config["datasets"]["vla_data"]
    assert framework["name"] == "PI05"
    assert framework["action_horizon"] == data_config.ACTION_HORIZON
    assert len(framework["image_keys"]) == len(data_config.VIDEO_NAMES)
    assert loader["image_size"] == [640, 480]  # (width, height) of the frames the station sends
    assert loader["include_state"] is True
    assert loader["persistent_workers"] is False  # else every epoch draws the same frames
    assert config["trainer"]["save_format"] == "safetensors"
    local = (
        config["run_id"],
        config["run_root_dir"],
        framework["tokenizer"]["model_path"],
        config["trainer"]["pretrained_checkpoint"],
    )
    assert all(value.startswith("<") and value.endswith(">") for value in local)
    assert "data_root_dir" not in loader and "data_mix" not in loader  # `train` sets them


RUN_CONFIG = """\
framework:
  name: PI05
  action_horizon: 30
datasets:
  vla_data:
    data_mix: {data_mix}
    per_device_batch_size: 8
"""


def make_run(run: Path, *, data_mix: str = data_config.ROBOT_TYPE) -> Path:
    """A StarVLA run folder as the trainer leaves it; returns one of its checkpoints.

    The two files follow StarVLA at the pinned commit. ``config.yaml`` is the configuration the
    run read, and ``datasets.vla_data.data_mix`` in it names the data config. The entries of
    ``dataset_statistics.json`` are named after the embodiment tag, which is ``new_embodiment``
    for the dual-PiPER data config, never after the data config.
    """
    (run / "checkpoints").mkdir(parents=True)
    checkpoint = run / "checkpoints" / "steps_1000_pytorch_model.pt"
    checkpoint.write_bytes(b"pt")
    (run / package.CONFIG_FILE).write_text(RUN_CONFIG.format(data_mix=data_mix))
    width = data_config.ACTION_DIM
    values = {name: [0.0] * width for name in ("mean", "std", "max", "min", "q01", "q99")}
    statistics = {
        "new_embodiment": {
            "action": values | {"mask": [True] * width},
            "state": values,
            "num_transitions": 2,
            "num_trajectories": 1,
        }
    }
    (run / package.STATISTICS_FILE).write_text(json.dumps(statistics))
    return checkpoint


def convert_to_pi05(source: Path, destination: Path) -> tuple[str, int]:
    destination.write_bytes(b"safetensors")
    return "PI05", data_config.ACTION_HORIZON


def card_of(folder: Path) -> dict:
    return json.loads((folder / package.CARD_FILE).read_text())


def test_export_writes_a_package_once(tmp_path):
    checkpoint = make_run(tmp_path / "run")
    sources = []

    def convert(source, destination):
        sources.append(source)
        return convert_to_pi05(source, destination)

    out = tmp_path / "pkg"
    result = export.export_package(checkpoint, out, model_id="piper-pi05", convert=convert)
    assert (result.action, result.weights, result.package) == ("exported", "converted", out)
    assert sources == [checkpoint.resolve()]
    card = card_of(out)
    assert card["model_id"] == "piper-pi05"
    source = card["source"]
    assert (source["run"], source["checkpoint"], source["step"]) == (
        "run",
        "checkpoints/" + checkpoint.name,
        1000,
    )
    assert source["r2s2r_version"] and "dataset" not in source
    # A run without config.full.yaml (written by an older StarVLA): the card cannot say how the
    # training examples were built, and the server then checks nothing against it.
    assert card["starvla"] == {
        "framework": "PI05",
        "robot_type": data_config.ROBOT_TYPE,
        "cameras": list(data_config.VIDEO_NAMES),
    }
    assert package.request_layout(package.load_package(out)[0]) == (None, None)
    assert card["action"]["chunk_size"] == 30
    assert package.load_package(out)[1] == out / package.WEIGHTS_FILE
    for name in (package.CONFIG_FILE, package.STATISTICS_FILE):
        assert (out / name).read_bytes() == (tmp_path / "run" / name).read_bytes()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["pkg", "run"]
    # Exporting the same checkpoint again keeps the package; another checkpoint is refused.
    again = export.export_package(checkpoint, out, model_id="piper-pi05", convert=convert)
    assert again.action == "kept" and len(sources) == 1
    other = checkpoint.with_name("steps_2000_pytorch_model.pt")
    other.write_bytes(b"pt")
    with pytest.raises(FileExistsError, match="not exported from"):
        export.export_package(other, out, convert=convert)
    with pytest.raises(FileExistsError, match="model_id 'piper-pi05'"):
        export.export_package(checkpoint, out, model_id="another", convert=convert)


def write_safetensors(path: Path, values: bytes = b"\x00\x00\x80\x3f") -> Path:
    """A one-tensor safetensors file, written by hand (safetensors is not installed here)."""
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, len(values)]}})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(header).to_bytes(8, "little") + header.encode() + values)
    return path


def make_safetensors_run(run: Path, steps=(100, 200), final: bool = True) -> Path:
    """A run saved with save_format safetensors, as r2s2r's config does; returns the run."""
    make_run(run).unlink()  # keep the config and statistics, drop the .pt checkpoint
    for step in steps:
        write_safetensors(run / "checkpoints" / f"steps_{step}_model.safetensors")
    if final:
        write_safetensors(run / "final_model" / "model.safetensors")
    return run


def no_convert(source, destination):
    raise AssertionError("a safetensors checkpoint is never loaded or rewritten")


def test_a_safetensors_checkpoint_is_hard_linked_not_rewritten(tmp_path):
    run = make_safetensors_run(tmp_path / "run")
    checkpoint = run / "checkpoints" / "steps_200_model.safetensors"
    out = tmp_path / "pkg"
    result = export.export_package(checkpoint, out, convert=no_convert)
    assert (result.action, result.weights, result.digest) == ("exported", "linked", None)
    weights = out / package.WEIGHTS_FILE
    assert weights.stat().st_ino == checkpoint.stat().st_ino and weights.stat().st_nlink == 2
    card = card_of(out)
    assert card["model_id"] == "pkg" and card["weights"]["sha256"] is None
    assert card["source"]["checkpoint"] == "checkpoints/steps_200_model.safetensors"
    # The chunk length comes from the run's config, the framework too.
    assert (card["action"]["chunk_size"], card["starvla"]["framework"]) == (30, "PI05")
    # Deleting the run leaves the package whole.
    contents = checkpoint.read_bytes()
    shutil.rmtree(run)
    assert weights.read_bytes() == contents
    package.load_package(out)


def test_weights_are_copied_where_a_hard_link_cannot_be_made(tmp_path, monkeypatch):
    run = make_safetensors_run(tmp_path / "run")

    def cross_device(source, destination):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(export.os, "link", cross_device)
    result = export.export_package(run / "final_model/model.safetensors", tmp_path / "pkg")
    assert result.weights == "copied"
    weights = tmp_path / "pkg" / package.WEIGHTS_FILE
    assert weights.stat().st_nlink == 1
    assert weights.read_bytes() == (run / "final_model/model.safetensors").read_bytes()
    assert card_of(tmp_path / "pkg")["source"]["final"] is True


@pytest.mark.parametrize("content", [b"", b"\x10\x00\x00\x00\x00\x00\x00\x00{}", b"\xff" * 16])
def test_a_broken_safetensors_checkpoint_is_refused(tmp_path, content):
    run = make_safetensors_run(tmp_path / "run")
    checkpoint = run / "checkpoints" / "steps_100_model.safetensors"
    checkpoint.write_bytes(content)
    with pytest.raises(ValueError, match="safetensors"):
        export.export_package(checkpoint, tmp_path / "pkg", convert=no_convert)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["run"]


def test_a_truncated_safetensors_checkpoint_is_refused(tmp_path):
    run = make_safetensors_run(tmp_path / "run")
    checkpoint = run / "checkpoints" / "steps_100_model.safetensors"
    checkpoint.write_bytes(checkpoint.read_bytes()[:-2])  # a save that stopped half-way
    with pytest.raises(ValueError, match="shorter than its header"):
        export.export_package(checkpoint, tmp_path / "pkg", convert=no_convert)


def test_the_chunk_length_of_a_safetensors_run_comes_from_its_config(tmp_path):
    run = make_safetensors_run(tmp_path / "run")
    config = run / package.CONFIG_FILE
    config.write_text(config.read_text().replace("action_horizon: 30", "action_horizon: 50"))
    with pytest.raises(ValueError, match="predicts 50 steps per chunk"):
        export.export(run, convert=no_convert)
    config.write_text(config.read_text().replace("  action_horizon: 50\n", ""))
    with pytest.raises(ValueError, match="does not say how many steps"):
        export.export(run, convert=no_convert)
    assert not export.packages_folder(run).exists() or not any(
        path.name.endswith(("-final", "-s100")) for path in export.packages_folder(run).iterdir()
    )


def test_select_names_the_checkpoints_of_a_run(tmp_path):
    run = make_safetensors_run(tmp_path / "run", steps=(100, 200, 1000))

    def labels(steps):
        return list(export.select(run, steps))

    assert labels(None) == labels("final") == ["final"]
    assert labels("latest") == ["final"]
    assert labels("all") == ["s100", "s200", "s1000", "final"]  # by step, not by name
    assert labels("1000,100") == ["s1000", "s100"]
    assert labels("200, final") == ["s200", "final"]
    with pytest.raises(ValueError, match="has no checkpoint s300; it has s100, s200, s1000, final"):
        export.select(run, "300")
    with pytest.raises(ValueError, match="not 'last'"):
        export.select(run, "last")
    # A run that is still training has no final model yet.
    unfinished = make_safetensors_run(tmp_path / "unfinished", final=False)
    assert list(export.select(unfinished, "latest")) == ["s200"]
    with pytest.raises(ValueError, match="use --steps latest"):
        export.select(unfinished, None)
    with pytest.raises(ValueError, match="holds no checkpoint"):
        export.select(tmp_path / "empty", "all")


def test_export_of_a_run_names_its_packages_and_keeps_what_is_there(tmp_path):
    run = make_safetensors_run(tmp_path / "run")
    results = export.export(run, steps="all", convert=no_convert)
    folder = tmp_path / "run.packages"
    assert [r.package for r in results] == [
        folder / "run-s100",
        folder / "run-s200",
        folder / "run-final",
    ]
    assert [r.action for r in results] == ["exported"] * 3
    assert [card_of(r.package)["model_id"] for r in results] == [
        "run-s100",
        "run-s200",
        "run-final",
    ]
    # A checkpoint saved since: exporting again adds it and keeps the others.
    write_safetensors(run / "checkpoints" / "steps_300_model.safetensors")
    again = export.export(run, steps="all", convert=no_convert)
    assert [(r.package.name, r.action) for r in again] == [
        ("run-s100", "kept"),
        ("run-s200", "kept"),
        ("run-s300", "exported"),
        ("run-final", "kept"),
    ]
    # One package can take another name and another folder.
    one = export.export(run, steps="200", to=tmp_path / "elsewhere", model_id="pi05-basket-v3")
    assert one[0].package == tmp_path / "elsewhere" / "run-s200"
    assert card_of(one[0].package)["model_id"] == "pi05-basket-v3"


def test_export_refuses_options_that_do_not_apply(tmp_path):
    run = make_safetensors_run(tmp_path / "run")
    with pytest.raises(ValueError, match="does not apply to several"):
        export.export(run, steps="all", model_id="x")
    with pytest.raises(ValueError, match="--steps applies to a run folder"):
        export.export(run / "final_model/model.safetensors", steps="all")
    with pytest.raises(FileNotFoundError):
        export.export(tmp_path / "missing")
    (packaged,) = export.export(run)
    with pytest.raises(ValueError, match="only --hash applies"):
        export.export(packaged.package)
    assert not (tmp_path / "missing").exists()


def test_the_weights_digest_is_written_on_request(tmp_path, caplog):
    run = make_safetensors_run(tmp_path / "run")
    weights = run / "final_model/model.safetensors"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    (fast,) = export.export(run)
    assert fast.digest is None
    with caplog.at_level("WARNING", logger=package.__name__):
        package.load_package(fast.package)  # loads, unchecked, with a warning
    assert "no sha256" in caplog.text and "--hash" in caplog.text
    # Adding it later reads the weights once; asking again changes nothing.
    (hashed,) = export.export(fast.package, digest=True)
    assert (hashed.action, hashed.digest) == ("hashed", digest)
    assert card_of(fast.package)["weights"]["sha256"] == digest
    assert export.export(fast.package, digest=True)[0].action == "kept"
    package.load_package(fast.package)
    # A package written with the digest at once; one that is there gets it on the next export.
    (direct,) = export.export(run, steps="200", digest=True)
    assert direct.digest == card_of(direct.package)["weights"]["sha256"]
    (later,) = export.export(run, steps="100")
    assert export.export(run, steps="100", digest=True)[0].action == "hashed"
    # The digest guards the weights: changed weights no longer load.
    (direct.package / package.WEIGHTS_FILE).unlink()
    write_safetensors(direct.package / package.WEIGHTS_FILE, b"\x00\x00\x00\x40")
    with pytest.raises(ValueError, match="does not match the sha256"):
        package.load_package(direct.package)
    assert later.digest is None


def test_export_command_reports_each_package(tmp_path, capsys):
    run = make_safetensors_run(tmp_path / "run")
    assert cli.main(["export", str(run), "--steps", "all"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["exported", "linked", str(tmp_path / "run.packages" / "run-s100")]
    assert len(lines) == 4 and "--hash" in lines[-1]
    assert cli.main(["export", str(run), "--steps", "all", "--hash"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in printed] == ["hashed"] * 3  # no warning: all hashed
    with pytest.raises(SystemExit) as stopped:
        cli.main(["export", str(run), "--steps", "300"])
    assert stopped.value.code == 2 and "has no checkpoint s300" in capsys.readouterr().err


FULL_CONFIG = """\
framework:
  name: PI05
datasets:
  vla_data:
    data_mix: {data_mix}
    data_root_dir: {view_root}
{loader}
"""


def write_full_config(run: Path, loader: str = "", view_root: Path | str = "/gone") -> None:
    """StarVLA's ``config.full.yaml``: every setting of the run, also those of the data loader,
    which ``config.yaml`` does not hold because only the worker processes read them."""
    text = FULL_CONFIG.format(data_mix=data_config.ROBOT_TYPE, view_root=view_root, loader=loader)
    (run / package.FULL_CONFIG_FILE).write_text(text)


def test_export_records_how_the_training_examples_were_built(tmp_path):
    source = make_source(tmp_path / "dataset")
    view.build_view(source, tmp_path / "views")
    checkpoint = make_run(tmp_path / "run")
    loader = "    image_size: [640, 480]\n    include_state: true"
    write_full_config(tmp_path / "run", loader, tmp_path / "views")
    out = tmp_path / "pkg"
    export.export_package(checkpoint, out, model_id="x", convert=convert_to_pi05)
    card = card_of(out)
    assert card["starvla"]["image_size"] == {"width": 640, "height": 480}
    assert card["starvla"]["include_state"] is True
    assert card["source"]["dataset"] == {
        "path": str(source.resolve()),
        "episodes": 1,
        "frames": 2,
        "tasks": ["t"],
    }
    loaded = package.load_package(out)[0]
    assert package.request_layout(loaded) == ((480, 640), True)  # as a request image's shape
    assert (out / package.FULL_CONFIG_FILE).read_text() == (
        tmp_path / "run" / package.FULL_CONFIG_FILE
    ).read_text()


@pytest.mark.parametrize(
    ("loader", "image_size", "include_state"),
    [
        ("", (224, 224), False),  # StarVLA's defaults: squashed to 224 x 224, no state
        ("    image_size: 256\n    include_state: 'False'", (256, 256), False),
        ("    include_state: true", (224, 224), True),
    ],
)
def test_training_setup_follows_starvla_when_the_config_does_not_say(
    tmp_path, loader, image_size, include_state
):
    make_run(tmp_path / "run")
    write_full_config(tmp_path / "run", loader)
    setup = export.training_setup(tmp_path / "run")
    assert (setup["image_size"], setup["include_state"]) == (image_size, include_state)
    assert export.dataset_of(setup["view_root"]) is None  # the view is gone: no dataset record


def test_export_takes_the_tokenizer_into_the_package(tmp_path, caplog):
    """The run's config.yaml names the tokenizer by its path on the training machine."""
    tokenizer = tmp_path / "models" / "paligemma_tokenizer.model"
    tokenizer.parent.mkdir()
    tokenizer.write_bytes(b"sentencepiece")
    checkpoint = make_run(tmp_path / "run")
    config = tmp_path / "run" / package.CONFIG_FILE
    named = f"  tokenizer: {{model_path: {tokenizer}}}\n"
    config.write_text(config.read_text().replace("  name: PI05\n", "  name: PI05\n" + named))
    export.export_package(checkpoint, tmp_path / "pkg", model_id="x", convert=convert_to_pi05)
    assert (tmp_path / "pkg" / package.TOKENIZER_FILE).read_bytes() == b"sentencepiece"
    package.load_package(tmp_path / "pkg")
    # Exported where the tokenizer is not: the package goes without it, with a warning.
    tokenizer.unlink()
    with caplog.at_level("WARNING", logger=export.__name__):
        export.export_package(checkpoint, tmp_path / "pkg2", model_id="x", convert=convert_to_pi05)
    assert "--config-override framework.tokenizer.model_path" in caplog.text
    assert not (tmp_path / "pkg2" / package.TOKENIZER_FILE).exists()


def test_export_refuses_an_unreadable_image_size(tmp_path):
    checkpoint = make_run(tmp_path / "run")
    write_full_config(tmp_path / "run", "    image_size: [640]")
    with pytest.raises(ValueError, match="image_size"):
        export.export_package(checkpoint, tmp_path / "pkg", model_id="x", convert=convert_to_pi05)
    assert not (tmp_path / "pkg").exists()


def test_code_versions_names_a_commit_only_for_a_git_checkout(tmp_path):
    assert export.git_commit(tmp_path) is None and export.git_commit(None) is None
    versions = export.code_versions()
    assert versions["r2s2r_version"]
    assert all(len(value) == 40 for name, value in versions.items() if name.endswith("_commit"))


def test_export_refuses_a_run_of_another_data_mix(tmp_path):
    def refused(checkpoint: Path, message: str) -> None:
        out = tmp_path / "pkg"
        with pytest.raises(ValueError, match=message):
            export.export_package(checkpoint, out, model_id="x", convert=convert_to_pi05)
        assert not out.exists() and not list(tmp_path.glob(".pkg*"))  # refused before any write

    refused(make_run(tmp_path / "bridge", data_mix="oxe_bridge"), "not trained on .*'oxe_bridge'")
    # A statistics entry named like the data config does not make it a dual-PiPER run.
    renamed = make_run(tmp_path / "renamed", data_mix="oxe_bridge")
    statistics = json.loads((renamed.parents[1] / package.STATISTICS_FILE).read_text())
    statistics = {data_config.ROBOT_TYPE: statistics["new_embodiment"]}
    (renamed.parents[1] / package.STATISTICS_FILE).write_text(json.dumps(statistics))
    refused(renamed, "not trained on")
    for name, config in (("empty", ""), ("no_mix", "framework: {name: PI05}\n")):
        checkpoint = make_run(tmp_path / name)
        (checkpoint.parents[1] / package.CONFIG_FILE).write_text(config)
        refused(checkpoint, "not trained on .*None")
    broken = make_run(tmp_path / "broken")
    (broken.parents[1] / package.CONFIG_FILE).write_text("framework: [unclosed\n")
    refused(broken, "not valid YAML")


@pytest.mark.parametrize("statistics", [{}, {"new_embodiment": {}, "gr1": {}}, []])
def test_export_refuses_statistics_the_server_cannot_pick_from(tmp_path, statistics):
    """StarVLA's normalisation takes the entry by itself only when the file holds exactly one."""
    checkpoint = make_run(tmp_path / "run")
    (checkpoint.parents[1] / package.STATISTICS_FILE).write_text(json.dumps(statistics))
    with pytest.raises(ValueError, match="one embodiment"):
        export.export_package(checkpoint, tmp_path / "pkg", model_id="x", convert=convert_to_pi05)
    assert not (tmp_path / "pkg").exists()


def test_export_refuses_a_model_of_another_chunk_length(tmp_path):
    """π0.5 built with its default of 50 steps trains on 30-step chunks padded with zeros."""
    checkpoint = make_run(tmp_path / "run")

    def convert(source, destination):
        destination.write_bytes(b"safetensors")
        return "PI05", 50

    with pytest.raises(ValueError, match=r"predicts 50 steps per chunk.* hold 30"):
        export.export_package(checkpoint, tmp_path / "pkg", model_id="x", convert=convert)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["run"]  # nothing left behind


def test_starvla_to_safetensors_reports_the_chunk_length_of_the_model(tmp_path, monkeypatch):
    """With stand-ins for StarVLA, its model and safetensors: none of them is installed here."""
    loaded, saved = [], {}

    class Tensor:
        def detach(self):
            return self

        contiguous = clone = detach

    class PI05:
        action_horizon = 30

        def state_dict(self):
            return {"action_head.weight": Tensor()}

    class Framework:
        @staticmethod
        def from_pretrained(checkpoint):
            loaded.append(checkpoint)
            return PI05()

    def save_file(tensors, destination, metadata):
        saved.update(tensors=tensors, destination=destination, metadata=metadata)

    stand_ins = {
        "starVLA.model.framework.base_framework": types.SimpleNamespace(baseframework=Framework),
        "safetensors.torch": types.SimpleNamespace(save_file=save_file),
    }
    for name, module in stand_ins.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(data_config, "register", lambda: loaded.append("registered"))

    result = export.starvla_to_safetensors(tmp_path / "model.pt", tmp_path / "model.safetensors")

    assert result == ("PI05", 30)
    assert loaded == ["registered", str(tmp_path / "model.pt")]  # the data config comes first
    assert list(saved["tensors"]) == ["action_head.weight"]
    assert saved["destination"] == str(tmp_path / "model.safetensors")


def test_export_for_sharing_keeps_runtime_inputs_without_training_paths(tmp_path, caplog):
    import yaml

    run = make_safetensors_run(tmp_path / "private-run")
    source = make_source(tmp_path / "private-dataset")
    view.build_view(source, tmp_path / "views")
    write_full_config(
        run, "    image_size: [640, 480]\n    include_state: true", tmp_path / "views"
    )
    tokenizer = tmp_path / "private-tokenizer.model"
    tokenizer.write_bytes(b"private-tokenizer")
    config = yaml.safe_load((run / package.CONFIG_FILE).read_text())
    config.update(run_id=run.name, trainer={"pretrained_checkpoint": str(tmp_path)})
    config["framework"]["tokenizer"] = {"model_path": str(tokenizer), "pad_state_value": -2.0}
    transform = {
        "apply_to": data_config.ACTION_KEYS,
        "normalization_modes": dict.fromkeys(data_config.ACTION_KEYS, "q99"),
    }
    config["datasets"]["vla_data"].update(
        data_root_dir=str(source), state_action_transform=transform
    )
    (run / package.CONFIG_FILE).write_text(yaml.safe_dump(config))
    stats = json.loads((run / package.STATISTICS_FILE).read_text())
    stats["new_embodiment"]["source"] = str(source)
    (run / package.STATISTICS_FILE).write_text(json.dumps(stats))
    before = snapshot(run)
    dest = tmp_path / "packages"
    assert (
        cli.main(
            ["export", str(run), "--for-sharing", "--to", str(dest), "--model-id", "pi05-example"]
        )
        == 0
    )
    out = dest / "pi05-example"
    assert snapshot(run) == before
    assert {p.relative_to(out).as_posix() for p in snapshot(out)} == {
        package.CARD_FILE,
        package.CONFIG_FILE,
        package.STATISTICS_FILE,
        package.WEIGHTS_FILE,
    }
    for data in snapshot(out).values():
        assert str(tmp_path).encode() not in data and b"private-" not in data
    card, weights = package.load_package(out)
    assert card.weights.sha256 == package.sha256(weights)
    checkpoint = run / "final_model/model.safetensors"
    assert not weights.samefile(checkpoint)
    checkpoint.write_bytes(b"changed after export")
    assert weights.read_bytes() == before[checkpoint]
    assert package.load_package(out)[0].weights.sha256 == card.weights.sha256
    assert package.request_layout(card) == ((480, 640), True)
    assert set(card_of(out)["source"]) == {"r2s2r_version"}
    assert "license" not in card_of(out)
    assert card_of(out)["starvla"]["required_tokenizer_override"] == package.TOKENIZER_KEY
    assert "--config-override framework.tokenizer.model_path" in caplog.text
    serving = yaml.safe_load((out / package.CONFIG_FILE).read_text())
    assert serving["trainer"] == {"pretrained_checkpoint": None}
    assert serving["framework"]["tokenizer"] == {"model_path": "", "pad_state_value": -2.0}
    assert serving["datasets"]["vla_data"] == {
        "data_mix": data_config.ROBOT_TYPE,
        "state_action_transform": transform,
    }
    public_stats = json.loads((out / package.STATISTICS_FILE).read_text())["new_embodiment"]
    assert public_stats == {key: stats["new_embodiment"][key] for key in ("action", "state")}


def test_export_for_sharing_does_not_reuse_an_internal_package(tmp_path):
    run = make_safetensors_run(tmp_path / "run")
    (internal,) = export.export(run)
    previous = snapshot(internal.package)
    with pytest.raises(FileExistsError, match="new package directory"):
        export.export(
            run, for_sharing=True, model_id=internal.package.name, to=internal.package.parent
        )
    with pytest.raises(ValueError, match="only --hash"):
        export.export(internal.package, for_sharing=True, digest=True)
    with pytest.raises(ValueError, match="--model-id"):
        export.export(run, to=tmp_path, for_sharing=True)
    with pytest.raises(ValueError, match="--model-id"):
        export.export(run, to=tmp_path, model_id="../private", for_sharing=True)
    with pytest.raises(ValueError, match="--to"):
        export.export(run, model_id="public", for_sharing=True)
    assert snapshot(internal.package) == previous


def test_shared_act_config_keeps_its_architecture_and_rejects_local_paths(tmp_path):
    import yaml

    run = make_safetensors_run(tmp_path / "run")
    dest = tmp_path / "release"
    config = yaml.safe_load((run / package.CONFIG_FILE).read_text())
    config["framework"] = {
        "name": "ACT",
        "chunk_size": 30,
        "state_dim": 14,
        "image_keys": ["a", "b", "c"],
    }
    (run / package.CONFIG_FILE).write_text(yaml.safe_dump(config))
    (result,) = export.export(run, to=dest, for_sharing=True, model_id="act")
    assert package.load_package(result.package)[0].model_id == "act"
    serving = yaml.safe_load((result.package / package.CONFIG_FILE).read_text())
    assert serving["framework"] == config["framework"]
    assert "required_tokenizer_override" not in card_of(result.package)["starvla"]
    config["framework"]["image_keys"] = [str(tmp_path)]
    (run / package.CONFIG_FILE).write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="paths"):
        export.export(run, to=dest, for_sharing=True, model_id="invalid")
    assert not (dest / "invalid").exists()


def test_export_for_sharing_rejects_embedded_metadata_and_leaves_no_package(tmp_path):
    run = make_safetensors_run(tmp_path / "run")
    checkpoint = run / "final_model/model.safetensors"
    raw = checkpoint.read_bytes()
    end = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:end])
    header["__metadata__"] = {"source": str(tmp_path)}
    modified = json.dumps(header).encode()
    checkpoint.write_bytes(len(modified).to_bytes(8, "little") + modified + raw[end:])
    out = tmp_path / "review"
    with pytest.raises(ValueError, match="safetensors metadata"):
        export.export_package(checkpoint, out, model_id="pi05", for_sharing=True)
    assert not out.exists()
    assert not list(tmp_path.glob(".review.*"))
    assert export.check_safetensors(checkpoint) == 1


@pytest.mark.parametrize("trailing", [True, False])
def test_sharing_checks_the_actual_copy(tmp_path, monkeypatch, trailing):
    run = make_safetensors_run(tmp_path / "run")

    def corrupt(source, destination):
        data = source.read_bytes()
        destination.write_bytes(data + b"x" if trailing else data[:-1] + b"x")

    monkeypatch.setattr(export.shutil, "copyfile", corrupt)
    with pytest.raises(ValueError, match="trailing" if trailing else "differ"):
        export.export(run, to=tmp_path, for_sharing=True, model_id="copy")
    assert not (tmp_path / "copy").exists()


def _write_header(path, header, payload=b"1234"):
    raw = header.encode("utf-8") if isinstance(header, str) else json.dumps(header).encode("utf-8")
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + payload)


@pytest.mark.parametrize(
    "key", ["/private/source", "../data", r"C:\local\data", "${env.USER}", "a..b"]
)
def test_sharing_refuses_tensor_paths_and_expressions(tmp_path, key):
    run = make_safetensors_run(tmp_path / "run")
    checkpoint = run / "final_model/model.safetensors"
    _write_header(checkpoint, {key: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
    assert export.check_safetensors(checkpoint) == 1
    with pytest.raises(ValueError, match="tensor names"):
        export.export_package(checkpoint, tmp_path / "out", model_id="test", for_sharing=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"extra": "internal"},
        {"dtype": "other"},
        {"shape": [2]},
        {"shape": [True]},
        {"data_offsets": [1, 5]},
        {"data_offsets": [0, 3]},
        {"data_offsets": [False, 4]},
    ],
)
def test_sharing_checks_exact_tensor_descriptors(tmp_path, change):
    path = tmp_path / "weights"
    descriptor = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
    _write_header(path, {"layer.0.weight": descriptor | change})
    with pytest.raises(ValueError, match="safetensors"):
        export.check_safetensors(path, for_sharing=True)


def test_sharing_checks_the_whole_payload_once(tmp_path):
    path = tmp_path / "weights"
    descriptor = {"dtype": "F32", "shape": [], "data_offsets": [0, 4]}
    _write_header(path, {"w": descriptor, "x": descriptor})
    with pytest.raises(ValueError, match="overlap"):
        export.check_safetensors(path, for_sharing=True)
    _write_header(path, '{"w": {}, "w": ' + json.dumps(descriptor) + "}")
    with pytest.raises(ValueError, match="duplicate"):
        export.check_safetensors(path, for_sharing=True)
    _write_header(path, {"w": descriptor}, b"1234unexpected")
    assert export.check_safetensors(path) == 1
    with pytest.raises(ValueError, match="trailing"):
        export.check_safetensors(path, for_sharing=True)
    _write_header(
        path,
        {
            "block.0.weight": descriptor,
            "__metadata__": {"format": "pt"},
            "block.0.bias": {"dtype": "BF16", "shape": [2], "data_offsets": [4, 8]},
        },
        b"12345678",
    )
    assert export.check_safetensors(path, for_sharing=True) == 2


@pytest.mark.parametrize(
    ("modality", "key", "values"),
    [
        ("state", "q01", None),
        ("action", "q99", None),
        ("action", "q01", []),
        ("state", "q99", [0.0] * 13),
        ("action", "mean", [0.0] * 15),
        ("action", "q01", [True] * 14),
        ("state", "max", [float("inf")] * 14),
        ("state", "std", [float("nan")] * 14),
        ("action", "mask", [True] * 13),
        ("action", "mask", [1] * 14),
        ("state", "q01", [1.0] * 14),
    ],
)
def test_shared_statistics_require_finite_vectors_per_modality(tmp_path, modality, key, values):
    run = make_safetensors_run(tmp_path / "run")
    path = run / package.STATISTICS_FILE
    stats = json.loads(path.read_text())
    fields = stats["new_embodiment"][modality]
    if values is None:
        del fields[key]
    else:
        fields[key] = values
    path.write_text(json.dumps(stats))
    with pytest.raises(ValueError, match=modality):
        export.export(run, to=tmp_path, model_id="test", for_sharing=True)
    assert not (tmp_path / "test").exists()
