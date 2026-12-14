"""`r2s2r eval` entry points that need no simulator: the command line, the layout selection, the
check that a result folder holds one evaluation, and the code version of the record."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from r2s2r.collect.experts.context import EpisodeSpec
from r2s2r.eval.run import (
    assert_same_evaluation,
    balance_visual_modes,
    build_parser,
    feasible_specs,
    git_state,
    parse_shard,
)

pytestmark = pytest.mark.fast

HEAVY = ("torch", "isaaclab", "isaacsim", "omni", "pxr", "cv2", "websockets")


def _python(*code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", "\n".join(code)], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize("argv", [["--help"], ["eval", "--help"], ["eval", "launch", "--help"]])
def test_help_needs_no_simulator_and_no_torch(argv):
    result = _python(
        "import sys",
        "from r2s2r.cli.__main__ import main",
        "try:",
        f"    main({argv!r})",
        "except SystemExit as exit:",
        "    assert exit.code in (0, None), exit.code",
        f"heavy = [name for name in {HEAVY!r} if name in sys.modules]",
        "print('HEAVY', heavy)",
    )
    assert result.returncode == 0, result.stderr
    assert "HEAVY []" in result.stdout
    assert "eval" in result.stdout


def test_parser_reads_shards_and_defaults():
    args = build_parser().parse_args(
        ["policy", "--model", "m.json", "--layouts", "runs/l", "--port", "10093", "--shard", "1/4"]
    )
    assert (args.shard, args.port, args.count, args.host) == ((1, 4), 10093, 200, "127.0.0.1")
    with pytest.raises(Exception, match="0 <= i < n"):
        parse_shard("4/4")
    assert args.first_draw is False
    for command in ("policy", "launch"):
        extra = ["--port", "1"] if command == "policy" else ["--gpus", "0", "--out", "o"]
        argv = [command, "--model", "m.json", "--layouts", "l", "--first-draw", *extra]
        assert build_parser().parse_args(argv).first_draw is True


def _layouts(root, outcomes: list[bool]):
    root.mkdir(parents=True)
    specs = []
    for index, success in enumerate(outcomes):
        spec = EpisodeSpec(
            episode_id=f"ep{index:03d}",
            task="pick_place_basket_eval",
            seed=100 + index,
            variant={"sku": "Capture_RI_007", "visual_mode": "clean" if index % 2 else "random"},
            config_hash="h",
        )
        specs.append(spec)
        folder = root / "episodes" / spec.episode_id
        folder.mkdir(parents=True)
        layout = [{"x_m": 0.1, "rest_face": 2}] if index == 0 else [{"x_m": 0.2}]
        physics = {
            "spec": {**json.loads(spec.to_json()), "attempt": 1},
            "success": success,
            "attempts": [{"randomization": {"layout": []}}, {"randomization": {"layout": layout}}],
        }
        (folder / "physics.json").write_text(json.dumps(physics), encoding="utf-8")
    (root / "episodes.jsonl").write_text("".join(s.to_json() + "\n" for s in specs))
    return root


def test_feasible_specs_take_the_solved_layouts_with_their_attempt(tmp_path):
    layouts = _layouts(tmp_path / "layouts", [True, False, True, True])
    chosen = feasible_specs(layouts, 2)
    assert [spec.episode_id for spec, _ in chosen] == ["ep000", "ep002"]
    first, layout = chosen[0]
    assert first.attempt == 1 and layout == [{"x_m": 0.1, "rest_face": 2}]
    assert first.variant["rest_face"] == 2  # the face the expert's attempt drew, as render does
    assert "rest_face" not in chosen[1][0].variant
    with pytest.raises(RuntimeError, match="has 3 layouts the expert solved"):
        feasible_specs(layouts, 4)


def test_first_draw_takes_every_planned_layout_at_its_first_attempt(tmp_path):
    layouts = _layouts(tmp_path / "layouts", [True, False, True, True])
    chosen = feasible_specs(layouts, 4, first_draw=True)
    assert [spec.episode_id for spec, _ in chosen] == ["ep000", "ep001", "ep002", "ep003"]
    assert all(spec.attempt == 0 and layout == [] for spec, layout in chosen)
    assert all("rest_face" not in spec.variant for spec, _ in chosen)
    with pytest.raises(RuntimeError, match="has 4 layouts planned"):
        feasible_specs(layouts, 5, first_draw=True)


def test_visual_modes_are_balanced_after_expert_filtering(tmp_path):
    layouts = _layouts(tmp_path / "layouts", [True, False] * 40 + [True] * 60)
    chosen = feasible_specs(layouts, 100)
    modes = ["clean"] * 3 + ["random"] * 7
    plan = {"seed": 2026, "only": {}, "config": {"variation": {"visual_mode": modes}}}
    balanced = balance_visual_modes(chosen, plan)
    assert sum(spec.variant["visual_mode"] == "clean" for spec, _ in chosen) == 30
    assert sum(spec.variant["visual_mode"] == "clean" for spec, _ in balanced) == 50
    assert balance_visual_modes(chosen, plan) == balanced
    assert balance_visual_modes(balanced, plan) == balanced
    for (before, layout), (after, actual) in zip(chosen, balanced, strict=True):
        assert actual == layout
        assert before.episode_id == after.episode_id and before.attempt == after.attempt
        assert before.variant | {"visual_mode": after.variant["visual_mode"]} == after.variant


@pytest.mark.parametrize("only", [{}, {"visual_mode": ["random"]}])
def test_visual_modes_respect_single_mode_tasks_and_filters(tmp_path, only):
    layouts = _layouts(tmp_path / "layouts", [True, False, True])
    chosen = feasible_specs(layouts, 2)
    modes = ["clean", "random"] if only else ["random"]
    plan = {"seed": 2026, "only": only, "config": {"variation": {"visual_mode": modes}}}
    assert balance_visual_modes(chosen, plan) == chosen


def test_feasible_specs_stop_at_a_layout_without_physics_result(tmp_path):
    layouts = _layouts(tmp_path / "layouts", [True, False, True, True])
    (layouts / "episodes" / "ep001" / "physics.json").unlink()
    with pytest.raises(RuntimeError, match=r"ep001 .*no physics result"):
        feasible_specs(layouts, 2)
    assert [spec.episode_id for spec, _ in feasible_specs(layouts, 1)] == ["ep000"]


def _record(**changes) -> dict:
    """eval.json of one evaluation, as run_policy writes it (the fields the resume check reads)."""
    model = {
        "name": "starvla_pi05_20hz",
        "policy": "r2s2r",
        "note": "first try",
        "config": "configs/starvla_pi05_20hz.json",
        "client": {"config": "deploy/runtime/configs/piper/models/pi05_basket_20hz.py"},
        "server": {"command": ["r2s2r", "serve", "starvla", "packages/a"], "cwd": None, "env": {}},
        "data": {"source": "simulation"},
    }
    record = {
        "task": "pick_place_basket_eval",
        "layouts": "runs/eval/pick_place_basket_eval/layouts",
        "layouts_config_hash": "h",
        "count": 200,
        "modes": {"clean": 100, "random": 100},
        "model": model,
        "eval_set": {"success": "mdp.object_placed_in_container", "max_episode_s": 60.0},
        "code_commit": "c1",
    }
    for key, value in changes.items():
        if key in model:
            model[key] = value
        else:
            record[key] = value
    return json.loads(json.dumps(record))  # as read back from eval.json


def test_a_result_folder_resumes_only_the_same_evaluation(tmp_path):
    before = _record()
    # The note, the path of the model config and the code version do not make another evaluation
    assert_same_evaluation(
        tmp_path, before, _record(note="resumed", config="/abs/m.json", code_commit="c2")
    )
    others = [
        _record(
            server={"command": ["r2s2r", "serve", "starvla", "packages/b"], "cwd": None, "env": {}}
        ),
        _record(eval_set={"success": "mdp.object_in_container", "max_episode_s": 60.0}),
        _record(client={"config": "deploy/runtime/configs/piper/models/pi05_basket_17hz.py"}),
        _record(count=100),
        _record(layouts="runs/eval/object_ood/2027/layouts"),
        _record(modes={"clean": 60, "random": 140}),
        _record(layouts_config_hash="g"),
    ]
    for other in others:
        with pytest.raises(RuntimeError, match="holds another evaluation"):
            assert_same_evaluation(tmp_path, before, other)


def test_git_state_does_not_wait_for_a_git_that_hangs(monkeypatch):
    def hang(command, **options):
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(subprocess, "run", hang)
    assert git_state() == {"code_commit": "", "code_dirty": None}
