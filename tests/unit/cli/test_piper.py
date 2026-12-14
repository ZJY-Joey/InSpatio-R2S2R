"""`r2s2r piper`: plan a tour from files, drive it on simulated arms, and the calibration chain
from a simulated capture to the solved station."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from r2s2r.cli.__main__ import main

pytestmark = pytest.mark.fast

ROOT = Path(__file__).resolve().parents[3]
URDF = ROOT / "tests/fixtures/piper_like_d435.urdf"
STATION = ROOT / "stations/piper_dual/station.json"
BOARD = ROOT / "stations/piper_dual/charuco_a4_7x5_36mm.json"
BOARDS = ROOT / "stations/piper_dual/charuco_boards_a4_7x5_36mm.json"


def cli(capsys, *args) -> dict:
    """Run `r2s2r piper ...` and return its JSON report."""
    assert main(["piper", *map(str, args)]) == 0
    return json.loads(capsys.readouterr().out)


def minimal_observations(scene) -> dict:
    """What `extrinsics.record` needs of the observations: the cameras and the world's board."""
    boards = {"A": scene.board.record()}
    spec = "r2s2r.piper_charuco_observations/v1"
    return {"spec": spec, "cameras": scene.intrinsics(), "boards": boards, "views": []}


def test_plan_then_dry_run_both_arms(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    args = ["piper", "plan", "--urdf", str(URDF), "--station", str(STATION), "--views", "4"]
    assert main([*args, "--out", str(plan)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert set(report["arms"]) == {"left", "right"} and report["arms"]["left"]["views"] == 4
    out = tmp_path / "dry"
    assert main(["piper", "run", "--plan", str(plan), "--out", str(out)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["result"] == "completed" and result["log_complete"]
    session = json.loads((out / "session.json").read_text())
    assert session["mode"] == "dry_run" and [a["arm"] for a in session["arms"]] == ["left", "right"]


def test_a_staged_dry_run_and_the_probe(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    main(
        [
            "piper",
            "plan",
            "--urdf",
            str(URDF),
            "--station",
            str(STATION),
            "--views",
            "3",
            "--arms",
            "left",
            "--out",
            str(plan),
        ]
    )
    capsys.readouterr()
    assert (
        main(
            [
                "piper",
                "run",
                "--plan",
                str(plan),
                "--arms",
                "left",
                "--moves",
                "2",
                "--out",
                str(tmp_path / "staged"),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["result"] == "completed"
    assert (
        main(
            [
                "piper",
                "run",
                "--plan",
                str(plan),
                "--arms",
                "left",
                "--probe",
                "--out",
                str(tmp_path / "probe"),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["result"] == "completed"
    legs = (tmp_path / "probe/legs.jsonl").read_text().splitlines()
    assert [json.loads(x)["kind"] for x in legs] == ["probe", "probe", "home"]


def test_live_needs_bindings(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    main(
        [
            "piper",
            "plan",
            "--urdf",
            str(URDF),
            "--station",
            str(STATION),
            "--views",
            "3",
            "--arms",
            "left",
            "--out",
            str(plan),
        ]
    )
    capsys.readouterr()
    with pytest.raises(SystemExit) as exit_info:
        main(["piper", "run", "--plan", str(plan), "--live", "--out", str(tmp_path / "live")])
    assert exit_info.value.code == 2 and "--bindings" in capsys.readouterr().err


def test_retreat_drives_a_stopped_run_back_home_from_its_held_pose(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    main(
        [
            "piper",
            "plan",
            "--urdf",
            str(URDF),
            "--station",
            str(STATION),
            "--views",
            "3",
            "--arms",
            "left",
            "--out",
            str(plan),
        ]
    )
    capsys.readouterr()
    tour = json.loads(plan.read_text())["arms"]["left"]
    points = [tour["start_rad"]] + [w["q_rad"] for w in tour["route"]]
    held = [0.5 * (a + b) for a, b in zip(points[1], points[2], strict=True)]  # inside move 2
    stopped = tmp_path / "stopped"
    stopped.mkdir()
    session = {
        "result": "stopped",
        "hold": {"q": held},
        "stopped_at": {"arm": "left", "points": points, "leg": 2, "phase": "move"},
    }
    (stopped / "session.json").write_text(json.dumps(session))
    out = tmp_path / "back"
    assert (
        main(["piper", "run", "--plan", str(plan), "--retreat", str(stopped), "--out", str(out)])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["result"] == "completed"
    legs = [json.loads(x) for x in (out / "legs.jsonl").read_text().splitlines()]
    assert [x["kind"] for x in legs] == ["retrace", "home"]


def test_solve_refuses_a_file_that_is_not_corner_observations(tmp_path, capsys):
    wrong = tmp_path / "plan.json"
    wrong.write_text(json.dumps({"spec": "r2s2r.piper_tour/v0"}))
    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "piper",
                "solve",
                "--observations",
                str(wrong),
                "--urdf",
                str(URDF),
                "--out",
                str(tmp_path / "out"),
            ]
        )
    assert exit_info.value.code == 2
    assert "Not a r2s2r.piper_charuco_observations/v1 file" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


# -- calibration chain ----------------------------------------------------------------------
def test_plan_capture_observe_and_solve_end_to_end_on_simulated_arms_and_cameras(tmp_path, capsys):
    """plan -> run --capture-dir (simulated arms, synthetic board images) -> observe -> solve,
    and the solve recovers the synthetic station."""
    from r2s2r.real2sim.calibration import charuco, synthetic, tour
    from r2s2r.real2sim.calibration import extrinsics as ex

    plan, recording = tmp_path / "plan.json", tmp_path / "recording"
    look_at = ("0.0", "0.32", "0.0")
    files = ("--urdf", URDF, "--station", STATION)
    planned = cli(
        capsys, "plan", *files, "--views", 8, "--holdout", 2, "--look-at", *look_at, "--out", plan
    )
    assert planned["joints"] == 6 and planned["arms"]["right"]["holdout"] == 2
    capture = ("--capture-dir", recording, "--board", BOARD, "--frames", 2)
    ran = cli(capsys, "run", "--plan", plan, *files, *capture, "--out", tmp_path / "run")
    assert ran["result"] == "completed", ran["reason"]
    assert ran["capture"]["by_arm"] == {a: {"fit": 6, "holdout": 2} for a in ("left", "right")}
    assert ran["capture"]["skipped"] == []
    log = json.loads((tmp_path / "run/session.json").read_text())
    assert log["board_precheck"]["detected"] and log["captures"] == {
        "taken": 16,
        "skipped": 0,
        "retried": 0,
    }
    session = json.loads((recording / "session.json").read_text())
    assert session["spec"] == "r2s2r.piper_calibration_capture/v0"
    assert session["mode"].startswith("dry_run") and session["joints"][-1] == "joint6"
    observations = tmp_path / "observations.json"
    observed = cli(
        capsys, "observe", "--recordings", recording, "--board", BOARD, "--out", observations
    )
    assert observed["skipped"] == 0
    assert observed["boards"] == ["A"] and observed["oblique"] == 0
    assert observed["by_camera"]["front"] == {"fit": 12, "holdout": 4}
    assert observed["by_camera"]["left"] == {"fit": 6, "holdout": 2}
    solve = ("solve", "--observations", observations, *files, "--no-overlays")
    solved = cli(capsys, *solve, "--out", tmp_path / "solved")
    assert solved["default"] == "calibration.json" and solved["chosen_offsets"] is None
    for camera, rms in solved["rms_px"]["rigid"].items():
        assert rms["fit"] < 0.5 and rms["holdout"] < 0.5, camera
    assert solved["physical_within_review_limits"] == {"rigid": True}
    assert solved["boards"] == ["A"] and solved["cross_board"] == {}
    for arm, shift in solved["wrist_holdout_mm"]["rigid"].items():
        assert shift["views"] == 2 and shift["max_mm"] < 1.0, arm
    calibration = json.loads((tmp_path / "solved/calibration.json").read_text())
    scene = synthetic.SyntheticStation(
        tour.Chain.load(URDF), STATION, charuco.Board.load(BOARD), [0.0, 0.32, 0.0]
    )
    truth = scene.truth()
    for arm in ("left", "right"):
        base = np.array(calibration["arms"][arm]["T_world_base"]["matrix"])
        hand_eye = np.array(calibration["cameras"][arm]["T_link6_camera"]["matrix"])
        assert np.abs(base[:3, 3] - truth["T_world_base"][arm][:3, 3]).max() < 2e-3, arm
        assert np.abs(hand_eye[:3, 3] - truth["T_wrist_camera"][:3, 3]).max() < 2e-3, arm
    # The front camera has one static view of a small board ~0.8 m away: its rotation and
    # translation trade off, so its pose is looser than the arms' (all views agree on it).
    front = np.array(calibration["cameras"]["front"]["T_world_camera"]["matrix"])
    error = ex.inverse(truth["T_world_front"]) @ front
    assert np.linalg.norm(error[:3, 3]) < 6e-3 and ex.angle_deg(error[:3, :3]) < 0.5


def test_a_board_check_from_an_image_aims_the_plan_at_the_board(tmp_path, capsys):
    import cv2

    from r2s2r.real2sim.calibration import charuco, synthetic, tour
    from r2s2r.real2sim.calibration import extrinsics as ex

    chain = tour.Chain.load(URDF)
    scene = synthetic.SyntheticStation(chain, STATION, charuco.Board.load(BOARD), (0.05, 0.33, 0))
    image, intrinsics = tmp_path / "front.png", tmp_path / "session.json"
    cv2.imwrite(str(image), scene.render("front"))
    intrinsics.write_text(json.dumps({"cameras": scene.intrinsics()}))
    arms = {s: ex.ArmPose(scene.bases[s], scene.hand_eye, np.zeros(6)) for s in ex.ARMS}
    cal = ex.Calibration(scene.front, arms, {}, {"left": (), "right": ()}, 3.0, chain.wrist)
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps(ex.record(cal, minimal_observations(scene), {})))
    frames = ("--image", image, "--intrinsics", intrinsics, "--calibration", calibration)
    files = ("--station", STATION, "--board", BOARD)
    found = cli(capsys, "board", *frames, *files, "--out", tmp_path / "board")
    assert found["detected"] == ["A"] and found["front_pose_source"] == "calibration"
    assert found["boards"]["A"]["on_table"] is True
    assert found["boards"]["A"]["plan_look_at"] == pytest.approx([0.05, 0.33, 0.0], abs=3e-3)
    plan = tmp_path / "plan.json"
    tour_args = ("plan", "--urdf", URDF, "--station", STATION, "--views", 3, "--arms", "left")
    planned = cli(capsys, *tour_args, "--board-check", tmp_path / "board/board.json", "--out", plan)
    assert planned["look_at"] == pytest.approx([0.05, 0.33, 0.0], abs=3e-3)
    assert planned["targets"] == [{"board": "A", "look_at": planned["look_at"]}]
    assert json.loads(plan.read_text())["params"]["look_at"] == planned["look_at"]
    check = json.loads((tmp_path / "board/board.json").read_text())
    check["boards"]["A"].update(detected=False, plan_look_at=None)
    (tmp_path / "empty.json").write_text(json.dumps(check))
    never = ("--board-check", tmp_path / "empty.json", "--out", tmp_path / "never.json")
    with pytest.raises(SystemExit) as exit_info:
        main(["piper", *map(str, tour_args), *map(str, never)])
    assert exit_info.value.code == 2 and "no board found" in capsys.readouterr().err


def test_a_capture_run_needs_a_new_directory_and_for_a_dry_run_the_description(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    files = ("--urdf", URDF, "--station", STATION)
    cli(capsys, "plan", *files, "--views", 3, "--holdout", 0, "--arms", "left", "--out", plan)
    taken = tmp_path / "taken"
    taken.mkdir()
    for extra, message in (
        (["--capture-dir", str(taken), "--urdf", str(URDF)], "exists"),
        (["--capture-dir", str(tmp_path / "new")], "needs --urdf"),
        (["--capture-dir", str(tmp_path / "new"), "--probe"], "not a probe"),
    ):
        run = [
            "piper",
            "run",
            "--plan",
            str(plan),
            "--arms",
            "left",
            "--out",
            str(tmp_path / "run"),
        ]
        with pytest.raises(SystemExit) as exit_info:
            main([*run, *extra])
        assert exit_info.value.code == 2 and message in capsys.readouterr().err
    assert not (tmp_path / "run").exists() and not (tmp_path / "new").exists()


def test_the_board_precheck_refuses_front_frames_without_the_board(tmp_path):
    import cv2

    from r2s2r.cli import piper

    class Blank:
        def request(self, folder, label, samples):
            self.asked = (folder, label, samples)

        def poll(self):
            folder, label, samples = self.asked
            (folder / label).mkdir(parents=True, exist_ok=True)
            frames = []
            for k in range(samples):
                rgb = f"{label}/front-{k:02d}-rgb.png"
                cv2.imwrite(str(folder / rgb), np.full((480, 640), 110, np.uint8))
                frames.append({"camera": "front", "sample": k, "rgb": rgb})
            return {"label": label, "frames": frames}

    check = piper._board_precheck(Blank(), tmp_path, BOARD, 2, lambda seconds: None)
    assert check == {
        "detected": False,
        "corners": {"A": 0},
        "missing": [],
        "min_corners": 6,
        "frames": 2,
    }
    with pytest.raises(ValueError, match="does not have"):
        piper._board_precheck(Blank(), tmp_path, BOARD, 2, lambda seconds: None, ["B"])


def test_three_boards_from_the_board_check_to_a_solved_layout(tmp_path, capsys):
    """board (three boards in one front image) -> plan -> run --capture-dir -> observe -> solve:
    the front camera lays the boards, the arms are fitted to them, each board is kept out once."""
    import cv2

    from r2s2r.real2sim.calibration import charuco, synthetic, tour
    from r2s2r.real2sim.calibration import extrinsics as ex

    chain, boards = tour.Chain.load(URDF), charuco.BoardSet.load(BOARDS)
    placed = {"A": (0.0, 0.43), "B": (-0.27, 0.5), "C": (0.27, 0.5)}
    scene = synthetic.SyntheticStation(chain, STATION, boards, placed)
    image, intrinsics = tmp_path / "front.png", tmp_path / "session.json"
    cv2.imwrite(str(image), scene.render("front"))
    intrinsics.write_text(json.dumps({"cameras": scene.intrinsics()}))
    arms = {s: ex.ArmPose(scene.bases[s], scene.hand_eye, np.zeros(6)) for s in ex.ARMS}
    cal = ex.Calibration(scene.front, arms, {}, {"left": (), "right": ()}, 3.0, chain.wrist)
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps(ex.record(cal, minimal_observations(scene), {})))
    files = ("--station", STATION, "--board", BOARDS)
    frames = ("--image", image, "--intrinsics", intrinsics, "--calibration", calibration)
    found = cli(capsys, "board", *frames, *files, "--out", tmp_path / "board")
    assert found["detected"] == ["A", "B", "C"] and set(found["boards"]) == {"A", "B", "C"}
    plan, recording = tmp_path / "plan.json", tmp_path / "recording"
    aim = ("--board-check", tmp_path / "board/board.json", "--views", 9, "--holdout", 3)
    planned = cli(capsys, "plan", "--urdf", URDF, "--station", STATION, *aim, "--out", plan)
    assert [t["board"] for t in planned["targets"]] == ["A", "B", "C"]
    assert planned["arms"]["left"]["views"] == 9 and planned["arms"]["left"]["holdout"] == 3
    capture = ("--capture-dir", recording, "--urdf", URDF, "--frames", 1)
    ran = cli(capsys, "run", "--plan", plan, *capture, *files, "--out", tmp_path / "run")
    assert ran["result"] == "completed", ran["reason"]
    assert ran["capture"]["captures"] == 18 and ran["capture"]["skipped"] == []
    log = json.loads((tmp_path / "run/session.json").read_text())
    assert log["board_precheck"]["detected"] and log["board_precheck"]["missing"] == []
    observations = tmp_path / "observations.json"
    args = ("observe", "--recordings", recording, "--board", BOARDS, "--out", observations)
    assert cli(capsys, *args)["skipped"] == 0
    solve = ("solve", "--observations", observations, "--urdf", URDF, "--station", STATION)
    solved = cli(capsys, *solve, "--no-overlays", "--out", tmp_path / "solved")
    assert solved["boards"] == ["A", "B", "C"]
    for camera, rms in solved["rms_px"]["rigid"].items():
        assert rms["fit"] < 0.5 and rms["holdout"] < 0.5, camera
    assert solved["physical_within_review_limits"] == {"rigid": True}
    for board, kept_out in solved["cross_board"].items():
        for arm in ex.ARMS:
            assert kept_out[arm]["views"] >= 2 and kept_out[arm]["max_mm"] < 2.0, (board, arm)
    for arm in ex.ARMS:
        assert solved["wrist_holdout_mm"]["rigid"][arm]["max_mm"] < 2.0
    # The boards lie where the run's synthetic station put them: at the points the plan aims at.
    aims = {t["board"]: t["look_at"] for t in planned["targets"]}
    truth = synthetic.SyntheticStation(chain, STATION, boards, aims).truth()
    record = json.loads((tmp_path / "solved/calibration.json").read_text())
    for name, pose in truth["layout"].items():
        solved_pose = np.array(record["boards"][name]["T_world_board"]["matrix"]) @ ex.T_BOARD_WORLD
        assert np.abs(solved_pose[:3, 3] - pose[:3, 3]).max() < 1e-3, name
    for arm in ex.ARMS:
        base = np.array(record["arms"][arm]["T_world_base"]["matrix"])
        assert np.abs(base[:3, 3] - truth["T_world_base"][arm][:3, 3]).max() < 2e-3, arm
    text = (tmp_path / "solved/report.md").read_text()
    assert "## Each board kept out of the arms' fits" in text and "| C | right |" in text


def test_print_boards_writes_one_true_size_page_per_board(tmp_path, capsys, monkeypatch):
    from r2s2r.real2sim.calibration import sheets

    monkeypatch.setattr(sheets, "IMAGE_DPI", 100)  # coarse: the real images are finer
    out = tmp_path / "boards.pdf"
    written = cli(
        capsys, "print-boards", "--board", BOARDS, "--out", out, "--images", tmp_path / "sheets"
    )
    assert [p["board"] for p in written["pages"]] == ["A", "B", "C", "D"]
    assert written["pages"][1]["markers"] == [17, 33] and written["page_mm"] == [210.0, 297.0]
    data = out.read_bytes()
    assert data.startswith(b"%PDF-1.6") and data.count(b"/Type /Page ") == 4
    names = sorted(p.name for p in (tmp_path / "sheets").iterdir())
    assert names == ["board_A.png", "board_B.png", "board_C.png", "board_D.png"]
    assert written["images"] == [str(tmp_path / "sheets" / name) for name in names]
    assert (tmp_path / "sheets" / "board_A.png").read_bytes().startswith(b"\x89PNG")
    with pytest.raises(SystemExit) as exit_info:
        main(["piper", "print-boards", "--board", str(BOARDS)])
    assert exit_info.value.code == 2 and "needs --out" in capsys.readouterr().err


def test_printed_boards_writes_a_board_file_the_other_commands_read(tmp_path, capsys):
    from r2s2r.real2sim.calibration import charuco

    out = tmp_path / "printed.json"
    measured = ("--measured", "A=244.4", "B=244.4x174.6", "D=252")
    report = cli(capsys, "printed-boards", "--board", BOARDS, *measured, "--out", out)
    assert report["boards"] == str(out) and list(report["printed"]) == ["A", "B", "D"]
    assert report["printed"]["A"] == {
        "square_mm": 34.914,
        "square_y_mm": 34.914,
        "marker_mm": 25.216,
        "scale_long": 0.96984,
        "scale_short": None,
    }
    assert (
        report["printed"]["B"]["square_y_mm"] == 34.92
        and report["printed"]["B"]["scale_short"] == 0.97
    )
    assert (
        report["printed"]["D"]["square_mm"] == 36.0 and report["printed"]["D"]["scale_long"] == 1.0
    )
    boards = charuco.BoardSet.load(out)
    assert list(boards.boards) == ["A", "B", "D"] and boards.boards["B"].first_marker_id == 17
    assert boards.boards["B"].pitch == (0.034914, 0.03492)  # along the long side, the short side
    assert boards.boards["A"].square_y_m is None
    for wrong in ("A", "A=", "A=1x2x3", "=250", "A=wide"):
        with pytest.raises(SystemExit) as exit_info:
            main(["piper", "printed-boards", "--measured", wrong, "--out", str(out)])
        assert exit_info.value.code == 2 and "BOARD=LONG" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["piper", "printed-boards", "--measured", "A=24.4", "--out", str(out)])
    assert "give millimetres" in capsys.readouterr().err


def test_plan_rejects_clipped_board_and_home_and_continuous_dry_runs_work(tmp_path, capsys):
    # 1. plan rejects a board-check whose board is flagged in_frame=False
    clipped_board = tmp_path / "clipped_board.json"
    clipped_board.write_text(
        json.dumps(
            {
                "boards": {
                    "A": {
                        "detected": True,
                        "corners": 14,
                        "in_frame": False,
                        "frame_margin_px": -12.4,
                        "plan_look_at": [0.35, 0.35, 0.0],
                    }
                },
                "clipped": ["A"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "piper",
                "plan",
                "--urdf",
                str(URDF),
                "--station",
                str(STATION),
                "--board-check",
                str(clipped_board),
                "--views",
                "3",
                "--out",
                str(tmp_path / "never_plan.json"),
            ]
        )
    assert exit_info.value.code == 2 and "clipped" in capsys.readouterr().err

    # 2. piper home dry-run with --from-check aligns an arm within max-offset-deg and refuses far poses
    check_ok = tmp_path / "check_ok.json"
    check_ok.write_text(
        json.dumps(
            {
                "arms": {
                    "left": {"pose_deg": [6.0, 2.0, -3.0, 0.0, 0.0, 0.0]},
                    "right": {"pose_deg": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                }
            }
        ),
        encoding="utf-8",
    )
    homed = cli(
        capsys,
        "home",
        "--station",
        STATION,
        "--arms",
        "left",
        "--from-check",
        check_ok,
        "--out",
        tmp_path / "home-dry",
    )
    assert homed["result"] == "completed", homed["reason"]
    home_session = json.loads((tmp_path / "home-dry/session.json").read_text(encoding="utf-8"))
    assert home_session["mode"] == "dry_run" and home_session["home"] is True

    check_far = tmp_path / "check_far.json"
    check_far.write_text(
        json.dumps({"arms": {"left": {"pose_deg": [25.0, 0.0, 0.0, 0.0, 0.0, 0.0]}}}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "piper",
                "home",
                "--station",
                str(STATION),
                "--arms",
                "left",
                "--from-check",
                str(check_far),
                "--out",
                str(tmp_path / "home-far"),
            ]
        )
    assert exit_info.value.code == 2 and "from home (limit 15.00 deg)" in capsys.readouterr().err

    # 3. piper run --from-check catches start-pose mismatch in dry-run, and --continuous runs probe + tour
    plan_path = tmp_path / "plan.json"
    cli(
        capsys,
        "plan",
        "--urdf",
        URDF,
        "--station",
        STATION,
        "--views",
        "4",
        "--holdout",
        "1",
        "--arms",
        "left",
        "--out",
        plan_path,
    )
    refused = cli(
        capsys,
        "run",
        "--plan",
        plan_path,
        "--arms",
        "left",
        "--from-check",
        check_ok,
        "--out",
        tmp_path / "run-refused",
    )
    assert refused["result"] == "refused" and "from the start" in refused["reason"]

    rec_dir = tmp_path / "rec-cont"
    cont = cli(
        capsys,
        "run",
        "--plan",
        plan_path,
        "--arms",
        "left",
        "--continuous",
        "--capture-dir",
        rec_dir,
        "--urdf",
        URDF,
        "--station",
        STATION,
        "--board",
        BOARD,
        "--frames",
        "1",
        "--out",
        tmp_path / "run-cont",
    )
    assert cont["result"] == "completed", cont["reason"]
    cont_session = json.loads((tmp_path / "run-cont/session.json").read_text(encoding="utf-8"))
    assert cont_session["continuous"] is True and cont["capture"]["captures"] == 4


def test_solve_emits_verdict_status_and_urdf_self_check(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    rec = tmp_path / "rec"
    obs = tmp_path / "obs.json"
    cli(
        capsys,
        "plan",
        "--urdf",
        URDF,
        "--station",
        STATION,
        "--views",
        "6",
        "--holdout",
        "2",
        "--out",
        plan,
    )
    ran = cli(
        capsys,
        "run",
        "--plan",
        plan,
        "--capture-dir",
        rec,
        "--urdf",
        URDF,
        "--station",
        STATION,
        "--board",
        BOARD,
        "--frames",
        "1",
        "--out",
        tmp_path / "run",
    )
    assert ran["result"] == "completed", ran["reason"]
    assert (
        cli(capsys, "observe", "--recordings", rec, "--board", BOARD, "--out", obs)["skipped"] == 0
    )
    solved = cli(
        capsys,
        "solve",
        "--observations",
        obs,
        "--urdf",
        URDF,
        "--station",
        STATION,
        "--no-overlays",
        "--out",
        tmp_path / "solved",
    )
    assert solved["status"] == "PASS"
    assert solved["out_of_review_limits"] == []
    assert solved["warnings"] == []
    assert "urdf_self_check" in solved
    report_md = (tmp_path / "solved/report.md").read_text(encoding="utf-8")
    assert "## Verdict: PASS" in report_md and "## URDF distal self-check" in report_md
