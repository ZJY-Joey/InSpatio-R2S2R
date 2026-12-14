"""Real against rendered: the states handed to the renderer, the camera colour response, and
the sheet and the video put together from rendered frames (stand-ins for Isaac Sim's renders)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from r2s2r.datasets import episode_log
from r2s2r.real2sim.assembly import silhouette as sil
from r2s2r.real2sim.qc import compare

pytestmark = pytest.mark.fast


def test_the_check_shows_the_episodes_start(world_parts, world_station, world_pair):
    log, poses, _, _ = world_parts.transfer_episode(world_station, world_pair)
    states = compare.check_states(world_station, log, poses)
    assert list(states["arms"]) == ["left", "right"] and list(states["objects"]) == [
        "alpha",
        "beta",
    ]
    assert states["frames"].tolist() == [0] and states["q"].shape == (1, 2, 5)
    assert states["q"][0, 1] == pytest.approx(
        world_station.arms["right"].targets(log.feedback["right"][1][0])[0]
    )
    assert np.allclose(states["pos"][0], [[0.20, 0.40, 0.025], [0.05, 0.45, 0.025]])
    assert np.allclose(states["quat"][0], [[1.0, 0.0, 0.0, 0.0]] * 2)


def test_the_video_follows_the_replay_at_the_real_frame_times(
    world_parts, world_station, world_pair
):
    log, _, _, trace = world_parts.transfer_episode(world_station, world_pair)
    states = compare.trace_states(world_station, log, trace, stride=30)
    assert states["frames"].tolist() == [0, 30, 60, 90, 120, 150]
    assert states["pos"][0, 0] == pytest.approx([0.20, 0.40, 0.025])  # frame 0: not the settling
    assert states["pos"][-1, 0] == pytest.approx([0.05, 0.45, 0.075])  # 5 s: stacked
    lifted = states["pos"][3, 0]  # 3 s: held, at the top of the lift
    assert lifted[2] == pytest.approx(0.125, abs=0.002) and states["q"].shape == (6, 2, 5)


def test_the_colour_response_is_fitted_on_the_table_only():
    rng = np.random.default_rng(1)
    rendered = rng.integers(40, 200, (60, 80, 3)).astype(np.uint8)
    gain, offset = np.array([0.8, 1.1, 0.95]), np.array([12.0, -5.0, 3.0])
    real = np.clip(rendered * gain + offset, 0, 255).astype(np.uint8)
    labels = np.ones((60, 80), np.uint8)  # table everywhere ...
    labels[20:40, 30:50] = 4  # ... but an object, whose real colour is something else
    real[20:40, 30:50] = (0, 0, 255)
    labels[45:, :] = 2  # ... and floor, which nobody measured
    real[45:, :] = (255, 255, 255)
    classes = ["table", "floor", "robot", "thing"]
    response = compare.colour_response(real, rendered, labels, classes)
    assert np.diag(response[:3]) == pytest.approx(gain, abs=0.01)
    assert response[3] == pytest.approx(offset, abs=1.0)
    assert response[0, 1] == 0.0  # no cross-talk between channels
    fixed = compare.respond(rendered, response)
    assert np.abs(fixed[:15].astype(int) - real[:15]).mean() < 1.0


def test_a_plain_table_gets_a_gain_alone():
    """Shading across a single-coloured table would otherwise be read as a wild gain and offset."""
    ramp = np.linspace(196, 204, 80)[None, :, None].repeat(60, 0).repeat(3, 2)
    rendered = ramp.astype(np.uint8)
    real = np.clip(150 - 3.0 * (ramp - 200), 0, 255).astype(
        np.uint8
    )  # darker, shaded the other way
    response = compare.colour_response(
        real, rendered, np.ones((60, 80), np.uint8), ["table", "floor"]
    )
    assert np.diag(response[:3]) == pytest.approx([0.75] * 3, abs=0.01) and (response[3] == 0).all()


ROBOT_PATCH = (slice(400, 460), slice(40, 120))  # where the stand-in renders draw a robot


def rendered_folder(
    world_parts, station, task, folder, placed_per_state: list[dict], frames: list[int]
):
    """What the renderer leaves behind: per camera an image and a label image for each state.
    Every view shows a dark patch labelled as a robot."""
    import cv2

    classes = [*compare.BACKGROUND, "robot", *task.objects]
    front = station.views[station.front]
    for key in station.views:
        (folder / key).mkdir(parents=True)
        for state, placed in enumerate(placed_per_state):
            image = np.full((480, 640, 3), 100, np.uint8)  # the render is darker than the camera
            labels = np.ones((480, 640), np.uint8)
            if key == station.front:
                image = (
                    world_parts.draw(front.kmat, front.pose, placed).astype(float) * 0.8
                ).astype(np.uint8)
                for name, points in placed.items():
                    labels[
                        sil.polygon_mask(sil.project(front.kmat, front.pose, points)[0], (480, 640))
                    ] = 1 + classes.index(name)
            image[ROBOT_PATCH], labels[ROBOT_PATCH] = 40, 1 + classes.index("robot")
            cv2.imwrite(str(folder / key / f"{state:06d}.png"), image)
            cv2.imwrite(str(folder / key / f"{state:06d}-labels.png"), labels)
    meta = {
        "states": len(frames),
        "classes": classes,
        "cameras": list(station.views),
        "frames": frames,
        "renderer": "stand-in",
    }
    (folder / "render.json").write_text(json.dumps(meta))


def test_the_sheet_puts_real_raw_and_corrected_side_by_side(
    world_parts, world_station, world_pair, tmp_path
):
    hull = world_pair.objects["alpha"].hull
    placed = {
        "alpha": sil.place(hull, 0.10, 0.40, 0.2, 0.0),
        "beta": sil.place(hull, -0.10, 0.45, 0.5, 0.0),
    }
    front = world_station.views[world_station.front]
    real = {key: np.full((480, 640, 3), 125, np.uint8) for key in world_station.views}
    real[world_station.front] = world_parts.draw(front.kmat, front.pose, placed)
    for image in real.values():
        image[ROBOT_PATCH] = (60, 80, 100)  # the real robot is lighter than the rendered one
    rendered_folder(world_parts, world_station, world_pair, tmp_path / "rendered", [placed], [0])
    report = compare.sheet(world_station, world_pair, real, tmp_path / "rendered", tmp_path / "out")
    assert (tmp_path / "out/check.jpg").is_file() and json.loads(
        (tmp_path / "out/check.json").read_text()
    ) == report
    front_row = report["cameras"][world_station.front]
    assert (
        front_row["mae_raw"] > 20 and front_row["mae_after_response"] < 5
    )  # the response removes the dimming
    assert report["objects"]["alpha"]["iou"] > 0.9 and report["objects"]["beta"]["iou"] > 0.9
    assert report["renderer"] == "stand-in"
    robots = front_row["robots"]  # their pixels on their own, off the patch's outline
    assert robots["pixels"] == 56 * 76 and robots["real_bgr"] == pytest.approx([60, 80, 100])
    assert robots["rendered_bgr"] == pytest.approx([50] * 3, abs=1)  # 40 after the response
    assert robots["mae_after_response"] == pytest.approx(30, abs=1)


def test_the_video_has_one_picture_per_state_and_its_metrics(
    world_parts, world_station, world_pair, tmp_path, video_encoder
):
    hull = world_pair.objects["alpha"].hull
    front = world_station.views[world_station.front]
    still = {"alpha": sil.place(hull, 0.10, 0.40, 0.2, 0.0)}
    moved = {"alpha": sil.place(hull, 0.16, 0.40, 0.2, 0.0)}  # the real object ends 6 cm away
    command = {arm: (np.array([0.0, 1.0]), np.zeros((2, 4))) for arm in world_station.arms}
    log = world_parts.episode_log(world_station, command, command, frame_count=8, fps=10.0)
    videos = {}
    for key in world_station.views:
        images = [np.full((480, 640, 3), 125, np.uint8)] * 8
        if key == world_station.front:
            images = [
                world_parts.draw(front.kmat, front.pose, still if k < 4 else moved)
                for k in range(8)
            ]
        videos[key] = tmp_path / f"{key}.mp4"
        video_encoder(videos[key], np.stack(images)[:, :, :, ::-1], fps=10)  # the encoder takes RGB
    log = episode_log.EpisodeLog(
        log.clock, log.fps, videos, log.frame_times, log.command, log.feedback
    )
    rendered_folder(
        world_parts, world_station, world_pair, tmp_path / "rendered", [still] * 4, [0, 2, 4, 6]
    )
    report = compare.video(
        world_station,
        world_pair,
        log,
        tmp_path / "rendered",
        tmp_path / "out",
        caption="audit PASS 3/3",
    )
    assert report["frames"] == 4 and report["stride"] == 2 and report["caption"] == "audit PASS 3/3"
    pictures = list(episode_log.frames(tmp_path / "out/comparison.mp4"))
    assert len(pictures) == 4 and pictures[0].shape == (2 * 480 + 36, 3 * 640, 3)
    metrics = json.loads((tmp_path / "out/metrics.json").read_text())
    overlap = metrics["per_frame"]["iou"]["alpha"]
    assert overlap[0] > 0.85 and overlap[1] > 0.85 and overlap[2] < 0.1 and overlap[3] < 0.1
    assert metrics["per_frame"]["t_s"] == pytest.approx([0.0, 0.2, 0.4, 0.6])
    assert report["mae_after_response"][world_station.front]["frames"] == 4
    assert len(list((tmp_path / "out").glob("still-*.jpg"))) >= 3
