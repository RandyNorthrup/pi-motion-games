"""Settings, the settings file, the program that runs unattended, and calibration."""

import json
import math

import cv2
import numpy as np
import pytest

from motion_studio import app, calibration, config
from motion_studio.program import Program, is_open
from motion_studio.scenes import SCENES
from motion_studio.studio import SETTINGS, Studio


# -- settings ----------------------------------------------------------------------------
def test_values_are_checked_and_limited(studio):
    assert studio.apply({"volume": 250, "threshold": "41", "play_mode": "2p", "open_from": "07:45"}) == {}
    assert (studio.volume, studio.threshold, studio.play_mode, studio.open_from) == (100, 41, "2p", "07:45")


@pytest.mark.parametrize(("name", "value"), [
    ("play_mode", "9p"), ("volume", "loud"), ("volume", None), ("volume", math.inf), ("game_speed", math.nan), ("paused", 1),
    ("open_from", "24:00"), ("open_from", "9:30"), ("playlist", "soccer"), ("playlist", [1]), ("no_such_setting", 1), ("lock", 1),
])
def test_nonsense_is_refused_and_changes_nothing(studio, name, value):
    before = getattr(studio, name, None)
    assert set(studio.apply({name: value})) == {name}
    assert getattr(studio, name, None) is before


def test_guests_may_only_change_the_harmless_settings(studio):
    assert studio.apply({"volume": 20, "threshold": 70, "display": "off"}, guest=True).keys() == {"threshold", "display"}
    assert studio.volume == 20 and studio.display == "on" and studio.threshold == SETTINGS["threshold"].default
    assert not {"calib_status", "threshold", "cameras"} & studio.status(admin=False).keys()
    assert {"calib_status", "threshold", "volume"} <= studio.status(admin=True).keys()


def test_settings_scene_and_records_survive_a_restart(studio):
    studio.apply({"volume": 35, "game_speed": 1.4, "playlist": ["pinball", "gone", "pinball", "koi_pond"]})
    assert studio.open_scene("koi_pond") and not studio.open_scene("gone")
    studio.record_best("pinball", 900)
    studio.record_best("pinball", 300)
    studio.save()
    after = Studio(SCENES)
    assert (after.volume, after.scene_id, after.playlist, after.bests) == (35, "koi_pond", ("pinball", "koi_pond"), {"pinball": 900})
    assert after.game_speed == 1.0, "the speed belongs to one session"
    fewer = Studio(["pinball"])
    assert fewer.scene_id == "pinball" and fewer.playlist == ("pinball",)


def test_nothing_is_written_without_a_change(studio):
    studio.save()
    assert not config.CONFIG_FILE.exists()


def test_a_damaged_file_does_not_stop_the_studio():
    config.CONFIG_FILE.write_text('{"settings": {"volume": 1', encoding="utf-8")
    assert Studio(SCENES).volume == SETTINGS["volume"].default
    assert config.update(scene_id="soccer")
    assert json.loads(config.CONFIG_FILE.read_text(encoding="utf-8")) == {"scene_id": "soccer"}


def test_a_failed_write_keeps_the_old_file(monkeypatch):
    config.update(scene_id="soccer")

    def full(*_args, **_options):
        raise OSError("no space left on device")

    monkeypatch.setattr(config.os, "fsync", full)
    assert not config.update(scene_id="pinball")
    assert config.load() == {"scene_id": "soccer"}


# -- program ------------------------------------------------------------------------------
@pytest.mark.parametrize(("opens", "closes", "now", "expected"), [
    ("09:00", "21:00", 8 * 60 + 59, False), ("09:00", "21:00", 9 * 60, True), ("09:00", "21:00", 21 * 60, False),
    ("18:00", "02:00", 23 * 60, True), ("18:00", "02:00", 60, True), ("18:00", "02:00", 12 * 60, False),
    ("09:00", "21:00", None, True),
])
def test_opening_hours(opens, closes, now, expected):
    assert is_open("hours", opens, closes, now) is expected
    assert is_open("on", opens, closes, now) and not is_open("off", opens, closes, now)


def test_program_moves_on_but_never_during_a_round():
    program, playlist = Program(), ("a", "b", "c")

    def after(seconds, scene="a", phase="wait", occupied=False, scenes=playlist):
        return program.next_scene(seconds, scene, scenes, 60, phase=phase, occupied=occupied)

    assert after(30) is None
    assert after(31) == "b"
    assert after(61, "b", "play", True) is None, "a round is running"
    assert after(1, "b", "over", True) == "c"
    assert after(61, "c", "", True) is None, "people enjoy a scene without rounds"
    assert after(36, "c", "", True) == "a", "but not for ever"
    assert after(500, "x") == "a", "a scene outside of the playlist leads to its start"
    assert after(500, "a", scenes=("a",)) is None


def test_the_clock_is_told_by_a_phone(studio):
    assert studio.minute_of_day() is None and studio.status(admin=True)["clock"] is None
    studio.set_clock(1_800_000_000 // 86400 * 86400 + 14 * 3600 + 5 * 60 + 20)
    assert studio.minute_of_day() == 14 * 60 + 5
    assert studio.status(admin=True)["clock"] == "14:05"


# -- calibration ----------------------------------------------------------------------------
CORNERS = np.array([[38, 30], [285, 42], [270, 205], [52, 214]], np.float32)


def camera_view(points):
    """Where a camera sees points of the tracking grid."""
    transform = cv2.getPerspectiveTransform(calibration.GRID_CORNERS, CORNERS)
    return cv2.perspectiveTransform(points.reshape(1, -1, 2), transform)[0]


def test_dots_lead_to_the_corners_even_with_one_wrong_dot():
    seen = camera_view(calibration.GRID_POINTS) + np.random.default_rng(3).normal(0, 0.25, (9, 2)).astype(np.float32)
    seen[4] += 40
    transform, corners, error = calibration.solve(seen, calibration.GRID_POINTS)
    assert np.abs(corners - CORNERS).max() < 3
    assert transform.dtype == np.float32
    assert error < 5


def test_a_bad_view_is_not_accepted():
    seen = camera_view(calibration.GRID_POINTS)
    assert calibration.solve(seen[:6], calibration.GRID_POINTS[:6]) is None, "too few dots"
    assert calibration.solve(np.random.default_rng(1).uniform(0, 240, (9, 2)), calibration.GRID_POINTS) is None, "dots that do not fit"
    assert calibration.solve(seen + 90, calibration.GRID_POINTS) is None, "part of the picture is out of view"


def test_corners_marked_by_hand_are_kept_for_each_surface(studio):
    assert calibration.apply_corners(studio, CORNERS.tolist())
    assert studio.setup_complete and studio.homography.shape == (3, 3)
    studio.apply({"view_mode": "floor"})
    assert studio.homography is None and studio.calib_status == calibration.MISSING
    studio.apply({"view_mode": "wall"})
    assert np.allclose(studio.cam_quad, CORNERS)
    again = Studio(SCENES)
    assert np.allclose(again.homography, studio.homography)
    calibration.clear(studio, "wall")
    assert studio.homography is None and Studio(SCENES).homography is None


@pytest.mark.parametrize("points", [
    None, [], [[0, 0]] * 4, [[0, 0], [10, 0], [10, 10], [0, 10]], [[0, 0], [300, 200], [300, 0], [0, 200]], [[0, 0], [math.nan, 0], [300, 200], [0, 200]],
])
def test_impossible_corners_are_refused(studio, points):
    assert not calibration.apply_corners(studio, points)
    assert studio.homography is None


def test_a_dot_is_located_below_pixel_accuracy():
    dark = np.full((240, 320), 40, np.uint8)
    lit = dark.astype(np.float32)
    yy, xx = np.mgrid[:240, :320]
    lit += 150 * np.exp(-((xx - 120.4) ** 2 + (yy - 80.7) ** 2) / 18)
    x, y = calibration._dot_position(lit.astype(np.uint8), dark)
    assert abs(x - 120.4) < 0.15 and abs(y - 80.7) < 0.15
    assert calibration._dot_position(dark + 9, dark) is None


def test_time_steps_are_even_and_add_up():
    pace = app.Pace()
    passed = [0.0167, 0.0167, 0.021, 0.0125] * 60
    steps = [pace.step(one) for one in passed]
    assert max(steps) - min(steps) < 0.002
    assert sum(steps) == pytest.approx(sum(passed), abs=0.01)
    assert pace.step(3.0) <= 0.05
