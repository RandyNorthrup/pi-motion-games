"""Finding people in the camera picture, and the process that does it."""

from types import SimpleNamespace
import threading
import time

import cv2
import numpy as np
import pytest

from motion_studio import vision_worker
from motion_studio.engine.field import SHARED, Field
from motion_studio.engine.projection import ProjectionModel
from motion_studio.simulation import SimulatedVision
from motion_studio.vision import GRID_H, GRID_W, MotionBlob, VisionEngine
from motion_studio.web.server import next_preview

RATE = 30


# -- the projection model ------------------------------------------------------------
class Stage:
    """A lively picture on a floor, and a camera that sees it a little later."""

    DELAY, AMBIENT, GAIN = 0.09, 34.0, 0.55

    def __init__(self, sees_the_picture=True):
        self.model, self.time, self.sees = ProjectionModel(), 0.0, sees_the_picture
        self.noise = np.random.default_rng(7)

    @staticmethod
    def picture(seconds):
        image = np.full((90, 160), 70, np.uint8)
        for i in range(5):
            x, y = 80 + 62 * np.sin(seconds * (1.1 + 0.3 * i) + i * 2), 45 + 32 * np.cos(seconds * (0.9 + 0.25 * i) + i)
            cv2.circle(image, (int(x), int(y)), 11, 120 + 30 * i, -1)
        return image

    def run(self, seconds, person=None):
        """Mask of the last frame."""
        for _ in range(round(seconds * RATE)):
            self.time += 1 / RATE
            self.model.add_scene(self.time, self.picture(self.time))
            shown = self.picture(self.time - self.DELAY if self.sees else self.time * 0.7 + 50)
            view = self.AMBIENT + self.GAIN * shown + self.noise.normal(0, 1.2, shown.shape)
            if person is not None:
                yy, xx = np.mgrid[:90, :160]
                view[np.hypot(xx - person[0], yy - person[1]) < 9] = 22
            mask = self.model.update(self.time, np.clip(view, 0, 255).astype(np.uint8), 1 / RATE)
        return mask


def test_the_moving_picture_is_not_a_person_but_a_person_is():
    stage = Stage()
    assert np.count_nonzero(stage.run(8)) < 40
    assert stage.model.aligned
    assert stage.model.delay == pytest.approx(stage.DELAY, abs=0.035)
    mask = stage.run(0.5, person=(60, 50))
    yy, xx = np.nonzero(mask)
    assert abs(np.median(xx) - 60) < 4 and abs(np.median(yy) - 50) < 4
    assert 100 < len(xx) < 520
    # A person who stands still for a while stays visible, and leaves no ghost.
    assert np.count_nonzero(stage.run(5, person=(60, 50))) > 100
    assert np.count_nonzero(stage.run(1.5)) < 40


def test_a_camera_that_looks_elsewhere_is_noticed():
    stage = Stage(sees_the_picture=False)
    mask = stage.run(12)
    assert not stage.model.aligned
    assert not mask.any(), "without a match nobody may be detected"


# -- the simple tracker, for mirrors and surfaces that are not calibrated ----------------
def test_moving_target_static_hold_and_release():
    engine = VisionEngine(None)
    bg = np.full((90, 160), 145, np.uint8)
    engine.bg_model = bg.astype(np.float32)
    engine.prev_gray = bg
    for x in [32, 48, 64, 80] + [80] * 10:
        frame = bg.copy()
        cv2.circle(frame, (x, 45), 9, 12, -1)
        mask = engine._motion_mask(frame, 30, True, True, 1 / 30)
        hits = engine._candidates(mask, None, 18)
        assert len(hits) == 1
        moments = cv2.moments(hits[0][0])
        assert abs(moments["m10"] / moments["m00"] - x) <= 1
    assert not engine._motion_mask(bg, 30, True, True, 1 / 30).any()
    assert not engine._motion_mask(np.zeros_like(bg), 30, True, True, 1 / 30).any()


def test_animation_does_not_leave_a_contact_when_its_mask_expires():
    engine = VisionEngine(None)
    bg = np.full((90, 160), 210, np.uint8)
    engine.bg_model = bg.astype(np.float32)
    engine.prev_gray = bg
    graphics = np.zeros_like(bg)
    graphics[25:68, 42:87] = 255
    frame = bg.copy()
    frame[29:63, 46:84] = 10
    for _ in range(7):
        mask = engine._motion_mask(frame, 30, True, True, 0.04, graphics)
        assert not engine._candidates(mask, graphics, 18)
    assert not engine._motion_mask(frame, 30, True, True, 0.04).any()
    # A hand entering from outside the animation remains visible.
    frame[41:51, 19:53] = 8
    mask = engine._motion_mask(frame, 30, True, True, 0.04, graphics)
    assert len(engine._candidates(mask, graphics, 18)) == 1


def test_grid_mapping_and_floor_rotation():
    engine = VisionEngine(None)
    img = np.arange(320 * 240, dtype=np.uint8).reshape(240, 320)
    matrix = np.eye(3, dtype=np.float32)
    assert np.array_equal(engine._warp(img, matrix, False), img[:GRID_H, :GRID_W])
    reduced = engine._warp(img, matrix, False, 160, 90)
    assert reduced[20, 60] == img[30, 90]
    assert np.array_equal(engine._warp(img, matrix, True, 160, 90), reduced[::-1, ::-1])


def test_single_contact_cannot_confirm_two_candidates():
    def point(x):
        return MotionBlob(x, 200, 22, 53, 0, 0, 0)

    engine = VisionEngine(None)
    assert not engine._confirm([point(100)], 0.05, 30, 44, False)
    confirmed = engine._confirm([point(116), point(150)], 0.05, 30, 44, False)
    assert len(confirmed) == 1 and confirmed[0].vx > 0
    assert not engine._confirm([], 0.05, 30, 44, False)


def test_preview_never_repeats_a_stale_or_disconnected_frame():
    now = time.monotonic()
    state = SimpleNamespace(running=True, lock=threading.Lock(), debug_jpeg=b"image", preview_ts=now - 3)
    assert next_preview(state, now - 4, 0.01)[0] == b""
    state.preview_ts = time.monotonic()
    jpg, timestamp = next_preview(state, now)
    assert jpg == b"image"
    assert next_preview(state, timestamp, 0.01)[0] == b""
    engine = VisionEngine(state)
    engine._clear_input()
    assert state.latest_cam_bgr is None and not state.latest_blobs and not state.debug_jpeg


# -- the vision process ------------------------------------------------------------------
def test_worker_results_reach_the_studio(studio, person):
    bridge, sent, field = vision_worker.VisionProcess(studio), [], Field()
    worker = vision_worker._WorkerState(bridge._shared, SimpleNamespace(send=sent.append))
    worker.latest_mask, worker.last_tracking_ts, worker.tracked_scene = person(400, 300), 5.0, "soccer"
    worker.latest_blobs = [MotionBlob(400, 300, 60, 100, 1, 2, 3)]
    worker.publish()
    bridge._receive(*sent.pop())
    field.adopt(studio.latest_field)
    assert field.at(np.array([400.0]), np.array([300.0]))[0] == 1
    assert studio.latest_blobs == worker.latest_blobs and studio.tracked_scene == "soccer"
    # Whoever is standing there when the scene changes is new to the next one.
    worker.last_tracking_ts, worker.tracked_scene = 5.03, "pinball"
    worker.publish()
    bridge._receive(*sent.pop())
    field.adopt(studio.latest_field)
    assert field.hit(np.array([400.0]), np.array([300.0]), 20)[0] == 1


def test_scene_copies_arrive_once_and_in_order(studio):
    bridge = vision_worker.VisionProcess(studio)
    worker = vision_worker._WorkerState(bridge._shared, None)
    for level in (10, 20, 30):
        bridge.show_scene(level / 10, np.full((90, 160, 4), level, np.uint8))
    assert [(stamp, int(luma[0, 0])) for stamp, luma in worker.take_scenes()] == [(1.0, 10), (2.0, 20), (3.0, 30)]
    assert not list(worker.take_scenes())


class FakeEngine(threading.Thread):
    """Stands in for the vision engine inside the worker process: repeats the last scene as a tracking mask."""

    def __init__(self, state):
        super().__init__(daemon=True)
        self.state = state

    def run(self):
        while self.state.running:
            for stamp, luma in self.state.take_scenes():
                with self.state.lock:
                    self.state.latest_mask, self.state.last_tracking_ts, self.state.tracked_scene = luma, stamp, self.state.scene_id
            time.sleep(0.005)

    def capture_camera_jpeg(self, cam_id):
        return f"picture of {cam_id}".encode()


def work_with_fake_engine(memory, pipe):
    vision_worker.VisionEngine = FakeEngine
    real_worker(memory, pipe)


real_worker = vision_worker._worker


def wait_for(condition, seconds=20):
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.02)
    return condition()


def test_the_vision_process_works_and_comes_back_after_a_crash(studio, person, monkeypatch, capfd):
    monkeypatch.setattr(vision_worker, "_worker", work_with_fake_engine)
    bridge = vision_worker.VisionProcess(studio)
    bridge.start()

    def tracked(x):
        """Show somebody at x until the studio knows."""
        bridge.show_scene(time.monotonic(), np.repeat(person(x, 300)[:, :, None], 4, axis=2))
        found = studio.latest_field
        return found is not None and found["occupied"][300 // 8, x // 8] > 0.9

    try:
        assert wait_for(lambda: tracked(400))
        assert studio.tracked_scene == studio.scene_id
        assert bridge.capture_camera_jpeg("front") == b"picture of front"
        first = bridge._process
        first.kill()
        assert wait_for(lambda: bridge._process is not None and bridge._process is not first)
        assert wait_for(lambda: tracked(900)), "a new process has to find the memory again"
    finally:
        studio.running = False
        bridge.join(10)
    assert not bridge.is_alive()
    assert "Traceback" not in capfd.readouterr().err


def test_simulated_players_look_like_tracking_results(studio):
    simulation = SimulatedVision(studio, 2)
    simulation.start()
    deadline = time.monotonic() + 5
    while studio.latest_field is None and time.monotonic() < deadline:
        time.sleep(0.02)
    studio.running = False
    simulation.join(2)
    assert studio.latest_field.dtype == SHARED and studio.latest_field["coverage"] > 0
    assert len(studio.latest_blobs) == 2 and studio.homography is not None
    assert simulation.capture_camera_jpeg("").startswith(b"\xff\xd8")
