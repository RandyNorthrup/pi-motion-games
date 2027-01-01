"""Runs the vision engine in its own process.

Rendering and vision each need most of a CPU core on the Pi. Two threads would
share one core under Python's global lock, and frames would wait for the
camera. Images travel through shared memory, small values through a pipe.
"""

import ctypes
import logging
import multiprocessing as mp
import os
import signal
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

from .cutout import PICTURE
from .engine.field import SHARED, Field
from .engine.projection import H as SCENE_H, W as SCENE_W
from .framing import ACROSS, DOWN, MAPS, cells, survey
from .mirror import People
from .vision import CAM_H, CAM_W, GRID_H, GRID_W, MotionBlob, VisionEngine

log = logging.getLogger(__name__)

SCENE_SLOTS, FRAME_SLOTS, PEOPLE_SLOTS = 32, 4, 4
BEHIND = 5          # how far this process stands back behind the game and its sound, if there are not enough processors for all
SETTINGS = (
    "view_mode", "screen_cam_id", "player_cam_id", "exposure", "light", "calib_number", "calibrating", "scene_id", "track_mode",
    "threshold", "bright_threshold", "min_area", "smoothing", "flip_h", "behind", "floor_rotate_180", "homography", "cam_quad",
)
SCENE = np.dtype([("serial", "<i8"), ("stamp", "<f8"), ("rgb", "u1", (SCENE_H, SCENE_W, 3))])
FRAME = np.dtype([
    ("field", SHARED), ("mirror", "u1", (GRID_H, GRID_W, 3)), ("camera", "u1", (CAM_H, CAM_W, 3)),
])
LAYOUT = np.dtype([("scenes", SCENE, SCENE_SLOTS), ("maps", MAPS, PEOPLE_SLOTS), ("frames", FRAME, FRAME_SLOTS),
                   ("people", PICTURE, PEOPLE_SLOTS)])


class _WorkerState(SimpleNamespace):
    """The part of the studio state the vision engine touches, inside the worker."""

    def __init__(self, shared, pipe):
        super().__init__(**dict.fromkeys(SETTINGS))
        self.lock = threading.Lock()
        self.running = True
        self.latest_cam_bgr = self.latest_mirror_rgb = self.latest_mask = self.latest_flow = None
        self.latest_cam_ts = self.preview_ts = self.last_tracking_ts = self.last_preview_request = 0.0
        self.latest_blobs, self.debug_jpeg, self.tracked_scene = [], b"", None
        self.cam_fps, self.active_cam_id, self.aligned, self.proven = 0.0, None, True, None
        self.cam_opened, self.cutout_problem, self._paper = 0.0, "", 0
        self._shared, self._pipe, self._seen, self._slot = shared, pipe, 0, 0
        self._pipe_lock = threading.Lock()
        self._field, self._field_of, self._field_ts = Field(), None, 0.0

    def take_scenes(self):
        fresh = [s for s in self._shared["scenes"] if s["serial"] > self._seen]
        fresh.sort(key=lambda s: s["serial"])
        for scene in fresh:
            self._seen = int(scene["serial"])
            yield float(scene["stamp"]), scene["rgb"].copy()

    def news(self):
        """Changes whenever there is something to publish. Only a calibration wants the bare camera picture."""
        camera = self.latest_cam_ts if self.calibrating or not self.latest_cam_ts else None
        return self.last_tracking_ts, self.preview_ts, camera, self.cam_opened

    def publish(self):
        """Hand the newest results to the studio process."""
        self._slot = (self._slot + 1) % FRAME_SLOTS
        out = self._shared["frames"][self._slot]
        if self.last_tracking_ts != self._field_ts:
            if self.tracked_scene != self._field_of:
                self._field, self._field_of = Field(), self.tracked_scene  # whoever is there already is new to this scene
            self._field.update(self.latest_mask, self.latest_flow, min(0.2, self.last_tracking_ts - self._field_ts))
            self._field_ts = self.last_tracking_ts
        self._field.share(out["field"])
        present = {}
        for key, value in ("mirror", self.latest_mirror_rgb), ("camera", self.latest_cam_bgr if self.calibrating else None):
            present[key] = value is not None
            if value is not None:
                out[key][...] = value
        self.send("frame", {
            "slot": self._slot, "present": present, "active_cam_id": self.active_cam_id, "cam_fps": self.cam_fps,
            "latest_cam_ts": self.latest_cam_ts, "last_tracking_ts": self.last_tracking_ts, "tracked_scene": self.tracked_scene,
            "aligned": self.aligned, "proven": self.proven, "cutout_problem": self.cutout_problem, "cam_opened": self.cam_opened,
            "preview_ts": self.preview_ts, "debug_jpeg": self.debug_jpeg,
            "blobs": [(b.x, b.y, b.r, b.area, b.vx, b.vy, b.speed) for b in self.latest_blobs],
        })

    def paper(self):
        """An empty picture for the next people."""
        self._paper = (self._paper + 1) % PEOPLE_SLOTS
        return self._shared["people"][self._paper]

    def show_people(self, **facts):
        """The last ``paper`` is finished. It goes to the display at once and does not wait for the tracking.

        The game has hardly any time in a picture of the display, so what can be found out here is.
        """
        slot, there = self._paper, facts["place"] is not None
        people = People(self._shared["people"][slot], **facts)
        if there:
            facts["cells"] = cells(people.picture["edges"], people.flip, people.part.size)
        self.send("people", {"slot": slot, **facts})
        if there:
            survey(people.seen(ACROSS, DOWN), self._shared["maps"][slot])
            self.send("maps", {"slot": slot, "stamp": people.stamp})

    def send(self, kind, value):
        with self._pipe_lock:
            self._pipe.send((kind, value))


def _answer_snapshot(state, engine, cam_id):
    state.send("snapshot", engine.capture_camera_jpeg(cam_id) if engine else b"")


def _worker(memory, pipe):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cv2.setNumThreads(1)
    if hasattr(os, "nice"):
        os.nice(BEHIND)
    state = _WorkerState(np.ndarray((), LAYOUT, memory), pipe)
    engine = None
    last = None
    try:
        while True:
            while pipe.poll(0.004):
                kind, value = pipe.recv()
                if kind == "stop":
                    return
                if kind == "settings":
                    with state.lock:
                        for key, item in value.items():
                            setattr(state, key, item)
                    if engine is None:
                        engine = VisionEngine(state)
                        engine.start()
                elif kind == "snapshot":
                    threading.Thread(target=_answer_snapshot, args=(state, engine, value), daemon=True).start()
            with state.lock:
                mark = state.news()
                if mark != last:
                    last = mark
                    state.publish()
    except (EOFError, BrokenPipeError, OSError):
        pass  # the studio has gone
    finally:
        state.running = False
        if engine is not None:
            engine.join(timeout=1.0)


class VisionProcess(threading.Thread):
    """Keeps the worker alive and copies its results into the studio state."""

    def __init__(self, state):
        super().__init__(daemon=True, name="vision-bridge")
        self.state = state
        self._spawn = mp.get_context("spawn")
        # This memory has no name. The system deletes named memory of a user who logs out, even if the studio still needs it.
        self._memory = self._spawn.RawArray(ctypes.c_ubyte, LAYOUT.itemsize)
        self._shared = np.ndarray((), LAYOUT, self._memory)
        self._serial = 0
        self._sent, self._compared = {}, 0.0
        self._pipe = self._process = None
        self._snapshot, self._snapshot_ready = b"", threading.Event()
        self._snapshot_lock = threading.Lock()
        self._outbox = []

    # -- called by the renderer and the web server --------------------------------
    def show_scene(self, stamp, rgba):
        """Tell the worker what the display showed: the 160 x 90 copy of a frame."""
        slot = self._shared["scenes"][self._serial % SCENE_SLOTS]
        slot["serial"] = -1
        slot["rgb"][...] = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
        slot["stamp"] = stamp
        self._serial += 1
        slot["serial"] = self._serial

    def capture_camera_jpeg(self, cam_id):
        with self._snapshot_lock:
            self._snapshot_ready.clear()
            self._outbox.append(("snapshot", cam_id))
            return self._snapshot if self._snapshot_ready.wait(6.0) else b""

    # -- bridge thread ---------------------------------------------------------------
    def _start_worker(self):
        self._pipe, child = self._spawn.Pipe()
        self._process = self._spawn.Process(target=_worker, args=(self._memory, child), daemon=True, name="vision")
        self._process.start()
        child.close()
        self._sent = {}

    def _push_settings(self):
        if time.monotonic() - self._compared < 0.05 and self._sent:
            return
        self._compared = time.monotonic()
        with self.state.lock:
            now = {key: getattr(self.state, key, None) for key in SETTINGS}
            preview = getattr(self.state, "last_preview_request", 0.0)
        changed = {k: v for k, v in now.items() if k not in self._sent or self._sent[k] is not v and not _same(self._sent[k], v)}
        if self._sent.get("last_preview_request") != preview:
            changed["last_preview_request"] = preview
        if changed:
            self._pipe.send(("settings", changed))
            self._sent.update(changed)

    def _receive(self, kind, value):
        if kind == "snapshot":
            self._snapshot = value
            self._snapshot_ready.set()
            return
        if kind == "people":
            picture = self._shared["people"][value.pop("slot")]
            with self.state.lock:
                # The worker returns to this picture after three more, when the display has long copied it.
                self.state.latest_people = People(picture, **value)
            return
        if kind == "maps":
            with self.state.lock:
                people = self.state.latest_people
                if people is not None and people.stamp == value["stamp"]:
                    people.maps = self._shared["maps"][value["slot"]]
            return
        frame = self._shared["frames"][value["slot"]]
        present = value["present"]
        with self.state.lock:
            s = self.state
            # The worker returns to this slot after three more camera frames, long after the last use here.
            s.latest_field = frame["field"]
            s.latest_mirror_rgb = frame["mirror"] if present["mirror"] else None
            s.latest_cam_bgr = frame["camera"].copy() if present["camera"] else None
            s.latest_blobs = [MotionBlob(*b) for b in value["blobs"]]
            for key in ("active_cam_id", "cam_fps", "latest_cam_ts", "last_tracking_ts", "tracked_scene", "aligned", "proven", "preview_ts",
                        "debug_jpeg", "cutout_problem", "cam_opened"):
                setattr(s, key, value[key])

    def run(self):
        while self.state.running:
            try:
                if self._process is None or not self._process.is_alive():
                    if self._process is not None:
                        log.warning("vision process ended with code %s, starting it again", self._process.exitcode)
                        VisionEngine(self.state)._clear_input()
                        time.sleep(1.0)
                    self._start_worker()
                self._push_settings()
                while self._outbox:
                    self._pipe.send(self._outbox.pop(0))
                if self._pipe.poll(0.05):
                    self._receive(*self._pipe.recv())
            except (EOFError, BrokenPipeError, ConnectionResetError):
                time.sleep(0.2)
        self.close()

    def close(self):
        if self._process is not None and self._process.is_alive():
            try:
                self._pipe.send(("stop", None))
            except OSError:
                pass
            self._process.join(timeout=2.0)
            if self._process.is_alive():
                self._process.terminate()
        self._process = None


def _same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return a is not None and b is not None and np.array_equal(a, b)
    return a == b
