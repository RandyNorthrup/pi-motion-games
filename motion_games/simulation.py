"""Pretend players, for trying the studio without a camera, for tests and for taking pictures of scenes."""

import math
import threading
import time

import cv2
import numpy as np

from .engine.field import SHARED, Field
from .vision import CAM_H, CAM_W, FLOW_H, FLOW_W, SCREEN_H, SCREEN_W, MotionBlob

MASK_W, MASK_H = 160, 90


def players(count, seconds):
    """(blobs, mask, flow) of people who wander about the picture."""
    blobs, mask, flow = [], np.zeros((MASK_H, MASK_W), np.uint8), np.zeros((FLOW_H, FLOW_W, 2), np.float32)
    for p in range(count):
        (x, y), (ahead_x, ahead_y) = (
            (SCREEN_W / 2 + 470 * math.sin(t * (0.8 + 0.23 * p) + p * 2.2), 390 + 220 * math.cos(t * (0.63 + 0.2 * p) + p))
            for t in (seconds, seconds + 0.02)
        )
        vx, vy = (ahead_x - x) * 50, (ahead_y - y) * 50
        blobs.append(MotionBlob(x, y, 58, 240, vx, vy, math.hypot(vx, vy)))
        cv2.ellipse(mask, (int(x * MASK_W / SCREEN_W), int(y * MASK_H / SCREEN_H)), (6, 9), 0, 0, 360, 255, -1)
        cv2.circle(flow, (int(x * FLOW_W / SCREEN_W), int(y * FLOW_H / SCREEN_H)), 4, (vx, vy), -1)
    return blobs, mask, flow


class SimulatedVision(threading.Thread):
    """Takes the place of the vision process."""

    def __init__(self, studio, count=2):
        super().__init__(daemon=True, name="simulation")
        self.studio, self.count = studio, count

    def run(self):
        studio, field = self.studio, Field()
        while studio.running:
            now = time.monotonic()
            blobs, mask, flow = players(self.count, now)
            field.update(mask, flow, 1 / 30)
            found = np.zeros((), SHARED)
            field.share(found)
            view = cv2.cvtColor(cv2.resize(mask, (CAM_W, CAM_H)), cv2.COLOR_GRAY2BGR)
            with studio.lock:
                studio.latest_blobs, studio.latest_field = blobs, found
                studio.latest_cam_bgr, studio.latest_cam_ts, studio.last_tracking_ts = view, now, now
                studio.latest_mirror_rgb = cv2.resize(view, (240, 135))
                studio.tracked_scene, studio.cam_fps, studio.aligned = studio.scene_id, 30.0, True
                studio.proven = studio.calib_number
                if studio.homography is None:
                    studio.homography, studio.calib_status = np.eye(3, dtype=np.float32), "Simulated players"
                if now - studio.last_preview_request < 2:
                    lower = cv2.resize(view, (320, 180))
                    studio.debug_jpeg, studio.preview_ts = cv2.imencode(".jpg", np.vstack((view, lower)))[1].tobytes(), now
            time.sleep(1 / 30)

    def show_scene(self, stamp, rgba):
        """The simulation does not look at the picture."""

    def capture_camera_jpeg(self, _cam_id):
        with self.studio.lock:
            view = self.studio.latest_cam_bgr
        return b"" if view is None else cv2.imencode(".jpg", view)[1].tobytes()
