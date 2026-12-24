"""Where the display lies in the camera picture: measured with nine dots, or marked by hand.

Walls and floors keep separate calibrations.
"""

import logging
import time

import cv2
import numpy as np

from . import config
from .vision import CAM_H, CAM_W, GRID_H, GRID_W, SCALE_X, SCALE_Y, SCREEN_H, SCREEN_W

log = logging.getLogger(__name__)

SURFACES = ("wall", "floor")
MISSING = "Not calibrated yet"
SCREEN_POINTS = np.array([[x, y] for y in (115.0, SCREEN_H / 2, SCREEN_H - 115.0) for x in (160.0, SCREEN_W / 2, SCREEN_W - 160.0)], np.float32)
GRID_POINTS = SCREEN_POINTS / np.array([SCALE_X, SCALE_Y], np.float32)
GRID_CORNERS = np.array([[0, 0], [GRID_W, 0], [GRID_W, GRID_H], [0, GRID_H]], np.float32)
NEEDED, LARGEST_ERROR, SMALLEST_AREA = 7, 20.0, 1200


def saved(surface):
    """(homography camera -> grid, corners in the camera picture, description)."""
    record = config.load().get("calibrations", {}).get(surface)
    if record:
        try:
            transform, corners = np.array(record["H"], np.float32), np.array(record["cam_quad"], np.float32)
            if transform.shape == (3, 3) and corners.shape == (4, 2):
                return transform, corners, record.get("status", "Calibrated")
        except (KeyError, TypeError, ValueError):
            log.warning("the saved %s calibration is damaged", surface)
    return None, None, MISSING


def _use(state, surface, transform, corners, status):
    with state.lock:
        if state.view_mode == surface:
            state.homography, state.cam_quad, state.calib_status = transform, corners, status


def store(state, surface, transform, corners, status):
    records = config.load().get("calibrations", {})
    records[surface] = {"H": transform.tolist(), "cam_quad": corners.tolist(), "status": status}
    config.update(calibrations=records, setup_complete=True)
    with state.lock:
        state.setup_complete = True
    _use(state, surface, transform, corners, status)


def clear(state, surface):
    records = config.load().get("calibrations", {})
    records.pop(surface, None)
    config.update(calibrations=records)
    _use(state, surface, None, None, MISSING)


def _surface(state):
    return state.view_mode if state.view_mode in SURFACES else "wall"


def usable(corners):
    """The marked area has to be a real four-sided shape of a useful size."""
    return bool(cv2.isContourConvex(corners)) and cv2.contourArea(corners) > SMALLEST_AREA


def apply_corners(state, points):
    """Calibrate from the four display corners marked in the camera picture. Returns success."""
    corners = np.array(points, np.float32)
    if corners.shape != (4, 2) or not np.isfinite(corners).all() or not usable(corners):
        return False
    transform = cv2.getPerspectiveTransform(corners, GRID_CORNERS).astype(np.float32)
    store(state, _surface(state), transform, corners, "Calibrated by hand with four corners")
    return True


def solve(camera_points, grid_points):
    """(homography, corners, error in display pixels), or None when the points do not fit together."""
    if len(camera_points) < NEEDED:
        return None
    camera, grid = np.array(camera_points, np.float32), np.array(grid_points, np.float32)
    transform, inliers = cv2.findHomography(camera, grid, cv2.RANSAC, 3.5)
    if transform is None or int(inliers.sum()) < NEEDED or abs(np.linalg.det(transform)) < 1e-8:
        return None
    transform = transform.astype(np.float32)
    # A dot can be confused with a reflection. What the others agree on still counts.
    good = inliers.ravel() > 0
    miss = (cv2.perspectiveTransform(camera.reshape(-1, 1, 2), transform).reshape(-1, 2) - grid) * np.array([SCALE_X, SCALE_Y], np.float32)
    error = float(np.sqrt(np.mean(np.sum(miss[good] ** 2, axis=1))))
    corners = cv2.perspectiveTransform(GRID_CORNERS[None], np.linalg.inv(transform))[0].astype(np.float32)
    inside = np.all(corners >= -2) and np.all(corners <= (CAM_W + 2, CAM_H + 2))
    return (transform, corners, error) if inside and usable(corners) and error < LARGEST_ERROR else None


def _average_view(gfx, state, settle, count=3):
    """Mean of camera frames that arrived after the display settled, or None without a camera."""
    end = time.monotonic() + settle
    while time.monotonic() < end:
        gfx.pump_events(state)
        time.sleep(0.02)
    frames, last = [], time.monotonic()
    deadline = last + 0.75
    while len(frames) < count and time.monotonic() < deadline and state.running:
        with state.lock:
            stamp, frame = state.latest_cam_ts, state.latest_cam_bgr
        if frame is not None and stamp > last:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            last = stamp
        else:
            time.sleep(0.008)
    if len(frames) < count:
        return None
    return cv2.GaussianBlur(np.mean(frames, axis=0).astype(np.uint8), (7, 7), 0)


def _dot_position(lit, dark):
    """Center of the bright spot between two camera views, below pixel accuracy."""
    change = cv2.subtract(lit, dark)
    _, peak, _, (px, py) = cv2.minMaxLoc(change)
    if peak < 18:
        return None
    x0, x1, y0, y1 = max(0, px - 22), min(CAM_W, px + 23), max(0, py - 22), min(CAM_H, py + 23)
    weight = np.maximum(0.0, change[y0:y1, x0:x1].astype(np.float32) - max(12.0, peak * 0.55))
    total = float(weight.sum())
    if total <= 0:
        return float(px), float(py)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return float((xx * weight).sum() / total), float((yy * weight).sum() / total)


def run(gfx, state):
    """Show nine dots, find them in the camera picture, and save the result."""
    with state.lock:
        state.view_mode = surface = _surface(state)
        state.calibrating = True
        state.calib_status = "Calibrating"
    try:
        time.sleep(0.35)  # the camera may have to change
        gfx.draw_calibration_frame(None, "Calibrating. Please keep clear of the picture.")
        dark = _average_view(gfx, state, 0.55)
        if dark is None:
            return _fail(state, "No camera picture. Check the camera cable.")
        camera, grid = [], []
        for number, (point, target) in enumerate(zip(SCREEN_POINTS, GRID_POINTS, strict=True), 1):
            gfx.draw_calibration_frame((int(point[0]), int(point[1])), f"Point {number} of {len(SCREEN_POINTS)}")
            lit = _average_view(gfx, state, 0.36)
            spot = None if lit is None else _dot_position(lit, dark)
            if spot is not None:
                camera.append(spot)
                grid.append(target)
        result = solve(camera, grid)
        if result is None:
            return _fail(state, f"The camera saw {len(camera)} of 9 points. Aim it so that the whole picture is in view.")
        transform, corners, error = result
        store(state, surface, transform, corners, f"Calibrated, accurate to {max(1, round(error))} px")
        state.set_toast("Calibration complete", "good")
        return True
    finally:
        with state.lock:
            state.calibrating = False


def _fail(state, message):
    with state.lock:
        state.calib_status = message
    state.set_toast(message, "bad", 6.0)
    return False
