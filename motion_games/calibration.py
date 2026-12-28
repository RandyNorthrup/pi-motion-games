"""Where the display lies in the camera picture, and how its colors look there.

Nine dots tell the place, unless somebody marks it by hand. Charts of colors then tell how much light arrives
from each spot. The camera keeps its exposure from then on. Walls and floors keep separate calibrations.
"""

import base64
import io
import logging
import time
import zipfile

import cv2
import numpy as np

from . import config
from .engine.projection import H as MODEL_H, W as MODEL_W, Light, around, beyond
from .vision import CAM_H, CAM_W, GRID_H, GRID_W, SCALE_X, SCALE_Y, SCREEN_H, SCREEN_W, recognize, rectifying_maps

log = logging.getLogger(__name__)

SURFACES = ("wall", "floor")
MISSING = "Not calibrated yet"
SCREEN_POINTS = np.array([[x, y] for y in (70.0, SCREEN_H / 2, SCREEN_H - 70.0) for x in (80.0, SCREEN_W / 2, SCREEN_W - 80.0)], np.float32)
GRID_POINTS = SCREEN_POINTS / np.array([SCALE_X, SCALE_Y], np.float32)
GRID_CORNERS = np.array([[0, 0], [GRID_W, 0], [GRID_W, GRID_H], [0, GRID_H]], np.float32)
CORNER_NAMES = "top left", "top right", "bottom right", "bottom left"
NEEDED, LARGEST_ERROR, SMALLEST_AREA = 7, 20.0, 1200
LARGEST_GAP = 0.05      # part of the picture that a camera may miss and still do
WAKE_UP = 10.0          # seconds that a camera may take to start

# Exposure time in units of 0.1 ms, and gain, from dark to bright. The times fit displays with 60 or 120 pictures per second.
EXPOSURES = (
    (20, 0), (40, 0), (83, 0), (167, 0), (333, 0), (333, 16), (333, 32), (333, 48), (333, 64), (333, 96), (333, 128), (333, 192), (333, 255),
)
BRIGHTEST = 205         # gray level that white may have in the camera, with a reserve for a sunny day
CHART = 9, 16           # rows and columns of patches
STEPS = 5               # measured levels of red, green and blue each
CHARTS = 6              # different ones, so that each color appears in as many places
LARGEST_MISFIT = 9.0    # gray levels by which the charts may contradict each other
SMALLEST_CONTRAST = 12  # gray levels between a black and a white display that make the effort worth it


def _pack(light):
    """A measured light as text, for the settings file."""
    file = io.BytesIO()
    np.savez_compressed(file, table=light.table, gain=light.gain.astype(np.float16), doubt=light.doubt.astype(np.uint8), exposure=light.exposure)
    return base64.b64encode(file.getvalue()).decode()


def _unpack(text):
    with np.load(io.BytesIO(base64.b64decode(text)), allow_pickle=False) as data:
        table, gain, doubt = (data[name].astype(np.float32) for name in ("table", "gain", "doubt"))
        light = Light(table, gain, doubt, tuple(int(v) for v in data["exposure"]))
    if light.table.shape != (STEPS,) * 3 or {light.gain.shape, light.doubt.shape} != {(MODEL_H, MODEL_W)} or len(light.exposure) != 2:
        raise ValueError("not a measured light")
    return light


def saved(surface, camera="", cameras=()):
    """(homography camera -> grid, corners in the camera picture, description, measured light or None, whether it is sure to fit).

    A calibration belongs to its camera, and it holds while that one stays in its socket. In another one it may have
    a new place in the room as well. If the camera is not plugged in at all, it may be one that nobody recognizes.
    Then the calibration has to prove itself. That goes for those of older versions too, which knew only the socket.
    """
    record = config.load().get("calibrations", {}).get(surface)
    owner = recognize(record.get("camera", camera), record.get("place", ""), cameras) if record else None
    if record and (owner is None or owner["id"] == camera):
        try:
            transform, corners = np.array(record["H"], np.float32), np.array(record["cam_quad"], np.float32)
            light = _unpack(record["light"]) if record["light"] else None
            if transform.shape == (3, 3) and corners.shape == (4, 2):
                sure = record.get("place") is not None and (owner is None and not cameras or owner is not None and owner["place"] == record["place"])
                return transform, corners, record.get("status", "Calibrated"), light, sure
        except (KeyError, TypeError, ValueError, OSError, zipfile.BadZipFile):
            log.warning("the saved %s calibration is damaged or from an older version", surface)
    return None, None, MISSING, None, True


def confirm(surface, camera):
    """The calibration has proved to fit this camera where it is now."""
    records = config.load().get("calibrations", {})
    if surface in records:
        records[surface] |= {"camera": camera["id"], "place": camera["place"]}
        config.update(calibrations=records)


def _use(state, surface, *found):
    with state.lock:
        if state.view_mode == surface:
            state.calibrated(*found)


def store(state, surface, transform, corners, status, light=None):
    records = config.load().get("calibrations", {})
    camera = state.camera(state.screen_cam_id)
    records[surface] = {
        "H": transform.tolist(), "cam_quad": corners.tolist(), "status": status,
        "camera": state.screen_cam_id, "place": "" if camera is None else camera["place"],
        "light": "" if light is None else _pack(light),
    }
    config.update(calibrations=records, setup_complete=True)
    with state.lock:
        state.setup_complete = True
    _use(state, surface, transform, corners, status, light)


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
    state.calib_request = "light"
    return True


def out_of_view(corners):
    """Names of the display corners that the camera does not see."""
    return [name for name, (x, y) in zip(CORNER_NAMES, corners, strict=True) if not (-2 <= x <= CAM_W + 2 and -2 <= y <= CAM_H + 2)]


def unseen(transform):
    """Part of the display that is outside of the camera picture, from 0 to 1."""
    yy, xx = np.mgrid[0.5:36, 0.5:64]
    spots = np.dstack((xx * GRID_W / 64, yy * GRID_H / 36)).astype(np.float32)
    x, y = np.moveaxis(cv2.perspectiveTransform(spots, np.linalg.inv(transform)), -1, 0)
    return float(np.mean((x < 0) | (y < 0) | (x > CAM_W) | (y > CAM_H)))


def solve(camera_points, grid_points):
    """(homography, corners, error in display pixels), or None when the points do not fit together. Corners may be out of view."""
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
    return (transform, corners, error) if usable(corners) and error < LARGEST_ERROR else None


def _wait_for_camera(gfx, state):
    """Until the chosen camera delivers, but not for ever."""
    began = time.monotonic()
    while state.running and time.monotonic() - began < WAKE_UP and (state.latest_cam_ts <= began or state.active_cam_id != state.screen_cam_id):
        gfx.pump_events(state)
        time.sleep(0.02)


def _view(gfx, state, settle, count=3):
    """Mean gray image of camera frames that arrived after the display settled, or None without a camera."""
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
    return np.mean(frames, axis=0, dtype=np.float32) if len(frames) == count else None


def _average_view(gfx, state, settle):
    view = _view(gfx, state, settle)
    return None if view is None else cv2.GaussianBlur(view.astype(np.uint8), (7, 7), 0)


def _plain(level):
    return np.full((*CHART, 3), level, np.uint8)


def _expose(gfx, state):
    """Find the longest exposure that shows a white picture without blinding the camera, and keep it."""
    low, high = 0, len(EXPOSURES) - 1
    while low < high and state.running:
        middle = (low + high + 1) // 2
        state.exposure = EXPOSURES[middle]
        gfx.draw_chart(_plain(255))
        white = _view(gfx, state, 0.45, 2)
        gfx.draw_chart(_plain(0))
        black = _view(gfx, state, 0.3, 2)
        if white is None or black is None:
            return
        change = white - black
        # Only the display counts. There may be a window next to it.
        level = np.quantile(white[change >= change.max() / 2], 0.98)
        low, high = (middle, high) if level <= BRIGHTEST else (low, middle - 1)
    state.exposure = EXPOSURES[low]


def color_charts():
    """Pictures of patches in which each color of an even grid appears in several places, and the number of the color in each patch."""
    colors = np.round(np.stack(np.meshgrid(*[np.linspace(0, 255, STEPS)] * 3, indexing="ij"), -1)).astype(np.uint8).reshape(-1, 3)
    dice = np.random.default_rng(1)
    for _ in range(CHARTS):
        numbers = np.concatenate((dice.permutation(len(colors)), dice.integers(0, len(colors), CHART[0] * CHART[1] - len(colors))))
        numbers = dice.permutation(numbers).reshape(CHART)
        yield colors[numbers], numbers


def light_of(dark, bright, charts):
    """(table of colors, gain, doubt, contradiction between the charts in gray levels).

    ``dark`` and ``bright`` are camera views of a black and a white display, and ``charts`` pairs of a view and color numbers.
    """
    gain = np.maximum(bright - dark, 0) / 255
    size, edge = MODEL_H // CHART[0], 2     # colors run into each other at the edges of a patch
    inside = (np.arange(MODEL_W) % size >= edge) & (np.arange(MODEL_W) % size < size - edge)
    inner = np.ix_(inside[:MODEL_H], inside)

    def patches(image):
        return image[inner].reshape(CHART[0], size - 2 * edge, CHART[1], size - 2 * edge).mean((1, 3))

    strength = np.maximum(patches(gain), 1e-3)
    levels = np.stack([patches(view - dark) / strength for view, _ in charts]).ravel()
    numbers = np.stack([numbers for _, numbers in charts]).ravel()
    table = np.array([np.median(levels[numbers == number]) for number in range(STEPS ** 3)], np.float32)
    misfit = (levels - table[numbers]) * np.tile(strength.ravel(), len(charts))
    # Where the charts do not look as they should, contacts need more evidence than elsewhere.
    doubt = np.zeros_like(gain)
    for view, numbers in charts:
        expected = cv2.blur(np.kron(table[numbers], np.ones((size, size), np.float32)), (3, 3))
        doubt = np.maximum(doubt, beyond(view - dark, *(gain * light for light in around(expected))))
    doubt = np.clip(cv2.dilate(doubt, np.ones((3, 3), np.uint8)) * 1.5 - 4, 0, 255)
    return table.reshape((STEPS,) * 3), gain.astype(np.float32), doubt, float(np.sqrt(np.mean(misfit ** 2)))


def _measure_light(gfx, state, transform):
    """Show the charts. Returns the ``Light``, or None if they contradict each other: somebody is in
    the picture, or the camera does not keep its exposure."""
    maps = rectifying_maps(transform, MODEL_W, MODEL_H)

    def seen(chart, count=3):
        gfx.draw_chart(chart)
        view = _view(gfx, state, 0.3, count)
        return None if view is None else cv2.blur(cv2.remap(view, *maps, cv2.INTER_LINEAR), (3, 3))

    dark, bright = seen(_plain(0), 6), seen(_plain(255), 6)
    charts = [(seen(chart), numbers) for chart, numbers in color_charts()]
    if dark is None or bright is None or any(view is None for view, _ in charts):
        return None
    table, gain, doubt, misfit = light_of(dark, bright, charts)
    log.info("light: white adds %.0f gray levels, black patches %.0f of 255, misfit %.1f, doubt in %.0f %% of the picture",
             255 * np.median(gain), table[0, 0, 0], misfit, 100 * np.mean(doubt > 0))
    if misfit > LARGEST_MISFIT or 255 * np.median(gain) < SMALLEST_CONTRAST:
        return None
    return Light(table, gain, doubt, state.exposure)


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


def _measure(gfx, state, others):
    """Show nine dots to one camera. Returns (result of ``solve`` or None, what is wrong, how well it has seen the picture).

    A camera that misses only the tip of a corner is good enough: it has a result, and still something is wrong.
    """
    gfx.draw_calibration_frame(None, "Calibrating. Please keep clear of the picture.")
    _wait_for_camera(gfx, state)
    _expose(gfx, state)
    gfx.draw_calibration_frame(None, "Calibrating. Please keep clear of the picture.")
    dark = _average_view(gfx, state, 0.55)
    if dark is None:
        return None, "No camera picture. Check the camera cable.", (-1, 0)
    camera, grid = [], []
    for number, (point, target) in enumerate(zip(SCREEN_POINTS, GRID_POINTS, strict=True), 1):
        gfx.draw_calibration_frame((int(point[0]), int(point[1])), f"Point {number} of {len(SCREEN_POINTS)}")
        lit = _average_view(gfx, state, 0.36)
        spot = None if lit is None else _dot_position(lit, dark)
        if spot is not None:
            camera.append(spot)
            grid.append(target)
        elif others and number - len(camera) > len(SCREEN_POINTS) - NEEDED:
            break  # this one looks somewhere else
    result = solve(camera, grid)
    missing = out_of_view(result[1]) if result else CORNER_NAMES
    if result and unseen(result[0]) <= LARGEST_GAP:
        corners = " and the ".join(f"{name} corner" for name in missing)
        return result, f"The camera does not see the {corners}, so nothing can be touched there." if missing else "", (len(camera), -len(missing))
    return None, _advice(state, others, len(camera), missing if result else ()), (len(camera), -len(missing))


def _advice(state, others, dots, missing):
    """What to do with a camera that does not see the whole picture. Among several, it says which one is meant."""
    port = next((c.get("port") for c in state.detected_cameras if c["id"] == state.screen_cam_id), "") if others else ""
    camera = f"The camera at {port}" if port else "The camera"
    if missing:
        what = f"the {missing[0]} corner" if len(missing) == 1 else f"{len(missing)} corners of the picture"
        return f"{camera} does not see {what}. Move it back or turn it a little."
    if dots == len(SCREEN_POINTS):
        return f"{camera} saw something else that shines. Dim the light, or turn the camera away from reflections."
    return f"{camera} saw {dots} of {len(SCREEN_POINTS)} points. Aim it so that the whole picture is in view."


def run(gfx, state, light_only=False):
    """Measure where the camera sees the picture and how, and save the result. Among several cameras, find the one that sees it."""
    with state.lock:
        state.view_mode = surface = _surface(state)
        known = state.homography, state.cam_quad, state.calib_status
        state.calibrating = True
        state.calib_status = "Calibrating"
        chosen, others = state.screen_cam_id, [c["id"] for c in state.detected_cameras if c["id"] != state.screen_cam_id]
    most, message, closest, best = (-2, 0), "", chosen, None
    try:
        time.sleep(0.35)  # the camera may have to change
        if light_only and known[0] is not None:
            _wait_for_camera(gfx, state)
            _expose(gfx, state)
            return _finish(gfx, state, surface, *known)
        for camera in (chosen, *others):
            state.screen_cam_id = camera
            result, problem, seen = _measure(gfx, state, others)
            if result is not None and (best is None or seen > most):
                best, most = (camera, result, problem, state.exposure), seen
                if not problem:
                    break
            elif best is None and seen > most:
                most, message, closest = seen, problem, camera
        state.screen_cam_id, last = chosen, state.screen_cam_id
        if best is not None:
            camera, (transform, corners, error), gap, exposure = best
            state.assign_cameras(screen=camera)
            state.exposure = exposure
            if camera != last:
                _wait_for_camera(gfx, state)
            return _finish(gfx, state, surface, transform, corners, f"Calibrated, accurate to {max(1, round(error))} px", gap)
        if closest != chosen and known[0] is None:
            state.assign_cameras(screen=closest)    # the controls show its picture, and it is the one to aim
        return _fail(state, message)
    finally:
        with state.lock:
            state.calibrating = False
            state.exposure = None if state.light is None else state.light.exposure


def _finish(gfx, state, surface, transform, corners, status, gap=""):
    light = _measure_light(gfx, state, transform)
    store(state, surface, transform, corners, f"{status}. {gap}" if gap else status, light)
    if light is None:
        state.set_toast("Calibrated, but touches may be less exact. Try again with nobody in the picture.", "bad", 6.0)
    else:
        state.set_toast(f"Calibrated. {gap}" if gap else "Calibration complete", "good", 8.0 if gap else 2.4)
    return True


def _fail(state, message):
    with state.lock:
        state.calib_status = message
    state.set_toast(message, "bad", 6.0)
    return False
