"""Pretend players, for trying the studio without a camera, for tests and for taking pictures of scenes."""

import functools
import itertools
import math
import threading
import time

import cv2
import numpy as np

from .cutout import HIGH, PICTURE, SMALL_H, SMALL_W, WIDE, split
from .engine.field import SHARED, Field
from .mirror import People
from .vision import CAM_H, CAM_W, FLOW_H, FLOW_W, SCREEN_H, SCREEN_W, MotionBlob

MASK_W, MASK_H = 160, 90
SKIN, HAIR, SHOES = (120, 160, 215), (30, 40, 55), (60, 60, 70)  # blue, green, red
CLOTHES = ((170, 90, 40), (70, 55, 50)), ((60, 70, 190), (110, 80, 60)), ((90, 150, 60), (60, 60, 90)), ((40, 170, 220), (80, 60, 50))
UPPER, LOWER = 0.16, 0.15          # how long the parts of an arm are, for somebody of size 1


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


def figure(picture, mask, x, feet, tall, hands=(None, None), clothes=CLOTHES[0]):
    """Draw somebody who stands at ``x``, ``feet`` and is so many points ``tall``, into a picture and, in white, into a mask.
    ``hands`` are the points where the left and the right hand are. Otherwise the arms hang down."""
    fine, (shirt, trousers) = 16, clothes

    def at(a, b):
        return round((x + a * tall) * fine), round((feet + b * tall) * fine)

    def line(color, wide, *points):
        for image, paint in (picture, color), (mask, 255):
            for a, b in itertools.pairwise(points):
                cv2.line(image, at(*a), at(*b), paint, max(1, round(wide * tall)), cv2.LINE_AA, 4)

    def disc(color, middle, wide, high):
        for image, paint in (picture, color), (mask, 255):
            cv2.ellipse(image, at(*middle), (round(wide * tall * fine), round(high * tall * fine)), 0, 0, 360, paint, -1, cv2.LINE_AA, 4)

    def darker(color, share):
        return tuple(int(part * share) for part in color)

    for side in (-1, 1):
        line(trousers if side > 0 else darker(trousers, 0.9), 0.085, (side * 0.05, -0.5), (side * 0.065, -0.27), (side * 0.075, -0.05))
        line(SHOES, 0.05, (side * 0.075, -0.025), (side * 0.105, -0.02))
    outline = np.array([at(a, b) for a, b in ((-0.125, -0.825), (0.125, -0.825), (0.1, -0.62), (0.095, -0.47), (-0.095, -0.47), (-0.1, -0.62))], np.int32)
    for image, paint in (picture, shirt), (mask, 255):
        cv2.fillPoly(image, [outline], paint, cv2.LINE_AA, 4)
    line(shirt, 0.05, (-0.105, -0.815), (0.105, -0.815))
    line(darker(SKIN, 0.85), 0.055, (0, -0.87), (0, -0.81))
    disc(HAIR, (0, -0.945), 0.058, 0.062)
    disc(SKIN, (0, -0.925), 0.047, 0.06)
    for side in (-1, 1):
        disc((40, 40, 40), (side * 0.018, -0.935), 0.006, 0.005)
    line(darker(SKIN, 0.6), 0.006, (-0.015, -0.895), (0.015, -0.895))
    for side, goal in zip((-1, 1), hands, strict=True):
        shoulder = np.array((side * 0.105, -0.8))
        way = np.array(((goal[0] - x) / tall, (goal[1] - feet) / tall)) - shoulder if goal else np.array((side * 0.1, 0.27))
        far = max(1e-6, math.hypot(*way))
        reach = min(far, UPPER + LOWER - 0.001)
        along, hand = way / far, shoulder + way / far * reach
        bend = (reach**2 + UPPER**2 - LOWER**2) / (2 * reach)     # the elbow points outward
        elbow = shoulder + along * bend + np.array((-along[1], along[0])) * -side * math.sqrt(max(0.0, UPPER**2 - bend**2))
        line(darker(shirt, 0.88), 0.062, shoulder, elbow)
        line(SKIN, 0.042, elbow, hand)
        disc(SKIN, hand, 0.028, 0.03)


@functools.cache
def living_room():
    """A room to stand in, as a camera at the screen sees it."""
    down, across = np.mgrid[:HIGH, :WIDE].astype(np.float32)
    picture = np.dstack((190 - 40 * down / HIGH, 200 - 30 * across / WIDE, 205 - 30 * down / HIGH))
    boards = np.sin(across / 9)
    picture[270:] = np.dstack((np.full_like(across, 70), 110 + 20 * boards, 150 + 15 * boards))[270:]
    picture = picture.astype(np.uint8)
    cv2.rectangle(picture, (60, 60), (160, 130), (60, 80, 120), -1)
    cv2.rectangle(picture, (470, 150), (600, 290), (80, 120, 90), -1)
    return picture


def mirrored(blobs, tall=330):
    """(camera picture, mask) of people who have one hand at each of the ``blobs``. They crouch or leave the picture below for low ones."""
    picture, mask = living_room().copy(), np.zeros((HIGH, WIDE), np.uint8)
    for number, blob in enumerate(blobs):
        x, y, side = blob.x * WIDE / SCREEN_W, blob.y * HIGH / SCREEN_H, 1 if number % 2 else -1
        feet = max(HIGH - 5, y - 40 + 0.8 * tall)
        figure(picture, mask, x + side * 0.25 * tall, feet, tall, ((x, y), None)[::side], CLOTHES[number % len(CLOTHES)])
    return picture, mask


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
            people = room = None
            if studio.view_mode == "mirror":
                picture, cut = mirrored(blobs)
                view = cv2.resize(picture, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)
                room = cv2.cvtColor(cv2.resize(picture, (240, 135), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                people = self.cut_out(picture, cut, now)
            with studio.lock:
                studio.latest_blobs, studio.latest_field = blobs, found
                studio.latest_cam_bgr, studio.latest_cam_ts, studio.last_tracking_ts = view, now, now
                studio.latest_mirror_rgb, studio.latest_people = room, people
                studio.tracked_scene, studio.cam_fps, studio.aligned = studio.scene_id, 30.0, True
                studio.proven = studio.calib_number
                if studio.homography is None:
                    studio.homography, studio.calib_status = np.eye(3, dtype=np.float32), "Simulated players"
                if now - studio.last_preview_request < 2:
                    lower = cv2.resize(view, (320, 180))
                    studio.debug_jpeg, studio.preview_ts = cv2.imencode(".jpg", np.vstack((view, lower)))[1].tobytes(), now
            time.sleep(1 / 30)

    @staticmethod
    def cut_out(picture, mask, now):
        """``People`` like those of the real thing (cutout.c), but nobody has to look for them."""
        paper = np.zeros((), PICTURE)
        paper["light"][...], blue, red = split(picture)
        paper["colors"][...] = np.dstack((blue, red))
        small = cv2.resize(mask, (SMALL_W, SMALL_H), interpolation=cv2.INTER_AREA)
        paper["edges"][...] = np.dstack((small, np.full_like(small, 128), np.zeros_like(small), cv2.blur(small, (7, 7))))
        paper["detail"][...] = 128
        x, y, w, h = cv2.boundingRect(small)
        place = (x / SMALL_W, y / SMALL_H, (x + w) / SMALL_W, (y + h) / SMALL_H) if w else None
        return People(paper, place, now, flip=False)

    def show_scene(self, stamp, rgba):
        """The simulation does not look at the picture."""

    def capture_camera_jpeg(self, _cam_id):
        with self.studio.lock:
            view = self.studio.latest_cam_bgr
        return b"" if view is None else cv2.imencode(".jpg", view)[1].tobytes()
