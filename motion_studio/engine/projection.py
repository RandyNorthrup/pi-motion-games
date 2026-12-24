"""Tell people apart from the picture that is projected on them.

The camera sees the projected scene and the players at the same time. Hiding
every moving graphic from the tracker leaves blind spots exactly where the
game happens. This model predicts the camera image instead:

    camera = ambient + gain * scene(t - delay)

``ambient`` and ``gain`` are learned per pixel while nobody covers it, and the
delay is found by matching changes in the scene with changes in the camera.
Whatever the prediction cannot explain is a player.
"""

from collections import deque

import cv2
import numpy as np

W, H = 160, 90
HISTORY = 24            # scene images kept, under a second at 30 per second
DELAY_STEPS = np.arange(0.0, 0.36, 0.03)
DEFAULT_DELAY = 0.09
WARMUP = 0.7            # seconds of scene and camera data before contacts count
# Square kernels are separable. On the Pi a round 9 x 9 one takes four times as long.
_OPEN, _SPREAD, _REACH = (np.ones((n, n), np.uint8) for n in (3, 5, 9))


class ProjectionModel:
    def __init__(self):
        self.scenes = deque(maxlen=HISTORY)
        self.delay = DEFAULT_DELAY
        self._score = np.zeros(len(DELAY_STEPS), np.float32)
        self._previous = None
        self._look = 0
        self.reset()

    def reset(self):
        """Forget the surface, for a new camera pose or exposure."""
        self.started = None
        self.gain_prior = 0.6
        self._x = self._y = self._xx = self._xy = None
        self._noise = np.full((H, W), 4.0, np.float32)
        self._crowded = self._pending = 0.0
        self.fit = None         # agreement of camera and scene, -1..1, None while unknown

    @property
    def aligned(self):
        """False once scene changes clearly do not show up where they should."""
        return self.fit is None or self.fit > 0.10

    # -- scene side ------------------------------------------------------------
    def add_scene(self, stamp, luma):
        """Record a displayed image: uint8 (90, 160), and when it was shown."""
        luma = cv2.blur(luma, (3, 3))
        self.scenes.append((stamp, luma, cv2.dilate(luma, _SPREAD), cv2.erode(luma, _SPREAD)))

    def _shown(self, stamp):
        """Index of the scene visible at a time, or None before the first one."""
        for index in range(len(self.scenes) - 1, -1, -1):
            if self.scenes[index][0] <= stamp:
                return index
        return None

    def moving(self, seconds=0.35):
        """Mask of pixels which changed lately, for a surface that is not calibrated."""
        recent = [s for s in self.scenes if self.scenes[-1][0] - s[0] <= seconds]
        if len(recent) < 2:
            return None
        high, low = recent[0][2], recent[0][3]
        for _, _, more, less in recent[1:]:
            high, low = cv2.max(high, more), cv2.min(low, less)
        still = cv2.subtract(recent[0][2], recent[0][3])
        return cv2.compare(cv2.subtract(cv2.subtract(high, low), still), 9, cv2.CMP_GT)

    # -- camera side -----------------------------------------------------------
    def update(self, stamp, image, dt, sensitivity=30):
        """Return a uint8 mask of players for one rectified gray camera image."""
        empty = np.zeros((H, W), np.uint8)
        observed = image.astype(np.float32)
        self._find_delay(stamp, observed, dt)
        index = self._shown(stamp - self.delay)
        if index is None:
            return empty
        near = [self.scenes[i] for i in range(max(0, index - 1), min(len(self.scenes), index + 2))]
        scene = self.scenes[index][1].astype(np.float32)
        if self._x is None:
            self._x, self._y = scene.copy(), observed.copy()
            self._xx, self._xy = np.zeros_like(scene), np.zeros_like(scene)
            self.started = stamp
            return empty

        gain = cv2.divide(cv2.add(self._xy, 90.0 * self.gain_prior), cv2.add(self._xx, 90.0))
        gain = cv2.min(cv2.max(gain, 0.02), 2.5)
        base = cv2.subtract(self._y, cv2.multiply(gain, self._x))
        high, low = near[0][2], near[0][3]
        for _, _, more, less in near[1:]:
            high, low = cv2.max(high, more), cv2.min(low, less)
        upper = cv2.multiply(gain, high, dtype=cv2.CV_32F)
        lower = cv2.multiply(gain, low, dtype=cv2.CV_32F)
        # Exposure drifts affect the whole frame at once. Remove the shift of
        # the pixels which nobody covers before judging the others.
        error = observed - base
        middle = error - (upper + lower) * 0.5
        shift = self._common_shift(middle)
        error -= shift
        outside = cv2.max(cv2.max(error - upper, lower - error), 0.0)

        # Two levels: a clear difference starts a player, and a fainter one
        # next to it still belongs to that player.
        limit = cv2.addWeighted(self._noise, 2.2, cv2.subtract(upper, lower), 0.10, sensitivity * 0.24)
        strong = cv2.morphologyEx(cv2.compare(outside, limit, cv2.CMP_GT), cv2.MORPH_OPEN, _OPEN)
        faint = cv2.compare(outside, cv2.multiply(limit, 0.5), cv2.CMP_GT)
        mask = cv2.bitwise_and(cv2.dilate(strong, _REACH), faint)
        mask = cv2.morphologyEx(cv2.bitwise_or(mask, strong), cv2.MORPH_CLOSE, _SPREAD)
        covered = cv2.countNonZero(mask) / mask.size
        self._crowded = self._crowded + dt if covered > 0.6 else 0.0
        warming = stamp - self.started < WARMUP
        if self._crowded > 1.2:
            # Lights switched, or the camera moved. Start over.
            self.reset()
            return empty
        # Learning is slow by design, so every second camera frame will do.
        self._pending += dt
        if warming or self._look % 2:
            self._learn(scene, observed - shift, outside, empty if warming else mask, self._pending, warming)
            self._pending = 0.0
        return empty if warming or not self.aligned else mask

    @staticmethod
    def _common_shift(middle):
        """Mean of the central residuals. It ignores the minority that is covered."""
        sample = middle[::4, ::4].ravel()
        cut = len(sample) // 4
        return float(np.partition(sample, (cut, len(sample) - cut))[cut:-cut].mean())

    def _learn(self, scene, observed, outside, mask, dt, warming):
        rate = 0.35 if warming else min(0.2, dt * 0.9)
        free = cv2.bitwise_not(cv2.dilate(mask, _SPREAD))
        dx, dy = cv2.subtract(scene, self._x), cv2.subtract(observed, self._y)
        cv2.accumulateWeighted(scene, self._x, rate, free)
        cv2.accumulateWeighted(observed, self._y, rate, free)
        # Spread is learned slowly, so a still picture does not erase the gain.
        slow = min(0.12, dt * 0.5)
        cv2.accumulateWeighted(cv2.multiply(dx, dx), self._xx, slow, free)
        cv2.accumulateWeighted(cv2.multiply(dx, dy), self._xy, slow, free)
        cv2.accumulateWeighted(cv2.min(outside, 12.0), self._noise, slow, free)
        cv2.max(self._noise, 1.2, dst=self._noise)
        # Something left on the floor becomes part of the floor in half a minute.
        cv2.accumulateWeighted(scene, self._x, dt / 30, mask)
        cv2.accumulateWeighted(observed, self._y, dt / 30, mask)
        spread = float(self._xx.sum())
        if spread > 14400 * 4:
            self.gain_prior += (float(np.clip(self._xy.sum() / spread, 0.05, 1.8)) - self.gain_prior) * 0.05

    def _find_delay(self, stamp, observed, dt):
        # The delay belongs to the hardware, so a few looks per second are enough.
        self._look += 1
        if self._look % 3:
            self._previous = (stamp, observed[::2, ::2]) if self._look % 3 == 2 else None
            return
        previous, self._previous = self._previous, None
        if previous is None or len(self.scenes) < 6:
            return
        size = observed.size // 4
        change = observed[::2, ::2] - previous[1]
        change -= change.mean()
        energy = float((change * change).sum())
        if energy < size * 1.5:
            return
        steps = {}
        for k, delay in enumerate(DELAY_STEPS):
            pair = self._shown(stamp - delay), self._shown(previous[0] - delay)
            if None in pair or pair[0] == pair[1]:
                continue
            if pair not in steps:
                step = self.scenes[pair[0]][1][::2, ::2].astype(np.float32) - self.scenes[pair[1]][1][::2, ::2]
                step -= step.mean()
                power = float((step * step).sum())
                steps[pair] = float((step * change).sum()) / (energy * power) ** 0.5 if power > size * 1.5 else None
            if steps[pair] is not None:
                self._score[k] += (steps[pair] - self._score[k]) * 0.15
        best = int(np.argmax(self._score))
        found = [value for value in steps.values() if value is not None]
        if found:
            self.fit = max(found) if self.fit is None else self.fit + (max(found) - self.fit) * 0.12
        if self._score[best] > 0.12:
            self.delay += (float(DELAY_STEPS[best]) - self.delay) * min(1.0, dt * 6)
