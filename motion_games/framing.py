"""Which part of the camera picture fills the display in the mirror view.

Whoever stands far away is small in the picture of the camera. So the display only shows the part that holds the players,
with room for their arms. It moves seldom and slowly: if somebody comes or goes, if somebody is about to touch its border,
or if everybody has been much too small for a while.
"""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

FILL = 0.8              # share of the height for somebody who stands. Raised arms need the rest
CLOSEST = 1.6           # a picture of 640x360 that is enlarged more than that gets visibly soft
ARMS = 0.52             # how far a stretched arm reaches from the middle of the body, for somebody of size 1
SOMEBODY = 40           # points of the small picture, less is not a person
MEMORY = 8              # seconds that count for the size of the players and for how far they reach
SETTLE = 1.5            # seconds until somebody who has come or gone counts
BORDER = 0.02           # whoever is closer to the border of the part than this needs more room
SMALL = 0.8             # and whoever could be shown larger than this share gets closer, after
PATIENCE = 6            # so many seconds
AWAY, NEAR = 0.45, 1.1  # seconds in which most of the way is done, to give more room and to come closer
FALLS = 0.016, 0.035    # how far the shadow of the people falls to the right and down, as shares of the display
FAINT = 0.11            # where the soft mask has less than this, there is no shadow
ACROSS, DOWN, CELL = 80, 45, 16.0  # the display in places of this size
# Where the people are on the display, how far each place is from the next of them, in px and below 0 inside of one, and the direction out of there.
MAPS = np.dtype([("far", "<f4", (DOWN, ACROSS)), ("way", "<f4", (2, DOWN, ACROSS)), ("mask", "?", (DOWN, ACROSS)), ("here", "?")], align=True)
_CLOSE, _PAIR = np.ones((3, 3), np.uint8), np.ones((2, 2), np.uint8)


@dataclass(frozen=True)
class Part:
    """A part of the camera picture, in shares of its width and height. It has the shape of the whole."""

    left: float = 0.0
    top: float = 0.0
    size: float = 1.0

    def mirrored(self):
        return Part(1 - self.left - self.size, self.top, self.size)

    def cut(self, image, wide, high, how=cv2.INTER_LINEAR):
        """This part of an image, as large as that."""
        rows, columns = image.shape[:2]
        if self.size > 0.999:
            return image if (columns, rows) == (wide, high) else cv2.resize(image, (wide, high), interpolation=how)
        # Exactly, not to whole points: a hand has to be where it is on the display.
        across, down = columns * self.size / wide, rows * self.size / high
        matrix = np.array([[across, 0, self.left * columns + across / 2 - 0.5], [0, down, self.top * rows + down / 2 - 0.5]], np.float32)
        return cv2.warpAffine(image, matrix, (wide, high), flags=how | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


WHOLE = Part()


def _cells(there):
    """Rectangles that hold every point of a picture that is not 0, as shares: left, top, right and bottom. Neighbors in a row are one."""
    rows, columns = there.shape[0] // 2, there.shape[1] // 2
    line = np.zeros((rows, columns + 2), np.int8)
    line[:, 1:-1] = cv2.dilate(there, _PAIR, anchor=(0, 0))[::2, ::2] > 0
    step = np.diff(line)
    top, left = np.nonzero(step > 0)
    right = np.nonzero(step < 0)[1]
    return (np.stack((left, top, right, top + 1), 1) / (columns, rows, columns, rows)).astype(np.float32)


def cells(edges, flip, size):
    """Where on the display something has to be drawn for the ``edges`` of the people in a ``cutout.PICTURE``.

    First the places that hold something of the people, then those that also hold the line around them and their shadow. The graphics
    chip of a Raspberry Pi 3 needs a third of its time for a picture that covers the display, even where nothing can be seen of it.
    """
    first, slope, _, soft = cv2.split(cv2.flip(edges, 1) if flip else edges)
    # The chip mixes each point with the next ones.
    people = cv2.dilate(cv2.bitwise_or(first, cv2.compare(slope, 128, cv2.CMP_NE)), _CLOSE)
    rows, columns = first.shape
    right, down = (int(way * size * points + 0.5) for way, points in zip(FALLS, (columns, rows), strict=True))
    shadow = cv2.dilate(cv2.compare(soft, int(FAINT * 255), cv2.CMP_GE), _CLOSE)
    shadow = cv2.copyMakeBorder(shadow, down, 0, right, 0, cv2.BORDER_REPLICATE)[:rows, :columns]
    return _cells(people), _cells(cv2.bitwise_or(cv2.dilate(people, _CLOSE), shadow))


def survey(mask, maps):
    """Fill ``maps``, a ``MAPS``, for a mask of 0 to 255 that has the shape of the display."""
    if mask.shape != (DOWN, ACROSS):
        mask = cv2.resize(mask, (ACROSS, DOWN), interpolation=cv2.INTER_AREA)
    body = cv2.compare(mask, 100, cv2.CMP_GE)
    maps["here"] = body.any()
    if not maps["here"]:
        return
    far = (cv2.distanceTransform(~body, cv2.DIST_L2, 3) - cv2.distanceTransform(body, cv2.DIST_L2, 3)) * CELL
    soft = cv2.blur(far, (3, 3))
    across, down = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    maps["mask"][...], maps["far"][...] = body > 0, far
    np.divide((across, down), np.maximum(cv2.magnitude(across, down), 1e-3), out=maps["way"])


class Framing:
    def __init__(self, closest=CLOSEST):
        self.closest = closest
        self.part = self._goal = WHOLE
        self._seen = deque()      # (when, how many, height of the tallest, left, top, right, bottom, first middle, last middle)
        self._many, self._news = 0, 0.0
        self._tight = 0           # for so many pictures somebody has been at the border
        self._loose, self._last, self._pace = None, None, NEAR

    def update(self, people, now):
        """The part for a camera picture with these people, a mask of 0 to 255."""
        passed = 0.0 if self._last is None else min(0.2, max(0.0, now - self._last))
        self._last = now
        found = self._look(people, now)
        while self._seen and now - self._seen[0][0] > MEMORY:
            self._seen.popleft()
        if found is None:
            if not self._seen:    # nobody is there who could see it jump
                self.part = self._goal = WHOLE
                self._many = 0
            return self.part
        self._decide(found, now)
        share = 1 - 0.1 ** (passed / self._pace)
        ways = [goal - at for goal, at in zip((self._goal.left, self._goal.top, self._goal.size), (self.part.left, self.part.top, self.part.size), strict=True)]
        if max(map(abs, ways)) < 0.002:
            self.part = self._goal
        else:
            self.part = Part(self.part.left + ways[0] * share, self.part.top + ways[1] * share, self.part.size + ways[2] * share)
        return self.part

    def _look(self, people, now):
        rows, columns = people.shape
        _, _, stats, middles = cv2.connectedComponentsWithStats(cv2.compare(people, 127, cv2.CMP_GT), connectivity=8)
        real = stats[1:, cv2.CC_STAT_AREA] >= SOMEBODY
        if not real.any():
            return None
        left, top, wide, high = (stats[1:][real, k] for k in range(4))
        middle = middles[1:][real, 0] / columns
        found = (now, int(real.sum()), high.max() / rows, left.min() / columns, top.min() / rows, (left + wide).max() / columns, (top + high).max() / rows,
                 middle.min(), middle.max())
        self._seen.append(found)
        return found

    def _decide(self, found, now):
        seen = np.array(self._seen)
        lately = seen[seen[:, 0] > now - SETTLE]
        many = round(float(np.median(lately[:, 1])))
        settled = now - self._seen[0][0] >= SETTLE
        if many != self._many and settled:
            self._many, self._pace = many, NEAR
            self._goal = self._fit(lately)
            self._loose = None
            return
        goal, (_, _, _, left, top, right, _, _, _) = self._goal, found
        close = BORDER * goal.size
        tight = (left < goal.left + close and goal.left > 0.001 or right > goal.left + goal.size - close and goal.left + goal.size < 0.999
                 or top < goal.top + close and goal.top > 0.001)
        self._tight = self._tight + 1 if tight else 0
        wanted = self._fit(seen)
        if self._tight >= 2:
            # More room at once, and less again only after a while.
            self._goal, self._pace, self._tight, self._loose = self._around(wanted, goal), AWAY, 0, None
        elif wanted.size > SMALL * goal.size:
            self._loose = None
        elif self._loose is None:
            self._loose = now
        elif now - self._loose > PATIENCE:
            self._goal, self._pace, self._loose = wanted, NEAR, None

    def _fit(self, seen):
        """The part that shows everybody who has been seen as large as possible."""
        tall = float(np.percentile(seen[:, 2], 40))  # raised arms do not make anybody taller
        left, top = np.percentile(seen[:, (3, 4)], 4, axis=0)
        right, bottom = np.percentile(seen[:, (5, 6)], 96, axis=0)
        arm = ARMS * tall * 9 / 16
        left, right = min(left - 0.02, seen[-1, 7] - arm), max(right + 0.02, seen[-1, 8] + arm)
        left, right = max(0.0, left), min(1.0, right)
        size = max(tall / FILL, bottom - top + 0.05, right - left, 1 / self.closest)
        if size > 0.93:
            return WHOLE
        # The feet stand at the lower border. If the camera does not see them, that is the border of its picture.
        low = 1.0 if bottom > 0.97 else min(1.0, bottom + 0.035)
        return Part(min(1 - size, max(0.0, (left + right - size) / 2)), max(0.0, low - size), size)

    @staticmethod
    def _around(one, two):
        """A part that holds both."""
        left, top = min(one.left, two.left), min(one.top, two.top)
        size = max(one.left + one.size, two.left + two.size) - left, max(one.top + one.size, two.top + two.size) - top
        size = min(1.0, max(size))
        return WHOLE if size > 0.93 else Part(min(left, 1 - size), min(top, 1 - size), size)
