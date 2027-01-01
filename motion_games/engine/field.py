"""The interaction field: where people are and how they move, as arrays.

A blob list suits one or two hands. A floor full of children needs every leaf
and balloon to feel whichever body is next to it, so scenes sample this field
for all of their objects at once. The vision process works it out and shares the
finished arrays, which leaves more of each frame to the scene.

Fingers on a touch screen and the markers of controllers need no camera. A
``Layer`` puts them into the same arrays, so scenes do not have to know them.
"""

from functools import cache
from itertools import product

import cv2
import numpy as np

W, H = 160, 90
CELL = 8.0  # screen pixels per field cell
COARSE_W, COARSE_H = W // 2, H // 2  # the soft surroundings need no detail
_SPOTS_X, _SPOTS_Y = np.array([0, 1, -1, 0, 0], np.float32), np.array([0, 0, 0, 1, -1], np.float32)
# The arrays of a field, as they travel between the processes.
SHARED = np.dtype([("occupied", "<f4", (H, W)), ("heat", "<f4", (H, W)), ("fresh", "<f4", (H, W)), ("flow", "<f4", (H, W, 2)),
                   ("_soft", "<f4", (COARSE_H, COARSE_W, 3)),
                   ("coverage", "<f8"), ("activity", "<f8")])


class Field:
    def __init__(self):
        self.occupied = np.zeros((H, W), np.float32)   # 0..1, smoothed
        self.heat = np.zeros((H, W), np.float32)       # occupancy that fades over a second
        self.fresh = np.zeros((H, W), np.float32)      # occupancy that was not there a moment ago
        self._usual = np.zeros((H, W), np.float32)
        self.flow = np.zeros((H, W, 2), np.float32)    # screen pixels per second
        self._soft = np.zeros((COARSE_H, COARSE_W, 3), np.float32)  # pressure, and the push away from it in x and y
        self.coverage = 0.0
        self.activity = 0.0
        self._calm = True

    def update(self, mask, flow, dt):
        """Take a uint8 player mask at any size, and optical flow in px/s or None."""
        if mask is None:
            now = np.zeros((H, W), np.float32)
        else:
            if mask.shape != (H, W):
                mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_AREA)
            now = mask.astype(np.float32) * (1 / 255)
        # Rise at once, so a stomp is never late. Fall over two or three frames.
        self.occupied = cv2.max(now, self.occupied * max(0.0, 1 - 14 * dt))
        self.heat = cv2.max(now, self.heat - 1.1 * dt)
        # A foot that comes down is fresh. One that stays there soon is not.
        self.fresh = cv2.max(self.occupied - self._usual * 1.15, 0)
        self._usual += (self.occupied - self._usual) * min(1.0, 1.6 * dt)
        if flow is None:
            self.flow = self.flow * max(0.0, 1 - 8 * dt)
        else:
            self.flow = cv2.resize(flow, (W, H), interpolation=cv2.INTER_LINEAR)
        coarse = cv2.resize(self.occupied, (COARSE_W, COARSE_H), interpolation=cv2.INTER_AREA)
        pressure = cv2.blur(cv2.blur(coarse, (7, 7)), (5, 5))
        self._soft = cv2.merge((pressure, cv2.Sobel(pressure, cv2.CV_32F, 1, 0, ksize=3, scale=-1),
                                cv2.Sobel(pressure, cv2.CV_32F, 0, 1, ksize=3, scale=-1)))
        self._calm = False
        self.coverage = float(now.mean())
        self.activity = float(np.abs(self.flow).mean()) if self.coverage else 0.0

    def share(self, record):
        """Copy the results into a ``SHARED`` record."""
        for name in SHARED.names:
            record[name] = getattr(self, name)

    def adopt(self, record, *, calm=False):
        """Use the results in a ``SHARED`` record or of a ``Layer``, without a copy. They are never changed in place. ``calm``: nobody is in it."""
        for name in SHARED.names[:-2]:
            setattr(self, name, record[name])
        self.coverage, self.activity = float(record["coverage"]), float(record["activity"])
        self._calm = calm

    def fade(self, dt):
        """Without tracking everybody disappears within a few frames, and nothing counts as a touch."""
        if self._calm:
            return
        keep = max(0.0, 1 - 14 * dt)
        self.fresh = np.zeros((H, W), np.float32)
        for name in ("occupied", "flow", "_soft"):
            setattr(self, name, getattr(self, name) * keep)
        self.heat = cv2.max(self.occupied, self.heat - 1.1 * dt)
        self.coverage = self.activity = 0.0
        self._calm = not self.heat.any()

    @staticmethod
    def _cells(x, y, scale=1):
        # Limit before converting. A far away float does not fit an integer.
        # Two ufuncs are quicker than np.clip on the short arrays scenes use.
        share = 1 / (CELL * scale)
        column = np.minimum(np.maximum(np.multiply(x, share, dtype=np.float32), 0), W // scale - 1).astype(np.intp)
        row = np.minimum(np.maximum(np.multiply(y, share, dtype=np.float32), 0), H // scale - 1).astype(np.intp)
        return row, column

    def at(self, x, y):
        """Occupancy 0..1 under each point."""
        return self.occupied[self._cells(x, y)]

    def hit(self, x, y, radius):
        """Strongest fresh occupancy inside each disc: a stomp, a grab or a slap."""
        r = np.asarray(radius, np.float32) * 0.62
        spots = self._cells(np.multiply.outer(_SPOTS_X, np.ones_like(x, np.float32)) * r + x,
                            np.multiply.outer(_SPOTS_Y, np.ones_like(y, np.float32)) * r + y)
        return self.fresh[spots].max(0)

    def near(self, x, y):
        """Softer occupancy that already rises about 80 px away from a body."""
        return np.minimum(1.0, self._soft[*self._cells(x, y, 2), 0] * 2.4)

    def velocity(self, x, y):
        """Flow (vx, vy) in px/s under each point."""
        v = self.flow[self._cells(x, y)]
        return v[..., 0], v[..., 1]

    def push(self, x, y):
        """Unit-scale vectors pointing away from the nearest body."""
        v = self._soft[self._cells(x, y, 2)] * 1.1
        return v[..., 1], v[..., 2]

    def feel(self, x=None, y=None):
        """``near``, ``push`` and ``velocity`` in one look, as five arrays. Without places it is the whole picture, in cells of 16 px."""
        if x is None:
            soft, flow = self._soft, cv2.resize(self.flow, (COARSE_W, COARSE_H), interpolation=cv2.INTER_AREA)
        else:
            row, column = self._cells(x, y, 2)
            soft, flow = self._soft[row, column], self.velocity(x, y)
            flow = np.stack(flow, -1)
        return np.minimum(1.0, soft[..., 0] * 2.4), soft[..., 1] * 1.1, soft[..., 2] * 1.1, flow[..., 0], flow[..., 1]

    def covers(self, x, y, radius):
        """Share of a disc that is occupied, for buttons and tiles."""
        r = max(1, int(radius / CELL))
        cx, cy = int(x / CELL), int(y / CELL)
        patch = self.occupied[max(0, cy - r):max(0, cy + r + 1), max(0, cx - r):max(0, cx + r + 1)]
        return float(patch.mean()) if patch.size else 0.0

    def grid(self, columns, rows):
        """Mean occupancy of each tile of a (rows, columns) grid over the screen."""
        return cv2.resize(self.occupied, (columns, rows), interpolation=cv2.INTER_AREA)


# -- fingers and markers --------------------------------------------------------------------
FRESH = 4               # news of the field during which a touch is fresh, about an eighth of a second
SOFT = 0.3              # how fresh the steps of a marker are that only walks: enough for ripples, too little for a hit
CLOSE, APART = 18, 42   # cells between two contacts whose bodies meet, and between two that feel each other
BURST = 700.0           # speed with which a touch without a direction moves everything away from its middle, in px/s
EDGE = 16               # cells around the picture that a contact at its edge may cover, so that nobody has to cut it


def _places(reach):
    """x + yi of each cell around a middle, in pixels."""
    y, x = np.mgrid[-reach:reach + 1, -reach:reach + 1] * CELL
    return x + 1j * y


def _tiles(reach):
    """For each row or column of a middle, what so many cells around it are in an array with an edge."""
    return [slice(middle + EDGE - reach, middle + EDGE + reach + 1) for middle in range(W)]


class Shape:
    """What a round contact of one size does to a field."""

    def __init__(self, radius):
        # How far it reaches around its middle: the body, the air that it drags along, and in coarse cells what is felt of it.
        self.reach, wide, far = int(radius / CELL) + 1, int(radius / CELL) + 5, int(radius / CELL / 2) + 7
        self.body_at, self.air_at, self.around_at = _tiles(self.reach), _tiles(wide), _tiles(far)
        self.body = np.clip((radius - np.abs(_places(self.reach))) / CELL + 0.5, 0, 1).astype(np.float32)
        self.coverage = float(self.body.sum()) / (W * H)
        self.burst = (_places(wide) / np.maximum(np.abs(_places(wide)), 1) * BURST).astype(np.complex64)
        self.around = {odd: self._surroundings(far, *odd) for odd in product((0, 1), (0, 1))}
        self._rims = {}

    def _surroundings(self, far, odd_row, odd_column):
        """What is felt around it. The cells for that are coarser, so it matters which quarter of one its middle is in."""
        probe, mask, row, column, n = Field(), np.zeros((H, W), np.uint8), H // 4, W // 4, self.reach
        at_row, at_column = 2 * row + odd_row, 2 * column + odd_column
        mask[at_row - n:at_row + n + 1, at_column - n:at_column + n + 1] = np.round(self.body * 255)
        probe.update(mask, None, 1)
        return probe._soft[row - far:row + far + 1, column - far:column + far + 1].copy()

    def rim(self, rows, columns, share):
        """The part of the body that was not covered when its middle was so many rows and columns away."""
        found = self._rims.get((rows, columns, share))
        if found is None:
            size = 2 * self.reach + 1
            found = self._rims[rows, columns, share] = self.body * share
            if abs(rows) < size and abs(columns) < size:
                here = slice(max(0, rows), size + min(0, rows)), slice(max(0, columns), size + min(0, columns))
                there = slice(max(0, -rows), size + min(0, -rows)), slice(max(0, -columns), size + min(0, -columns))
                found[here] *= 1 - self.body[there]
        return found

    def inside(self, row, column, top, bottom, left, right):
        """How many cells of these rows and columns a contact with this middle covers."""
        up, aside = self.reach - row, self.reach - column
        return float(self.body[max(0, top + up):max(0, bottom + up), max(0, left + aside):max(0, right + aside)].sum())


@cache
def shape(radius):
    """The only one for this radius: it takes a moment to work out."""
    return Shape(radius)


def cell(x, y):
    """Row and column of a place on the picture."""
    return min(H - 1, max(0, int(y / CELL))), min(W - 1, max(0, int(x / CELL)))


class Layer:
    """Round contacts in a field, on top of what a camera sees or alone.

    To work out a field from a mask takes a Raspberry Pi 3 about 3 ms. The surroundings of a round contact always
    look the same, so here they are only copied to where it is, and removed again the next time.
    """

    def __init__(self):
        self._whole = {name: np.zeros((size[0] + 2 * EDGE, size[1] + 2 * EDGE, *size[2:]), np.float32)
                       for name, size in ((name, SHARED[name].shape) for name in SHARED.names) if size}
        self.record = {name: array[EDGE:-EDGE, EDGE:-EDGE] for name, array in self._whole.items()}
        self._occupied, self._fresh, self._soft = (self._whole[name] for name in ("occupied", "fresh", "_soft"))
        self._flow = self._whole["flow"].view(np.complex64)[..., 0]  # one number is much quicker to fill in than two
        self._used, self._middles = [], []
        self._strange = False  # whether there is something in it from a camera

    def put(self, contacts, seen=None):
        """The field with these contacts, and with what the camera has ``seen``: a ``SHARED`` record, which stays as it is."""
        if seen is not None:
            for name, array in self.record.items():
                if name in self._whole:
                    array[...] = seen[name]
        elif self._strange:
            for array in self._whole.values():
                array.fill(0)
        else:
            for array, tile, *_ in self._used:
                array[tile] = 0
        self._used.clear()
        self._middles.clear()
        self._strange, covered, fastest = seen is not None, 0.0, 0.0
        for contact in contacts:
            covered, fastest = covered + self._add(contact), max(fastest, contact.speed)
        if seen is not None:
            covered += float(seen["coverage"])
        # Somebody whom a camera sees moving like that is about as active.
        self.record["coverage"], self.record["activity"] = covered, 0.05 * fastest + (float(seen["activity"]) if seen is not None else 0.0)
        return self.record

    def _add(self, contact):
        """Returns how much of the picture it covers."""
        form, middle = shape(contact.r), cell(contact.x, contact.y)
        row, column = middle
        body = form.body_at[row], form.body_at[column]
        # Often nobody else is so close. Then it is enough to copy, which is three times as quick.
        away = 0 if self._strange else min((max(abs(row - r), abs(column - c)) for r, c in self._middles), default=APART)
        stamps = [(self._occupied, body, form.body, None if away >= CLOSE else np.maximum),
                  (self._soft, (form.around_at[row // 2], form.around_at[column // 2]), form.around[row % 2, column % 2], None if away >= APART else np.add)]
        new = self._new(form, contact, middle)
        if new is not None:
            stamps.append((self._fresh, body, new, stamps[0][3]))
        for array, tile, stamp, mix in stamps:
            if mix is None:
                array[tile] = stamp
            else:
                view = array[tile]
                mix(view, stamp, out=view)
        if contact.burst or contact.speed:
            air = form.air_at[row], form.air_at[column]
            self._flow[air] = form.burst if contact.burst else complex(contact.vx, contact.vy)
            stamps.append((self._flow, air, None, None))
        self._used += stamps
        self._middles.append(middle)
        contact.trail.append(middle)
        return form.coverage

    @staticmethod
    def _new(form, contact, middle):
        """What it has covered within the last moment: at first all of it, later only where it has moved to."""
        trail = contact.trail
        if len(trail) < FRESH:
            return form.body if contact.touching else None
        (row, column), before = middle, trail[0]
        return None if before == middle else form.rim(before[0] - row, before[1] - column, 1.0 if contact.touching else SOFT)
