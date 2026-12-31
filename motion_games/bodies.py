"""What the players hide while they stand in front of a game.

In the mirror view the people are in front of everything but cards, scores and buttons. So whatever they hide has to react,
and nothing stays out of sight for longer than about a second. What moves by itself goes around the people, everything else
takes the shortest way to where everybody sees it.
"""

import itertools

import cv2
import numpy as np

from .framing import ACROSS, CELL, DOWN, MAPS, survey
from .vision import SCREEN_H, SCREEN_W

LOOK = 0.08              # seconds between two looks at what is hidden
WAIT = 0.3               # seconds behind somebody until something goes. A hand that only passes leaves it alone
CALM = 1.2               # seconds that its place has to be free until something comes back there
SLOW, QUICK = 260, 1100  # px/s on the way out
YIELD = 320              # px/s at which things that move by themselves make room
JUMP = 100               # px in one picture of the display: it has begun anew somewhere else
FEW = 2                  # so many ways are looked for at once
_RING = np.arange(8) * np.pi / 4
_SPOTS_X, _SPOTS_Y = np.append(0, np.cos(_RING)) * 0.36, np.append(0, np.sin(_RING)) * 0.36
_Y, _X = np.mgrid[1:DOWN:2, 1:ACROSS:2]
PLACES_X, PLACES_Y = _X.ravel() * CELL, _Y.ravel() * CELL


class Bodies:
    """Where on the display the people are who stand in front of the game."""

    def __init__(self):
        self.here, self.stamp = False, None  # the time of the camera picture
        self._take(np.zeros((), MAPS))

    def see(self, people):
        """Take what the display shows: ``mirror.People``, or None if nobody stands in front of the game."""
        if people is None or people.place is None:
            self.here, self.stamp = False, None
        elif people.stamp != self.stamp and people.maps is not None:
            self.stamp = people.stamp
            self._take(people.maps)
        elif people.stamp != self.stamp and people.cells is None:  # otherwise the maps come in a moment, and the last ones are still good
            self.stamp = people.stamp
            self.show(people.seen(ACROSS, DOWN))

    def show(self, mask):
        """Take a mask of 0 to 255 in the shape of the display."""
        maps = np.zeros((), MAPS)
        survey(mask, maps)
        self._take(maps)

    def _take(self, maps):
        self.here, self.mask, far = bool(maps["here"]), maps["mask"], maps["far"]
        self._far, (self._way_x, self._way_y) = far.reshape(-1), maps["way"].reshape(2, -1)
        self.places = far[1::2, 1::2].ravel()

    @staticmethod
    def _at(x, y):
        """The number of the place, row after row. One number is quicker to look up than two."""
        return (np.minimum(np.maximum(np.asarray(y) / CELL, 0), DOWN - 1).astype(np.intp) * ACROSS
                + np.minimum(np.maximum(np.asarray(x) / CELL, 0), ACROSS - 1).astype(np.intp))

    def far(self, x, y):
        """How far places are from the next body, in px, and below 0 inside of one."""
        return self._far.take(self._at(x, y))

    def hide(self, x, y, size):
        """Whether nearly nothing can be seen of things of this size."""
        shape = np.broadcast(x, y, size).shape
        if not self.here:
            return np.zeros(shape, bool)
        spots = (len(_SPOTS_X), *(1,) * len(shape))
        return np.add.reduce(self.far(x + _SPOTS_X.reshape(spots) * size, y + _SPOTS_Y.reshape(spots) * size) < 1, 0) >= 7

    def around(self, dt, x, y, vx, vy, gap):
        """Lead things that move by themselves around the people, ``gap`` px away from them. Changes places and speeds.

        Returns how fast they make room, in x and y, or None if nobody is near.
        """
        if not self.here:
            return None
        at = self._at(x, y)
        lack = gap - self._far.take(at)
        close = lack > 0
        if not close.any():
            return None
        way_x, way_y = self._way_x.take(at), self._way_y.take(at)
        pace = np.minimum(lack * 5, YIELD) * close
        room_x, room_y = way_x * pace, way_y * pace
        x += room_x * dt
        y += room_y * dt
        inwards = np.minimum(0, vx * way_x + vy * way_y) * close
        vx -= way_x * inwards
        vy -= way_y * inwards
        return room_x, room_y

    def lead(self, dt, x, y, vx, vy, gap):
        """The same for a single thing. Returns its place and speed."""
        if not self.here:
            return x, y, vx, vy
        thing = np.array([[x], [y], [vx], [vy]], float)
        self.around(dt, *thing, gap)
        return thing[:, 0].tolist()

    def cover(self, x, y, wide, high):
        """Which share of the width of large things is behind people, for things that stand at places ``x``."""
        x = np.asarray(x, float)
        if not self.here:
            return np.zeros(x.shape)
        rows = self.mask[max(0, int((y - high / 2) / CELL)):int((y + high / 2) / CELL) + 1].mean(0)
        sums = np.append(0.0, np.cumsum(rows))
        left, right = (np.minimum(np.maximum((x + side * wide / 2) / CELL, 0), ACROSS).astype(np.intp) for side in (-1, 1))
        return (sums[right] - sums[left]) * CELL / wide


class Aside:
    """Leads things of one kind out from behind the people. With ``homes`` they return as soon as that is possible."""

    _turns = itertools.cycle(range(5))

    def __init__(self, count, homes=None):
        self.since, self.calm = np.zeros(count), np.zeros(count)
        self.goal = np.full((2, count), np.nan)
        self.last = np.zeros((2, count))
        self.homes = None if homes is None else np.array(homes, float)
        self._busy = False  # whether something waits or is on its way. Most of the time nothing is
        turn = next(self._turns)
        self._due = self._early = turn * LOOK / 5  # so not all kinds look in the same picture
        self._even, self._room = bool(turn % 2), None  # and how fast things make room, which stays for two pictures

    def lead(self, dt, bodies, x, y, size, *, area=(50, 50, SCREEN_W - 50, SCREEN_H - 50), only=True, speeds=None, gap=0.36):
        """Move ``x`` and ``y`` in place. ``only`` says which things are there at all. Returns which of them are on their way out.

        Things that move by themselves hand over their ``speeds``. They go around the people, ``gap`` times their size away.
        """
        if not bodies.here and self.homes is None:
            if self._due < 9:
                self.goal[:], self.since[:], self._due, self._busy, self._room = np.nan, 0, 9, False, None
            return np.zeros(len(self.since), bool)
        if self._busy:
            fresh = np.abs(self.last - (x, y)).max(0) > JUMP
            if fresh.any():
                self.goal[:, fresh], self.since[fresh] = np.nan, 0
        if speeds is not None:
            self._even = not self._even
            if self._even:  # people on the display change more slowly than the pictures, so what was found is good for the next one too
                self._room = bodies.around(dt, x, y, *speeds, size * gap if only is True else np.where(only, size * gap, -9999))
            elif self._room is not None:
                x += self._room[0] * dt
                y += self._room[1] * dt
        self._due += dt
        if self._due > LOOK:
            self._look(min(self._due, 2 * LOOK), bodies, x, y, np.broadcast_to(np.asarray(size, float), self.since.shape), area, only)
            self._due = self._early if self._due > 9 else 0.0
        if not self._busy:
            return np.zeros(len(self.since), bool)
        going = ~np.isnan(self.goal[0])
        if going.any():
            way_x, way_y = self.goal[0, going] - x[going], self.goal[1, going] - y[going]
            far = np.hypot(way_x, way_y)
            share = np.minimum(1, np.clip(far * 6, SLOW, QUICK) * dt / np.maximum(far, 1e-3))
            x[going] += way_x * share
            y[going] += way_y * share
            there = np.flatnonzero(going)[far < 4]
            self.goal[:, there], self.since[there] = np.nan, 0
        self.last[:] = x, y
        return going

    def _look(self, dt, bodies, x, y, size, area, only):
        """See what is hidden, and find ways out."""
        hidden = bodies.hide(x, y, size) & only
        self.since = np.where(hidden, self.since + dt, 0)
        if self.homes is not None:
            self.calm = np.where(bodies.hide(*self.homes, size), 0, self.calm + dt)
            back = (np.abs(self.homes - (x, y)).max(0) > 1) & (self.calm > CALM) & ~hidden
            self.goal[:, back] = self.homes[:, back]
        going = ~np.isnan(self.goal[0])
        if going.any():
            lost = going & (bodies.hide(*np.nan_to_num(self.goal), size) | ~np.broadcast_to(only, hidden.shape))
            self.goal[:, lost] = np.nan
        for i in np.flatnonzero(hidden & (self.since > WAIT) & np.isnan(self.goal[0]))[:FEW]:
            self.goal[:, i] = self._out(i, bodies, x, y, size, area)
        self._busy = bool(self.since.any()) or not np.isnan(self.goal[0]).all()

    def _out(self, i, bodies, x, y, size, area):
        """The nearest place where a thing can be seen and does not lie on others."""
        left, top, right, bottom = (edge if np.ndim(edge) == 0 else edge[i] for edge in area)
        cost = np.hypot(PLACES_X - x[i], PLACES_Y - y[i]) + 5 * np.maximum(0, size[i] * 0.45 - bodies.places)
        cost += 1e4 * ((PLACES_X < left) | (PLACES_X > right) | (PLACES_Y < top) | (PLACES_Y > bottom))
        others = np.arange(len(x)) != i
        if len(x) >= 40 or not others.any():  # where everything is full of small things nobody minds
            at = int(cost.argmin())
            return PLACES_X[at], PLACES_Y[at]
        there, reach = np.where(np.isnan(self.goal), (x, y), self.goal)[:, others], (size[i] + size[others]) * 0.4
        # The others cost at most this much, so a place that costs more than the best and that is no longer in question.
        few = np.flatnonzero(cost <= cost.min() + max(0.0, reach.max()) * 1.5)
        apart = np.hypot(PLACES_X[few] - there[0][:, None], PLACES_Y[few] - there[1][:, None])
        at = few[int((cost[few] + np.maximum(0, reach[:, None] - apart).max(0) * 1.5).argmin())]
        return PLACES_X[at], PLACES_Y[at]


class Slide:
    """Something large that steps to the side when somebody stands in front of it."""

    HIDDEN, FREE = 0.36, 0.12  # the share of it behind people from which it goes, and below which it returns

    def __init__(self, home):
        self.x = self.home = self.goal = float(home)
        self._due = 0.0

    def lead(self, dt, bodies, y, wide, high, low, most):
        """Move on, between ``low`` and ``most``. Returns the new middle."""
        self._due -= dt
        if self._due < 0:
            self._due = 0.3
            now, home = bodies.cover((self.goal, self.home), y, wide, high)
            if home < self.FREE:
                self.goal = self.home
            elif now > self.HIDDEN:  # it does not run away from a hand that wants to touch it
                places = np.arange(low, most + 1, CELL)
                self.goal = float(places[np.argmin(bodies.cover(places, y, wide, high) + np.abs(places - self.x) * 1e-4)])
        self.x += (self.goal - self.x) * min(1.0, 4 * dt)
        return self.x


class Glass:
    """Where the players see through themselves, because something is behind them that everybody has to see right now.

    It changes softly in space and in time, so nothing flickers.
    """

    ACROSS, DOWN = 32, 18
    COMES, GOES = 7.0, 2.5   # how quickly, in shares of the way per second
    _Y, _X = (np.mgrid[:DOWN, :ACROSS] + 0.5) * SCREEN_W / ACROSS

    def __init__(self):
        self.map = np.zeros((self.DOWN, self.ACROSS), np.float32)
        self.on = False

    def lead(self, dt, things):
        """Move on. ``things`` are the middle, the width and the height of what has to be seen."""
        want = np.zeros_like(self.map)
        for x, y, wide, high in things:
            far = np.hypot((self._X - x) / wide, (self._Y - y) / high) * 2
            want = np.maximum(want, np.minimum(np.maximum(3 - 2 * far, 0), 1))  # whole inside, and nothing half as far outside
        self.map += (want - self.map) * (1 - np.exp(-dt * np.where(want > self.map, self.COMES, self.GOES))).astype(np.float32)
        self.on = bool(self.map.max() > 0.02)
        if not self.on:
            self.map[:] = 0

    @property
    def picture(self):
        return cv2.convertScaleAbs(self.map, alpha=255)


__all__ = ["Aside", "Bodies", "Glass", "Slide"]
