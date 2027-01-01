"""The camera that looks at the players, while they are cut out of its pictures.

One thread receives the pictures. Another one does everything with the newest of them: it unpacks it, lets the network look
at it, cuts out the people and sends them to the display at once. Whoever calls ``read`` looks for movement in the same
picture, with the same people. On a slow computer only about 15 pictures a second get that far, at an even pace. The game
and its sound come first, and a Raspberry Pi 3 with a weak power supply does not have four processors to spare.
"""

from dataclasses import dataclass
import logging
import threading
import time

import cv2
import numpy as np

from .cutout import Cutout, CutoutError, Decoder, fit, split
from .framing import WHOLE, Framing, Part

log = logging.getLogger(__name__)

PATIENCE = 1.5          # seconds without a picture until the camera counts as gone
WAKES = 20              # the same for its first picture. On a Raspberry Pi 3 that may take 11
CALM = 0.045            # seconds that a slow computer lets pass at least from one picture to the next
QUICK, SLOW = 0.012, 0.018  # a computer that needs less than this for a picture takes all of them, until it needs more than that


@dataclass
class View:
    """A camera picture for the tracking, as in a mirror if that is wanted."""

    stamp: float                      # when it arrived
    gray: np.ndarray
    people: np.ndarray | None         # where people are, 0 to 255, or None if nobody can say that
    part: Part = WHOLE                # what the display shows of it
    picture: np.ndarray | None = None  # in color and not mirrored, if somebody has asked for it


class PlayerCamera:
    """Reads from ``capture``. ``paper()`` gives an empty ``cutout.PICTURE``, and ``show(**facts)`` puts it on the display."""

    def __init__(self, capture, paper, show, *, gray, small, flip=True, engine=Cutout):
        self.capture, self.paper, self.show, self.engine = capture, paper, show, engine
        self.gray, self.small, self.flip = gray, small, flip  # sizes of the pictures in a ``View``, and whether they are mirrored
        self.wanted = 0.0                 # when somebody has last asked for color pictures
        self.problem = ""                 # why nobody can be cut out
        self._open, self._news = True, threading.Condition()
        self._due = time.monotonic() + WAKES  # when the camera counts as gone if it has not sent another picture
        self._fresh = self._view = None   # what waits for the cut, and for ``read``
        self._decoder, self._cutout, self._framing = Decoder(), None, Framing()
        self._cost, self._quick = SLOW, False
        self._threads = [threading.Thread(target=self._guard, args=(work,), daemon=True, name=name)
                         for work, name in ((self._receive, "player camera"), (self._work, "cut out people"))]
        for thread in self._threads:
            thread.start()

    # -- what the tracking calls, like a cv2.VideoCapture ----------------------------------------------------
    def isOpened(self):  # noqa: N802
        return self._open

    @property
    def alive(self):
        """Whether the next picture may still come, although ``read`` had nothing to give."""
        return self._open and time.monotonic() < self._due

    def read(self):
        """The newest picture, once. Waits for it if necessary, but not until a camera has woken up."""
        with self._news:
            if not self._news.wait_for(lambda: self._view is not None or not self._open, PATIENCE):
                return False, None
            view, self._view = self._view, None
        return view is not None, view

    def release(self):
        self._close()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=2.0)

    # -- the threads -------------------------------------------------------------------------------------------
    def _close(self):
        with self._news:
            self._open = False
            self._news.notify_all()

    def _guard(self, work):
        try:
            work()
        except Exception:
            log.exception("the player camera stops")
        finally:
            self._close()

    def _receive(self):
        try:
            self._pictures()
        finally:
            self.capture.release()  # here, because nobody may do that while this thread still waits for a picture

    def _pictures(self):
        while self._open:
            ok, frame = self.capture.read()
            if not ok or frame is None:
                return
            stamp = time.monotonic()
            self._due = stamp + PATIENCE
            with self._news:
                self._fresh = stamp, frame    # in place of an older one that nobody has taken
                self._news.notify_all()

    def _take(self, after):
        """Wait for a picture that is not too close to the last one. None if the camera is closed."""
        with self._news:
            self._news.wait_for(lambda: self._fresh is not None and self._fresh[0] >= after or not self._open)
            work, self._fresh = self._fresh if self._open else None, None
        return work

    @staticmethod
    def _planes(frame, decoder):
        """What the camera sends is usually a JPEG, sometimes a picture without compression."""
        if frame.ndim == 2 and min(frame.shape) == 1:
            return decoder(frame.ravel())
        if frame.ndim == 3 and frame.shape[2] == 2:  # Y U Y V
            return [np.ascontiguousarray(plane) for plane in (frame[:, :, 0], frame[:, ::2, 1], frame[:, 1::2, 1])]
        return split(frame)

    def _work(self):
        try:
            self._cutout = self.engine()
        except CutoutError as error:
            self.problem = str(error)
            log.warning("nobody can be cut out: %s", error)
        stamp = 0
        while (work := self._take(stamp + (0 if self._quick else CALM))) is not None:
            stamp, frame = work
            begin = time.monotonic()
            planes = self._planes(frame, self._decoder)
            if planes is None:               # damaged
                continue
            view = self._cut(stamp, fit(planes))
            self._cost += (time.monotonic() - begin - self._cost) * 0.05
            self._quick = self._cost < (SLOW if self._quick else QUICK)
            with self._news:
                self._view = view
                self._news.notify_all()

    def _cut(self, stamp, planes):
        engine, people, part = self._cutout, None, WHOLE
        if engine is not None:
            paper = self.paper()
            place = engine.look(planes, paper)
            part = self._framing.update(engine.people, stamp)
            cells = engine.cells(paper["edges"], self.flip, part.size) if place else None
            self.show(place=place, part=part, stamp=stamp, flip=self.flip, levels=engine.levels, calm=engine.calm, cells=cells)
            people = engine.people.copy()
        return self._small(stamp, planes, people, part)

    def _small(self, stamp, planes, people, part):
        gray = cv2.resize(planes[0], self.gray, interpolation=cv2.INTER_LINEAR)
        if self.flip:
            gray, people, part = cv2.flip(gray, 1), None if people is None else cv2.flip(people, 1), part.mirrored()
        picture = None
        if stamp - self.wanted < 2.0:
            light, blue, red = (cv2.resize(plane, self.small, interpolation=cv2.INTER_LINEAR) for plane in planes)
            picture = cv2.cvtColor(cv2.merge((light, red, blue)), cv2.COLOR_YCrCb2BGR)
        return View(stamp, gray, people, part, picture)
