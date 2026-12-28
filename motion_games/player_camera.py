"""The camera that looks at the players, while they are cut out of its pictures.

The steps run side by side, because together they take longer than a camera picture lasts: one thread receives the
pictures and unpacks them, a second one lets the network look at them, a third one cuts out the people and sends them to
the display at once. Whoever calls ``read`` looks for movement in the same picture, with the same people. A step that
is late takes the newest picture and leaves out the others. On a slow computer the network only looks at some of the
pictures; people who move fast then drag a piece of their room along for a moment.
"""

from dataclasses import dataclass
import logging
import threading
import time

import cv2
import numpy as np

from .cutout import NOT_LOOKED, Cutout, CutoutError, Decoder, fit, split

log = logging.getLogger(__name__)

PATIENCE = 1.5          # seconds without a picture until the camera counts as gone
WAKES = 20              # the same for its first picture. On a Raspberry Pi 3 that may take 11


@dataclass
class View:
    """A camera picture for the tracking, as in a mirror if that is wanted."""

    stamp: float                      # when it arrived
    gray: np.ndarray
    people: np.ndarray | None         # where people are, 0 to 255, or None if nobody can say that
    picture: np.ndarray | None = None  # in color and not mirrored, if somebody has asked for it


class PlayerCamera:
    """Reads from ``capture``. ``paper()`` gives an empty ``cutout.PICTURE``, and ``show(**facts)`` puts it on the display."""

    every = 1                             # the network looks at each picture, or at each second one

    def __init__(self, capture, paper, show, *, gray, small, flip=True, engine=Cutout):
        self.capture, self.paper, self.show, self.engine = capture, paper, show, engine
        self.gray, self.small, self.flip = gray, small, flip  # sizes of the pictures in a ``View``, and whether they are mirrored
        self.wanted = 0.0                 # when somebody has last asked for color pictures
        self.problem = ""                 # why nobody can be cut out
        self._open, self._news = True, threading.Condition()
        self._due = time.monotonic() + WAKES  # when the camera counts as gone if it has not sent another picture
        self._fresh = self._found = self._view = None  # what waits for the network, for the cut, and for ``read``
        self._free = [Decoder() for _ in range(5)]  # one unpacks, two wait, two are worked on
        self._cutout = None
        self._threads = [threading.Thread(target=self._guard, args=(work,), daemon=True, name=name)
                         for work, name in ((self._receive, "player camera"), (self._find, "find people"), (self._cut, "cut out people"))]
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
                decoder = self._free.pop()
            planes = self._planes(frame, decoder)
            if planes is None:            # damaged
                with self._news:
                    self._free.append(decoder)
            else:
                self._hand_over("_fresh", stamp, fit(planes), decoder)

    def _hand_over(self, place, *work):
        """Leave work for the next step. Its last item is the decoder that holds the picture."""
        with self._news:
            late = getattr(self, place)
            if late is not None:
                self._free.append(late[-1])
            setattr(self, place, work)
            self._news.notify_all()

    def _take(self, place):
        """Wait for work from the step before. None if the camera is closed."""
        with self._news:
            self._news.wait_for(lambda: getattr(self, place) is not None or not self._open)
            work = getattr(self, place) if self._open else None
            setattr(self, place, None)
        return work

    @staticmethod
    def _planes(frame, decoder):
        """What the camera sends is usually a JPEG, sometimes a picture without compression."""
        if frame.ndim == 2 and min(frame.shape) == 1:
            return decoder(frame.ravel())
        if frame.ndim == 3 and frame.shape[2] == 2:  # Y U Y V
            return [np.ascontiguousarray(plane) for plane in (frame[:, :, 0], frame[:, ::2, 1], frame[:, 1::2, 1])]
        return split(frame)

    def _find(self):
        try:
            self._cutout = self.engine()
        except CutoutError as error:
            self.problem = str(error)
            log.warning("nobody can be cut out: %s", error)
        number = 0
        while (work := self._take("_fresh")) is not None:
            stamp, planes, decoder = work
            found, number = None, number + 1
            if self._cutout:
                found = NOT_LOOKED if number % self.every else self._cutout.find(planes)
            with self._news:
                if found is NOT_LOOKED and self._found is not None:
                    self._free.append(decoder)     # the picture before still waits, and the network has looked at that one
                    continue
            self._hand_over("_found", stamp, planes, found, decoder)

    def _cut(self):
        while (work := self._take("_found")) is not None:
            stamp, planes, found, decoder = work
            engine, people = self._cutout, None
            if engine is not None:
                place = engine.look(planes, self.paper(), found)
                self.show(place=place, stamp=stamp, flip=self.flip, bright=engine.bright, calm=engine.calm)
                people = engine.people.copy()
            view = self._small(stamp, planes, people)
            with self._news:
                self._free.append(decoder)
                self._view = view
                self._news.notify_all()

    def _small(self, stamp, planes, people):
        gray = cv2.resize(planes[0], self.gray, interpolation=cv2.INTER_LINEAR)
        if self.flip:
            gray, people = cv2.flip(gray, 1), None if people is None else cv2.flip(people, 1)
        picture = None
        if stamp - self.wanted < 2.0:
            light, blue, red = (cv2.resize(plane, self.small, interpolation=cv2.INTER_LINEAR) for plane in planes)
            picture = cv2.cvtColor(cv2.merge((light, red, blue)), cv2.COLOR_YCrCb2BGR)
        return View(stamp, gray, people, picture)
