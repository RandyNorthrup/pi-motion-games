"""Playing without a camera: fingers on a touch screen, a mouse with its button held, and game controllers.

All of them become contacts, as the hands and feet that a camera sees, so every scene works with them. A finger is
one only while it is down, and it is where the picture is: nothing has to be calibrated.

A controller moves a marker in the color of its player. The marker is somebody who stands in the picture and walks
about: animals run from it, stones carry it. Its button is the step or the slap, with the force of a stroke in the
direction of the stick, or to all sides if the stick rests. Where walking about would press everything on its way,
as on the keys of a piano, the scene lets the marker float (``Scene.floats``), and only the button touches.
"""

from collections import deque
import json
import logging
import math
import os
from pathlib import Path

import numpy as np
import pygame
from pygame._sdl2 import controller, touch

from .engine.field import FRESH, Layer, cell, shape
from .gfx import BLUE, GOLD, GREEN, RED, WHITE
from .vision import MotionBlob, SCREEN_H as H, SCREEN_W as W

log = logging.getLogger(__name__)

FINGER, BODY = 48.0, 56.0       # how far a finger and a marker reach, in pixels. The scenes are made for hands and feet of this size
SHORT = 0.1                     # seconds a touch lasts at least, so that no scene misses it
STILL = 40.0                    # how far a finger may slip and still be a tap
FASTEST = 2200.0                # as with a camera
SPEED, STROKE = 950.0, 950.0    # px/s of a marker at full tilt, and of what its button does
DEAD = 0.18                     # how far a stick may be off its middle at rest
GLIDE = 1500.0                  # px/s on the way back to where the player belongs
IDLE, FADE = 20.0, 1.0          # seconds until an unused marker leaves, and how long that takes. Some games ask for patience
LINGER = 4.0                    # seconds after a touch during which its finger will probably come back
WELCOME = 3.0                   # seconds during which a new marker shows its number
POINTER = 3.0                   # seconds a mouse is shown after it has moved
LOOK = 1.0                      # seconds between two looks at what is connected
FULL = 32767
NEVER = float("-inf")
COLORS = RED, BLUE, GREEN, GOLD             # of the players, in the order of the teams
HOMES = (W / 2, 430.0), (W / 2 + 140, 430.0), (W / 2 - 140, 430.0), (W / 2 + 280, 430.0)
TOUCHES = {pygame.CONTROLLER_BUTTON_A, pygame.CONTROLLER_BUTTON_X, pygame.CONTROLLER_BUTTON_Y}
LEAVES = {pygame.CONTROLLER_BUTTON_B, pygame.CONTROLLER_BUTTON_START}
WAYS = {pygame.CONTROLLER_BUTTON_DPAD_LEFT: (-1, 0), pygame.CONTROLLER_BUTTON_DPAD_RIGHT: (1, 0),
        pygame.CONTROLLER_BUTTON_DPAD_UP: (0, -1), pygame.CONTROLLER_BUTTON_DPAD_DOWN: (0, 1)}
AXES = {pygame.CONTROLLER_AXIS_LEFTX: 0, pygame.CONTROLLER_AXIS_LEFTY: 1}
CROSSES = "ps3", "ps4", "ps5", "playstation", "dualshock", "dualsense", "sony"


def screens():
    """How many touch screens there are."""
    return touch.get_num_devices()


def still_down(key):
    """Whether SDL knows this finger, or the button of the mouse. The end of a touch gets lost with its touch screen."""
    if key == "mouse":
        return pygame.mouse.get_pressed()[0]
    screen, finger = key
    try:
        return any((touch.get_finger(screen, i) or {}).get("id") == finger for i in range(touch.get_num_fingers(screen)))
    except pygame.error:
        return False


class Contact(MotionBlob):
    """A finger or a marker. For the scenes it is the same as what a camera sees."""

    hand = touching = True
    burst = False       # whether it moves everything away from its middle

    def __init__(self, x, y, radius):
        super().__init__(x, y, radius, 240.0, 0.0, 0.0, 0.0)
        self.trail = deque(maxlen=FRESH)  # where it was when the field was worked out, in cells

    @property
    def strike(self):
        return self.touching and len(self.trail) < FRESH

    def go(self, vx, vy):
        speed = math.hypot(vx, vy)
        share = min(1.0, FASTEST / speed) if speed > 1 else 0.0
        self.vx, self.vy, self.speed = vx * share, vy * share, speed * share

    def inside(self, top, bottom, left, right):
        """How many cells of these rows and columns it covers."""
        return shape(self.r).inside(*cell(self.x, self.y), top, bottom, left, right)


class Finger(Contact):
    def __init__(self, x, y):
        super().__init__(x, y, FINGER)
        self.start = self.goal = x, y
        self.age, self.tap = 0.0, True

    def move(self, x, y):
        self.goal = x, y
        if math.hypot(x - self.start[0], y - self.start[1]) > STILL:
            self.tap = False

    def update(self, dt, force):
        """Follow the finger. Its events come in irregular bunches, so its speed is smoothed."""
        self.age += dt
        (x, y), mix, step = self.goal, min(1.0, 25 * dt), max(dt, 1e-3)
        self.go(self.vx + ((x - self.x) / step - self.vx) * mix, self.vy + ((y - self.y) / step - self.vy) * mix)
        self.x, self.y = x, y
        self.burst = force and self.strike and self.speed < 200


def _walk(now, step, low, high, dt):
    """The next place on one axis, within these limits. Whoever is outside, because they have changed, glides back."""
    goal = min(high, max(low, now + step))
    return goal if low <= now <= high else now + min(GLIDE * dt, max(-GLIDE * dt, goal - now))


class Marker(Contact):
    """A controller, and what it moves over the picture once somebody uses it."""

    def __init__(self, pad):
        super().__init__(W / 2, H / 2, BODY)
        self.pad, self.number = pad, None  # the number of the player, once there is one
        self.tilt, self.ways, self.held = [0.0, 0.0], set(), set()
        self.pace = 0.0, 0.0
        self.idle, self.age, self.pressed = IDLE + FADE, 0.0, NEVER
        self.tilted = False
        self.touching = False

    @property
    def shown(self):
        """From 0, asleep, to 1."""
        return min(1.0, max(0.0, (IDLE + FADE - self.idle) / FADE))

    @property
    def here(self):
        return self.number is not None and self.idle < IDLE

    def wake(self):
        self.idle = 0.0

    def join(self, number):
        self.number, self.age, (self.x, self.y) = number, 0.0, HOMES[number]
        self.wake()

    def press(self):
        self.pressed = self.age
        self.trail.clear()  # every press is a new touch

    def home(self):
        """In a new scene everybody starts at the same place."""
        if self.number is not None:
            self.x, self.y = HOMES[self.number]
            self.trail.clear()

    def way(self):
        """Where the stick or the cross points, with fine control around the middle."""
        if self.ways:
            x, y = (sum(way[axis] for way in self.ways) for axis in (0, 1))
            share = 0.7 / max(1.0, math.hypot(x, y))
            return x * share, y * share
        x, y = self.tilt
        far = math.hypot(x, y)
        if far <= DEAD:
            return 0.0, 0.0
        share = min(1.0, (far - DEAD) / (0.97 - DEAD)) ** 1.5 / far
        return x * share, y * share

    def update(self, dt, area, force):
        self.idle += dt
        self.touching = bool(self.held) or self.age - self.pressed < SHORT
        self.age += dt
        (x, y), (along, down), mix = self.way(), self.pace, min(1.0, 14 * dt)
        self.tilted = bool(x or y)
        along, down = along + (x * SPEED - along) * mix, down + (y * SPEED - down) * mix
        if not self.tilted and abs(along) + abs(down) < 6:
            along = down = 0.0
        self.pace = along, down
        left, top, right, bottom = area
        before, step = (self.x, self.y), max(dt, 1e-3)
        self.x, self.y = _walk(self.x, along * dt, left, right, dt), _walk(self.y, down * dt, top, bottom, dt)
        stroke = force and self.strike
        self.burst = stroke and not self.tilted
        if stroke:  # straight ahead if the stick rests, as somebody who throws a ball
            share = STROKE / math.hypot(x, y) if self.tilted else 0.0
            self.go(x * share, y * share if self.tilted else -STROKE)
        else:
            self.go((self.x - before[0]) / step, (self.y - before[1]) / step)


class Hands:
    """Everybody who plays by touch or with a controller."""

    def __init__(self, gfx):
        self.fingers, self.leaving, self.markers = {}, [], {}
        self.taps, self.back, self.arrived = [], False, False
        self.layer, self.face = Layer(), Face(gfx)
        self.gfx, self.players = gfx, []  # the markers in the picture
        self.touched_at = self.used_at = self.looked_at = NEVER
        self.screens, self.pointer, self.pointed = 0, (0.0, 0.0), POINTER
        self._events = {
            pygame.FINGERDOWN: self._finger_down, pygame.FINGERMOTION: self._finger_moves, pygame.FINGERUP: self._finger_up,
            pygame.MOUSEBUTTONDOWN: self._mouse_down, pygame.MOUSEMOTION: self._mouse_moves, pygame.MOUSEBUTTONUP: self._mouse_up,
            pygame.CONTROLLERBUTTONDOWN: self._button_down, pygame.CONTROLLERBUTTONUP: self._button_up, pygame.CONTROLLERAXISMOTION: self._stick,
            pygame.CONTROLLERDEVICEADDED: self._plug, pygame.CONTROLLERDEVICEREMOVED: self._unplug,
        }
        controller.init()

    def handle(self, event):
        act = self._events.get(event.type)
        if act is not None:
            act(event)

    # -- fingers and the mouse ----------------------------------------------------------------
    def _down(self, key, x, y):
        self._up(key)
        self.fingers[key] = Finger(x, y)

    def _up(self, key):
        finger = self.fingers.pop(key, None)
        if finger is None:
            return
        self.leaving.append(finger)
        if finger.tap:
            self.taps.append(finger.goal)

    def _finger_down(self, event):
        self._down((event.touch_id, event.finger_id), event.x * W, event.y * H)

    def _finger_moves(self, event):
        finger = self.fingers.get((event.touch_id, event.finger_id))
        if finger is not None:
            finger.move(event.x * W, event.y * H)

    def _finger_up(self, event):
        self._up((event.touch_id, event.finger_id))

    # With a desktop every finger comes a second time, as a mouse.
    def _mouse_down(self, event):
        if event.button == 1 and not getattr(event, "touch", False):
            self._down("mouse", *self._point(event))

    def _mouse_moves(self, event):
        if getattr(event, "touch", False):
            return
        place, finger = self._point(event), self.fingers.get("mouse")
        if finger is not None:
            finger.move(*place)

    def _mouse_up(self, event):
        if event.button == 1:
            self._up("mouse")

    def _point(self, event):
        wide, high = pygame.display.get_window_size()
        self.pointer, self.pointed = (event.pos[0] * W / wide, event.pos[1] * H / high), 0.0
        return self.pointer

    # -- controllers ------------------------------------------------------------------------
    def _plug(self, event):
        try:
            pad = controller.Controller(event.device_index)
            number = pad.as_joystick().get_instance_id()
        except pygame.error as error:
            log.warning("cannot use a controller: %s", error)
            return
        if number in self.markers:
            pad.quit()          # SDL tells about those that were there at the start twice
        else:
            self.markers[number], self.arrived = Marker(pad), True
            log.info("controller: %s", pad.name)

    def _unplug(self, event):
        marker = self.markers.pop(event.instance_id, None)
        if marker is not None:
            marker.pad.quit()      # pygame keeps its file open otherwise

    def _button_down(self, event):
        marker = self.markers.get(event.instance_id)
        if marker is None:
            return
        if event.button in WAYS:
            marker.ways.add(WAYS[event.button])
        if event.button in LEAVES:
            self.back = True
            if marker.number is None:
                return          # somebody who only wants the menu needs no marker, such as a phone that shows this picture
        if not marker.here:
            self._join(marker)  # the first press only brings the marker. Nobody has seen yet where it is
        elif event.button in TOUCHES:
            marker.held.add(event.button)
            marker.press()
            self.taps.append((marker.x, marker.y))
        marker.wake()

    def _button_up(self, event):
        marker = self.markers.get(event.instance_id)
        if marker is not None:
            marker.ways.discard(WAYS.get(event.button))
            marker.held.discard(event.button)

    def _stick(self, event):
        marker, axis = self.markers.get(event.instance_id), AXES.get(event.axis)
        if marker is None or axis is None:
            return
        marker.tilt[axis] = event.value / FULL
        if math.hypot(*marker.tilt) > (DEAD if marker.here else 0.4):  # a worn stick never rests quite in its middle
            if not marker.here:
                self._join(marker)
            marker.wake()

    def _join(self, marker):
        """Give it the first free number. If there are four players, it takes over from one who has left."""
        if marker.number is not None:
            marker.wake()
            return
        others = {other.number: other for other in self.markers.values() if other.number is not None}
        number = next((n for n in range(len(COLORS)) if n not in others), None)
        if number is None:
            longest = max(others.values(), key=lambda other: other.idle)
            if longest.here:
                return
            number, longest.number = longest.number, None
        marker.join(number)

    @property
    def button(self):
        """What stands on the button that touches, on the controller in use."""
        name = next((marker.pad.name.lower() for marker in self.markers.values() if marker.here), "")
        return "the cross" if any(word in name for word in CROSSES) else "A"

    # -- for each frame ------------------------------------------------------------------------
    def enter(self):
        """A new scene begins. A finger that is still down is new to it."""
        for finger in (*self.fingers.values(), *self.leaving):
            finger.trail.clear()
            finger.tap = False  # it has chosen this scene, and not what is in its place now
        for marker in self.markers.values():
            marker.home()

    def update(self, dt, now, scene):
        """Move everybody on. Returns the contacts, with those markers that only float."""
        if now - self.looked_at > LOOK:
            self._look(now)
        force = not scene.gentle
        self.pointed += dt
        contacts = [*self.fingers.values(), *self.leaving]
        for finger in contacts:
            finger.update(dt, force)
        self.leaving = [finger for finger in self.leaving if finger.age < SHORT or not finger.trail]
        if contacts or self.taps:
            self.touched_at = self.used_at = now
        for marker in self.markers.values():
            if marker.number is not None and marker.idle < IDLE + FADE:
                marker.update(dt, scene.area(marker.number), force)
        self.players = [marker for marker in self.markers.values() if marker.here]
        if self.players:
            self.used_at = now
        return contacts + self.players

    def _look(self, now):
        """Now and then: what is connected, and whether a finger has gone without a word."""
        self.looked_at, self.screens = now, screens()
        for key in [key for key, finger in self.fingers.items() if finger.age > LOOK and not still_down(key)]:
            del self.fingers[key]

    def somebody(self, now):
        """Whether somebody plays like this at the moment. Between two touches people are still there."""
        return now - self.touched_at < LINGER or any(marker.here for marker in self.markers.values())

    @property
    def ready(self):
        """Whether somebody could."""
        return bool(self.screens or self.markers)

    def take(self):
        """(taps, whether somebody wants to leave) since the last call."""
        news = self.taps, self.back
        self.taps, self.back = [], False
        return news

    def forget(self):
        """What has just been touched does not count, because the picture was about to change."""
        self.leaving.clear()
        self.taps, self.back = [], False

    # -- picture ---------------------------------------------------------------------------------
    def draw(self):
        gfx = self.gfx
        for finger in (*self.fingers.values(), *self.leaving):
            gfx.draw(gfx.ring, finger.x, finger.y, 118 + 60 * max(0.0, 1 - finger.age * 5), alpha=0.6)
        if self.pointed < POINTER and "mouse" not in self.fingers:
            gfx.draw(gfx.disc, *self.pointer, 30, color=(20, 12, 40), alpha=0.8)
            gfx.draw(gfx.disc, *self.pointer, 20)
        for marker in self.markers.values():
            if marker.number is not None and marker.idle < IDLE + FADE:
                self.face.draw(marker)


class Glass:
    """The button on a phone that shows this picture with Pi Home. Fingers on that picture do everything else.

    Pi Home draws it. This writes the word that stands on it into the file that ``PI_HOME_CONTROLS`` names, whenever it leads somewhere else."""

    def __init__(self):
        place = os.environ.get("PI_HOME_CONTROLS")
        self.file, self._told = Path(place) if place else None, None

    def tell(self, word):
        """``word``: where the button for the way out leads now, or "" if it leads nowhere. Then there is none."""
        if self.file is None or word == self._told:
            return
        self._told = word
        half = self.file.with_name(f".{self.file.name}.new")
        try:
            half.write_text(json.dumps({"way": "", "menu": True, "buttons": {"b": word} if word else {}}), encoding="utf-8")
            half.replace(self.file)         # so that nobody reads half of it
        except OSError as error:
            log.warning("cannot tell Pi Home about the button: %s", error)


class Face:
    """The marker of a controller: a round fellow in the color of its player, who looks where it goes."""

    SIZE = 92

    def __init__(self, gfx):
        self.gfx, self._kept = gfx, {}

    def draw(self, marker):
        gfx, key = self.gfx, (marker.number, self._look(marker), marker.touching, round(marker.shown, 1))
        kept = self._kept.get(key)
        if kept is None:
            kept = self._kept[key] = self._paint(*key)
        gfx.ren.patches(gfx.disc, marker.x, marker.y, *kept)
        if marker.age < WELCOME:
            alpha = min(1.0, (WELCOME - marker.age) * 3)
            gfx.text(f"Player {marker.number + 1}", marker.x, marker.y + (82 if marker.y < H - 120 else -82), 36, COLORS[marker.number], alpha=alpha)

    @staticmethod
    def _look(marker):
        """One of eight directions, or None at rest."""
        return round(math.atan2(marker.vy, marker.vx) / (math.pi / 4)) % 8 if marker.speed > 40 else None

    def _paint(self, number, look, touching, shown):
        """The corners of its parts around the middle, and their colors. All of them are in one image, so it is a single draw call."""
        gfx, color = self.gfx, COLORS[number]
        to_x, to_y = (0.0, 0.0) if look is None else (math.cos(look * math.pi / 4), math.sin(look * math.pi / 4))
        size = self.SIZE * (0.84 if touching else 1.0)
        parts = [(gfx.shadow, 5, 9, size * 1.24, (10, 6, 30), 0.5)]
        if touching:
            parts.append((gfx.ring, 0, 0, self.SIZE * 1.6, WHITE, 0.95))
        parts += [(gfx.disc, 0, 0, size, WHITE, 1.0), (gfx.disc, 0, 0, size * 0.86, color, 1.0)]
        for side in (-1, 1):
            x, y = side * size * 0.17 + to_x * size * 0.10, -size * 0.05 + to_y * size * 0.10
            parts += [(gfx.disc, x, y, size * 0.29, WHITE, 1.0), (gfx.disc, x + to_x * size * 0.05, y + to_y * size * 0.05, size * 0.15, (30, 18, 60), 1.0)]
        corners = np.zeros((len(parts), 4, 4), np.float32)
        for corner, (region, x, y, wide, _, _) in zip(corners, parts, strict=True):
            u0, v0, u1, v1 = region.uv
            corner[:] = [(x + a * wide, y + b * wide, u0 + (u1 - u0) * (a + 0.5), v0 + (v1 - v0) * (b + 0.5)) for b in (-0.5, 0.5) for a in (-0.5, 0.5)]
        tints, alphas = np.array([part[4] for part in parts], np.float32), np.array([part[5] * shown for part in parts], np.float32)
        return corners, gfx.ren.tint(len(parts), tints, alphas)
