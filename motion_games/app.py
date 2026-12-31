#!/usr/bin/env python3
"""Motion Games: the display loop and the start of everything else."""

import argparse
from collections import deque
import contextlib
import ctypes
import gc
import logging
import math
import os
from pathlib import Path
import signal
import socket
import sys
import threading
import time

# Raspberry Pi OS Lite has no desktop. SDL then draws straight to the display.
if sys.platform == "linux" and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("SDL_VIDEODRIVER", "kmsdrm")

import pygame

from motion_games import calibration
from motion_games.audio import SoundEngine
from motion_games.auth import AuthManager
from motion_games.gfx import GfxEngine
from motion_games.hands import Glass, Hands
from motion_games.mirror import People
from motion_games.navigation import Callout, WayOut
from motion_games.network import Lookout
from motion_games.overlays import ConnectCard, Messages
from motion_games.program import Program, is_open
from motion_games.scenes import CATEGORIES, SCENES
from motion_games.simulation import SimulatedVision
from motion_games.stage import Room, Scene
from motion_games.studio import Studio
from motion_games.turns import NEXT, animal
from motion_games.vision_worker import VisionProcess
from motion_games.web.server import start_studio_server

log = logging.getLogger(__name__)

FADE_OUT, FADE_IN = 0.22, 0.45
SETTLE = 0.35           # seconds without contacts after a scene change
STALE = 0.18            # tracking results older than this do not count
GONE = 0.6              # and pictures of the players older than this are no mirror any more
UNSEEN = 3              # seconds without anybody in the mirror until it says how to get in
CAMERA_LOST = 2.5
CAMERA_START = 8        # seconds after the start in which nothing is said about the camera
CAMERA_WAKES = 20       # seconds until the first picture of a camera. On a Raspberry Pi 3 it takes up to 11
PROOF = 20              # seconds that a calibration has to prove itself in a new place. Usually it takes two
MENU = "menu"
MENU_REST = 30          # seconds without anybody until the program goes on from the menu
RESULT = 5              # seconds to look at a result before the next one takes over
BY_HAND = 300           # seconds after a touch or a controller during which nobody misses the camera
LAST = 3                # seconds in which the sound can be closed at the end
HALF_RATE = 0.024       # seconds between two changes of the field by hand: every second frame, as with a camera
# Seconds without a sign of the player until the remote is free: with its page open on a phone, and without.
PATIENCE_MENU, PATIENCE_GAME, PATIENCE_SCENE, PATIENCE_BLIND = (60, 30), (120, 60), (300, 90), (600, 300)


def catalog():
    """What the controls need to know about every scene."""
    return [
        {
            "id": cls.id, "name": cls.name, "category": cls.category, "accent": list(cls.accent), "description": cls.description,
            "camera": cls.camera, "floor": cls.suits("floor"),
            "game": hasattr(cls, "seconds"), "versus": getattr(cls, "versus", False), "computer": getattr(cls, "computer", False),
            "clears": cls.clear is not Scene.clear, "thumb": f"/thumb/{cls.id}.jpg",
        }
        for cls in SCENES.values()
    ]


class Pace:
    """Even time steps. Frames are finished at irregular times, but the display shows them at regular ones."""

    def __init__(self):
        self.usual, self.behind = 1 / 60, 0.0

    def step(self, passed):
        passed = min(0.05, passed)
        self.usual += (passed - self.usual) * 0.05
        step = min(0.05, max(0.0, self.usual + self.behind * 0.1))
        self.behind += passed - step
        return step


class Telemetry(threading.Thread):
    """Reads temperature and power state, and saves changed settings, away from the display loop."""

    LASTS, NEWS = 3.0, 600.0        # seconds: how long the power has to be short until somebody should know, and for how long that is news

    def __init__(self, studio):
        super().__init__(daemon=True, name="telemetry")
        self.studio = studio
        self.power = next((p.parent / "in0_lcrit_alarm" for p in Path("/sys/class/hwmon").glob("*/name")
                           if p.read_text(encoding="utf-8").strip() == "rpi_volt"), Path("missing"))
        self.short = []         # when the voltage was too low

    def look(self, now):
        """The voltage falls for a moment when something is plugged in. That is no reason to worry anybody, but more than that is."""
        if self.power.read_text(encoding="utf-8").strip() == "1":
            self.short.append(now)
        self.short = [then for then in self.short if now - then < self.NEWS]
        self.studio.power_ok = not self.short or self.short[-1] - self.short[0] < self.LASTS

    def run(self):
        while self.studio.running:
            try:
                self.studio.temp_str = f"{int(Path('/sys/class/thermal/thermal_zone0/temp').read_text(encoding='utf-8')) / 1000:.0f} °C"
                self.look(time.monotonic())
            except (OSError, ValueError):
                pass  # not a Raspberry Pi
            self.studio.look_for_cameras()
            self.studio.keep_proof()
            self.studio.save()
            time.sleep(4.0)


class Show:
    """One scene at a time, a curtain between them, and the studio's own messages on top."""

    def __init__(self, studio, gfx, sound):
        self.studio, self.gfx, self.sound = studio, gfx, sound
        self.room, self.program, self.messages = Room(studio.field), Program(), Messages(gfx)
        self.connect, self.way_out, self.callout = ConnectCard(gfx), WayOut(gfx), Callout(gfx, sound)
        self.hands = gfx.hands = Hands(gfx)
        self.glass = Glass()
        self.scene, self.curtain, self.quiet_until = None, 1.0, 0.0
        self._started = self._field_ts = self._put_at = self._mirrored_at = time.monotonic()
        self._handled = False  # whether somebody who plays by hand is in the field
        self._judging = None, 0.0   # which calibration, and since when the camera may judge it
        self._waking = 0.0, self._started  # which opening of a camera, and since when its first picture is awaited
        self._wants_out = False

    # -- scenes -------------------------------------------------------------------
    def open(self, scene_id):
        """Replace the scene. The old one is freed first: both may not fit into memory."""
        cls = SCENES[scene_id]
        self.gfx.ren.clear()
        self.messages.curtain(cls.name, cls.accent, 1.0)
        self.gfx.ren.present()
        self.scene = None
        gc.unfreeze()
        gc.collect()
        self.gfx.ren.collect()
        started = time.monotonic()
        self.scene = cls(self.gfx, self.sound)
        self.scene.best = self.studio.bests.get(scene_id, 0)
        # Everything that exists now stays for long. Later collections skip it.
        gc.freeze()
        log.info("%s ready after %.2f s", scene_id, time.monotonic() - started)
        self.sound.music(cls.music)
        self.quiet_until = time.monotonic() + SETTLE
        self.way_out.reset()
        self.hands.enter()

    def _change(self, dt):
        """Work the curtain. Returns True while the old scene still has to leave."""
        studio = self.studio
        if studio.reset_scene_req:
            studio.reset_scene_req = False
            self.open(studio.scene_id)
        if self.scene is not None and self.scene.id == studio.scene_id:
            self.curtain = max(0.0, self.curtain - dt / FADE_IN)
            return
        self.curtain = min(1.0, self.curtain + dt / FADE_OUT) if self.scene is not None else 1.0
        if self.curtain >= 1.0:
            self.open(studio.scene_id)

    def _autoplay(self, dt):
        studio, room = self.studio, self.room
        resting = self.scene is not None and self.scene.id == MENU and room.absent > MENU_REST
        if not studio.autoplay or studio.paused or self.scene is None or studio.turns.holder is not None or self.scene.id == MENU and not resting:
            self.program.stay = 0.0  # nobody interrupts what somebody has chosen
            return
        playlist = studio.playlist or tuple(i for i, cls in SCENES.items() if cls.category != "setup" and cls.suits(studio.view_mode))
        following = self.program.next_scene(dt, studio.scene_id, playlist, 0 if resting else studio.autoplay_minutes * 60,
                                            phase=getattr(self.scene, "phase", ""), occupied=room.present > 0)
        if following:
            studio.open_scene(following)

    # -- choosing games, and whose turn it is ---------------------------------------
    def _choose(self, dt, now):
        """Obey the menu and the way out on the picture."""
        studio, scene, way_out = self.studio, self.scene, self.way_out
        if scene.id != studio.scene_id:
            return
        if scene.id == MENU and scene.chosen is not None:
            (name, mode), scene.chosen = scene.chosen, None
            studio.turns.chosen(now)
            if mode:
                studio.apply({"play_mode": mode})
            studio.open_scene(name)
        elif scene.id == MENU and scene.card:
            scene.card, studio.show_qr_overlay = False, True
        elif scene.id == MENU and scene.wants_calibration:
            scene.wants_calibration, studio.calib_request = False, "all"
        elif self._wants_out:
            self._go_back()
        elif self._has_way_out():
            if way_out.update(dt, self.room, self._between_rounds()):
                self._leave()
        else:
            way_out.reset()
        self._wants_out = False
        if not way_out.asking and self.callout.update(dt, self.room, studio.turns.called(now), studio.touch_menu and not self.room.problem):
            studio.turns.answer(now)

    def _between_rounds(self):
        return getattr(self.scene, "phase", "") in ("wait", "over")

    def _leave(self):
        self.sound.play("flip")
        self.studio.turns.left()
        self.studio.open_scene(MENU)

    def leads(self):
        """Where the button for the way out leads now, in the word that a phone shows on it. Nothing if it leads nowhere."""
        studio, scene = self.studio, self.scene
        if studio.asleep:
            return ""
        if self._card():
            return "Close"
        if scene.id == MENU:
            return "Back" if scene.game is not None else ""
        if not studio.touch_menu:
            return ""       # games are chosen elsewhere
        return "All games" if self.way_out.asking else "Menu"

    def _go_back(self):
        """A controller has a button for the way out. During a round it asks first, and the second press is the answer."""
        if not self.leads():
            return
        if self.scene.id == MENU:
            self.scene.back()
        elif self.way_out.asking or self._between_rounds() or not self._has_way_out():
            self._leave()
        else:
            self.sound.play("flip")
            self.way_out.ask()

    def _card(self):
        """Whether the card with the codes for phones covers everything."""
        return self.studio.show_qr_overlay and self.room.ways is not None

    def _has_way_out(self):
        studio = self.studio
        return studio.touch_menu and not studio.minimal_hud and not studio.paused and self.scene.category != "setup" and not self.room.problem

    def _turns(self, now):
        studio, scene, room = self.studio, self.scene, self.room
        if scene.id != studio.scene_id:
            return  # it is on its way out and says nothing about the next turn
        if not room.news:
            return
        phase, menu, limit = getattr(scene, "phase", None), scene.id == MENU, studio.turn_minutes * 60
        seen = room.present > 0 and room.absent < 1.5 and not studio.paused and not menu
        if seen and phase == "play":
            studio.turns.playing(now)
        alone = room.blind and now - self.hands.used_at > BY_HAND
        patience = PATIENCE_BLIND if alone and not menu else PATIENCE_MENU if menu else PATIENCE_SCENE if phase is None else PATIENCE_GAME
        pause = studio.paused or phase in (None, "wait") or phase == "over" and scene.phase_age > RESULT
        news = studio.turns.update(now, seen=seen, pause=pause, limit=limit, patience=patience)
        if news:
            studio.open_scene(MENU)
        if news == NEXT:
            self.sound.play("chime_4")
        left = None if menu else studio.turns.ending(now, limit)
        if left is not None and left < 15 and phase is None:
            called = studio.turns.called(now)
            if called:
                studio.set_toast(f"{animal(called[0])} plays in {max(1, round(left))}", seconds=0.5)

    # -- people -------------------------------------------------------------------
    def _wakes(self, now):
        """Whether a camera is there that only needs a moment until its first picture. Hold the lock."""
        studio = self.studio
        opened, since = self._waking
        if studio.cam_opened != opened:
            opened, since = self._waking = studio.cam_opened, now
        if studio.latest_cam_ts > since:
            _, since = self._waking = opened, -math.inf
        return bool(studio.detected_cameras) and now - since <= CAMERA_WAKES

    def _trouble(self, now):
        """Why no camera can see the people. Hold the lock."""
        studio = self.studio
        if now - studio.latest_cam_ts > CAMERA_LOST:
            return "No picture from the camera. Check its cable."
        if studio.view_mode == "mirror":
            return ""
        if studio.homography is None:
            return "The camera is not calibrated yet. Start the calibration in the controls."
        if studio.trusted:
            return "" if studio.aligned else "The camera has moved, or the light has changed a lot. Calibrate again."
        return "The camera has a new place. " + ("One moment, it is looking for the picture." if self._waits(now) else "Calibrate again.")

    def _waits(self, now):
        """Whether a calibration may still prove that it fits the camera in its new place."""
        return not self.studio.trusted and self.studio.aligned and now - self._judging[1] <= PROOF

    def _by_hand(self, now):
        """Whether nobody needs a camera, because there are other ways to play. The test picture for the camera wants to know everything."""
        if self.scene.category == "setup" and self.scene.id != MENU:
            return False
        return now - self.hands.used_at < BY_HAND or self.hands.ready and not self.studio.detected_cameras

    def _hands(self, dt, now):
        """Those who play by touch or with a controller. Returns the contacts, and those of them that belong into the field."""
        studio, room, hands, scene = self.studio, self.room, self.hands, self.scene
        contacts = hands.update(dt, now, scene)
        if hands.used_at == now:
            studio.touched = now
        if hands.arrived:
            hands.arrived = False
            if now - self._started > CAMERA_START:
                studio.set_toast("A new controller! Press a button to join in.", "good")
        card = self._card()
        if now < self.quiet_until or card:
            taps, back = hands.take()
            if card and (taps or back):
                studio.show_qr_overlay = False  # it covers everything, and the menu brings it back
            hands.forget()
            contacts, room.taps = [], []
        else:
            room.taps, self._wants_out = hands.take()
        room.hands = hands.somebody(now)
        room.button = hands.button if hands.players else ""
        walks = not scene.floats and not self.way_out.asking
        room.standing = [marker for marker in hands.players if not marker.touching] if walks and contacts else []
        return contacts, [contact for contact in contacts if contact.touching or walks]

    def _look(self, dt, now):
        """Take over the newest tracking results, and add who plays by hand."""
        studio, room = self.studio, self.room
        contacts, present = self._hands(dt, now)
        with studio.lock:
            if self._judging[0] != studio.calib_number or not studio.latest_cam_ts:
                self._judging = studio.calib_number, now    # the time counts from the first picture of the camera
            trouble = self._trouble(now)
            room.offer = studio.touch_menu and studio.homography is not None and bool(trouble) and not self._waits(now) and now - studio.latest_cam_ts <= CAMERA_LOST
            by_hand = bool(trouble) and self._by_hand(now)  # what a camera sees that is not calibrated would only disturb
            fresh = (now - studio.last_tracking_ts < STALE and studio.tracked_scene == studio.scene_id and now > self.quiet_until
                     and not by_hand and (studio.trusted or studio.homography is None or studio.view_mode == "mirror"))
            mirror = studio.view_mode == "mirror"
            room.blobs = [*studio.latest_blobs, *contacts] if fresh else contacts
            found = studio.latest_field if fresh else None
            room.mirror = self._players(now) if mirror else None
            room.bodies.see(room.mirror if isinstance(room.mirror, People) else None)
            if not isinstance(room.mirror, People) or room.mirror.place is not None:
                self._mirrored_at = now
            stamp = studio.last_tracking_ts
            room.view_mode, room.players = studio.view_mode, 2 if studio.play_mode == "2p" else 1
            room.mirror_alpha = studio.mirror_alpha / 100
            room.touch, room.ways = studio.touch_menu, studio.ways
            room.code = studio.menu_code and studio.phones != "host" and not studio.show_qr_overlay  # the card says more, in the same place
            room.invited, room.untouched = studio.turns.invited, now - studio.touched
            room.blind = bool(trouble)
            # The camera needs a moment after the start, and when another one takes its place.
            quiet = by_hand or self._wakes(now) or now - self._started <= CAMERA_START
            room.problem = studio.problem = "" if quiet else trouble
        # The field follows the camera, not the display.
        room.news = stamp != self._field_ts or found is None
        self._field_ts = stamp
        if present or self._handled:
            self._feel(present, found, now)
        elif found is None:
            room.field.fade(min(0.1, dt))
        elif room.news:
            room.field.adopt(found)

    def _players(self, now):
        """What the players see of themselves in the mirror. Hold the lock."""
        if self.studio.behind == "room":
            return self.studio.latest_mirror_rgb
        people = self.studio.latest_people
        return people if people is not None and now - people.stamp < GONE else None

    def _invites(self):
        """Whether to say how to get into the mirror. It only shows who has moved since the camera started (see cutout.c), and somebody
        who does not see themselves needs to know that. A game that waits for players says it anyway, and so does the screen saver."""
        studio, room, scene = self.studio, self.room, self.scene
        if studio.minimal_hud or studio.paused or studio.show_qr_overlay or self.way_out.asking or self.curtain > 0 or room.hands or room.problem:
            return False
        return (scene.category != "setup" or scene.id == MENU) and getattr(scene, "phase", "") != "wait" and not getattr(scene, "saving", 0)

    def _feel(self, present, found, now):
        """Put those who play by hand into the field, on top of what the camera has found."""
        room = self.room
        new = room.taps or not present or any(not contact.trail for contact in present)
        room.news = bool(new) or found is not None and room.news or now - self._put_at > HALF_RATE
        if room.news:
            self._handled, self._put_at = bool(present), now
            room.field.adopt(self.hands.layer.put(present, found), calm=not present and found is None)

    # -- frames -------------------------------------------------------------------
    def frame(self, dt, now):
        """Advance and draw. Returns False while the picture is off."""
        studio, gfx = self.studio, self.gfx
        studio.asleep = not is_open(studio.display, studio.open_from, studio.open_until, studio.minute_of_day())
        self.sound.enabled, self.sound.music_on, self.sound.volume = studio.audio_on and not studio.asleep, studio.music_on, studio.volume / 100
        self.sound.update()
        if studio.asleep:
            self.hands.forget()
            self.glass.tell("")
            gfx.ren.clear()
            return False
        self._autoplay(dt)
        self._change(dt)
        self._look(dt, now)
        scene, room = self.scene, self.room
        if studio.clear_canvas_req:
            studio.clear_canvas_req = False
            scene.clear()
        self._choose(dt, now)
        self.glass.tell(self.leads())
        self._turns(now)
        step = 0.0 if studio.paused or self.way_out.asking else dt * studio.game_speed
        room.advance(step)
        scene.advance(step, room)
        studio.score, studio.best, studio.phase = scene.score, scene.best, getattr(scene, "phase", "")
        studio.record_best(scene.id, scene.best)

        gfx.ren.clear()
        scene.render(room, hud=not studio.minimal_hud)
        if studio.show_grid:
            gfx.draw_alignment_grid(room.blobs)
        if studio.paused:
            self.messages.paused()
        elif self._has_way_out():
            self.way_out.draw()
        if not self.way_out.asking:
            self.callout.draw()
        self.hands.draw()
        if self.curtain > 0:
            self.messages.curtain("", scene.accent, self.curtain)
        if self._card():
            self.connect.draw(room.ways, studio.first_password)
        self.messages.draw(now, studio.toast, "" if scene.category == "setup" else room.problem)
        if self._invites():
            self.messages.wave(now - self._mirrored_at - UNSEEN)
        return True


def take_display():
    """Pi Home shows a picture of its own while this program loads. Ask it for the display, and wait until that is free."""
    number = os.environ.pop("PI_HOME_DISPLAY", "")
    if number.isdecimal():
        with contextlib.suppress(OSError), socket.socket(fileno=int(number)) as line:
            line.settimeout(5)
            line.send(b".")
            line.recv(1)


class Alarm(ctypes.Structure):
    """``struct sigevent`` of the C library, for a function that it calls in a thread of its own."""

    _fields_ = (("value", ctypes.c_void_p), ("signal", ctypes.c_int), ("how", ctypes.c_int), ("function", ctypes.c_void_p),
                ("attributes", ctypes.c_void_p), ("rest", ctypes.c_byte * 64))
    THREAD = 2


def leave():
    """Close everything, the display first. SDL can wait without end for a sound output that takes nothing any more, and nothing in Python
    gets through to it then. But the home screen waits for this program, and would report an error if a signal ended it. So the C library
    does it after a while."""
    pygame.display.quit()
    if sys.platform.startswith("linux"):
        libc, timer = ctypes.CDLL(None), ctypes.c_void_p()
        alarm = Alarm(None, 0, Alarm.THREAD, ctypes.cast(libc._exit, ctypes.c_void_p))
        if libc.timer_create(time.CLOCK_MONOTONIC, ctypes.byref(alarm), ctypes.byref(timer)) == 0:
            libc.timer_settime(timer, 0, (ctypes.c_long * 4)(0, 0, LAST, 0), None)
    pygame.quit()


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Interactive projections for walls and floors")
    parser.add_argument("--demo", type=int, metavar="PLAYERS", help="simulate players instead of using a camera")
    parser.add_argument("--port", type=int, default=8080, help="port of the controls (default: %(default)s)")
    parser.add_argument("--hidden", action="store_true", help="draw without a window")
    options = parser.parse_args(arguments)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    SoundEngine.look_ahead()
    studio = Studio(SCENES)

    def stop(_signal, _frame):
        studio.running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    auth = AuthManager()
    if auth.first_boot_admin_password:
        # Until the first sign-in this card is the only way to learn the password.
        studio.first_password, studio.show_qr_overlay = auth.first_boot_admin_password, True
    take_display()
    gfx = GfxEngine(hidden=options.hidden)
    log.info("renderer: %s", gfx.ren.description)
    sound = SoundEngine()
    vision = VisionProcess(studio) if options.demo is None else SimulatedVision(studio, options.demo)
    vision.start()
    Telemetry(studio).start()
    Lookout(studio).start()
    server = start_studio_server(studio, catalog(), auth, vision=vision, categories=CATEGORIES, port=options.port)
    if studio.touch_menu and not studio.autoplay:
        studio.open_scene(MENU)
    show = Show(studio, gfx, sound)

    clock, pace = pygame.time.Clock(), Pace()
    # The display sets the pace. Waiting here as well would use up the time that a slow frame needs to catch up.
    limit = 60 if options.hidden else 90
    frames, counted_from = 0, time.monotonic()
    since_sample = 0
    shown_at = deque(maxlen=3)  # when the scene copies that are still in flight were on display
    while studio.running:
        dt = pace.step(clock.tick(limit) / 1000)
        now = time.monotonic()
        gfx.pump_events(studio)
        if studio.calib_request:
            wanted, studio.calib_request = studio.calib_request, ""
            calibration.run(gfx, studio, light_only=wanted == "light")
            show.quiet_until = time.monotonic() + SETTLE
            continue
        awake = show.frame(dt, now)
        # Vision compares the camera with what was really shown. Every second
        # frame is enough, if possible one that had no tracking results to digest.
        since_sample += 1
        if awake and since_sample > show.room.news + 1 and studio.view_mode != "mirror":
            since_sample = 0
            shown_at.append(now)
            sample = gfx.ren.sample_scene()
            if sample is not None:
                vision.show_scene(shown_at[0], sample[1])
        gfx.ren.present()
        if not awake:
            time.sleep(0.2)

        frames += 1
        if now - counted_from >= 1.0:
            studio.game_fps = frames / (now - counted_from)
            frames, counted_from = 0, now

    server.shutdown()
    studio.save()
    vision.join(timeout=4.0)
    leave()


if __name__ == "__main__":
    main()
