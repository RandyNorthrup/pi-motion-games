"""Playing without a camera: fingers, a mouse and game controllers."""

import json
import math
import time
from types import SimpleNamespace

import numpy as np
import pygame
import pytest

from motion_games import app, hands
from motion_games import studio as studio_module
from motion_games.app import Show
from motion_games.engine.field import FRESH, SHARED, Field, Layer
from motion_games.hands import BODY, FINGER, HOMES, IDLE, Finger, Glass, Hands, Marker, screens, still_down
from motion_games.navigation import Spot, stay
from motion_games.scenes import SCENES
from motion_games.stage import EDGE, H, Room, W

STEP = 1 / 60
A, X, Y, B, START = (getattr(pygame, f"CONTROLLER_BUTTON_{name}") for name in ("A", "X", "Y", "B", "START"))
LEFT, UP = pygame.CONTROLLER_BUTTON_DPAD_LEFT, pygame.CONTROLLER_BUTTON_DPAD_UP
HOUSE = 62, H - 62
PLAYABLE = [name for name, cls in SCENES.items() if cls.category != "setup"]


class Quiet:
    def __init__(self):
        self.heard = []

    def play(self, name, *_args, **_options):
        self.heard.append(name)

    def __getattr__(self, _name):
        return lambda *_args, **_options: None


class Stage:
    """The show, with nobody but those who touch the screen or hold a controller. No camera is connected, unless ``camera`` is a mask."""

    def __init__(self, gfx, studio):
        self.gfx, self.studio, self.show = gfx, studio, Show(studio, gfx, Quiet())
        self.now, self.camera, self.field = self.show._started, None, Field()
        self.hands, self.room = self.show.hands, self.show.room

    @property
    def scene(self):
        return self.show.scene

    def run(self, seconds, until=None):
        for _ in range(max(1, round(seconds / STEP))):
            self.now += STEP
            if self.camera is not None:
                self._film()
            self.show.frame(STEP, self.now)
            self.gfx.ren.present()
            if until and until():
                return True
        return False

    def _film(self):
        studio, found = self.studio, np.zeros((), SHARED)
        self.field.update(self.camera, None, STEP)
        self.field.share(found)
        studio.latest_field, studio.tracked_scene, studio.last_tracking_ts, studio.latest_cam_ts = found, studio.scene_id, self.now, self.now

    def open(self, name, **settings):
        self.studio.apply(settings)
        self.studio.open_scene(name)
        self.run(1)
        assert self.scene.id == name
        return self.scene

    def begin(self, name, **settings):
        """A round of a game, right after its start."""
        scene = self.open(name, **settings)
        scene.phase, scene.phase_age, scene.clock = "play", 0.0, scene.seconds
        scene.teams = scene.versus and self.studio.play_mode == "2p"
        scene.start(self.room)
        self.run(STEP)
        return scene

    def do(self, kind, **what):
        self.hands.handle(pygame.event.Event(kind, **what))

    # -- fingers
    def down(self, x, y, finger=1):
        self.do(pygame.FINGERDOWN, touch_id=5, finger_id=finger, x=x / W, y=y / H)

    def move(self, x, y, finger=1):
        self.do(pygame.FINGERMOTION, touch_id=5, finger_id=finger, x=x / W, y=y / H)

    def up(self, finger=1):
        self.do(pygame.FINGERUP, touch_id=5, finger_id=finger, x=0.0, y=0.0)

    def tap(self, x, y, finger=1):
        self.down(x, y, finger)
        self.run(0.05)
        self.up(finger)
        self.run(2 * STEP)

    # -- controllers
    def plug(self, *numbers, name="Xbox 360 Controller", join=True):
        for number in numbers:
            self.hands.markers[number] = Marker(SimpleNamespace(name=name, quit=lambda: None))
            if join:
                self.push(number)
                self.run(0.15)
        return [self.hands.markers[number] for number in numbers]

    def push(self, number=0, button=A):
        self.press(number, button)
        self.release(number, button)

    def press(self, number=0, button=A):
        self.do(pygame.CONTROLLERBUTTONDOWN, instance_id=number, button=button)

    def release(self, number=0, button=A):
        self.do(pygame.CONTROLLERBUTTONUP, instance_id=number, button=button)

    def stick(self, x, y, number=0):
        for axis, value in ((pygame.CONTROLLER_AXIS_LEFTX, x), (pygame.CONTROLLER_AXIS_LEFTY, y)):
            self.do(pygame.CONTROLLERAXISMOTION, instance_id=number, axis=axis, value=int(value * 32767))

    def put(self, number, x, y):
        """Let a marker stand there."""
        marker = self.hands.markers[number]
        marker.x, marker.y, marker.pace = x, y, (0.0, 0.0)
        marker.trail.clear()
        return marker


@pytest.fixture()
def stage(gfx, studio, monkeypatch):
    studio.apply({"view_mode": "wall"})
    studio.open_scene("menu")
    stage = Stage(gfx, studio)
    for module in app, studio_module:        # one clock for all. On a busy computer the real one runs ahead of the played frames, and new scenes wait for it
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: stage.now, time=time.time, sleep=time.sleep))
    return stage


def at(x, y):
    return np.array([x], np.float32), np.array([y], np.float32)


def feels(room, x, y):
    """(occupied, freshly touched) there."""
    return float(room.field.at(*at(x, y))[0]), float(room.field.hit(*at(x, y), 20)[0])


# -- the field ------------------------------------------------------------------------------------------
def body(x, y, radius):
    yy, xx = np.mgrid[:90, :160] * 8 + 4
    return np.round(np.clip((radius - np.hypot(xx - x, yy - y)) / 8 + 0.5, 0, 1) * 255).astype(np.uint8)


@pytest.mark.parametrize("radius", [FINGER, BODY])
@pytest.mark.parametrize("x, y", [(644, 364), (636, 364), (644, 356), (636, 356), (4, 4), (1276, 716), (300, 12)])
def test_the_scene_feels_a_finger_as_a_camera_would_have_seen_it(x, y, radius):
    seen, touched, finger = Field(), Field(), Finger(x, y)
    finger.r = radius
    seen.update(body(x, y, radius), None, STEP)
    touched.adopt(Layer().put([finger]))
    for name in ("occupied", "fresh"):
        assert np.abs(getattr(seen, name) - getattr(touched, name)).max() < 0.01, name
    px, py = np.meshgrid(np.arange(4, W, 24.0), np.arange(4, H, 24.0))
    inside = (np.abs(px - x) > 0) & (min(x, W - x, y, H - y) > 160)  # at the edge a camera image ends, and the soft surroundings differ a little
    assert np.abs(seen.near(px, py) - touched.near(px, py))[inside].max(initial=0) < 0.02
    for a, b in zip(seen.push(px, py), touched.push(px, py), strict=True):
        assert np.abs(a - b)[inside].max(initial=0) < 0.02
    assert touched.coverage == pytest.approx(seen.coverage, rel=0.02) or not inside.any()


def test_two_who_are_close_are_both_felt():
    field, one, two = Field(), Finger(604, 364), Finger(676, 364)
    field.adopt(Layer().put([one, two]))
    assert field.at(*at(604, 364))[0] == field.at(*at(676, 364))[0] == 1
    assert field.near(*at(640, 364))[0] == 1
    outside, between = field.push(*(np.array(places, np.float32) for places in ((540, 640), (364, 364))))[0]
    assert outside < -0.3 and abs(between) < abs(outside) / 2, "between them nothing knows where to run"


def test_nothing_stays_behind_where_somebody_was():
    layer, finger, camera = Layer(), Finger(100, 100), np.zeros((), SHARED)
    camera["occupied"][40:50, 40:50] = 1
    camera["coverage"] = 0.5
    before = camera.copy()
    for seen in (None, None, camera, None, camera):
        finger.x += 130
        finger.go(300, 50)
        record = layer.put([finger], seen)
        assert record["coverage"] == pytest.approx(0.5 * (seen is not None) + np.pi * FINGER**2 / (W * H), rel=0.05)
    assert np.array_equal(camera, before), "the picture of the camera is not ours to change"
    alone = layer.put([], camera)
    assert all(np.array_equal(alone[name], camera[name]) for name in SHARED.names)
    empty = layer.put([])
    assert not any(np.any(empty[name]) for name in SHARED.names)


def test_only_the_first_moment_of_a_touch_and_its_way_are_fresh():
    layer, field, finger = Layer(), Field(), Finger(400, 300)
    for _ in range(FRESH):
        field.adopt(layer.put([finger]))
        assert field.hit(*at(400, 300), 20)[0] == 1
    field.adopt(layer.put([finger]))
    assert field.hit(*at(400, 300), 40)[0] == 0 and field.at(*at(400, 300))[0] == 1
    for _ in range(FRESH + 1):
        finger.x += 8
        field.adopt(layer.put([finger]))
    ahead, behind = finger.x + 28, finger.x - 40
    assert field.fresh[37, int(ahead / 8)] == 1 and field.fresh[37, int(behind / 8)] == 0


# -- fingers ----------------------------------------------------------------------------------------------
def test_a_tap_on_a_picture_starts_its_game_at_once(stage):
    stage.run(1)
    menu = stage.scene
    choice = next(i for i, cls in enumerate(menu.listed()) if not getattr(cls, "versus", False))
    game = menu.listed()[choice].id
    stage.tap(menu.cards[choice].x, menu.cards[choice].y)
    assert stage.studio.scene_id == game and stage.studio.turns.holder == "picture"


def test_a_child_that_keeps_its_finger_there_starts_the_game_too(stage):
    stage.run(1)
    menu = stage.scene
    stage.down(menu.cards[1].x, menu.cards[1].y)
    stage.run(0.7)
    assert menu.cards[1].fill > 0.3 and stage.studio.scene_id == "menu"
    assert stage.run(2, until=lambda: stage.studio.scene_id != "menu" or menu.game is not None)


def test_the_finger_that_has_chosen_a_scene_chooses_nothing_in_the_next_one(stage):
    stage.run(1)
    card = stage.scene.phones
    stage.down(card.x, card.y)
    stage.open("koi_pond")
    stage.up()
    stage.run(STEP)
    assert not stage.room.taps
    stage.tap(card.x, card.y)
    stage.down(card.x, card.y)
    stage.up()
    stage.run(STEP)
    assert stage.room.taps, "but the next touch counts"


def test_two_teams_are_two_taps_away_and_the_arrows_turn_pages(stage):
    stage.run(1)
    menu = stage.scene
    for arrow, page in ((1, 1), (0, 0)):
        stage.tap(menu.arrows[arrow].x, menu.arrows[arrow].y)
        assert menu.page == page
        stage.run(0.5)
    game = menu.listed()[0]
    assert game.versus
    stage.tap(menu.cards[0].x, menu.cards[0].y)
    assert menu.game is game
    stage.run(0.6)
    stage.tap(menu.teams[1].x, menu.teams[1].y)
    assert stage.studio.scene_id == game.id and stage.studio.play_mode == "2p"


def test_a_finger_that_slips_or_wipes_is_no_tap(stage):
    stage.run(1)
    menu = stage.scene
    stage.down(200, 300)
    stage.run(0.1)
    stage.move(320, 300)
    stage.run(0.1)
    stage.up()
    stage.run(0.2)
    assert menu.game is None and stage.studio.scene_id == "menu"


def test_a_very_short_touch_still_arrives(stage):
    scene = stage.open("koi_pond")
    stage.down(640, 360)
    stage.up()
    stage.run(STEP)
    assert feels(stage.room, 640, 360) == (1, 1) and scene is stage.scene
    stage.run(0.3)
    assert feels(stage.room, 640, 360) == (0, 0) and not stage.room.blobs, "a finger exists only while it is down"


def test_every_finger_is_a_person_of_its_own(stage):
    stage.open("koi_pond")
    places = [(150 + 230 * i, 200 + 60 * i) for i in range(5)]
    for i, place in enumerate(places):
        stage.down(*place, finger=i)
    stage.run(STEP)
    assert [(round(b.x), round(b.y)) for b in stage.room.blobs] == places
    assert all(feels(stage.room, *place) == (1, 1) for place in places)
    stage.up(2)
    stage.run(0.3)
    assert [feels(stage.room, *place)[0] for place in places] == [1, 1, 0, 1, 1]


def test_a_finger_has_the_speed_of_its_swipe(stage):
    stage.open("koi_pond")
    stage.down(200, 300)
    stage.run(0.1)
    for k in range(20):
        stage.move(200 + 12 * k, 300)
        stage.run(STEP)
    blob, = stage.room.blobs
    assert blob.vx == pytest.approx(720, rel=0.1) and abs(blob.vy) < 1
    assert stage.room.field.velocity(*at(blob.x, blob.y))[0][0] == pytest.approx(720, rel=0.15)


def test_the_mouse_is_a_finger_while_its_button_is_held(stage):
    stage.open("koi_pond")
    wide, high = pygame.display.get_window_size()
    stage.do(pygame.MOUSEMOTION, pos=(wide // 2, high // 2), rel=(1, 1), buttons=(0, 0, 0), touch=False)
    stage.run(STEP)
    assert not stage.room.blobs
    stage.do(pygame.MOUSEBUTTONDOWN, pos=(wide // 2, high // 2), button=1, touch=False)
    stage.run(STEP)
    assert feels(stage.room, W / 2, H / 2) == (1, 1)
    stage.do(pygame.MOUSEMOTION, pos=(wide // 4, high // 2), rel=(1, 1), buttons=(1, 0, 0), touch=False)
    stage.run(0.1)
    assert feels(stage.room, W / 4, H / 2)[0] == 1
    stage.do(pygame.MOUSEBUTTONUP, pos=(wide // 4, high // 2), button=1, touch=False)
    stage.run(0.2)
    assert not stage.room.blobs


def test_what_a_desktop_makes_of_a_finger_does_not_count_twice(stage):
    stage.open("koi_pond")
    stage.down(300, 300)
    stage.do(pygame.MOUSEMOTION, pos=(300, 300), rel=(1, 1), buttons=(1, 0, 0), touch=True)
    stage.do(pygame.MOUSEBUTTONDOWN, pos=(300, 300), button=1, touch=True)
    stage.run(STEP)
    assert len(stage.room.blobs) == 1


def test_the_window_passes_touches_on(stage):
    pygame.event.clear()
    pygame.event.post(pygame.event.Event(pygame.FINGERDOWN, touch_id=5, finger_id=1, x=0.5, y=0.5, dx=0.0, dy=0.0, pressure=1.0))
    stage.studio.touched = 0.0
    stage.gfx.pump_events(stage.studio)
    assert stage.hands.fingers and stage.studio.touched > 0


def test_a_finger_of_a_touch_screen_that_was_unplugged_goes_away(stage, monkeypatch):
    stage.open("koi_pond")
    stage.down(300, 300)
    stage.run(3)
    assert len(stage.room.blobs) == 1, "whoever keeps a finger there for long stays"
    monkeypatch.setattr(hands, "still_down", lambda _key: False)
    stage.run(1.2)
    assert not stage.room.blobs


def test_sdl_can_be_asked_about_touch_screens(gfx):
    assert screens is not hands.screens, "these are the real ones, not those of the fixture"
    assert screens() >= 0
    assert not still_down((123456, 1)) and not still_down("mouse")


# -- the way out ------------------------------------------------------------------------------------------
def test_a_tap_on_the_house_asks_and_a_tap_on_the_answer_leads_to_the_menu(stage):
    stage.begin("whack_a_mole")
    stage.run(0.3)
    stage.tap(*HOUSE)
    assert stage.show.way_out.asking
    clock = stage.scene.clock
    stage.run(0.4)
    assert stage.scene.clock == clock, "the game rests while it asks"
    keep, leave = stage.show.way_out.keep, stage.show.way_out.leave
    stage.tap(keep.x, keep.y)
    assert not stage.show.way_out.asking and stage.studio.scene_id == "whack_a_mole"
    assert stage.run(12, until=lambda: stage.show.way_out.rest == 0)
    stage.run(0.1)
    stage.tap(*HOUSE)
    stage.run(0.4)
    stage.tap(leave.x, leave.y)
    assert stage.studio.scene_id == "menu"


def test_playing_right_beside_the_house_does_not_lead_out(stage):
    stage.begin("whack_a_mole")
    stage.run(0.3)
    stage.tap(HOUSE[0] + 62, HOUSE[1])
    assert not stage.show.way_out.asking


def test_a_tap_answers_whoever_calls_the_next_one(stage):
    turns = stage.studio.turns
    stage.studio.apply({"turn_minutes": 1})
    turns.take("anna", stage.now)
    stage.open("koi_pond")
    stage.down(900, 300, finger=2)
    stage.run(0.2)
    turns.ask("ben", stage.now - 100)
    assert stage.run(5, until=lambda: stage.show.callout.shown is not None and stage.show.callout.spot.ready)
    spot = stage.show.callout.spot
    stage.tap(spot.x, spot.y)
    assert stage.show.callout.shown[1] or turns.called(stage.now)[1]


# -- in every scene ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", PLAYABLE)
def test_fingers_and_markers_are_felt_in_every_scene_on_walls_and_floors(stage, name):
    for view in ("wall", "floor") if SCENES[name].suits("floor") else ("wall",):
        scene = stage.begin(name, view_mode=view) if hasattr(SCENES[name], "seconds") else stage.open(name, view_mode=view)
        marker, = stage.plug(7)
        stage.put(7, 900, 300)
        stage.down(300, 300)
        stage.run(STEP)
        assert len(stage.room.blobs) == 2 and not stage.room.problem
        assert feels(stage.room, 300, 300) == (1, 1), view
        assert feels(stage.room, marker.x, marker.y) == (0 if scene.floats else 1, 0), "it stands there, but it has not hit anything"
        stage.press(7)
        stage.stick(-0.6, 0.3, 7)
        stage.run(STEP)
        assert feels(stage.room, marker.x, marker.y) == (1, 1)
        for k in range(20):
            stage.move(300 + 15 * k, 300 + 5 * k)
            stage.run(STEP)
        assert stage.room.present > 0 and feels(stage.room, 300 + 15 * 19, 300 + 5 * 19)[0] == 1
        stage.up()
        stage.release(7)
        stage.stick(0, 0, 7)
        stage.studio.open_scene("menu")
        stage.run(0.6)


# -- controllers ----------------------------------------------------------------------------------------------
def test_a_controller_joins_with_its_first_press_and_only_then(stage):
    stage.open("koi_pond")
    marker, = stage.plug(3, join=False)
    stage.run(1)
    assert not marker.here and not stage.room.blobs and stage.room.present == 0, "a controller on the table is nobody"
    stage.press(3)
    stage.run(STEP)
    assert marker.here and marker.number == 0 and not marker.touching, "nobody has seen yet where the marker is"
    stage.release(3)
    stage.press(3)
    stage.run(STEP)
    assert marker.touching and feels(stage.room, marker.x, marker.y) == (1, 1)


def test_the_menu_is_one_press_away_for_somebody_without_a_marker(stage):
    stage.open("koi_pond")
    marker, = stage.plug(3, join=False)
    stage.push(3, B)
    stage.run(0.1)
    assert (stage.show.way_out.asking or stage.studio.scene_id == "menu") and marker.number is None, "a phone that only shows the picture is no player"
    stage.push(3, B)
    stage.run(0.1)
    assert stage.studio.scene_id == "menu"


def test_the_stick_and_the_cross_move_the_marker_and_the_edge_holds_it(stage):
    stage.open("koi_pond")
    marker, = stage.plug(0)
    x, y = marker.x, marker.y
    stage.stick(0.1, -0.1)
    stage.run(0.5)
    assert (marker.x, marker.y) == (x, y), "a worn stick does not creep"
    stage.stick(1, 0)
    stage.run(0.3)
    assert marker.x > x + 150 and marker.y == pytest.approx(y, abs=1) and marker.vx > 700
    stage.run(2)
    assert marker.x == W - EDGE
    stage.stick(0, 0)
    stage.run(0.5)
    assert marker.speed == 0
    for button in (LEFT, UP):
        stage.press(0, button)
    stage.run(0.3)
    assert marker.x < W - EDGE - 60 and marker.y < y - 60
    stage.run(3)
    assert (marker.x, marker.y) == (EDGE, EDGE)
    for button in (LEFT, UP):
        stage.release(0, button)
    stage.run(0.5)
    assert marker.speed == 0


def test_a_little_tilt_is_slow_and_exact(stage):
    marker = Marker(SimpleNamespace(name="Pad"))
    ways = []
    for tilt in (0.1, 0.3, 0.6, 1.0):
        marker.tilt[:] = tilt, 0.0
        ways.append(marker.way()[0])
    assert ways[0] == 0 and 0 < ways[1] < 0.1 and ways[2] < 0.5 and ways[3] == pytest.approx(1)
    marker.tilt[:] = 1.0, 1.0  # the corner of a square stick
    assert math.hypot(*marker.way()) == pytest.approx(1)


def test_who_walks_about_does_not_press_everything(stage):
    scene = stage.begin("whack_a_mole")
    marker, = stage.plug(0)
    x, y = scene.SPOTS[-1]
    stage.put(0, 200, y - 60)
    stage.stick(1, 0)
    for _ in range(60):
        scene.stay[:], scene.up[:], scene.hits[:], scene.kind[:] = 1.0, 1.0, 1, 0  # all of them look out
        stage.run(STEP)
    assert marker.x > W - 200 and scene.points[0] == 0
    stage.stick(0, 0)
    stage.run(0.5)
    stage.put(0, x, y - 60)
    scene.stay[:], scene.up[:] = 1.0, 1.0
    stage.push()
    stage.run(0.1)
    assert scene.points[0] == 2


def test_the_button_strikes_where_the_stick_points_or_to_all_sides(stage):
    stage.open("light_trails")
    marker, = stage.plug(0)
    stage.put(0, 640, 360)
    stage.stick(-1, 0)
    stage.press(0)
    stage.run(STEP)
    vx, vy = stage.room.field.velocity(*at(marker.x, marker.y))
    assert vx[0] < -900 and abs(vy[0]) < 10
    stage.release(0)
    stage.stick(0, 0)
    stage.run(0.6)
    stage.press(0)
    stage.run(STEP)
    right, left = (stage.room.field.velocity(*at(marker.x + side, marker.y))[0][0] for side in (32, -32))
    assert right > 300 and left < -300


def test_every_press_is_a_new_touch(stage):
    stage.open("koi_pond")
    marker, = stage.plug(0)
    for button in (A, X, Y, A):
        stage.push(0, button)
        stage.run(STEP)
        assert feels(stage.room, marker.x, marker.y)[1] == 1
        stage.run(0.2)
        assert feels(stage.room, marker.x, marker.y) == (1, 0)


def test_four_players_have_a_number_and_a_place_each_and_a_fifth_waits(stage):
    stage.open("koi_pond")
    markers = stage.plug(*range(10, 15))
    assert [m.number for m in markers] == [0, 1, 2, 3, None]
    assert [(m.x, m.y) for m in markers[:4]] == list(HOMES) and len(stage.room.blobs) == 4
    markers[1].idle = IDLE + 5  # the second one has gone home
    stage.push(14)
    assert markers[4].number == 1 and markers[1].number is None
    stage.do(pygame.CONTROLLERDEVICEREMOVED, instance_id=10)
    stage.run(STEP)
    assert len(stage.room.blobs) == 3
    stage.push(11)
    assert markers[1].number == 0, "and has come back, to the place that is free now"


def test_a_marker_fades_when_nobody_uses_it_and_comes_back_as_the_same_player(stage):
    stage.open("koi_pond")
    first, second = stage.plug(0, 1)
    stage.run(IDLE + 0.5)
    assert not second.here and 0 < second.shown < 1 and not stage.room.blobs
    stage.run(1)
    assert second.shown == 0
    stage.stick(0, 1, 1)
    stage.run(0.1)
    assert second.here and second.number == 1 and not first.here
    stage.push(0)
    stage.run(STEP)
    assert first.here and not first.touching, "the first press only shows where it is"


def test_a_controller_works_whenever_it_is_plugged_in(stage, monkeypatch):
    stage.open("koi_pond")
    stage.run(8)
    closed = []

    def plug(_index):
        pad = SimpleNamespace(name="8BitDo", as_joystick=lambda: SimpleNamespace(get_instance_id=lambda: 42))
        pad.quit = lambda: closed.append(pad)
        return pad

    monkeypatch.setattr(hands.controller, "Controller", plug)
    for _ in range(2):  # SDL tells about those that were there at the start twice
        stage.do(pygame.CONTROLLERDEVICEADDED, device_index=0)
    stage.run(STEP)
    assert list(stage.hands.markers) == [42] and "controller" in stage.studio.toast[0].lower()
    used = stage.hands.markers[42].pad
    assert len(closed) == 1 and closed[0] is not used

    def broken(_index):
        raise pygame.error("not a controller")

    monkeypatch.setattr(hands.controller, "Controller", broken)
    stage.do(pygame.CONTROLLERDEVICEADDED, device_index=1)
    assert len(stage.hands.markers) == 1
    stage.do(pygame.CONTROLLERDEVICEREMOVED, instance_id=42)
    assert closed[-1] is used, "otherwise its file stays open for good"


def test_events_of_unknown_controllers_and_fingers_are_harmless(stage):
    stage.push(99)
    stage.stick(1, 1, 99)
    stage.move(100, 100, 99)
    stage.up(99)
    stage.do(pygame.CONTROLLERDEVICEREMOVED, instance_id=99)
    stage.do(pygame.CONTROLLERAXISMOTION, instance_id=99, axis=pygame.CONTROLLER_AXIS_TRIGGERLEFT, value=1)
    stage.run(STEP)
    assert not stage.hands.markers and not stage.hands.fingers


def test_the_menu_is_chosen_with_the_button_and_not_by_standing_there(stage):
    stage.run(1)
    menu = stage.scene
    stage.plug(0)
    card = menu.cards[1]
    stage.put(0, card.x, card.y)
    stage.run(3)
    assert card.fill == 0 and stage.studio.scene_id == "menu" and menu.game is None
    stage.push()
    stage.run(2 * STEP)
    assert menu.game is not None or stage.studio.scene_id != "menu"


def test_b_or_the_menu_button_leads_to_the_menu(stage):
    stage.begin("whack_a_mole")
    stage.plug(0)
    stage.push(0, B)
    stage.run(0.1)
    assert stage.show.way_out.asking, "somebody else may still be playing"
    stage.push(0, B)
    stage.run(0.1)
    assert stage.studio.scene_id == "menu"
    stage.run(1)
    stage.push(0, B)
    stage.run(0.1)
    assert stage.studio.scene_id == "menu"
    stage.open("koi_pond", touch_menu=False)
    stage.push(0, START)
    stage.run(0.1)
    assert stage.studio.scene_id == "koi_pond" and not stage.show.way_out.asking, "somebody else chooses the games"
    stage.studio.apply({"touch_menu": True})
    stage.scene.phase = "over"
    stage.push(0, START)
    stage.run(0.1)
    assert stage.studio.scene_id == "menu", "between rounds nobody has to be asked"


@pytest.fixture
def word(stage, tmp_path, monkeypatch):
    """What stands on the button of a phone that shows this picture, "" without a button."""
    place = tmp_path / "controls.json"
    monkeypatch.setenv("PI_HOME_CONTROLS", str(place))
    stage.show.glass = Glass()

    def read():
        told = json.loads(place.read_text(encoding="utf-8"))
        assert told["way"] == "" and told["menu"] is True and set(told["buttons"]) <= {"b"} and len(told["buttons"].get("b", "")) <= 14
        return told["buttons"].get("b", "")
    return read


@pytest.mark.parametrize("name", PLAYABLE)
def test_the_button_on_a_phone_does_what_it_says_in_every_scene(stage, word, name):
    stage.plug(3, join=False)
    stage.open(name)
    if hasattr(stage.scene, "phase"):
        stage.scene.phase, stage.scene.clock = "play", 60.0
    stage.run(STEP)
    assert word() == "Menu"
    stage.push(3, B)
    stage.run(0.1)
    assert stage.show.way_out.asking and word() == "All games", "as on the picture"
    stage.push(3, B)
    stage.run(1)
    assert stage.scene.id == "menu" and word() == "", "here it would do nothing"
    stage.push(3, B)
    stage.run(0.1)
    assert stage.scene.id == stage.studio.scene_id == "menu"


def test_the_button_on_a_phone_is_only_there_when_it_does_something(stage, word, ways):
    stage.run(1)
    stage.plug(3, join=False)
    assert word() == ""
    stage.scene.game = SCENES["soccer"]
    stage.run(STEP)
    assert word() == "Back"
    stage.push(3, B)
    stage.run(0.1)
    assert stage.scene.game is None and word() == ""

    stage.studio.ways, stage.studio.show_qr_overlay = ways(), True
    stage.run(0.1)
    assert word() == "Close"
    stage.push(3, B)
    stage.run(0.1)
    assert not stage.studio.show_qr_overlay and word() == ""
    stage.studio.ways = None

    stage.open("koi_pond", touch_menu=False)
    assert word() == "", "somebody else chooses the games"
    stage.studio.apply({"touch_menu": True})
    stage.run(STEP)
    assert word() == "Menu"
    stage.show.glass.file.unlink()
    stage.run(1)
    assert not stage.show.glass.file.exists(), "it is only written when something changes"
    stage.studio.display = "off"
    stage.run(STEP)
    assert stage.studio.asleep and word() == "", "the picture is off"


def test_without_a_phone_nobody_writes_and_a_full_disk_stops_no_game(tmp_path, monkeypatch):
    monkeypatch.delenv("PI_HOME_CONTROLS", raising=False)
    assert Glass().file is None
    Glass().tell("Menu")
    monkeypatch.setenv("PI_HOME_CONTROLS", str(tmp_path / "not there" / "controls.json"))
    Glass().tell("Menu")


def test_b_goes_one_step_back_from_the_number_of_teams(stage):
    stage.run(1)
    menu = stage.scene
    stage.plug(0)
    menu.game = SCENES["soccer"]
    stage.push(0, B)
    stage.run(0.1)
    assert menu.game is None and stage.studio.scene_id == "menu"


def test_the_question_is_answered_with_a_marker(stage):
    stage.begin("whack_a_mole")
    stage.plug(0)
    stage.push(0, START)
    stage.run(0.5)
    keep = stage.show.way_out.keep
    stage.put(0, keep.x, keep.y)
    stage.run(2)
    assert stage.show.way_out.asking, "standing there is no answer"
    stage.push()
    stage.run(STEP)
    assert not stage.show.way_out.asking and stage.studio.scene_id == "whack_a_mole"


def test_a_marker_may_stand_on_the_house_but_only_its_button_opens_the_door(stage):
    stage.open("koi_pond")
    stage.plug(0)
    stage.put(0, *HOUSE)
    stage.run(3)
    assert stage.show.way_out.house.fill == 0 and not stage.show.way_out.asking
    stage.push()
    stage.run(STEP)
    assert stage.show.way_out.asking


def test_the_picture_names_the_button_as_it_is_printed(stage):
    pads = SimpleNamespace
    for name, label in (("PS5 Controller", "the cross"), ("Nintendo Switch Pro Controller", "A"), ("Phone 1", "A")):
        stage.hands.markers = {1: Marker(pads(name=name))}
        assert stage.hands.button == "A"
        stage.push(1)
        assert stage.hands.button == label


# -- who is there ----------------------------------------------------------------------------------------------
def test_a_game_starts_for_somebody_with_a_finger_or_a_controller(stage):
    stage.open("sweet_match")
    stage.run(3)
    assert stage.scene.phase == "wait"
    stage.tap(640, 600)
    assert stage.run(9, until=lambda: stage.scene.phase == "play"), "nobody has to keep the finger there for that"
    stage.open("whack_a_mole")
    stage.plug(0)
    assert stage.run(9, until=lambda: stage.scene.phase == "play")


def test_somebody_with_a_controller_keeps_the_turn_and_frees_it_by_leaving(stage):
    turns = stage.studio.turns
    stage.begin("lava_floor")
    turns.chosen(stage.now)
    stage.plug(0)
    for _ in range(8):  # longer than an abandoned game would wait
        stage.stick(0.6, 0)
        stage.run(5)
        stage.stick(-0.6, 0)
        stage.run(5)
        if stage.scene.phase != "play":
            stage.scene.phase, stage.scene.clock = "play", 90.0
        assert stage.studio.scene_id == "lava_floor" and turns.holder is not None
    stage.stick(0, 0)
    assert stage.run(150, until=lambda: stage.studio.scene_id == "menu"), "somebody who has gone does not block the game"
    assert stage.studio.turns.take("ben", stage.now)


def test_without_a_camera_nobody_waits_ten_minutes_for_a_player_who_has_gone(stage):
    stage.begin("whack_a_mole")
    stage.studio.turns.take("anna", stage.now)
    stage.tap(640, 600)
    began = stage.now
    assert stage.run(200, until=lambda: stage.studio.scene_id == "menu")
    assert stage.now - began < 150


def test_a_touch_ends_the_screen_saver(stage):
    stage.studio.touched = stage.now - 1000
    stage.run(0.2)
    assert stage.room.untouched > 900
    stage.down(640, 700)
    stage.run(0.1)
    assert stage.room.untouched < 1 and stage.room.absent == 0


def test_what_somebody_touches_while_the_picture_is_off_chooses_nothing_later(stage):
    stage.run(1)
    menu = stage.scene
    stage.studio.apply({"display": "off"})
    stage.run(0.1)
    stage.tap(menu.cards[0].x, menu.cards[0].y)
    stage.studio.apply({"display": "on"})
    stage.run(0.2)
    assert stage.studio.scene_id == "menu" and menu.game is None


# -- cameras are optional ---------------------------------------------------------------------------------------
def test_nobody_complains_about_a_missing_camera_to_those_who_do_not_need_one(stage, monkeypatch):
    stage.open("koi_pond")
    stage.run(9)
    assert "camera" in stage.room.problem.lower() and "camera" in stage.studio.problem.lower()
    stage.tap(640, 400)
    stage.run(0.1)
    assert not stage.room.problem and not stage.studio.problem and stage.room.blind
    monkeypatch.setattr(hands, "screens", lambda: 1)
    stage.now += 320  # nobody has touched anything for so long
    stage.run(0.1)
    assert not stage.room.problem, "with a touch screen the camera is not missed at all"
    stage.studio.detected_cameras = [{"index": 0, "name": "Camera"}]
    stage.run(0.1)
    assert stage.room.problem, "but one that is connected should work"
    stage.open("camera_check")
    stage.tap(640, 400)
    assert stage.room.problem, "whoever looks at the test picture wants to know"


def test_a_camera_and_fingers_and_a_controller_work_at_the_same_time(stage, person):
    stage.studio.homography, stage.camera = np.eye(3, dtype=np.float32), person(300, 500, 60)
    stage.studio.aligned = True
    stage.open("koi_pond")
    stage.plug(0)
    stage.put(0, 640, 300)
    stage.down(1000, 500)
    stage.run(2 * STEP)
    assert not stage.room.problem and not stage.room.blind
    assert [feels(stage.room, x, y)[0] for x, y in ((300, 500), (640, 300), (1000, 500), (1200, 100))] == [1, 1, 1, 0]
    stage.up()
    stage.run(IDLE + 2)
    assert [feels(stage.room, x, y)[0] for x, y in ((300, 500), (640, 300), (1000, 500))] == [1, 0, 0]
    stage.camera = np.zeros_like(stage.camera)
    stage.run(0.5)
    assert stage.room.field.coverage == 0


def test_the_card_with_the_codes_can_be_put_away_and_brought_back_by_touch(stage, ways):
    stage.studio.ways = ways()
    stage.run(1)
    stage.studio.show_qr_overlay = True
    stage.run(0.5)
    before = stage.studio.scene_id, stage.scene.game
    stage.tap(stage.scene.cards[0].x, stage.scene.cards[0].y)
    assert not stage.studio.show_qr_overlay and (stage.studio.scene_id, stage.scene.game) == before, "it covers the menu"
    stage.run(0.5)
    assert stage.room.code
    stage.tap(stage.scene.phones.x, stage.scene.phones.y)
    stage.run(STEP)
    assert stage.studio.show_qr_overlay


# -- what single games need -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", [name for name in PLAYABLE if SCENES[name].__dict__.get("own_half")])
def test_two_teams_stay_on_their_halves(stage, name):
    stage.begin(name, play_mode="2p")
    red, blue, third = stage.plug(0, 1, 2)
    stage.stick(1, 0, 0)
    stage.stick(-1, 0, 1)
    stage.stick(1, 0, 2)
    stage.run(1.5)
    assert red.x == third.x == W / 2 - EDGE and blue.x == W / 2 + EDGE


@pytest.mark.parametrize("name", ["air_hockey", "robot_boxing"])
def test_against_the_computer_everybody_plays_for_red(stage, name):
    scene = stage.begin(name, play_mode="1p")
    markers = stage.plug(0, 1)
    for number in (0, 1):
        stage.stick(1, 0, number)
    stage.run(1.5)
    assert all(m.x < W / 2 for m in markers) and [scene.team_of(n) for n in range(4)] == [0] * 4


def test_the_mallet_follows_a_finger_even_over_the_middle(stage):
    scene = stage.begin("air_hockey", play_mode="1p")
    stage.down(300, 200)
    stage.run(0.4)
    assert np.abs(scene.mallets[0] - (300, 200)).max() < 5
    stage.move(900, 500)
    stage.run(0.4)
    assert scene.mallets[0] == pytest.approx((W / 2 - scene.MALLET, 500), abs=5) and scene.mallets[1][0] > W / 2


def test_a_finger_that_stays_keeps_its_flipper_up(stage):
    scene = stage.begin("pinball")
    stage.down(300, 400)
    stage.run(1)
    assert scene.angle[0] == pytest.approx(-0.55) and scene.angle[1] == pytest.approx(0.42)
    stage.up()
    stage.run(0.5)
    assert scene.angle[0] == pytest.approx(0.42)
    marker, = stage.plug(0)
    assert abs(marker.x - W / 2) < 60
    stage.press(0)
    stage.run(0.5)
    assert scene.angle.tolist() == pytest.approx([-0.55, -0.55]), "from the middle one button swings both"


def test_a_tap_is_a_punch_and_a_marker_at_the_top_blocks(stage):
    scene = stage.begin("robot_boxing", play_mode="1p")
    scene.cool[0], scene.punch[0] = 0.24, [0.1, 9.0]        # the robots spar while nobody plays, and one has just struck
    scene.start(stage.room)
    scene.brain, scene.punch[1] = 100.0, [9.0, 9.0]
    stage.down(1000, 500)  # the whole screen belongs to the only player
    stage.run(0.1)
    assert min(scene.punch[0]) < 0.12 and min(scene.punch[1]) > 1
    stage.up()
    stage.plug(0)
    stage.run(0.5)
    stage.put(0, 300, 120)
    stage.run(0.2)
    assert scene.guard[0] > 0
    scene.punch[0] = [9.0, 9.0]
    stage.push()
    stage.run(0.05)
    assert min(scene.punch[0]) < 0.2


def test_the_ball_rolls_when_the_button_is_pressed(stage):
    scene = stage.begin("bowling")
    stage.plug(0)
    stage.run(2)
    stage.put(0, 700, 500)
    stage.run(0.5)
    assert scene.ball is None and scene.aim > 0
    stage.push()
    stage.run(0.1)
    assert scene.ball is not None


def test_a_marker_kicks_the_ball_by_running_into_it(stage):
    scene = stage.begin("soccer")
    stage.plug(0)
    stage.run(1.2)
    ball = scene.balls[0]
    ball.update(x=600.0, y=360.0, vx=0.0, vy=0.0)
    scene.robot[:] = 1100, 600
    stage.put(0, 420, 360)
    stage.stick(1, 0)
    stage.run(0.3)
    assert ball["vx"] > 200


def test_who_stands_on_a_green_stone_is_safe(stage):
    scene = stage.begin("lava_floor")
    stage.plug(0)
    stage.run(0.2)
    stone = int(np.flatnonzero(scene.safe)[0])
    stage.put(0, float(scene.x[stone]), float(scene.y[stone]))
    assert stage.run(15, until=lambda: scene.points[0] == 10)


def test_the_globe_turns_with_a_swipe_and_a_tap_opens_and_closes_a_postcard(stage):
    scene = stage.open("planet_earth")
    stage.run(0.3)
    before = scene.lon
    stage.down(500, 360)
    for k in range(20):
        stage.move(500 + 14 * k, 360)
        stage.run(STEP)
    stage.up()
    assert (scene.lon - before + 180) % 360 - 180 < -5 and scene.card is None
    scene.turn[:], scene.lon, scene.lat = 0.0, 20.0, 20.0
    stage.run(STEP)
    x, y, z = scene.sights_at(1.06)
    sight = int(z.argmax())
    stage.tap(x[sight], y[sight] - 30)
    assert scene.card == sight
    stage.run(1)
    stage.tap(900, 360)
    assert scene.closing


def test_the_finger_that_holds_a_landmark_open_does_not_close_it_when_it_leaves(stage):
    scene = stage.open("planet_earth")
    scene.turn[:], scene.lon, scene.lat = 0.0, 20.0, 20.0
    stage.run(STEP)
    x, y, z = scene.sights_at(1.06)
    sight = int(z.argmax())
    stage.down(x[sight], y[sight] - 30)
    assert stage.run(1, until=lambda: scene.card is not None)
    stage.run(1)
    stage.up()
    stage.run(0.1)
    assert scene.card is not None and not scene.closing


def test_a_fingertip_means_the_small_country_under_it(stage):
    scene = stage.open("world_explorer")
    small = next(c for c in scene.map.countries.values() if c["name"] == "Lesotho")  # South Africa is all around it
    rows, columns = np.nonzero(scene.map.at_cell == small["id"])
    stage.tap(columns[0] * 8 + 4, rows[0] * 8 + 4)
    assert scene.labels[0][0] is small


def test_on_the_piano_only_the_button_plays(stage):
    scene = stage.open("rainbow_piano")
    stage.plug(0)
    stage.put(0, 192, 500)
    stage.stick(0.5, 0)
    scene.since[:] = 9
    stage.run(0.8)
    assert not scene.down.any() and scene.since.min() > 9
    stage.stick(0, 0)
    stage.run(0.4)
    stage.put(0, 5.5 * W / 10, 500)
    stage.press()
    stage.run(0.05)
    assert np.flatnonzero(scene.since < 1).tolist() == [5]


@pytest.mark.parametrize("gentle", [True, False])
def test_animals_do_not_flee_from_a_button_only_because_it_comes_down_gently(stage, monkeypatch, gentle):
    monkeypatch.setattr(SCENES["safari"], "gentle", gentle)
    scene = stage.open("safari")
    stage.plug(0)
    for _ in range(4):
        stage.put(0, float(scene.x[0]), float(scene.y[0]) - 40)
        stage.push()
        stage.run(0.3)
    assert (scene.fear.max() > 0) != gentle


# -- parts ----------------------------------------------------------------------------------------------------------
def test_a_tap_beside_a_place_that_is_not_ready_chooses_nothing():
    spot, room = Spot(640, 360, 200, 100), Room()
    assert stay([spot], room.field, STEP, [(640, 360)]) is None, "it has just appeared"
    assert stay([spot], room.field, STEP, [(900, 360)]) is None
    assert stay([spot], room.field, STEP, [(735, 405)]) is spot


def test_the_picture_of_a_marker_is_painted_once(gfx):
    team = Hands(gfx)
    team.markers = {n: Marker(SimpleNamespace(name="Pad")) for n in range(4)}
    for number, marker in team.markers.items():
        marker.join(number)
        marker.age = 9.0
    gfx.ren.clear()
    calls = gfx.ren.draw_calls
    team.draw()
    kept = dict(team.face._kept)
    team.draw()
    assert len(kept) == 4 and all(team.face._kept[key] is value for key, value in kept.items())
    assert gfx.ren.draw_calls - calls <= 2, "all of them are in one image"
    gfx.ren.present()


# -- a camera with a new place ------------------------------------------------------------------------------------
@pytest.fixture()
def moved(stage, person):
    """The menu, and a camera in another socket that sees somebody on the arrow at the left."""
    stage.studio.calibrated(np.eye(3, dtype=np.float32), None, "Calibrated", None, False)
    stage.camera = person(56, 318, 90)
    stage.studio.latest_cam_ts = stage.now
    stage.run(0.1)
    return stage


def picture_of(stage, spot):
    seen = stage.gfx.ren.screenshot().astype(int)
    return seen[round(spot.y - 30):round(spot.y + 30), round(spot.x - 90):round(spot.x - 70)].mean((0, 1))


def test_a_calibration_in_a_new_place_touches_nothing_until_it_has_proved_to_fit(moved):
    menu = moved.scene
    moved.run(9)
    assert menu.arrows[0].fill == 0 and moved.room.field.coverage == 0 and not moved.room.offer
    assert moved.room.problem == "The camera has a new place. One moment, it is looking for the picture."
    moved.camera = np.zeros_like(moved.camera)
    moved.studio.proven = moved.studio.calib_number
    moved.run(0.5)
    assert not moved.room.problem and not moved.room.blind and not moved.room.offer, "the note ends by itself"


def test_it_counts_as_soon_as_it_has_proved_to_fit(moved):
    moved.run(1)
    assert moved.scene.arrows[0].fill == 0
    moved.studio.proven = moved.studio.calib_number
    moved.run(0.4)
    assert moved.room.field.coverage > 0


@pytest.mark.parametrize("why", ["it sees that the picture is elsewhere", "it sees nothing that tells"])
def test_a_calibration_that_does_not_fit_can_be_repaired_with_one_press(moved, why):
    menu, studio = moved.scene, moved.studio
    studio.aligned = why == "it sees nothing that tells"
    moved.run(21 if studio.aligned else 9)
    assert moved.room.problem == "The camera has a new place. Calibrate again." and moved.room.offer and studio.calib_request == ""
    orange = picture_of(moved, menu.repair)
    moved.tap(menu.repair.x, menu.repair.y)
    assert studio.calib_request == "all"
    studio.calib_request = ""
    studio.calibrated(np.eye(3, dtype=np.float32), None, "Calibrated")      # as the calibration does at its end
    studio.aligned, moved.camera = True, np.zeros_like(moved.camera)
    moved.run(1)
    assert not moved.room.offer and not moved.room.problem
    assert np.abs(picture_of(moved, menu.repair) - orange).max() > 40, "the button has gone"
    moved.tap(menu.repair.x, menu.repair.y)
    assert studio.calib_request == "", "where nothing is offered, nothing happens"


def test_a_controller_and_fingers_play_on_while_the_camera_is_wrong(moved):
    moved.studio.aligned = False
    moved.run(9)
    menu = moved.scene
    moved.plug(0)
    moved.run(0.5)
    assert not moved.room.problem and moved.room.offer, "nobody complains to those who need no camera, but the offer stays"
    moved.put(0, menu.repair.x, menu.repair.y)
    moved.push(0)
    moved.run(2 * STEP)
    assert moved.studio.calib_request == "all"
    moved.studio.calib_request = ""
    page = menu.page
    moved.tap(menu.arrows[1].x, menu.arrows[1].y)
    assert menu.page == page + 1 and menu.arrows[0].fill == 0, "the finger turns the page, and the wrong camera does not"


def test_a_camera_that_was_pushed_offers_the_same(stage):
    stage.studio.calibrated(np.eye(3, dtype=np.float32), None, "Calibrated")
    stage.camera, stage.studio.aligned = np.zeros((90, 160), np.uint8), False
    stage.run(9)
    assert stage.room.problem == "The camera has moved, or the light has changed a lot. Calibrate again." and stage.room.offer
    stage.studio.apply({"touch_menu": False})
    stage.run(0.1)
    assert not stage.room.offer
