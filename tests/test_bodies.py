"""The players stand in front of the game, and what they hide makes room for them."""

import cv2
import numpy as np
import pytest

from motion_games.bodies import DOWN, ACROSS, Aside, Bodies, Glass, Slide
from motion_games.cutout import HIGH, WIDE
from motion_games.framing import Part
from motion_games.mirror import People
from motion_games.scenes import SCENES
from motion_games.simulation import SimulatedVision, figure
from motion_games.stage import Game, Room

DT = 1 / 60


def somebody(*places, wide=200, top=120):
    """Bodies that stand at these places of the display, down to its lower edge."""
    mask = np.zeros((DOWN, ACROSS), np.uint8)
    for x in places:
        mask[top // 16:, int(x - wide / 2) // 16:int(x + wide / 2) // 16] = 255
    bodies = Bodies()
    bodies.show(mask)
    return bodies


class Quiet:
    enabled = music_on = True
    volume = 1.0

    def __getattr__(self, _name):
        return lambda *_args, **_more: None


# -- what is hidden -------------------------------------------------------------------------------
def test_only_what_nobody_can_see_is_hidden():
    bodies = somebody(640)
    assert bodies.hide(640, 400, 120)
    assert not bodies.hide(640, 400, 400), "it looks out on both sides"
    assert not bodies.hide(760, 400, 120) and not bodies.hide(640, 60, 100)
    assert bodies.hide([640, 100], [400, 400], [120, 120]).tolist() == [True, False]
    assert not Bodies().hide([640, 100], [400, 400], 100).any(), "nobody is there"


@pytest.mark.parametrize("flip", [False, True])
def test_bodies_are_where_the_mirror_shows_them(flip):
    picture, mask, part = np.full((HIGH, WIDE, 3), 200, np.uint8), np.zeros((HIGH, WIDE), np.uint8), Part(0.1, 0.3, 0.625)
    figure(picture, mask, 200, 340, 230)
    people = SimulatedVision.cut_out(picture, mask, 1.0)
    people.flip, people.part = flip, part
    bodies, x, y = Bodies(), (200 / WIDE - 0.1) / 0.625 * 1280, (190 / HIGH - 0.3) / 0.625 * 720
    bodies.see(people)
    assert (bodies.far(1280 - x if flip else x, y) < 0) and bodies.far(x if flip else 1280 - x, y) > 200


def test_an_empty_picture_means_that_nobody_is_there():
    bodies = somebody(640)
    assert bodies.here
    bodies.show(np.zeros((DOWN, ACROSS), np.uint8))
    assert not bodies.here


# -- things that lie there ------------------------------------------------------------------------
def test_what_is_hidden_comes_out_within_a_second_on_the_short_way():
    bodies, aside = somebody(640), Aside(3)
    x, y = np.array([610.0, 690.0, 200.0]), np.array([400.0, 500.0, 300.0])
    hidden = 0.0
    for _ in range(90):
        aside.lead(DT, bodies, x, y, 110)
        hidden += DT * bodies.hide(x, y, 110).any()
    assert hidden < 1.0
    assert x[0] < 540 and x[1] > 740 and x[2] == 200, "each to its side, and the third one was never hidden"
    assert abs(y[0] - 400) < 130 and abs(y[1] - 500) < 130


def test_a_hand_that_only_passes_moves_nothing():
    aside, x, y = Aside(1), np.array([640.0]), np.array([400.0])
    for frame in range(60):
        aside.lead(DT, somebody(640) if frame < 12 else somebody(200), x, y, 100)
    assert x[0] == 640 and y[0] == 400


def test_things_do_not_end_up_on_each_other():
    bodies, aside = somebody(640), Aside(4)
    x, y = np.array([600.0, 610.0, 600.0, 610.0]), np.array([380.0, 400.0, 420.0, 440.0])
    for _ in range(120):
        aside.lead(DT, bodies, x, y, 90)
    apart = np.hypot(x[:, None] - x, y[:, None] - y) + np.eye(4) * 999
    assert apart.min() > 45 and not bodies.hide(x, y, 90).any()


def test_a_place_that_is_free_again_gets_its_thing_back():
    aside, x, y = Aside(1, ([640.0], [400.0])), np.array([640.0]), np.array([400.0])
    for _ in range(90):
        aside.lead(DT, somebody(640), x, y, 200)
    assert abs(x[0] - 640) > 100
    for _ in range(30):
        aside.lead(DT, somebody(200), x, y, 200)
    assert abs(x[0] - 640) > 100, "not at once"
    for _ in range(180):
        aside.lead(DT, somebody(200), x, y, 200)
    assert (x[0], y[0]) == (640, 400)


def test_a_thing_that_begins_anew_elsewhere_forgets_its_way():
    bodies, aside, x, y = somebody(640), Aside(1), np.array([640.0]), np.array([400.0])
    for _ in range(26):
        aside.lead(DT, bodies, x, y, 100)
    x[0], y[0] = 1100, 200
    for _ in range(60):
        aside.lead(DT, bodies, x, y, 100)
    assert (x[0], y[0]) == (1100, 200)


@pytest.mark.parametrize("empty", [0, 30])
def test_not_all_kinds_of_things_look_in_the_same_picture(monkeypatch, empty):
    """A Raspberry Pi 3 needs milliseconds for each look, and a picture has only 16 of them."""
    looks, look = [], Aside._look
    monkeypatch.setattr(Aside, "_look", lambda aside, *how: (looks.append(frame), look(aside, *how)))
    kinds = [(Aside(4), np.linspace(100, 1100, 4), np.full(4, 400.0)) for _ in range(5)]
    for frame in range(120):
        for aside, x, y in kinds:
            aside.lead(DT, Bodies() if frame < empty else somebody(640), x, y, 110)
    many = np.bincount(looks, minlength=120)
    if empty:
        assert many[:empty].sum() == 0 and many[empty] == 5, "all of them as soon as somebody comes"
    assert many[empty + 1:].max() == 1 and many[empty + 1:].sum() > 70, "and then in turns"


# -- things that move by themselves ---------------------------------------------------------------
def test_a_fish_swims_around_somebody():
    bodies, aside = somebody(640), Aside(1)
    x, y, vx, vy = np.array([[300.0], [420.0], [150.0], [10.0]])
    for _ in range(300):
        x += vx * DT
        y += vy * DT
        aside.lead(DT, bodies, x, y, 120, speeds=(vx, vy))
        assert not bodies.hide(x, y, 120).any()
    # One that swims straight at them turns away and keeps its distance.
    x, y, vx, vy = np.array([[300.0], [420.0], [150.0], [0.0]])
    for _ in range(300):
        x += vx * DT
        aside.lead(DT, bodies, x, y, 120, speeds=(vx, vy))
    assert vx[0] < 15 and bodies.far(x, y)[0] > 25
    # One that somebody comes close to makes room, although it does not swim itself.
    x, y, vx, vy = np.array([[520.0], [420.0], [0.0], [0.0]])
    for _ in range(60):
        bodies.around(DT, x, y, vx, vy, 60)
    assert x[0] < 505


def test_making_room_is_an_even_movement_although_it_is_worked_out_only_in_every_second_picture(monkeypatch):
    asked, around = [], Bodies.around
    monkeypatch.setattr(Bodies, "around", lambda bodies, *how: (asked.append(1), around(bodies, *how))[1])
    bodies, aside = somebody(640), Aside(1)
    x, y, vx, vy = np.array([[545.0], [420.0], [0.0], [0.0]])
    way = [x[0]]
    for _ in range(40):
        aside.lead(DT, bodies, x, y, 120, speeds=(vx, vy))
        way.append(x[0])
    steps = -np.diff(way)
    assert len(asked) == 20
    moving = steps[2:12]
    assert way[0] - way[-1] > 30 and moving.min() > 0.1 * moving.max(), "no stop in every second picture"


def test_whoever_steps_in_front_of_a_fish_sends_it_out():
    bodies, aside = somebody(640), Aside(1)
    x, y, vx, vy = np.array([[660.0], [420.0], [0.0], [0.0]])
    frames = 0
    while bodies.hide(x, y, 100).any():
        aside.lead(DT, bodies, x, y, 100, speeds=(vx, vy))
        frames += 1
        assert frames < 45


def test_large_things_step_aside_but_not_for_a_hand():
    step = Slide(640)
    for _ in range(120):
        step.lead(DT, somebody(640), 360, 380, 480, 310, 970)
    assert abs(step.x - 640) > 200
    kept = step.x
    for _ in range(120):
        step.lead(DT, somebody(640, kept, wide=60), 360, 380, 480, 310, 970)
    assert abs(step.x - kept) < 5, "it does not run away from a hand"
    for _ in range(240):
        step.lead(DT, somebody(kept), 360, 380, 480, 310, 970)
    assert abs(step.x - 640) < 5 or abs(step.x - kept) > 200


def test_people_see_through_themselves_softly():
    glass, steps = Glass(), []
    for frame in range(240):
        before = glass.map.copy()
        glass.lead(DT, [(640, 300, 200, 200)] if frame < 90 and frame % 4 else [])  # it comes and goes in every fourth picture
        steps.append(np.abs(glass.map - before).max())
        if frame == 89:
            assert glass.on and glass.map[7, 16] > 0.8 and glass.map[7, 8] == 0 and glass.map[16, 16] == 0
            assert np.abs(np.diff(glass.map, axis=1)).max() < 0.75, "it has no hard edge"
    assert max(steps) < 0.13 and max(steps[30:90]) < 0.05, "and it does not flicker"
    assert not glass.on and glass.map.max() == 0


def test_the_clock_is_not_in_front_of_a_face(gfx):
    scene, room = SCENES["balloon_party"](gfx, Quiet()), Room(view_mode="mirror", bodies=somebody(640, wide=240, top=0))
    for _ in range(120):
        scene.advance(DT, room)
    assert room.bodies.cover(scene.top.x, 60, scene.banner, 110) < 0.1 and abs(scene.top.x - 640) < 400


def shoot(gfx, scene, room):
    """The scene with these people, as large as their picture."""
    for _ in range(3):
        room.mirror.stamp += 1
        gfx.ren.clear()
        scene.render(room, hud=False)
        shown = cv2.resize(gfx.ren.screenshot()[..., :3], (WIDE, HIGH), interpolation=cv2.INTER_AREA).astype(int)
        gfx.ren.present()
    return shown


def everywhere():
    """Somebody in white so near that nothing else is in the picture."""
    return SimulatedVision.cut_out(np.full((HIGH, WIDE, 3), 250, np.uint8), np.full((HIGH, WIDE), 255, np.uint8), 5.0)


# -- the scenes -----------------------------------------------------------------------------------
class Watch:
    """Notes where a scene draws things, and how long each of them has been out of sight."""

    def __init__(self, gfx, monkeypatch):
        self.on, self.seen, self.hidden, self.worst = False, [], [], (0.0,)
        soft = gfx.shadow, gfx.glow, gfx.ring, gfx.white, gfx.spark, gfx.disc
        for name in "sprites", "quad":
            monkeypatch.setattr(gfx.ren, name, self._noting(getattr(gfx.ren, name), soft))

    def _noting(self, real, soft):
        def call(tex, x, y, w, h=None, *args, **more):
            if self.on and tex not in soft:
                size = np.maximum(w, w if h is None else h)
                self.seen += [place for place in np.broadcast(x, y, size) if 40 < place[2] < 300]
            return real(tex, x, y, w, h, *args, **more)

        return call

    def look(self, bodies, dt):
        things, self.seen = np.array(self.seen or [(-99, -99, 50)], float), []
        inside = (things[:, 0] > 0) & (things[:, 0] < 1280) & (things[:, 1] > 0) & (things[:, 1] < 720)
        now = []
        for x, y, size in things[bodies.hide(*things.T) & inside]:
            before = [age for px, py, _, age in self.hidden if np.hypot(px - x, py - y) < 30]
            now.append((x, y, size, max(before, default=0.0) + dt))
            self.worst = max(self.worst, (now[-1][3], x, y, size))
        self.hidden = now


STILL = "lava_floor", "leaf_scatter", "flower_garden", "world_explorer", "map_quest", "thin_ice", "whack_a_mole"  # what is hidden there is the ground
TABLES = "pinball", "bowling"  # players see through themselves there


@pytest.mark.parametrize("name", SCENES)
def test_nothing_stays_hidden_behind_somebody_who_stands_still(gfx, monkeypatch, name):
    np.random.seed(5)
    monkeypatch.setattr(np.random, "default_rng", lambda seed=5, real=np.random.default_rng: real(seed))
    picture, mask = np.full((HIGH, WIDE, 3), 200, np.uint8), np.zeros((HIGH, WIDE), np.uint8)
    figure(picture, mask, 250, 355, 330)
    room = Room(view_mode="mirror", mirror=SimulatedVision.cut_out(picture, mask, 1.0), present=1.0)
    room.bodies.see(room.mirror)
    assert room.bodies.here
    scene, watch = SCENES[name](gfx, Quiet()), Watch(gfx, monkeypatch)
    for _ in range(9 * 30):
        room.advance(1 / 30)
        room.present = 1.0
        scene.advance(1 / 30, room)
        gfx.ren.clear()
        watch.on = True
        scene.draw(room)
        watch.on = False
        watch.look(room.bodies, 1 / 30)
        gfx.ren.present()
    scene.render(room)
    gfx.ren.present()
    assert name in (*STILL, *TABLES, "menu", "camera_check") or watch.worst[0] < 1.3, watch.worst


def test_no_mole_comes_out_behind_somebody(gfx):
    scene, room = SCENES["whack_a_mole"](gfx, Quiet()), Room(view_mode="mirror", bodies=somebody(490, wide=300))
    came = np.zeros(len(scene.SPOTS))
    for _ in range(40 * 30):
        scene.advance(1 / 30, room)
        came = np.maximum(came, scene.up)
    x = np.array(scene.SPOTS)[:, 0]
    behind = np.abs(x - 490) < 80
    assert behind.sum() == 2 and came[behind].max() == 0 and came[~behind].min() == 1


@pytest.mark.parametrize("name", TABLES)
def test_people_are_solid_and_only_a_little_glassy_where_something_has_to_be_seen(gfx, name):
    """People always count more than what is behind them, and their outline stays."""
    picture, mask = np.full((HIGH, WIDE, 3), 200, np.uint8), np.zeros((HIGH, WIDE), np.uint8)
    figure(np.zeros_like(picture), mask, 320, 355, 330)
    picture[mask > 0] = (30, 30, 220)
    scene = SCENES[name](gfx, Quiet())
    scene.phase = "play"
    if name == "pinball":
        scene.balls = [[560.0, 260.0, 0.0, 0.0, 0.0]]
    scene.draw = lambda room: gfx.rect(0, 0, 1280, 720, (0, 0, 255))
    scene.signs = scene.play = scene.hud = lambda *_: None
    people = SimulatedVision.cut_out(picture, mask, 5.0)
    room = Room(view_mode="mirror", mirror=people)
    room.bodies.see(people)
    gfx.mirror(People(people.picture, None, 0.0))
    for _ in range(90):
        scene.advance(DT, room)
    shown, glass = shoot(gfx, scene, room), scene.glass
    scene.glass = Glass()
    solid = shoot(gfx, scene, room)
    assert glass.on
    inside = cv2.erode(mask, np.ones((9, 9))) > 0
    red, blue = shown[..., 0][inside], shown[..., 2][inside]
    assert 80 < blue.max() < 130 and red.min() > 0.58 * red.max(), "never less than 60 percent of them"
    assert np.mean(blue < 50) > 0.45, "and about half of them is solid even if they stand exactly there"
    lines = [cv2.dilate(picture.min(axis=2).astype(np.uint8), np.ones((3, 3))) for picture in (shown, solid)]
    behind, edge = cv2.resize(glass.map, (WIDE, HIGH)) > 0.7, (mask > 0) & (cv2.erode(mask, np.ones((3, 3))) == 0)
    assert np.percentile(lines[1][behind & edge], 20) > 130
    assert np.mean(lines[0][behind & edge]) > 0.92 * np.mean(lines[1][behind & edge]), "and the outline stays as bright as everywhere"


@pytest.mark.parametrize("flip", [False, True])
def test_people_see_through_themselves_at_the_right_place(gfx, flip):
    """Also if the display shows only a part of the camera picture."""
    scene, people = SCENES["lava_floor"](gfx, Quiet()), everywhere()
    people.flip, people.part = flip, Part(0.05, 0.3, 0.625)
    scene.draw = lambda room: gfx.rect(0, 0, 1280, 720, (0, 0, 255))
    scene.signs = lambda room: None
    scene.glass.lead(9.0, [(330, 500, 200, 200)])
    gfx.mirror(People(people.picture, None, 0.0))
    shown = shoot(gfx, scene, Room(view_mode="mirror", mirror=people))
    y, x = np.nonzero(shown[..., 0] < shown[..., 0].max() * 0.8)
    assert len(x) > 200 and np.hypot(x.mean() * 2 - 330, y.mean() * 2 - 500) < 25


@pytest.mark.parametrize(("name", "ball", "x", "y"), [("pinball", [640.0, 300.0, 0.0, 0.0, 0.0], 640, 300), ("bowling", [0.0, 2.0, 0.0, 0.0, 0.0], 640, None)])
def test_a_ball_rolls_in_front_of_people(gfx, name, ball, x, y):
    scene, room = SCENES[name](gfx, Quiet()), Room(view_mode="mirror", mirror=everywhere())
    scene.phase, scene.rest = "play", 1.0
    gfx.mirror(People(room.mirror.picture, None, 0.0))
    without = shoot(gfx, scene, room)
    if name == "pinball":
        scene.balls = [ball]
    else:
        scene.ball = ball
        _, y, scale = scene.place(*ball[:2])
        y -= 50 * scale
    change = np.abs(shoot(gfx, scene, room) - without).max(axis=2)[int(y) // 2 - 6:int(y) // 2 + 6, x // 2 - 6:x // 2 + 6]
    assert np.median(change) > 80


@pytest.mark.parametrize("name", [name for name, scene in SCENES.items() if issubclass(scene, Game)])
def test_points_and_clock_can_be_read_on_a_white_sleeve(gfx, name):
    scene = SCENES[name](gfx, Quiet())
    scene.start(Room(view_mode="mirror"))
    scene.phase = "play"
    room = Room(view_mode="mirror", mirror=everywhere())
    gfx.mirror(People(room.mirror.picture, None, 0.0))
    gfx.ren.clear()
    scene.render(room)
    shown = gfx.ren.screenshot()[..., :3].astype(int)
    gfx.ren.present()
    assert shown[600:, 1100:].min() > 200, "the sleeve is everywhere"
    middle = int(scene.top.x)
    for place in (shown[24:64, middle - 30:middle + 70], shown[24:70, 100:130]):
        plate, letters = np.percentile(place.min(axis=2), 10), np.percentile(place.max(axis=2), 97)
        assert plate < 90 and letters > 200


def test_people_stand_in_front_of_the_game_and_behind_its_signs(gfx):
    """The names and cards of a scene come after the people, and everything else before them."""
    picture, mask = np.full((HIGH, WIDE, 3), 200, np.uint8), np.zeros((HIGH, WIDE), np.uint8)
    figure(np.zeros_like(picture), mask, 320, 355, 330)
    picture[mask > 0] = (30, 30, 220)
    scene = SCENES["galaxy_dance"](gfx, Quiet())
    scene.draw = lambda room: gfx.rect(0, 0, 1280, 720, (0, 200, 0))
    scene.signs = lambda room: gfx.rect(0, 340, 1280, 40, (0, 0, 255))
    room = Room(view_mode="mirror", mirror=SimulatedVision.cut_out(picture, mask, 5.0))
    gfx.mirror(People(room.mirror.picture, None, 0.0), 1.0)  # nobody was there before
    gfx.ren.clear()
    scene.render(room, hud=False)
    shown = cv2.resize(gfx.ren.screenshot()[..., :3], (640, 360))
    gfx.ren.present()
    red, green, blue = shown[150, 320].tolist()
    assert red > 150 and green < 100, "in front of the game"
    red, green, blue = shown[180, 320].tolist()
    assert blue > 200 and red < 60, "behind the sign"
