"""Cutting the players out of their room: the engine, its libraries, the camera and the picture. All people here are drawn."""

from pathlib import Path
import shutil
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from motion_games import cutout, vision
from motion_games.app import GONE, UNSEEN, Show
from motion_games.bodies import Bodies
from motion_games.cutout import HIGH, PICTURE, SMALL_H, SMALL_W, SOMEBODY, WIDE, Cutout, CutoutError, Decoder, fit, split
from motion_games.engine.field import Field
from motion_games.framing import CLOSEST, WHOLE, Framing, Part, among, cells
from motion_games.mirror import People
from motion_games.player_camera import PlayerCamera, View
from motion_games.simulation import CLOTHES, HAIR, SKIN, SimulatedVision, figure, living_room, mirrored
from motion_games.vision_worker import SETTINGS, VisionProcess, _WorkerState

LONG = 300          # pictures, as in cutout.c
REFERENCE = np.load(Path(__file__).with_name("person.npz"))


def small(mask):
    return cv2.resize(mask, (SMALL_W, SMALL_H), interpolation=cv2.INTER_AREA)


class Film:
    """What a camera sees of a room, and what the engine makes of it."""

    def __init__(self, room=None):
        self.engine, self.paper, self.taken = Cutout(), np.zeros((), PICTURE), 0
        self.room = living_room() if room is None else room
        self.noise = [np.random.default_rng(seed).normal(0, 1.5, (HIGH, WIDE, 3)).astype(np.float32) for seed in range(5)]

    def picture(self, *people, light=1.0, moved=0):
        """(picture, mask) of people, in some light, by a camera that has been bumped."""
        picture, mask = self.room.copy(), np.zeros((HIGH, WIDE), np.uint8)
        for person in people:
            figure(picture, mask, **person)
        if moved:
            picture, mask = np.roll(picture, moved, 1), np.roll(mask, moved, 1)
        self.taken += 1
        return cv2.convertScaleAbs(cv2.add(cv2.blur(picture, (3, 3)).astype(np.float32) * light, self.noise[self.taken % 5])), small(mask)

    def show(self, *people, **how):
        """(share of the people that is visible, places that are visible although nobody is there)"""
        picture, mask = self.picture(*people, **how)
        self.place = self.engine.look(split(picture), self.paper)
        return self.compare(mask)

    def compare(self, mask):
        shown, around = self.engine.people > 127, cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0
        inside = mask > 250
        return float(shown[inside].mean()) if inside.any() else 1.0, int(np.count_nonzero(shown & ~around))

    def hold(self, pictures, *people):
        """The same for a long time. Returns the smallest share of the people that was visible in between."""
        different = [self.picture(*people) for _ in range(5)]
        different, mask = [split(picture) for picture, _ in different], different[0][1]
        least = 1.0
        for number in range(pictures):
            self.place = self.engine.look(different[number % 5], self.paper)
            least = min(least, self.compare(mask)[0])
        return least


def waving(t, x=300, tall=300, feet=350, **more):
    """Somebody who waves with one hand and does not stand quite still."""
    x += 6 * np.sin(t / 6)
    return {"x": x, "feet": feet, "tall": tall, "hands": ((x - tall * (0.33 + 0.05 * np.sin(t / 4)), feet - tall * (0.75 + 0.18 * np.sin(t / 5))), None), **more}


# -- the network, and the libraries that hold it ------------------------------------------------
def test_the_network_says_the_same_as_the_original():
    """scripts/build_person.py has asked the original."""
    engine, found = Cutout(), np.empty((SMALL_H, SMALL_W), np.uint8)
    planes = [np.ascontiguousarray(REFERENCE[f"small_{name}"]) for name in ("light", "blue", "red")]
    engine.library.cut_find(engine.handle, *(plane.ctypes.data for plane in planes), 256, 144, 128, 72, 0, SMALL_W, found.ctypes.data)
    off = np.abs(found.astype(int) - REFERENCE["small_found"])
    assert np.count_nonzero(REFERENCE["small_found"] > 127) > 500, "there are two people in the picture"
    assert off.mean() < 0.3 and off.max() < 25
    # The same for a part of the large picture. That is made smaller in another way, so the edges are a little different.
    planes = [np.ascontiguousarray(REFERENCE[name]) for name in ("light", "blue", "red")]
    for part, original in zip(REFERENCE["parts"], REFERENCE["found"], strict=True):
        engine._part = tuple(int(edge) for edge in part)
        found = engine.find(planes)
        assert np.array_equal(found > 0, original > 0), "it only speaks about what it has seen"
        assert np.count_nonzero((found > 127) != (original > 127)) < 0.05 * np.count_nonzero(original > 127)


def test_every_library_was_built_from_the_present_source():
    """If this fails, run scripts/build_cutout.py."""
    libraries = sorted(path.name for path in cutout.LIBRARIES.iterdir())
    assert libraries == ["cutout-linux-aarch64.so", "cutout-linux-armv7.so", "cutout-linux-x86_64.so", "cutout-windows-x86_64.dll"]
    for name in libraries:
        assert cutout.stamp().encode() in (cutout.LIBRARIES / name).read_bytes(), name


@pytest.mark.parametrize(("machine", "bits", "facts", "library"), [
    ("aarch64", 8, "", "cutout-linux-aarch64.so"), ("aarch64", 4, "Features : fp asimd crc32", "cutout-linux-armv7.so"),
    ("armv7l", 4, "Features : half thumb neon vfpv4", "cutout-linux-armv7.so"), ("armv6l", 4, "Features : half thumb vfp", None),
    ("x86_64", 8, "", "cutout-linux-x86_64.so"), ("riscv64", 8, "", None)])
def test_each_computer_gets_the_library_that_it_can_run(monkeypatch, machine, bits, facts, library):
    monkeypatch.setattr(cutout.platform, "machine", lambda: machine)
    monkeypatch.setattr(cutout.sys, "platform", "linux")
    monkeypatch.setattr(cutout, "SUFFIX", ".so")
    monkeypatch.setattr(cutout.C, "sizeof", lambda _kind: bits)
    real = cutout.Path.read_text
    monkeypatch.setattr(cutout.Path, "read_text", lambda path, **how: facts if path.name == "cpuinfo" else real(path, **how))
    found = cutout.shipped()
    assert (found and found.name) == library


def test_a_ready_library_needs_no_compiler(monkeypatch):
    if cutout.shipped() is None:
        pytest.skip("there is no library for this computer")
    monkeypatch.setattr(cutout, "build", lambda: pytest.fail("it looks for a compiler"))
    assert Cutout().handle


def test_a_compiler_makes_the_same_engine_where_no_library_fits(monkeypatch, tmp_path):
    try:
        cutout._compiler()
    except CutoutError:
        pytest.skip("no compiler")
    planes = [np.ascontiguousarray(REFERENCE[name]) for name in ("light", "blue", "red")]
    ready = Cutout().find(planes)
    monkeypatch.setattr(cutout, "LIBRARIES", tmp_path / "nothing")
    monkeypatch.setattr(cutout, "CACHE", tmp_path / "cache")
    built = Cutout().find(planes)
    assert np.abs(ready.astype(int) - built).max() < 12
    assert len(list((tmp_path / "cache").iterdir())) == 1
    monkeypatch.setattr(cutout, "_compiler", lambda: pytest.fail("it has built this before"))
    assert Cutout().handle


def test_without_a_library_and_a_compiler_it_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(cutout, "LIBRARIES", tmp_path)
    monkeypatch.setattr(cutout, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setenv("PROGRAMFILES", str(tmp_path))
    with pytest.raises(CutoutError, match="gcc"):
        Cutout()


# -- camera pictures ------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["420", "422", "444"])
def test_jpegs_are_unpacked_into_planes(kind):
    picture = cv2.GaussianBlur(living_room(), (9, 9), 0)
    jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, getattr(cv2, f"IMWRITE_JPEG_SAMPLING_FACTOR_{kind}")])[1]
    unpack = Decoder()
    for plane, right in zip(unpack(jpeg), split(picture), strict=True):
        assert np.abs(cv2.resize(plane, right.shape[::-1], interpolation=cv2.INTER_AREA).astype(int) - right).mean() < 2
    assert unpack(b"no picture at all") is None
    torn = unpack(jpeg.tobytes()[:len(jpeg) // 2])
    assert torn is None or torn[0].shape == (HIGH, WIDE), "a torn picture stops nobody"
    assert unpack(jpeg)[0].shape == (HIGH, WIDE)


def test_every_shape_of_picture_fills_the_display():
    wide = np.zeros((480, 640, 3), np.uint8)
    wide[60:420] = 200                       # what remains of 4:3
    for picture, bright in (wide, 200), (np.full((720, 1280, 3), 90, np.uint8), 90), (np.full((240, 320, 3), 50, np.uint8), 50):
        light, blue, red = fit(split(picture))
        assert light.shape == (HIGH, WIDE) and blue.shape == red.shape == (HIGH // 2, WIDE // 2)
        assert np.abs(light[4:-4].astype(int) - bright).max() < 3
        assert all(plane.flags.c_contiguous for plane in (light, blue, red))


def test_a_camera_without_compression_gives_the_same_planes():
    bgr = cv2.GaussianBlur(living_room(), (9, 9), 0)
    light, blue, red = split(bgr)
    raw = np.empty((HIGH, WIDE, 2), np.uint8)
    raw[:, :, 0], raw[:, ::2, 1], raw[:, 1::2, 1] = light, blue.repeat(2, 0), red.repeat(2, 0)
    paper = np.zeros((), PICTURE)
    Cutout().look(fit(PlayerCamera._planes(raw, None)), paper)
    assert np.array_equal(paper["light"], light)
    assert np.array_equal(paper["colors"], np.dstack((blue, red)))


# -- who is a person ------------------------------------------------------------------------------
def test_people_are_whole_and_nothing_of_the_room_is():
    film = Film()
    for _ in range(20):
        assert film.show() == (1.0, 0) and film.place is None
    film_of = [film.show(waving(t, x=min(300, -60 + 12 * t))) for t in range(90)]
    assert min(share for share, _ in film_of[40:]) > 0.95
    assert max(room for _, room in film_of) < 5
    left, top, right, bottom = film.place
    assert 0.2 < left < 0.35 < 0.55 < right < 0.65 and top < 0.2 and bottom > 0.93
    edges = film.paper["edges"][..., 0]
    above = film.engine.people[:42] > 250       # the gap between the legs is cut out only on the display
    assert (edges[:42][above] > 127).all() and not edges[:, 100:].any(), "the display gets the same people"
    # Somebody who stands perfectly still from now on is still somebody.
    assert film.hold(LONG + 100, waving(89)) > 0.95
    # They leave.
    gone = [film.show()[1] for _ in range(30)]
    assert max(gone[10:]) < 5 and film.place is None


def test_the_wall_between_the_legs_is_left_to_the_display():
    """The network sees nothing of a narrow gap. The display compares each of its points with the known room."""
    film, tall, feet, gap = Film(), 200, 345, []
    for _ in range(20):
        film.show()
    top, bottom = (int((feet - share * tall) * SMALL_H / HIGH) for share in (0.27, 0.12))
    for t in range(110):
        person = waving(t, x=min(300, -60 + 12 * t), tall=tall, feet=feet)
        assert film.show(person)[0] > 0.95 or t < 40
        middle = round(person["x"] * SMALL_W / WIDE - 0.5)
        gap.append(film.paper["edges"][top:bottom, middle - 1:middle + 2, 0].min(1).max() if t > 50 else 0)
    assert np.median(gap[51:]) < 160


def test_a_face_as_bright_as_the_wall_stays_between_dark_hair():
    wall, tall, feet = np.full((HIGH, WIDE, 3), SKIN, np.uint8), 300, 350
    wall[300:] = 90, 110, 140
    film = Film(wall)
    for _ in range(20):
        film.show()
    least = []
    for t in range(80):
        x, up = min(300, -60 + 12 * t) + 6 * np.sin(t / 6), np.clip((t - 40) / 12, 0, 1)     # they come in and raise both arms
        high, head = feet - tall * (0.6 + 0.45 * up), (int(x), int(feet - 0.905 * tall))
        picture, nobody, face = wall.copy(), np.zeros((HIGH, WIDE), np.uint8), np.zeros((HIGH, WIDE), np.uint8)
        figure(picture, nobody, x, feet, tall, ((x - 50, high), (x + 50, high)), ((60, 40, 40), (50, 40, 40)))
        cv2.ellipse(picture, head, (30, 39), 0, 0, 360, HAIR, -1, cv2.LINE_AA)
        cv2.ellipse(picture, head, (15, 21), 0, 0, 360, SKIN, -1, cv2.LINE_AA)
        cv2.ellipse(face, head, (13, 18), 0, 0, 360, 255, -1)
        film.engine.look(split(cv2.blur(picture, (3, 3))), film.paper)
        least.append(film.paper["edges"][..., 0][small(face) > 200].min() if t > 30 else 255)
    assert min(least) > 200


def test_light_and_a_bumped_camera_do_not_bring_back_the_room():
    room, dice = living_room().copy(), np.random.default_rng(3)
    for x, y, w, h in dice.integers((0, 0, 15, 15), (600, 330, 90, 70), (60, 4)).tolist():
        cv2.rectangle(room, (x, y), (x + w, y + h), dice.integers(30, 220, 3).tolist(), -1)
    film = Film(room)
    for t in range(60):
        film.show(waving(t))
    darker = [film.show(waving(60), light=0.55)]
    known = film.paper["room"][..., 0].astype(int)[:, 90:]
    assert np.abs(known - small(film.paper["light"])[:, 90:]).mean() < 5, "it knows at once how the room looks in this light"
    darker += [film.show(waving(t), light=0.55) for t in range(61, 90)]
    assert max(room for _, room in darker) < 20 and min(share for share, _ in darker) > 0.9
    bumped = [film.show(waving(t), light=0.55, moved=40) for t in range(90, 130)]
    assert max(room for _, room in bumped) < 0.03 * SMALL_W * SMALL_H
    assert max(room for _, room in bumped[10:]) < 20 and min(share for share, _ in bumped[10:]) > 0.9


def swinging(t, x, tall, feet, phase):
    """Somebody who swings both arms up and down, as fast as people do in a game."""
    angle, high = 1.25 * np.sin(t * 0.9 + phase), feet - tall * 0.8
    hands = tuple((x + side * tall * (0.1 + 0.4 * np.cos(angle)), high - tall * 0.4 * np.sin(angle)) for side in (-1, 1))
    return {"x": x + 8 * np.sin(t / 7 + phase), "feet": feet, "tall": tall, "hands": hands}


def plain_wall():
    wall = np.empty((HIGH, WIDE, 3), np.uint8)
    wall[:] = np.linspace((196, 204, 208), (168, 180, 186), WIDE)
    return wall


@pytest.mark.parametrize("many", [2, 4])
def test_swinging_arms_leave_nothing_of_the_wall_behind_from_the_first_second_on(many):
    """Nobody has ever seen the wall behind them. The network looks at two people in turns, and at four from far away."""
    film, wide, tall = Film(plain_wall()), WIDE / many, 300 if many == 2 else 330
    shown = [film.show(*(swinging(t, wide * (k + 0.5), tall, 355, k * 1.7) for k in range(many))) for t in range(75)]
    whole, wrong = np.array(shown).T
    assert whole[12:].min() > 0.9, "everybody is there within a second, although all of them move at the same time"
    assert wrong[15:].mean() < 5, "without the repair it was the wall in 170 to 270 of 9216 places around four people"


@pytest.mark.parametrize("many", [2, 4])
def test_whoever_moves_is_there_at_once(many):
    film, wide = Film(plain_wall()), WIDE / many
    shown = [film.show(*(swinging(t, wide * (k + 0.5), 300 if many == 2 else 330, 355, k * 1.7) for k in range(many))) for t in range(15)]
    whole, wrong = np.array(shown).T
    assert whole[2:].min() > 0.9, "in the third picture. It took five, and with real people one of four came after two seconds"
    assert wrong.mean() < 12, "and as little of the wall as possible comes with them: it was 18 around four, before anybody knew the wall"


@pytest.mark.parametrize(("small", "tall", "speed"), [(130, 200, 8), (130, 200, 16), (130, 320, 30), (150, 260, 24)])
def test_whoever_walks_in_does_not_fall_apart_while_the_network_looks_at_somebody_else(small, tall, speed):
    """It looks at the two in turns, and at the whole picture now and then, in which it overlooks a lot. None of this means that the camera
    has been moved. There were pictures with a tenth or half of the walker."""
    film, beside = Film(), {"x": 120, "tall": small, "feet": 300}
    for t in range(40):
        film.show(waving(t, **beside))
    seen = []
    for t in range(50):
        walker = {"x": max(700 - speed * t, 330 + 6 * np.sin(t)), "feet": 355, "tall": tall}
        film.show(waving(t + 40, **beside), walker)
        inside = film.picture(walker)[1] > 250
        seen.append(float((film.engine.people > 127)[inside].mean()) if inside.sum() > 100 else 0.0)
    first = next(t for t, share in enumerate(seen) if share > 0.05)
    assert first < 14 and min(seen[first:]) > 0.9


def test_two_small_players_far_apart_are_both_there():
    film = Film()
    for _ in range(20):
        film.show()
    how = {"tall": 210, "feet": 310}
    together = [film.show(waving(t, x=min(130, 6 * t - 60), **how), waving(t + 9, x=max(530, 700 - 6 * t), clothes=CLOTHES[1], **how)) for t in range(140)]
    assert np.mean([share for share, _ in together[60:]]) > 0.9 and min(share for share, _ in together[60:]) > 0.8


@pytest.mark.parametrize("tall, changes, few", [(300, 0.4, 0), (80, 0, 3)])
def test_it_tells_how_dark_and_how_bright_the_people_are(monkeypatch, tall, changes, few):
    film, told, times = Film(), [], {True: 0, False: 0}
    monkeypatch.setattr(film.engine, "_level", lambda *tones: told.append(tones))
    for t in range(60):
        told.clear()
        film.show(waving(t, tall=tall, feet=300), light=1 + changes * float(np.sin(t / 5)))
        light = cv2.resize(film.paper["light"], (SMALL_W, SMALL_H), interpolation=cv2.INTER_AREA)[film.engine.people > 200]
        if film.place:
            times[bool(told)] += 1
            assert bool(told) == (len(light) >= SOMEBODY), "a few places say nothing about a person"
        if told:
            assert np.array(told[0]) * 255 == pytest.approx(np.percentile(light, (3, 25, 50, 97)), abs=1.01)
    assert times[True] > 10 and times[False] >= few


def edges_of(*places):
    """Edges, as in a ``cutout.PICTURE``, with something at these places: (row, column, which of the four numbers, how much)."""
    edges = np.zeros((SMALL_H, SMALL_W, 4), np.uint8)
    edges[..., 1] = 128                                # no slope
    for row, column, which, much in places:
        edges[row, column, which] = much
    return edges


@pytest.mark.parametrize("flip", [False, True])
def test_the_engine_finds_the_places_that_hold_somebody_as_the_display_does(flip):
    engine, dice = Cutout(), np.random.default_rng(5)
    corners = [(row, column, which, much) for row in (0, 35, SMALL_H - 1) for column in (0, 63, 64, SMALL_W - 1) for which, much in ((0, 1), (1, 127), (3, 28), (3, 27), (2, 255))]
    alone = [edges_of(corner) for corner in corners]
    crowds = [edges_of(*zip(dice.integers(0, SMALL_H, many), dice.integers(0, SMALL_W, many), dice.choice([0, 1, 3], many), dice.integers(0, 256, many), strict=True))
              for many in dice.integers(0, 400, 60)]
    full = np.full((SMALL_H, SMALL_W, 4), 255, np.uint8)
    for edges in [edges_of(), full, *alone, *crowds]:
        size = dice.uniform(1 / CLOSEST, 1)
        for ready, right in zip(engine.cells(edges, flip, size), cells(edges, flip, size), strict=True):
            assert ready.dtype == right.dtype and np.array_equal(ready, right)


def test_a_thing_that_looks_like_a_person_belongs_to_the_room():
    room, doll = living_room().copy(), np.zeros((HIGH, WIDE), np.uint8)
    figure(room, doll, 430, 345, 230, clothes=CLOTHES[2])
    film, doll = Film(room), small(doll) > 250
    film.hold(LONG + 40)
    assert film.place is None
    seen = []
    for t in range(110):
        x = min(250, -80 + 5 * t)            # somebody comes in and touches it
        film.show({"x": x, "feet": 355, "tall": 310, "hands": (None, (410 + 25 * np.sin(t / 5), 200 + 50 * np.sin(t / 7)) if t > 60 else None)})
        seen.append(film.engine.people[:, 88:][doll[:, 88:]].mean() / 255)
    assert max(seen) < 0.1


def test_whoever_has_only_sat_still_so_far_can_wave_to_join():
    film = Film()
    film.hold(LONG + 40, waving(0))
    assert film.place is None, "nobody can tell them from a thing"
    joined = [film.show(waving(t)) for t in range(60)]
    assert min(share for share, _ in joined[20:]) > 0.95 and max(room for _, room in joined) < 5


# -- the camera -----------------------------------------------------------------------------------
class Camera:
    """A cv2.VideoCapture of a film. ``raw`` pictures are JPEGs."""

    def __init__(self, picture, raw=True, pictures=10**6):
        self.picture, self.raw, self.left, self.number, self.open = picture, raw, pictures, 0, True

    def isOpened(self):  # noqa: N802
        return self.open

    def read(self):
        time.sleep(1 / 60)
        if self.number >= self.left or not self.open:
            return False, None
        self.number += 1
        picture = self.picture(self.number)
        return True, cv2.imencode(".jpg", picture)[1].reshape(1, -1) if self.raw else picture

    def release(self):
        self.open = False


def wait_for(condition, seconds=20):
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


def open_camera(camera, **options):
    papers, shown = [np.zeros((), PICTURE) for _ in range(4)], []
    turn = iter(range(10**6))
    return PlayerCamera(camera, lambda: papers[next(turn) % 4], lambda **facts: shown.append(facts), gray=(160, 90), small=(320, 240), **options), shown


def test_the_player_camera_shows_people_and_tells_where_they_are():
    film, before = Film(), threading.active_count()
    camera, shown = open_camera(Camera(lambda t: film.picture(waving(t, x=200))[0]))
    assert wait_for(lambda: shown and shown[-1]["place"])
    ok, view = camera.read()
    assert ok and view.gray.shape == (90, 160) and view.picture is None, "color pictures cost time, so nobody gets them unasked"
    assert wait_for(lambda: np.count_nonzero(camera.read()[1].people > 127) > SOMEBODY)
    ok, view = camera.read()
    assert np.median(np.nonzero(view.people > 127)[1]) > 0.55 * SMALL_W, "like in a mirror"
    assert view.stamp <= shown[-1]["stamp"] and shown[-1]["flip"]
    camera.wanted = time.monotonic()
    assert wait_for(lambda: camera.read()[1].picture is not None)
    camera._framing.update = lambda _people, _now: Part(0.1, 0.2, 0.5)
    assert wait_for(lambda: camera.read()[1].part == Part(0.4, 0.2, 0.5)) and shown[-1]["part"] == Part(0.1, 0.2, 0.5), "both mean the same place"
    camera.release()
    assert not camera.capture.open and not camera.isOpened()
    assert threading.active_count() == before
    assert camera.read() == (False, None)


def test_a_camera_that_goes_away_ends_the_player_camera():
    film = Film()
    camera, _ = open_camera(Camera(lambda t: film.picture()[0], pictures=5))
    assert wait_for(lambda: not camera.isOpened())
    camera.release()
    while camera.read()[0]:
        pass                                 # the last picture is still good


def test_nobody_is_cut_out_of_another_picture():
    """Somebody walks fast. Where the display shows them is where they are in this very picture, not in the one before."""
    film, paper, off = Film(), np.zeros((), PICTURE), []
    wall = cv2.cvtColor(film.room, cv2.COLOR_BGR2YCrCb)[..., 0].astype(np.int16)

    def show(place, part, flip, **facts):
        if place:
            assert all(map(np.array_equal, facts["cells"], cells(paper["edges"], flip, part.size))), "and only these places are drawn"
            there, cut = (np.nonzero(mask > 127) for mask in (small(np.uint8(np.abs(paper["light"] - wall) > 30) * 255), camera._cutout.people))
            if len(there[1]) > SOMEBODY and len(cut[1]) > SOMEBODY:
                off.append(abs(np.median(there[1]) - np.median(cut[1])))

    def picture(t):
        return film.picture(waving(t, x=100 + abs(440 - 8 * t % 880)))[0]

    camera = PlayerCamera(Camera(picture), lambda: paper, show, gray=(160, 90), small=(320, 240))
    assert wait_for(lambda: len(off) > 60)
    camera.release()
    assert np.median(off[20:]) < 1.5 and np.percentile(off[20:], 95) < 4, "in places of the small picture. The next picture is at least 1.6 away"


def test_a_camera_may_need_a_while_for_its_first_picture(monkeypatch):
    film, begin, ready = Film(), time.monotonic(), threading.Event()
    source = Camera(lambda t: film.picture()[0])
    read = source.read
    monkeypatch.setattr(source, "read", lambda: (time.sleep(max(0, begin + 2.5 - time.monotonic())), read())[1])

    class Slow(Cutout):
        def find(self, planes):
            ready.wait(10)
            return super().find(planes)

    camera, _ = open_camera(source, engine=Slow)
    assert camera.read() == (False, None) and camera.alive, "whoever waits can do something else in between"
    assert camera.read() == (False, None) and camera.alive, "a picture has come, and is still worked on"
    ready.set()
    assert wait_for(lambda: camera.read()[0], 5)
    monkeypatch.setattr(source, "read", lambda: (time.sleep(4), (True, None))[1])
    assert wait_for(lambda: not camera.read()[0], 8)
    assert camera.isOpened() and not camera.alive, "it has stopped without a word"
    camera.release()
    # Whoever does not want to wait any longer does not take the camera away from the one who still reads from it.
    begin = time.monotonic() + 1
    source = Camera(lambda t: film.picture()[0])
    monkeypatch.setattr(source, "read", lambda: (time.sleep(3), (source.open, None))[1])
    camera, _ = open_camera(source)
    camera.release()
    assert source.open and wait_for(lambda: not source.open, 5)


def test_damaged_pictures_are_left_out(monkeypatch):
    good = cv2.imencode(".jpg", living_room())[1].reshape(1, -1)
    bad = np.zeros((1, 500), np.uint8)
    source = Camera(None)
    monkeypatch.setattr(source, "read", lambda: (time.sleep(0.02), (True, bad if (number := next(turn)) < 40 and number % 2 else good))[1])
    turn = iter(range(10**6))
    camera, shown = open_camera(source)
    assert wait_for(lambda: next(turn) > 80 and len(shown) > 3)
    assert camera.isOpened()
    camera.release()


def test_without_an_engine_nobody_is_shown_and_somebody_hears_why():
    def engine():
        raise CutoutError("no engine")

    film = Film()
    camera, shown = open_camera(Camera(lambda t: film.picture(waving(t))[0]), engine=engine)
    ok, view = camera.read()
    assert wait_for(lambda: camera.problem) == "no engine"
    assert ok and view.people is None and not shown, "the room stays hidden"
    camera.release()


# -- what counts as a touch -----------------------------------------------------------------------
class Pipe:
    """The end of a pipe that hands everything to the studio at once."""

    def __init__(self, bridge):
        self.bridge = bridge

    def send(self, message):
        kind, value = message
        self.bridge._receive(kind, dict(value) if isinstance(value, dict) else value)


def test_only_people_touch_things_and_the_switch_shows_the_room(studio, monkeypatch):
    film, opened = Film(), []

    def picture(t):
        """Somebody waves on the left, and a curtain moves on the right."""
        image = film.picture(waving(t, x=200, tall=280))[0]
        across = round(520 + 60 * np.sin(t / 5))
        image[40:300, across:across + 60] = (40, 40, 160)
        return image

    def open_capture(_cam_id, _exposure=None, size=(320, 240), raw=False):
        opened.append((size, raw))
        return Camera(picture, raw)

    monkeypatch.setattr(vision, "_open_v4l_capture", open_capture)
    monkeypatch.setattr(vision, "discover_cameras", lambda *_args, **_options: [{"id": "drawn", "label": "drawn", "path": "none"}])
    studio.apply({"view_mode": "mirror"})
    studio.player_cam_id = studio.screen_cam_id = "drawn"
    bridge = VisionProcess(studio)
    worker = _WorkerState(bridge._shared, Pipe(bridge))

    def settings():
        with worker.lock:
            for name in SETTINGS:
                setattr(worker, name, getattr(studio, name, None))

    def touched(pictures, least=0):
        """Where something was touched in so many pictures, as shares of the width. A busy computer needs more of them for the ``least``."""
        places, seen, deadline = [], 0, time.monotonic() + 20
        while seen < pictures or len(places) < least:
            assert time.monotonic() < deadline, f"only {seen} pictures with {len(places)} touches"
            with worker.lock:
                news = worker.last_tracking_ts != touched.last
                touched.last = worker.last_tracking_ts
                if news:
                    worker.publish()
            if news:
                seen += 1
                places += [blob.x / vision.SCREEN_W for blob in studio.latest_blobs]
            time.sleep(0.002)
        return np.array(places)

    touched.last = 0.0
    settings()
    worker.scene_id = "koi_pond"
    engine = vision.VisionEngine(worker)
    engine.start()
    try:
        assert wait_for(lambda: studio.latest_people is not None and studio.latest_people.place is not None)
        touched(15)
        # In the mirror they are on the right, and the curtain on the left.
        assert touched(60, least=10).min() > 0.4
        assert studio.latest_mirror_rgb is None, "the picture of the room does not even leave the camera process"
        assert engine.capture_camera_jpeg("drawn").startswith(b"\xff\xd8"), "whoever aims the camera sees everything"
        studio.apply({"behind": "room"})
        settings()
        assert wait_for(lambda: touched(1) is not None and studio.latest_mirror_rgb is not None)
        touched(15)
        assert (touched(60, least=10) < 0.4).any(), "without the cutout nobody can tell a curtain from a person"
        assert opened == [((WIDE, HIGH), True), ((320, 240), False)]
    finally:
        worker.running = False
        engine.join(5)
    assert not engine.is_alive()


class Gone(Camera):
    """Sends its last picture, and then somebody pulls it out. Linux may take a while until it says so, and only then others can have it."""

    def __init__(self, picture, raw, silent=0.0):
        super().__init__(picture, raw, pictures=90)
        self.silent, self.held = silent, True

    def read(self):
        found = super().read()
        if not found[0]:
            time.sleep(self.silent)
        return found

    def release(self):
        super().release()
        self.held = False


@pytest.mark.parametrize("fault, openings", [
    ("the camera fails for a moment", ["gone", "works"]),
    ("somebody pulls out the camera and puts it back later", ["gone", "missing", "missing", "missing", "works"]),
    ("the camera is pulled out and Linux says so late", ["gone late", "works"]),
    ("another app has the camera", ["missing", "empty", "missing", "works"]),
    ("the network fails", ["works", "works"]),
])
def test_people_come_back_after(studio, monkeypatch, fault, openings):
    film, opened, looks, find, left = Film(), [], iter(range(10**6)), Cutout.find, iter(openings)
    known = []

    def open_capture(_cam_id, _exposure=None, size=(320, 240), raw=False):
        if any(camera.held for camera in known):        # the camera process itself still has it
            how = "missing"
        else:
            how = next(left)
        if how == "missing":
            return SimpleNamespace(isOpened=lambda: False, read=lambda: (False, None), release=lambda: None)
        picture = lambda t: film.picture(waving(t))[0]  # noqa: E731
        if how.startswith("gone"):
            known.append(Gone(picture, raw, 4.0 if "late" in how else 0.0))
        if how in ("gone", "gone late", "works"):
            opened.append(time.monotonic())
        return known[-1] if how.startswith("gone") else Camera(picture, raw, pictures=0 if how == "empty" else 10**6)

    def look(engine, planes):
        if "network" in fault and next(looks) == 30:
            raise RuntimeError("the network fails")
        return find(engine, planes)

    monkeypatch.setattr(Cutout, "find", look)
    monkeypatch.setattr(vision, "_open_v4l_capture", open_capture)
    monkeypatch.setattr(vision, "discover_cameras", lambda *_args, **_options: [{"id": "drawn", "label": "drawn", "path": "none"}])
    studio.apply({"view_mode": "mirror"})
    studio.player_cam_id = studio.screen_cam_id = "drawn"
    bridge = VisionProcess(studio)
    worker = _WorkerState(bridge._shared, Pipe(bridge))
    for name in SETTINGS:
        setattr(worker, name, getattr(studio, name, None))
    worker.scene_id = "koi_pond"
    engine = vision.VisionEngine(worker)
    engine.start()
    try:
        for times in range(1, 1 + len([how for how in openings if how not in ("missing", "empty")])):
            assert wait_for(lambda: len(opened) == times)  # noqa: B023
            assert wait_for(lambda: studio.latest_people is not None and studio.latest_people.place and studio.latest_people.stamp > opened[-1])
    finally:
        worker.running = False
        engine.join(5)
    assert not engine.is_alive() and not [thread.name for thread in threading.enumerate() if thread.name in ("player camera", "cut out people")]


@pytest.mark.parametrize("flip", [False, True])
def test_the_camera_process_works_out_what_people_hide_and_the_game_only_takes_it(studio, monkeypatch, flip):
    film, sent = Film(), []
    bridge = VisionProcess(studio)
    worker = _WorkerState(bridge._shared, SimpleNamespace(send=sent.append))
    bodies, x, y = Bodies(), *np.meshgrid(np.arange(8, 1280, 16), np.arange(8, 720, 16))
    for t in range(12):
        paper = worker.paper()
        place = film.engine.look(split(film.picture(waving(t, x=150 + 20 * t))[0]), paper)
        ready = film.engine.cells(paper["edges"], flip, 0.7)
        worker.show_people(place=place, part=Part(0.1, 0.2, 0.7), stamp=5.0 + t, flip=flip, levels=(0.0, 1.0, 1.0), calm=1.0, cells=ready)
    alone, before = Bodies(), None
    with monkeypatch.context() as patch:
        patch.setattr("motion_games.bodies.survey", lambda *_args: pytest.fail("the game has no time for that"))
        for kind, value in sent[-8:]:                   # the last four pictures are still there
            bridge._receive(kind, dict(value))
            bodies.see(studio.latest_people)
            if kind == "people":                        # they are on the display before anybody knows what they hide
                assert before is None or np.array_equal(bodies.far(x, y), before)
            before = bodies.far(x, y).copy()
    people = studio.latest_people
    alone.see(People(people.picture, people.place, people.stamp, flip=flip, part=people.part))
    assert alone.here and np.array_equal(alone.mask, bodies.mask) and np.array_equal(alone.far(x, y), before)
    for name in ("_far", "_way_x", "_way_y"):
        own, ready = getattr(alone, name), getattr(bodies, name)
        assert np.allclose(own, ready, atol=1e-5) and ready.flags.aligned, "a Raspberry Pi is slow with numbers at odd places"
    for ready, own in zip(people.cells, cells(people.picture["edges"], flip, 0.7), strict=True):
        assert np.array_equal(ready, own)


def test_simulated_players_have_a_hand_where_they_touch():
    high, low = (vision.MotionBlob(x, y, 58, 240, 0, 0, 0) for x, y in ((300, 150), (900, 600)))
    picture, mask = mirrored([high, low])
    for blob in high, low:
        assert mask[blob.y // 2, blob.x // 2] == 255 and picture[blob.y // 2, blob.x // 2].tolist() == list(SKIN)


def test_simulated_players_are_cut_out_too(studio):
    studio.apply({"view_mode": "mirror"})
    simulation = SimulatedVision(studio, 2)
    simulation.start()
    assert wait_for(lambda: studio.latest_people is not None)
    studio.running = False
    simulation.join(2)
    assert studio.latest_people.place and studio.latest_people.picture["edges"][..., 0].max() == 255
    assert studio.latest_mirror_rgb.shape == (135, 240, 3)


# -- the picture ----------------------------------------------------------------------------------
def people_at(x, stamp=1.0, flip=False):
    """Somebody in bright red in front of a bright green room."""
    picture, mask = np.full((HIGH, WIDE, 3), (20, 230, 20), np.uint8), np.zeros((HIGH, WIDE), np.uint8)
    figure(np.zeros_like(picture), mask, x, 350, 300)
    picture[mask > 0] = (30, 30, 220)
    people = SimulatedVision.cut_out(picture, mask, stamp)
    people.flip = flip
    return people, mask


def draw(gfx, people, color=(40, 60, 140), alone=True):
    if alone:  # nobody was there before
        gfx.mirror(People(people.picture, None, 0.0), 1.0)
    gfx.ren.clear()
    gfx.rect(0, 0, 1280, 720, color)
    gfx.mirror(people, 1.0)
    image = gfx.ren.screenshot()
    gfx.ren.present()
    return cv2.resize(image, (WIDE, HIGH), interpolation=cv2.INTER_AREA).astype(int)


@pytest.mark.parametrize("flip", [False, True])
def test_the_scene_is_behind_the_players_and_their_room_is_not(gfx, flip):
    people, mask = people_at(220, stamp=2.0 + flip, flip=flip)
    image = draw(gfx, people)
    if flip:
        mask = mask[:, ::-1]
    inside, outside = cv2.erode(mask, np.ones((9, 9))) > 0, cv2.dilate(mask, np.ones((41, 41))) == 0
    assert (image[inside][:, 0] > 150).all() and (image[inside][:, 1:] < 100).all()
    assert np.abs(image[outside] - (40, 60, 140)).max() < 12
    assert (image[:, :, 1] - image[:, :, 0].clip(60) < 60).all(), "no green edge"
    # The shadow falls on the scene, close to them.
    close = (cv2.dilate(mask, np.ones((25, 25))) > 0) & (cv2.dilate(mask, np.ones((7, 7))) == 0)
    assert image[close].sum(axis=1).min() < 0.85 * sum((40, 60, 140))
    # A light line goes around them. It is as wide as two points here, wherever the edge is exactly.
    lightest = cv2.dilate(image.min(axis=2).astype(np.uint8), np.ones((3, 3)))
    edge = (mask > 0) & (cv2.erode(mask, np.ones((3, 3))) < 255)
    assert np.percentile(lightest[edge], 20) > 130


@pytest.mark.parametrize(("flip", "size"), [(False, 1.0), (True, 1.0), (False, 0.625), (True, 0.8)])
def test_only_the_places_that_hold_somebody_are_drawn_and_nothing_of_them_is_missing(gfx, flip, size):
    film, everywhere = Film(), [np.array([[0, 0, 1, 1]], np.float32)] * 2
    for t in range(12):
        film.show(waving(t, x=150), waving(t, x=520, hands=((620, 20), (520, 100))))
    # The hardest case is a mask with something faint in many places.
    faint, rng = film.paper.copy(), np.random.default_rng(5)
    some = rng.random((SMALL_H, SMALL_W)) < 0.02
    faint["edges"][..., 0][some], faint["edges"][..., 1][some] = 200, rng.integers(60, 200, int(some.sum()))
    for number, paper in enumerate((film.paper, faint)):
        people = People(paper, film.place, 40.0 + 2 * number, flip=flip, part=Part((1 - size) / 2, 1 - size, size))
        seen = [draw(gfx, people, (250, 250, 250))]  # so bright that even a faint shadow can be seen
        people.cells, people.stamp = everywhere, people.stamp + 1
        seen.append(draw(gfx, people, (250, 250, 250)))
        assert np.abs(seen[0] - seen[1]).max() <= 2
        assert seen[0].std() > 20
        if number == 0:
            alone, around = (float(np.prod(some[:, 2:] - some[:, :2], axis=1).sum()) for some in cells(paper["edges"], flip, size))
            assert alone < 0.4 and alone < around < 0.6, "the chip has no time for the rest"


def test_a_fast_hand_has_the_color_of_the_person_and_not_of_the_wall(gfx):
    """In the camera picture it is a thin veil, half hand and half wall."""
    wall, red, mask = (20, 230, 20), np.array((30, 30, 220)), np.zeros((HIGH, WIDE), np.uint8)
    figure(np.zeros((HIGH, WIDE, 3), np.uint8), mask, 220, 350, 300)
    share = cv2.blur(mask.astype(np.float32) / 255, (25, 1))
    picture = (wall * (1 - share[..., None]) + red * share[..., None]).astype(np.uint8)
    people = SimulatedVision.cut_out(picture, (share * 255).astype(np.uint8), 60.0)
    light, red_part, blue_part = cv2.cvtColor(np.full((1, 1, 3), wall, np.uint8), cv2.COLOR_BGR2YCrCb)[0, 0].tolist()
    people.picture["room"][...] = light, blue_part, red_part, 255
    veil = draw(gfx, people)[(share > 0.5) & (share < 0.75)]
    assert np.median(veil[:, 0]) > 215 and np.median(veil[:, 1]) < 125


def pieces(gfx, film, stamp):
    """How large each piece of the people is that the display shows, in points of the camera picture, the largest one first."""
    gfx.mirror(People(film.paper, None, 0.0), 1.0)
    gfx.mirror(People(film.paper, film.place, stamp), 1.0)
    gfx.ren.present()
    seen = []
    for tone in (0, 255):       # what lets both through is nobody
        gfx.ren.clear((tone, tone, tone, 255))
        gfx.ren.quad(gfx.players.bare.tex, 640, 360, 1280, 720)
        seen.append(gfx.ren.screenshot().astype(int))
        gfx.ren.present()
    there = cv2.resize((255 - (seen[1] - seen[0]).mean(axis=2)).astype(np.uint8), (WIDE, HIGH), interpolation=cv2.INTER_AREA) > 127
    return sorted(cv2.connectedComponentsWithStats(there.astype(np.uint8), connectivity=8)[2][1:, 4].tolist(), reverse=True)


@pytest.mark.parametrize(("joint", "long"), [("gray", 5), ("nothing", 24)])
def test_a_hand_is_not_in_the_air_beside_its_sleeve(gfx, joint, long):
    """A blue sleeve and a hand that blur into each other are as gray as the wall, only darker, which looks like a shadow. And of the wrist
    of a fast arm nothing at all is left. The hand was apart in 12 and in 14 of 14 pictures."""
    film, apart, fine = Film(plain_wall()), [], 16
    for t in range(24):
        picture, mask = film.room.copy(), np.zeros((HIGH, WIDE), np.uint8)
        figure(picture, mask, 300, 350, 300, ((195, 150 + 20 * np.sin(t / 5)), (300, 170)))
        angle = 0.35 * np.sin(t / 4) - 0.25
        shoulder, before, sleeve, behind, hand = (tuple(int(v * fine) for v in (330 + d * np.cos(angle), 140 + d * np.sin(angle))) for d in (0, 99, 105, 111, 117 + long))
        cv2.line(picture, shoulder, sleeve, CLOTHES[0][0], 16, cv2.LINE_AA, 4)
        if joint == "gray":
            blurred = cv2.line(np.zeros_like(mask), before, behind, 255, 16, cv2.LINE_AA, 4) > 127
            picture[blurred] = film.room[blurred] * 0.8
        cv2.circle(picture, hand, 13 * fine, SKIN, -1, cv2.LINE_AA, 4)
        film.taken += 1
        film.place = film.engine.look(split(cv2.convertScaleAbs(cv2.add(cv2.blur(picture, (3, 3)).astype(np.float32), film.noise[t % 5]))), film.paper)
        if t >= 10:
            apart.append(len([size for size in pieces(gfx, film, 100.0 + t) if size > 80]) > 1)
    assert sum(apart) <= 3


def test_people_from_a_dim_room_get_the_whole_range_from_dark_to_bright(gfx):
    film = Film()
    for t in range(40):
        film.show(waving(t), light=0.45)
    black, factor, _ = film.engine.levels
    assert factor > 1.3
    people, mask = people_at(220, stamp=70.0)
    people.picture["light"][...] = 90
    people.picture["colors"][...] = 128
    dim = draw(gfx, people)[mask > 250].mean()
    people.levels, people.stamp = (black, factor, 1.0), 71.0
    assert draw(gfx, people)[mask > 250].mean() > 1.2 * dim


def test_the_next_people_take_the_place_of_the_last_ones_when_they_are_finished(gfx):
    (first, _), (second, _) = people_at(160, stamp=20.0), people_at(480, stamp=21.0)

    def reds(people, **how):
        red = draw(gfx, people, **how)[..., 0] > 150
        return int(red[:, :WIDE // 2].sum()), int(red[:, WIDE // 2:].sum())

    left, nothing = reds(first)
    assert left > 9000 and nothing < 50
    left, nothing = reds(second, alone=False)
    assert left > 9000 and nothing < 50, "half of the work is done, and nobody sees that"
    nothing, right = reds(second, alone=False)
    assert right > 9000 and nothing < 50


@pytest.mark.parametrize("flip", [False, True])
def test_a_hand_touches_what_it_covers_on_the_display(gfx, flip):
    """The display and the tracking show the same part of the camera picture at the same place."""
    people, mask = people_at(220, stamp=30.0 + flip, flip=flip)
    people.part = Part(0.12, 0.31, 0.625)
    shown = draw(gfx, people)[..., 0] > 150
    part, seen = (people.part.mirrored(), mask[:, ::-1].copy()) if flip else (people.part, mask)
    # The small picture that the tracking uses, in the size of the camera picture.
    touched = cv2.resize(part.cut(cv2.resize(seen, (160, 90), interpolation=cv2.INTER_AREA), 160, 90), (WIDE, HIGH)) > 127
    assert shown.sum() > 2 * (mask > 0).sum() * 0.9, "they are larger"
    assert (shown & touched).sum() > 0.93 * (shown | touched).sum()


# -- the part of the camera picture that the display shows ----------------------------------------------------
class Stage:
    """Players in front of a camera, 15 pictures a second, and the part of them that the display shows."""

    def __init__(self):
        self.framing, self.now, self.parts, self.cut = Framing(), 0.0, [], []

    def play(self, seconds, *players):
        """``players`` are functions of the time that say where somebody is. Returns the last part."""
        for _ in range(round(seconds * 15)):
            self.now += 1 / 15
            mask = np.zeros((HIGH, WIDE), np.uint8)
            for player in players:
                figure(np.zeros((HIGH, WIDE, 3), np.uint8), mask, **player(self.now * 30))
            part = self.framing.update(small(mask), self.now)
            self.parts.append(part)
            self.cut.append(1 - part.cut(mask, WIDE, HIGH).mean() * part.size**2 / max(1e-6, mask.mean()))
        return part


class Views:
    """The tracking of the mirror view, picture by picture, without a camera and without a clock."""

    def __init__(self, studio, part):
        studio.apply({"view_mode": "mirror"})
        self.studio, self.part, self.now, self.field = studio, part, 100.0, Field()
        self.next, self.done, self.view = threading.Semaphore(0), threading.Semaphore(0), None
        self.alive, self.wanted, self.problem, self.first = True, 0.0, "", True
        engine = vision.VisionEngine(studio)

        def open_camera(camera, exposure, cutting, _flip):
            engine.active_cam_id, engine.active_exposure, engine.cutting = camera, exposure, cutting
            return self

        engine._open = open_camera
        studio.running = True
        threading.Thread(target=engine.run, daemon=True).start()

    def isOpened(self):  # noqa: N802
        return True

    def release(self):
        pass

    def read(self):
        if not self.first:
            self.done.release()
        self.first = False
        self.next.acquire()
        return True, self.view

    def show(self, x, feet, tall, hand):
        """Somebody holds a hand there. Returns what the games feel."""
        picture, mask = living_room().copy(), np.zeros((HIGH, WIDE), np.uint8)
        figure(picture, mask, x, feet, tall, (None, hand))
        self.now += 1 / 15
        gray = cv2.resize(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_LINEAR)
        self.view = View(self.now, cv2.flip(gray, 1), cv2.flip(small(mask), 1), self.part.mirrored())
        self.next.release()
        assert self.done.acquire(timeout=20)
        self.field.update(self.studio.latest_mask, self.studio.latest_flow, 1 / 15)
        return self.field, self.studio.latest_blobs

    def on_the_display(self, x, y):
        """Where the display shows a point of the camera picture (see ``Mirror.draw``)."""
        part = self.part.mirrored()
        return (1 - x / WIDE - part.left) / part.size * 1280, (y / HIGH - part.top) / part.size * 720


def far(t, x=300, **more):
    return waving(t, x=x, tall=165, feet=300, **more)


def test_players_fill_the_display_and_it_stays_calm_while_they_dance():
    stage = Stage()
    part = stage.play(4, far)
    assert part.size == pytest.approx(1 / CLOSEST, abs=0.02), "somebody far away is shown as large as the camera picture allows"
    settled = len(stage.parts)
    stage.play(20, far)
    ways = [abs(a.left - b.left) + abs(a.top - b.top) + abs(a.size - b.size) for a, b in zip(stage.parts[settled:], stage.parts[settled + 1:], strict=False)]
    assert sum(ways) < 0.15 and max(stage.cut[settled:]) < 0.02
    assert stage.play(12, lambda t: waving(t, tall=330)) == WHOLE, "whoever is close already fills it"


def test_the_part_makes_room_for_whoever_comes_or_walks_away():
    stage = Stage()
    stage.play(4, far)
    begin = len(stage.parts)
    stage.play(4, lambda t: far(t, x=300 + min(240, (t - 120) * 2)))
    assert max(stage.cut[begin:]) < 0.12 and stage.cut[-1] < 0.02, "it follows a step aside"
    stage = Stage()
    stage.play(4, far)
    stage.play(4, far, lambda t: far(t, x=560))
    assert stage.cut[-1] < 0.02, "both are there"
    stage.play(10, far)
    assert stage.parts[-1].size == pytest.approx(1 / CLOSEST, abs=0.05), "and closer again"
    assert stage.play(10) == WHOLE


def test_the_display_stays_calm_with_what_the_engine_really_sees():
    """Its masks tremble and lose a hand now and then. That must not move the picture, or everybody gets dizzy."""
    film, framing, now, parts = Film(), Framing(), 0.0, []
    for t in range(16 * 15):
        dancer = far(2 * t + 8, x=300 + 25 * np.sin(t / 11), hands=((230 + 30 * np.sin(t / 3), 190 - 50 * np.cos(t / 4)), None)) if t > 15 else None
        film.show(*filter(None, (dancer,)))
        now += 1 / 15
        parts.append(framing.update(film.engine.people, now))
    settled = parts[7 * 15:]
    assert settled[-1].size < 0.75, "somebody that far away is enlarged"
    steps = [max(abs(a.left - b.left), abs(a.top - b.top), abs(a.size - b.size)) for a, b in zip(settled, settled[1:], strict=False)]
    assert max(steps) < 0.02 and np.count_nonzero(steps) < 0.25 * len(steps), "it stands still nearly all the time"


@pytest.mark.parametrize("zoom", [1.0, 1.6])
def test_a_hand_touches_exactly_the_place_where_the_display_shows_it(studio, zoom):
    """The whole way from the camera picture to the field that the games ask, also while the picture is enlarged."""
    view = Views(studio, WHOLE if zoom == 1 else Part(0.2, 0.3, 1 / zoom))
    away, near, hits, felt = [], [], [], []
    for t in range(60):
        hand = 262 + 12 * np.sin(t / 2), 165 + 35 * np.cos(t / 2)  # within the reach of the arm
        field, blobs = view.show(200, 340, 230, hand)
        if t < 20:
            continue
        x, y = view.on_the_display(*hand)
        found = field.occupied * (np.hypot(*(np.mgrid[:90, :160] * 8 + 4 - np.array([y, x])[:, None, None])) < 200 * zoom)
        rows, columns = np.nonzero(found > 0.5)
        assert len(rows), "the hand moves, so it touches"
        away.append(np.hypot(columns * 8 + 4 - x, rows * 8 + 4 - y).min())
        hits.append(float(field.hit(x, y, 40)) > 0.5)
        felt.append((-35 * 7.5 * np.sin(t / 2) * 2 * zoom, field.flow[int(y // 8) - 3:int(y // 8) + 4, int(x // 8) - 3:int(x // 8) + 4, 1].mean()))
        if blobs:
            near.append(min(np.hypot(blob.x - x, blob.y - y) for blob in blobs))
    # The hand is as bright as the wall, and only its color tells them apart.
    assert np.median(away) < 8 and np.percentile(away, 85) < 25 and np.mean(hits) > 0.8
    assert len(near) > 30 and np.median(near) < 60 * zoom
    really, seen = np.array(felt).T
    assert (really * seen).sum() / (really**2).sum() > 0.25, "what it pushes moves with it, also where all is larger"


def test_a_glimpse_at_the_border_or_somebody_who_crouches_moves_nothing():
    stage = Stage()
    part = stage.play(5, far)
    left, high = int((part.left * WIDE) * SMALL_W / WIDE), int((part.top + part.size / 2) * SMALL_H)
    for t in range(150):
        mask = np.zeros((HIGH, WIDE), np.uint8)
        figure(np.zeros((HIGH, WIDE, 3), np.uint8), mask, **far(t))
        mask = small(mask)
        if t % 25 == 0:
            mask[high - 4:high + 4, max(0, left - 6):left + 40] = 255  # an arm that the engine sees in one picture only
        stage.now += 1 / 15
        assert stage.framing.update(mask, stage.now) == part
    stage = Stage()
    part = stage.play(5, lambda t: waving(t, tall=260, feet=340))
    assert stage.play(8, lambda t: waving(t, tall=150, feet=340)) == part


def test_there_is_room_for_the_arms_before_somebody_stretches_them():
    stage, how = Stage(), {"feet": 300, "tall": 165}
    assert stage.play(5, lambda _: {"x": 120, **how}, lambda _: {"x": 480, **how}).size < 0.9
    begin = len(stage.parts)
    stage.play(1, lambda _: {"x": 120, "hands": ((60, 168), None), **how}, lambda _: {"x": 480, "hands": (None, (540, 168)), **how})
    assert max(stage.cut[begin:]) < 0.01


def test_raised_hands_stay_in_the_picture_with_air_above_them():
    """Whoever has been shown large raises both hands. They are what people play with."""
    for tall, feet in (165, 300), (220, 330), (270, 350):
        stage, how, top = Stage(), {"x": 300, "feet": feet, "tall": tall}, feet - 1.1 * tall
        stage.play(9, lambda _, how=how: how)
        begin, hands = len(stage.parts), {"hands": ((300 - 0.12 * tall, top), (300 + 0.12 * tall, top))}
        stage.play(3, lambda _, how=how | hands: how)
        air = [(top / HIGH - part.top) / part.size for part in stage.parts[begin:]]
        assert max(stage.cut[begin:]) < 0.003 and min(air) > 0.05


@pytest.mark.parametrize("many", [1, 2, 3, 10, 101])
def test_the_share_of_a_few_numbers_is_the_same_as_with_numpy(many):
    values = np.random.default_rng(many).normal(0, 9, many).tolist()
    for share in (0.0, 0.1, 0.5, 0.93, 1.0):
        assert among(values, share) == pytest.approx(np.percentile(values, 100 * share))


def test_the_part_glides():
    stage = Stage()
    stage.play(5, far)
    steps = [abs(a.left - b.left) + abs(a.top - b.top) + abs(a.size - b.size) for a, b in zip(stage.parts, stage.parts[1:], strict=False)]
    assert sum(steps) > 0.4 and max(steps) < 0.25 * sum(steps)


def test_nobody_and_nothing_known_leave_the_scene_alone(gfx):
    people, _ = people_at(220, stamp=9.0)
    people.place = None
    assert np.abs(draw(gfx, people) - (40, 60, 140)).max() < 4


class Quiet:
    enabled = music_on = True
    volume = 1.0

    def __getattr__(self, _name):
        return lambda *_args, **_options: None


class Mirror:
    """The show in the mirror view, with a clock of its own."""

    def __init__(self, gfx, studio, scene):
        studio.apply({"view_mode": "mirror", "autoplay": False})
        studio.open_scene(scene)
        self.studio, self.show, self.gfx = studio, Show(studio, gfx, Quiet()), gfx
        self.now, self.people, self.notes = self.show._started, None, []
        note = self.show.messages._note
        self.show.messages._note = lambda text, *rest: (self.notes.append(text), note(text, *rest))

    def run(self, seconds):
        """Whether it has said how to join in the meantime."""
        self.notes.clear()
        for _ in range(round(seconds * 30)):
            self.now += 1 / 30
            studio = self.studio
            studio.latest_cam_ts = studio.last_tracking_ts = self.now
            if self.people is not None:
                self.people.stamp = self.now
            studio.latest_people = self.people
            self.show.frame(1 / 30, self.now)
            self.gfx.ren.present()
        return "Wave to join" in self.notes


def test_the_room_is_only_there_if_an_operator_wants_it(gfx, studio):
    mirror = Mirror(gfx, studio, "koi_pond")
    mirror.people, _ = people_at(300)
    mirror.run(1)
    assert mirror.show.room.mirror is mirror.people
    studio.latest_mirror_rgb = np.full((135, 240, 3), 200, np.uint8)
    mirror.people.stamp -= GONE + 0.1
    assert mirror.show._players(mirror.now) is None, "a camera that is gone leaves no picture behind"
    studio.latest_people = None
    assert mirror.show._players(mirror.now) is None, "and not the room either"
    studio.apply({"behind": "room"})
    assert mirror.show._players(mirror.now) is studio.latest_mirror_rgb


def test_whoever_does_not_see_themselves_learns_how(gfx, studio):
    mirror = Mirror(gfx, studio, "koi_pond")
    mirror.people = People(np.zeros((), PICTURE), None, 0.0)
    assert not mirror.run(UNSEEN - 0.5)
    assert mirror.run(4)
    mirror.run(5)
    assert not mirror.run(10), "the room may just as well be empty"
    assert mirror.run(4)
    mirror.people, _ = people_at(300)
    assert not mirror.run(5), "somebody is there"
    # Without the engine nobody appears, however much they wave.
    mirror.people = None
    assert not mirror.run(8)
    # A game that waits for players says it in its own words, and whoever wants no hints gets none.
    mirror.people = People(np.zeros((), PICTURE), None, 0.0)
    studio.open_scene("balloon_party")
    mirror.run(1)
    mirror.show.scene.phase = "wait"
    assert not mirror.run(8)
    studio.open_scene("koi_pond")
    studio.apply({"minimal_hud": True})
    assert not mirror.run(10)


def test_whoever_sees_themselves_is_not_covered_by_the_name_of_the_game(gfx, studio):
    mirror = Mirror(gfx, studio, "balloon_party")
    mirror.people, _ = people_at(320)
    mirror.run(1)
    assert mirror.show.scene.phase == "wait"
    mirror.show.scene.draw = lambda room: mirror.show.scene.background(mirror.show.scene.bg, room)  # without the balloons
    mirror.run(0.2)
    mirror.show.frame(1 / 30, mirror.now)
    face_and_body = gfx.ren.screenshot()[120:420, 630:650].astype(int)
    assert (face_and_body[..., 0] > face_and_body[..., 1] + 80).all()


def test_a_camera_that_wakes_up_for_the_mirror_is_not_reported_as_missing(gfx, studio, monkeypatch):
    """With everything that the camera process does: it opens another camera, or the same one in another way, and that takes a while."""
    film, slow, plugged = Film(), [0], [True]

    def open_capture(_cam_id, _exposure=None, size=(320, 240), raw=False):
        time.sleep(slow[0])
        source = Camera(lambda t: film.picture()[0], raw)
        source.open = plugged[0]
        opened.append(source)
        return source

    opened = []
    monkeypatch.setattr(vision, "_open_v4l_capture", open_capture)
    studio.detected_cameras = [{"id": name, "label": name, "port": "", "place": name, "path": "none"} for name in ("wall", "room")]
    studio.apply({"view_mode": "wall", "autoplay": False})
    studio.screen_cam_id, studio.player_cam_id = "wall", "wall"
    show, bridge = Show(studio, gfx, Quiet()), VisionProcess(studio)
    show.open("koi_pond")
    show._started -= 60                      # what is allowed after the start of the program is over
    worker = _WorkerState(bridge._shared, Pipe(bridge))

    def missing(seconds, until=lambda: False):
        """Whether the display says that no picture comes: {True}, {False}, or both one after the other."""
        for name in SETTINGS:
            setattr(worker, name, getattr(studio, name, None))
        said, end = set(), time.monotonic() + seconds
        while time.monotonic() < end and not until():
            with worker.lock:
                if missing.last != worker.news():
                    missing.last = worker.news()
                    worker.publish()
            show._look(1 / 60, time.monotonic())
            said.add("Check its cable" in studio.problem)
            time.sleep(0.005)
        return said

    def there():
        return time.monotonic() - studio.latest_cam_ts < 0.5

    missing.last = None
    engine = vision.VisionEngine(worker)
    engine.start()
    try:
        assert missing(10, there) == {False} and there()
        for change in ({"view_mode": "mirror"}, {"behind": "room"}, {"behind": "game"}, {"view_mode": "wall"}):
            slow[0], before = 1.0, len(opened)
            studio.apply(change)
            assert missing(0.8) == {False} and not there(), change
            assert missing(10, there) == {False} and there() and len(opened) == before + 1, change
        slow[0] = 0
        plugged[0] = opened[-1].open = False
        missing(1)
        assert missing(1.5) == {True}, "somebody has pulled the plug"
        slow[0], plugged[0], studio.player_cam_id = 3, True, "room"
        studio.apply({"view_mode": "mirror"})
        missing(1)
        assert missing(1) == {False} and not there(), "the other one is still there and wakes up"
    finally:
        worker.running = False
        engine.join(5)
    assert not engine.is_alive()


def test_an_operator_chooses_what_is_behind_the_players(studio):
    assert studio.behind == "game", "without any step"
    studio.apply({"behind": "room"})
    assert studio.behind == "room"
    studio.apply({"behind": "nothing"})
    assert studio.behind == studio.status(admin=True)["behind"] == "room"
    studio.cutout_problem = "no engine"
    assert studio.status(admin=True)["cutout_problem"] == "no engine"
