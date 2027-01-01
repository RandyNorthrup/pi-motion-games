"""The renderer, checked by looking at the pixels it produces."""

import ast
import gc
from pathlib import Path
import re

import cv2
import numpy as np
import pygame
import pytest

from motion_games.engine import gl as G
from motion_games.engine.render import READ_H, READ_W, Texture
from motion_games.gfx import ASSETS_DIR, GfxEngine
from motion_games.overlays import ConnectCard, Messages


@pytest.fixture(autouse=True)
def no_errors(gfx):
    yield
    gfx.ren.present()
    assert gfx.ren.gl.glGetError() == 0


@pytest.fixture()
def quarters(gfx):
    """An image with four different corners."""
    pixels = np.zeros((64, 64, 3), np.uint8)
    pixels[:32, :32], pixels[:32, 32:], pixels[32:, :32], pixels[32:, 32:] = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)
    return Texture.from_array(gfx.ren, pixels, smooth=False)


def close(pixel, color, by=3):
    return np.abs(np.asarray(pixel, int) - color).max() <= by


def test_an_image_lands_where_it_should_and_the_right_way_up(gfx, quarters):
    gfx.ren.clear((10, 20, 30, 255))
    gfx.draw(quarters, 300, 200, 200, 100)
    shot = gfx.ren.screenshot()
    assert shot.shape == (720, 1280, 3)
    for (x, y), color in {(220, 170): (255, 0, 0), (380, 170): (0, 255, 0), (220, 230): (0, 0, 255), (380, 230): (255, 255, 0),
                          (195, 200): (10, 20, 30), (405, 200): (10, 20, 30), (300, 145): (10, 20, 30)}.items():
        assert close(shot[y, x], color), (x, y)


def test_a_quarter_turn_is_clockwise(gfx, quarters):
    gfx.ren.clear()
    gfx.draw(quarters, 300, 200, 200, 200, angle=np.pi / 2)
    shot = gfx.ren.screenshot()
    assert close(shot[150, 350], (255, 0, 0)) and close(shot[150, 250], (0, 0, 255))


@pytest.mark.parametrize("many", [False, True], ids=["one by one", "as arrays"])
def test_color_transparency_and_light(gfx, many):
    n = 40 if many else 1
    x, y = np.linspace(100, 1100, n), np.full(n, 300.0)
    gfx.ren.clear((100, 100, 100, 255))
    gfx.ren.sprites(gfx.white, x, y, 20, 20, color=(200, 0, 0), alpha=0.5)
    gfx.ren.sprites(gfx.white, x, y + 100, 20, 20, color=(200, 0, 0), alpha=0.5, additive=1.0)
    shot = gfx.ren.screenshot()
    assert close(shot[300, 100], (150, 50, 50)) and close(shot[400, 100], (200, 100, 100))
    assert close(shot[300, int(x[-1])], (150, 50, 50))


def test_offscreen_images_keep_row_zero_on_top(gfx, quarters):
    target = gfx.ren.target(320, 180)
    gfx.ren.clear()
    gfx.ren.draw_to(target, (0, 0, 0, 0))
    gfx.draw(quarters, 640, 360, 1280, 720)
    gfx.ren.draw_to(None)
    gfx.ren.backdrop(target)
    shot = gfx.ren.screenshot()
    for (x, y), color in {(100, 100): (255, 0, 0), (1200, 100): (0, 255, 0), (100, 600): (0, 0, 255), (1200, 600): (255, 255, 0)}.items():
        assert close(shot[y, x], color), (x, y)


def test_a_backdrop_can_cover_some_rows(gfx, quarters):
    gfx.ren.clear((9, 9, 9, 255))
    gfx.ren.backdrop(quarters, rows=(0.0, 0.25))
    shot = gfx.ren.screenshot()
    assert close(shot[100, 100], (255, 0, 0)) and close(shot[400, 100], (9, 9, 9))


def test_vision_gets_a_small_copy_of_an_earlier_frame(gfx):
    ages = []
    for level in (40, 80, 120, 160, 200):
        gfx.ren.clear((0, 0, 0, 255))
        gfx.rect(0, 0, 1280, 360, (level, level, level))
        sample = gfx.ren.sample_scene()
        if sample is not None:
            age, pixels = sample
            assert pixels.shape == (READ_H, READ_W, 4) == (90, 160, 4)
            ages.append((level, int(pixels[10, 80, 0]), int(pixels[80, 80, 0]), age))
        gfx.ren.present()
    assert ages[-1] == (200, 120, 0, 2), "the upper half was lit two frames ago"


def test_an_updated_image_shows_the_new_pixels(gfx):
    tex = Texture.from_array(gfx.ren, np.full((8, 8, 3), 50, np.uint8))
    for level in (90, 130, 170, 210):
        tex.update(np.full((8, 8, 3), level, np.uint8))
        gfx.ren.clear()
        gfx.draw(tex, 640, 360, 100, 100)
        assert close(gfx.ren.screenshot()[360, 640], (level,) * 3)
        gfx.ren.present()
    with pytest.raises(ValueError, match="size"):
        tex.update(np.zeros((9, 8, 3), np.uint8))


def test_too_many_objects_do_not_crash(gfx, caplog):
    n = 9000
    for _ in range(3):
        gfx.ren.clear()
        for _ in range(3):
            gfx.ren.sprites(gfx.white, np.zeros(n), np.zeros(n), 4, 4)
        gfx.ren.present()
    assert "too many objects" in caplog.text


def test_text_is_as_wide_as_announced_and_centered(gfx):
    for text, size in (("Whack-a-Mole", 76), ("9", 220), ("São Tomé", 40)):
        gfx.ren.clear()
        gfx.text(text, 640, 360, size, edge=(255, 255, 255))
        yy, xx = np.nonzero(gfx.ren.screenshot().max(axis=2) > 60)
        wide = xx.max() - xx.min() + 1
        assert -2 <= gfx.width(text, size) - wide <= size * 0.15, text  # there is room for the soft edge
        assert (xx.max() + xx.min()) / 2 == pytest.approx(640, abs=size * 0.08), text
        assert (yy.max() + yy.min()) / 2 == pytest.approx(360, abs=size * 0.25), text


def test_text_can_be_limited_and_aligned(gfx):
    def extent(**options):
        gfx.ren.clear()
        gfx.text("Rainbow Piano", 640, 360, 60, edge=None, **options)
        columns = np.nonzero(gfx.ren.screenshot().max(axis=(0, 2)) > 60)[0]
        return columns.min(), columns.max()

    left, right = extent(fit=150)
    assert 130 < right - left <= 152
    assert abs(extent(align=0)[0] - 640) < 6 and abs(extent(align=1)[1] - 640) < 6
    gfx.text("", 0, 0)


def test_sheet_cells_are_not_mixed_up(gfx):
    """Many cells at once, one cell, and the kept corners of a cell must look the same."""
    sheet = gfx.sheet("sport")
    x, y, cells = np.array([200.0, 500.0, 800.0] * 4), np.repeat([90.0, 270.0, 450.0, 630.0], 3), np.arange(12) % 9
    pictures = []
    for way in range(3):
        gfx.ren.clear()
        if way == 0:
            sheet.draw(cells, x, y, 160)
        elif way == 1:
            for c, px, py in zip(cells, x, y, strict=True):
                sheet.draw(c, px, py, 160)
        else:
            gfx.ren.patches(sheet.tex, 0, 0, sheet.place(cells, x, y, np.full(12, 160.0), np.zeros(12)), (255, 255, 255), 1.0)
        pictures.append(gfx.ren.screenshot().astype(int))
        gfx.ren.present()
    assert pictures[0].std() > 20
    assert np.abs(pictures[0] - pictures[1]).mean() < 0.2 and np.abs(pictures[0] - pictures[2]).mean() < 0.2


def test_unused_images_leave_graphics_memory(gfx):
    path = next((ASSETS_DIR / "bg").glob("*.jpg")).stem
    tex = gfx.backdrop(path)
    name = tex.name
    assert gfx.backdrop(path) is tex and gfx.ren.gl.glGetError() == 0
    target = gfx.ren.target(64, 64)
    gfx.ren.clear()
    gfx.ren.backdrop(tex)
    gfx.ren.present()
    del tex, target
    gc.collect()
    assert name in gfx.ren._dead
    gfx.ren.collect()
    assert not gfx.ren._dead and not gfx.ren._dead_targets


def test_a_broken_shader_says_why(gfx):
    with pytest.raises(G.GLError):
        gfx.ren.shader("precision mediump float; void main() { gl_FragColor = nonsense; }")


def test_messages_and_the_connect_card_draw(gfx, ways):
    messages, card = Messages(gfx), ConnectCard(gfx)
    for draw in (lambda: messages.draw(1.0, ("Hello", (120, 200, 255), 3.0), "The camera has moved."), messages.paused,
                 lambda: messages.curtain("Koi Pond", (90, 200, 240), 0.8), lambda: card.draw(ways()), lambda: card.draw(ways(), "ABCD-EFGHJ")):
        gfx.ren.clear()
        draw()
        assert gfx.ren.screenshot().std() > 5
        gfx.ren.present()


def read_codes(picture, columns):
    """What a phone reads in each of these parts of the picture, from left to right."""
    reader = cv2.QRCodeDetector()
    return [reader.detectAndDecode(cv2.resize(np.ascontiguousarray(picture[:, left:right]), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))[0] for left, right in columns]


def test_the_connect_card_follows_the_network(gfx, ways, monkeypatch):
    card, words, text, join = ConnectCard(gfx), [], gfx.text, "WIFI:T:WPA;S:TestNet;P:example-password;;"
    monkeypatch.setattr(gfx, "text", lambda line, *rest, **more: (words.append(line), text(line, *rest, **more)))

    def look(now, *columns):
        words.clear()
        gfx.ren.clear()
        card.draw(now)
        seen = read_codes(gfx.ren.screenshot(), columns)
        gfx.ren.present()
        return seen

    both, middle = ((250, 570), (710, 1030)), ((480, 800),)
    hotspot = ways()
    assert look(hotspot, *both) == [join, "http://192.168.4.1"] and "TestNet" in words and "192.168.4.1" in words
    assert look(hotspot, *both) == [join, "http://192.168.4.1"] and not words, "it is painted once"
    assert look(ways(addresses=["http://192.168.1.20"], wifi="Home"), (75, 395), (472, 792), (878, 1198)) == ["http://192.168.1.20", join, "http://192.168.4.1"]
    assert "Phone in Home" in words and "Any other phone" in words, "phones in the other network get a code of their own"
    assert look(ways(False, ["http://192.168.1.77"], "Home"), *middle) == ["http://192.168.1.77"], "a new address"
    assert "TestNet" not in words and "Your phone has to be in the same Wi-Fi: Home" in words
    assert look(ways(False), *middle) == [""] and "There is no network at the moment." in words and not any("192.168" in line for line in words)


def test_the_connect_card_keeps_the_pictures_of_codes_that_stay(gfx, ways):
    card = ConnectCard(gfx)
    pictures = []
    for now in ways(), ways(addresses=["http://192.168.1.20"]):
        gfx.ren.clear()
        card.draw(now)
        gfx.ren.present()
        pictures.append(card.codes)
    assert len(pictures[1]) == 3 and all(pictures[1][text] is picture for text, picture in pictures[0].items())


FUNCTIONS = "abs|ceil|clamp|cos|cross|degrees|distance|dot|exp|exp2|floor|fract|inversesqrt|length|log|log2|max|min|mix|mod|normalize|pow|radians|reflect|sign|sin|smoothstep|sqrt|step|tan"


def test_no_shader_uses_the_name_of_a_function_for_something_else():
    """Then the function is gone. Windows does not mind, but the Raspberry Pi refuses to draw anything."""
    found, wrong = 0, []
    for file in Path(ASSETS_DIR).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.search(r"gl_FragColor|gl_Position|\bvec[234]\(", node.value):
                found += 1
                wrong += [(file.name, name) for name in re.findall(rf"\b({FUNCTIONS})\b(?!\s*\()", re.sub(r"//.*", "", node.value))]
    assert found > 15 and not wrong


def test_kept_quads_look_the_same_again(gfx):
    x = np.array([200.0, 640.0, 1000.0], np.float32)

    def paint():
        gfx.ren.sprites(gfx.disc, x, x * 0.5, 120, color=(255, 120, 40), alpha=0.5)
        gfx.plate(640, 600, 400, 90)

    gfx.ren.clear()
    kept = gfx.ren.keep(paint)
    first = gfx.ren.screenshot()
    gfx.ren.clear()
    gfx.rect(0, 0, 10, 10, (0, 0, 0))
    gfx.ren.repeat(kept)
    assert np.array_equal(first, gfx.ren.screenshot())
    assert first.max() > 100


def test_the_chip_gets_the_picture_before_the_program_waits_for_the_display(gfx, monkeypatch):
    """With the display of a Raspberry Pi, ``flip`` waits first and hands over afterwards."""
    done, draw, hand_over = [], gfx.ren.gl.glDrawElements, gfx.ren.gl.glFlush
    monkeypatch.setattr(gfx.ren.gl, "glDrawElements", lambda *how: (done.append("draw"), draw(*how)))
    monkeypatch.setattr(gfx.ren.gl, "glFlush", lambda: (done.append("hand over"), hand_over()))
    monkeypatch.setattr(pygame.display, "flip", lambda: done.append("wait"))
    gfx.ren.clear()
    gfx.rect(10, 10, 50, 50, (255, 0, 0))
    gfx.ren.present()
    assert done == ["draw", "hand over", "wait"]


def test_the_arrow_of_the_system_is_gone_before_there_is_a_window(monkeypatch):
    """With an arrow that moves while the display is off, the graphics driver of the Raspberry Pi crashes in the kernel."""
    seen = []

    def stop(**_more):
        seen.append(pygame.mouse.get_visible())
        raise RuntimeError("no window here")
    monkeypatch.setattr("motion_games.gfx.Renderer", stop)
    pygame.display.init()
    pygame.mouse.set_visible(True)
    with pytest.raises(RuntimeError):
        GfxEngine(hidden=True)
    assert seen == [False]
