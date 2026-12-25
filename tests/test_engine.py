"""The renderer, checked by looking at the pixels it produces."""

import gc

import numpy as np
import pytest

from motion_games import overlays
from motion_games.engine import gl as G
from motion_games.engine.render import READ_H, READ_W, Texture
from motion_games.gfx import ASSETS_DIR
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


def test_messages_and_the_connect_card_draw(gfx):
    messages, card = Messages(gfx), ConnectCard(gfx)
    for draw in (lambda: messages.draw(1.0, ("Hello", (120, 200, 255), 3.0), "The camera has moved."), messages.paused,
                 lambda: messages.curtain("Koi Pond", (90, 200, 240), 0.8), card.draw, lambda: card.draw("ABCD-EFGHJ")):
        gfx.ren.clear()
        draw()
        assert gfx.ren.screenshot().std() > 5
        gfx.ren.present()


def test_the_connect_card_follows_the_network(gfx, monkeypatch):
    network = {"ssid": "TestNet", "password": "example-password", "portal_url": "http://192.168.4.1", "eth_url": "http://192.168.1.20", "ap_enabled": True}
    monkeypatch.setattr(overlays, "load_wifi_info", lambda: dict(network))
    card, words, text = ConnectCard(gfx), [], gfx.text
    monkeypatch.setattr(card, "LOOK", 0.0)
    monkeypatch.setattr(gfx, "text", lambda line, *rest, **more: (words.append(line), text(line, *rest, **more)))

    def codes():
        """How many codes there are on the card."""
        words.clear()
        gfx.ren.clear()
        card.draw()
        row = gfx.ren.screenshot()[250:430].astype(int)
        gfx.ren.present()
        return sum(((part.min(2) > 250).mean() > 0.3) for part in (row[:, 310:510], row[:, 540:740], row[:, 770:970]))

    assert codes() == 2 and "TestNet" in words and "192.168.4.1" in words
    assert codes() == 2 and not words, "it is painted once"
    network |= {"wifi": "Home", "addresses": ["http://192.168.1.20"]}
    assert codes() == 2 and "In Home: 192.168.1.20" in words
    network["ap_enabled"] = False
    assert codes() == 1 and "192.168.1.20" in words and "TestNet" not in words and "Your phone has to be in the same Wi-Fi: Home" in words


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
