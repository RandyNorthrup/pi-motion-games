"""Pink is for what people can choose, and gold for points. Both can be read from a sofa."""

from pathlib import Path
import re

from motion_games import gfx, navigation, overlays, stage
from motion_games.hands import COLORS

PACKAGE = Path(gfx.__file__).parent
LETTERS = 4.5           # how much lighter one of two colors has to be, so that text can be read


def light(color):
    parts = (part / 255 for part in color)
    return sum(share * (part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4) for share, part in zip((0.2126, 0.7152, 0.0722), parts, strict=True))


def contrast(one, other):
    low, high = sorted((light(one), light(other)))
    return (high + 0.05) / (low + 0.05)


def test_what_can_be_chosen_stands_out_and_is_no_team():
    assert contrast(gfx.PINK, navigation.NIGHT) >= LETTERS and contrast(gfx.PINK, overlays.NIGHT) >= LETTERS
    assert gfx.PINK not in COLORS and gfx.PINK not in (stage.RED, stage.BLUE, stage.GREEN, stage.GOLD)


def test_nothing_but_games_is_gold():
    for file in "navigation.py", "overlays.py", "scenes/setup.py":
        assert "GOLD" not in (PACKAGE / file).read_text(encoding="utf-8"), file


def test_the_page_for_phones_can_be_read():
    sheet = (PACKAGE / "web/portal.css").read_text(encoding="utf-8")
    colors = {name: tuple(bytes.fromhex(color)) for name, color in re.findall(r"--([\w-]+): #([0-9a-f]{6})", sheet)}
    for ground in "night", "deep", "plate", "raised":
        assert contrast(colors["pick"], colors[ground]) >= LETTERS and contrast(colors["soft"], colors[ground]) >= LETTERS
    assert colors["pick"] == gfx.PINK, "the display and the phone have the same"
    assert contrast(colors["pick"], colors["on-pick"]) >= LETTERS and "gold" not in sheet
