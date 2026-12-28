"""What the studio itself draws on top of a scene: messages, the pause sign and how to connect."""

import numpy as np

from .engine.render import Texture
from .gfx import GOLD, INK, WHITE
from .network import other_way
from .vision import SCREEN_H as H, SCREEN_W as W

NIGHT = (24, 14, 58)
SOFT = (206, 198, 240)


def same_network(wifi):
    """What a phone needs while there is no hotspot."""
    return f"Your phone has to be in the same Wi-Fi: {wifi['wifi']}" if wifi.get("wifi") else "Your phone has to be in the same network."


def bare(address):
    """As people type it."""
    return address.replace("http://", "")


def code_pictures(ren, ways, before):
    """{text: picture} of the codes, one pixel for each of their squares. Those of ``before`` stay. None without the qrcode package."""
    return {text: before[text] if text in before else _picture(ren, squares) for text, squares in ways.codes.items()}


def _picture(ren, squares):
    if squares is None:
        return None
    gray = np.where(squares, 24, 255).astype(np.uint8)
    return Texture.from_array(ren, np.repeat(gray[:, :, None], 3, axis=2), smooth=False)


class ConnectCard:
    """The codes that bring a phone to the controls. The address depends on the network of the phone: with a hotspot beside
    another network there are three, one for phones in that network and two for all others. Without a hotspot there is one."""

    def __init__(self, gfx):
        self.gfx, self.codes = gfx, {}
        self.wide, self.picture, self.shown = 980, None, None

    def draw(self, ways, first_password=""):
        ren = self.gfx.ren
        if self.shown != (ways, first_password):
            # The card may stay for hours. As one finished picture it hardly costs the scene behind it anything.
            self.picture, self.shown = self.picture or ren.target(W, H), (ways, first_password)
            self.codes, self.wide = code_pictures(ren, ways, self.codes), 1200 if ways.near else 980
            ren.draw_to(self.picture, (0, 0, 0, 0))
            self._paint(ways, first_password)
            ren.draw_to(None)
        w, h = self.wide + 40, 640  # the plate and its shadow
        ren.quad(self.picture.tex, W / 2, H / 2, w, h, uv=(0.5 - w / W / 2, 0.5 - h / H / 2, 0.5 + w / W / 2, 0.5 + h / H / 2))

    def _paint(self, ways, first_password):
        gfx = self.gfx
        gfx.plate(W / 2, H / 2, self.wide, 600, NIGHT, 1.0, 56)
        gfx.text("Control the studio with your phone", W / 2, 106, 48, GOLD, fit=880)
        if ways.near:
            self._paint_both(ways)
        elif ways.join:
            self._paint_hotspot(ways, (W / 2 - 230, W / 2 + 230))
        elif ways.page:
            self._paint_code(ways.page, W / 2, "Open the controls", bare(ways.page), same_network(ways.wifi), wide=880)
        else:
            self._paint_nothing()
        if first_password:
            gfx.text(f"First admin password: {first_password}", W / 2, 604, 34, GOLD, edge=None, fit=880)
        elif ways.join:
            gfx.text("The controls open by themselves after joining.", W / 2, 604, 28, SOFT, edge=None, fit=880)

    def _paint_both(self, ways):
        """Phones in the other network need one code, and all others the two on the right."""
        gfx, (network, address) = self.gfx, other_way(ways.wifi)
        for x, text, wide in ((235, f"Phone in {network}", 340), (835, "Any other phone", 740)):
            gfx.text(text, x, 160, 34, GOLD, fit=wide)
        gfx.rect(431, 146, 2, 414, SOFT, 0.35)
        self._paint_code(ways.near, 235, "Open the controls", address, "Nothing else is needed.")
        self._paint_hotspot(ways, (632, 1038))

    def _paint_hotspot(self, ways, places):
        wifi, password = ways.wifi, ways.wifi.get("password", "")
        self._paint_code(ways.join, places[0], "1. Join the Wi-Fi", wifi["ssid"], f"Password: {password}" if password else "")
        self._paint_code(ways.page, places[1], "2. Open the controls", bare(ways.page))

    def _paint_code(self, text, x, title, line, detail="", *, wide=370):
        gfx, code = self.gfx, self.codes[text]
        gfx.text(title, x, 200, 30, fit=wide)
        gfx.plate(x, 350, 260, 260, WHITE, 1.0, 26)
        if code is not None:
            gfx.draw(code, x, 350, 240, 240)
        gfx.text(line, x, 508, 32, edge=None, fit=wide)
        if detail:
            gfx.text(detail, x, 548, 28, SOFT, edge=None, fit=wide)

    def _paint_nothing(self):
        gfx = self.gfx
        gfx.text("There is no network at the moment.", W / 2, 300, 40, fit=880)
        for number, line in enumerate(("Connect this Raspberry Pi with a network cable or a Wi-Fi,", "or switch its hotspot on. The code then appears here.")):
            gfx.text(line, W / 2, 366 + number * 42, 30, SOFT, edge=None, fit=880)


class Messages:
    """Short notes for whoever operates the studio."""

    PROBLEM_SECONDS, PROBLEM_EVERY = 12.0, 300.0
    WAVE_SECONDS, WAVE_EVERY = 8.0, 20.0

    def __init__(self, gfx):
        self.gfx = gfx
        self._problem, self._since = "", 0.0

    def draw(self, now, toast, problem):
        text, color, until = toast
        left = until - now
        if text and left > 0:
            self._note(text, 60, color, min(1.0, left * 4))
        if problem != self._problem:
            self._problem, self._since = problem, now
        if problem and (now - self._since) % self.PROBLEM_EVERY < self.PROBLEM_SECONDS:
            self._note(problem, H - 44, (255, 150, 90), 1.0)

    def wave(self, seconds):
        """Nobody has been in the mirror for so many seconds. The line comes and goes, because the room may just as well be empty."""
        since = seconds % self.WAVE_EVERY
        if seconds > 0 and since < self.WAVE_SECONDS:
            self._note("Wave to join", H - 44, WHITE, min(1.0, since * 3, (self.WAVE_SECONDS - since) * 3))

    def _note(self, text, y, color, alpha):
        width = min(W - 60, self.gfx.width(text, 28, edge=None) + 100)
        self.gfx.plate(W / 2, y, width, 58, NIGHT, 0.92 * alpha, 29)
        self.gfx.draw(self.gfx.disc, W / 2 - width / 2 + 32, y, 18, color=color, alpha=alpha)
        self.gfx.text(text, W / 2 + 12, y, 28, edge=None, alpha=alpha, fit=width - 90)

    def paused(self):
        gfx = self.gfx
        gfx.rect(0, 0, W, H, (10, 6, 30), 0.45)
        gfx.plate(W / 2, H / 2, 420, 150, NIGHT, 0.95, 48)
        for x in (-1, 1):
            gfx.plate(W / 2 - 130 + x * 15, H / 2, 18, 64, GOLD, 1.0, 8)
        gfx.text("Paused", W / 2 + 34, H / 2, 72, GOLD)

    def curtain(self, name, accent, alpha):
        """Covers a change of scenes."""
        gfx = self.gfx
        gfx.rect(0, 0, W, H, INK, alpha)
        if name:
            gfx.text(name, W / 2, H / 2, 76, accent, alpha=alpha, fit=1100)
