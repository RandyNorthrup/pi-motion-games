"""What the studio itself draws on top of a scene: messages, the pause sign and how to connect."""

import time

import numpy as np

from .auth import load_wifi_info
from .engine.render import Texture
from .gfx import GOLD, INK, WHITE
from .qr_util import build_wifi_qr_payload, make_qr_matrix
from .vision import SCREEN_H as H, SCREEN_W as W

NIGHT = (24, 14, 58)
SOFT = (206, 198, 240)


def portal_address(wifi):
    return wifi["portal_url"] if wifi.get("ap_enabled") else wifi["eth_url"]


def other_way(wifi):
    """(network, address) for phones that are not in the hotspot, or nothing if there is no such way."""
    addresses = wifi.get("addresses") if wifi.get("ap_enabled") else None
    return (wifi.get("wifi") or "the same network", addresses[0].replace("http://", "")) if addresses else None


def same_network(wifi):
    """What a phone needs while there is no hotspot."""
    return f"Your phone has to be in the same Wi-Fi: {wifi['wifi']}" if wifi.get("wifi") else "Your phone has to be in the same network."


def code_texture(ren, text):
    """The QR code of a text, one pixel for each of its squares. None without the qrcode package."""
    modules = make_qr_matrix(text)
    if modules is None:
        return None
    gray = np.where(modules, 24, 255).astype(np.uint8)
    return Texture.from_array(ren, np.repeat(gray[:, :, None], 3, axis=2), smooth=False)


class ConnectCard:
    """The two codes that bring a phone to the controls, or one while there is no hotspot."""

    LOOK = 2.0  # seconds between two looks at the network, while the card is shown

    def __init__(self, gfx):
        self.gfx = gfx
        self.wifi, self.address, self.codes, self._looked = None, "", [], -1e9
        self.picture, self.shown = None, None

    def _look(self):
        """The hotspot comes and goes, and so do the codes."""
        now = time.monotonic()
        if now - self._looked < self.LOOK:
            return
        self._looked, wifi = now, load_wifi_info()
        if wifi != self.wifi:
            self.wifi, self.address, self.shown = wifi, portal_address(wifi), None
            texts = [build_wifi_qr_payload(wifi["ssid"], wifi.get("password", ""))] if wifi.get("ap_enabled") else []
            self.codes = [code_texture(self.gfx.ren, text) for text in (*texts, self.address)]

    def draw(self, first_password=""):
        self._look()
        ren = self.gfx.ren
        if self.shown != first_password:
            # The card may stay for hours. As one finished picture it hardly costs the scene behind it anything.
            self.picture, self.shown = self.picture or ren.target(W, H), first_password
            ren.draw_to(self.picture, (0, 0, 0, 0))
            self._paint(first_password)
            ren.draw_to(None)
        w, h = 1020, 640  # the plate and its shadow
        ren.quad(self.picture.tex, W / 2, H / 2, w, h, uv=(0.5 - w / W / 2, 0.5 - h / H / 2, 0.5 + w / W / 2, 0.5 + h / H / 2))

    def _paint(self, first_password):
        gfx = self.gfx
        gfx.plate(W / 2, H / 2, 980, 600, NIGHT, 1.0, 56)
        gfx.text("Control the studio with your phone", W / 2, 112, 48, GOLD, fit=880)
        hotspot, password, other = len(self.codes) == 2, self.wifi.get("password", ""), other_way(self.wifi)
        page = "Open the controls", self.address.replace("http://", ""), f"In {other[0]}: {other[1]}" if other else ""
        steps = (("1. Join the Wi-Fi", self.wifi["ssid"], f"Password: {password}" if password else ""), ("2. " + page[0], *page[1:])) if hotspot else (page,)
        for x, code, (title, line, detail) in zip((W / 2 - 230, W / 2 + 230) if hotspot else (W / 2,), self.codes, steps, strict=True):
            gfx.text(title, x, 176, 34)
            gfx.plate(x, 342, 270, 270, WHITE, 1.0, 26)
            if code is not None:
                gfx.draw(code, x, 342, 250, 250)
            gfx.text(line, x, 506, 32, edge=None, fit=420)
            if detail:
                gfx.text(detail, x, 546, 28, SOFT, edge=None, fit=420)
        if not hotspot:
            gfx.text(same_network(self.wifi), W / 2, 546, 28, SOFT, edge=None, fit=880)
        if first_password:
            gfx.text(f"First admin password: {first_password}", W / 2, 600, 34, GOLD, edge=None, fit=880)
        elif hotspot:
            gfx.text("The controls open by themselves after joining.", W / 2, 600, 28, SOFT, edge=None, fit=880)


class Messages:
    """Short notes for whoever operates the studio."""

    PROBLEM_SECONDS, PROBLEM_EVERY = 12.0, 300.0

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
