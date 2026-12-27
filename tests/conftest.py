"""Shared fixtures. Tests never touch the settings of the person who runs them."""

import os

os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from motion_games import config, hands
from motion_games.engine.gl import GLError
from motion_games.gfx import GfxEngine
from motion_games.network import Ways
from motion_games.scenes import SCENES
from motion_games.studio import Studio


@pytest.fixture(autouse=True)
def own_settings_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "studio.json")


@pytest.fixture(autouse=True)
def no_touch_screen(monkeypatch):
    """Tests run on laptops with touch screens too. The fingers in them are made up, so SDL would say that they are gone."""
    monkeypatch.setattr(hands, "screens", lambda: 0)
    monkeypatch.setattr(hands, "still_down", lambda _key: True)


@pytest.fixture()
def studio():
    return Studio(SCENES)


@pytest.fixture(scope="session")
def gfx():
    """The real renderer in a hidden window. CI sets MOTION_GAMES_NEEDS_GL, so that a lack of OpenGL ES is an error."""
    try:
        engine = GfxEngine(hidden=True, vsync=False)
    except (pygame.error, GLError, OSError) as error:
        if os.environ.get("MOTION_GAMES_NEEDS_GL"):
            raise
        pytest.skip(f"no OpenGL ES 2: {error}")
    yield engine
    pygame.quit()


@pytest.fixture()
def ways():
    """How phones get here, with a hotspot or without one, beside another network or not. Nothing of it exists."""
    def make(hotspot=True, addresses=(), wifi=""):
        return Ways.of({"ssid": "TestNet", "password": "example-password", "portal_url": "http://192.168.4.1", "ap_enabled": hotspot,
                        "addresses": list(addresses), "wifi": wifi})

    return make


@pytest.fixture()
def person():
    """Draws a round person of the given radius into an empty tracking mask."""
    def draw(x, y, radius=60):
        yy, xx = np.mgrid[:90, :160] * 8 + 4
        return ((np.hypot(xx - x, yy - y) < radius) * 255).astype(np.uint8)

    return draw
