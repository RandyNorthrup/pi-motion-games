"""Which way the sound takes to the loudspeakers. Nothing is played here."""

import json
import os
from pathlib import Path

import pygame
import pytest

from motion_games.audio import SoundEngine

NAMES = ("SDL_AUDIO_DEVICE_APP_NAME", "SDL_AUDIO_DEVICE_STREAM_NAME")


@pytest.fixture()
def tried(monkeypatch, tmp_path):
    """Every way that is tried, in turn. Those in ``broken`` do not work. PipeWire runs where its socket is in the folder of the session."""
    class Tried(list):
        broken, folder = (), tmp_path

    found = Tried()

    def init(*_how):
        driver = os.environ.get("SDL_AUDIODRIVER")
        found.append(driver)
        if driver in found.broken:
            raise pygame.error("no such device")

    for name in ("SDL_AUDIODRIVER", *NAMES):
        monkeypatch.setenv(name, "")      # so that everything is as before after the test
        monkeypatch.delenv(name)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(pygame.mixer, "init", init)
    monkeypatch.setattr(pygame.mixer, "quit", lambda: None)
    monkeypatch.setattr(pygame.mixer, "set_num_channels", lambda _count: None)
    return found


def test_the_sound_goes_to_pipewire_where_that_runs(tried):
    """SDL lists all devices every five seconds with ALSA, and pictures come late on a Raspberry Pi 3."""
    (tried.folder / "pipewire-0").touch()
    assert SoundEngine._open() and tried == ["pipewire"]
    assert {os.environ[name] for name in NAMES} == {"Motion Games"}, "a mixer shows this name"


def test_everything_else_comes_after_it_and_without_it_nothing_changes(tried):
    tried.broken = ("pipewire", None)
    (tried.folder / "pipewire-0").touch()
    assert SoundEngine._open() and tried == ["pipewire", None, "alsa"]
    (tried.folder / "pipewire-0").unlink()
    tried.clear()
    os.environ.pop("SDL_AUDIODRIVER", None)
    tried.broken = ()
    assert SoundEngine._open() and tried == [None], "SDL chooses by itself"


def test_whoever_sets_a_way_decides(tried, monkeypatch):
    (tried.folder / "pipewire-0").touch()
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    assert SoundEngine._open() and tried == ["dummy"]


def test_pi_home_does_not_set_one():
    """What stands there would go first, and it said ALSA for a long time."""
    entry = json.loads((Path(__file__).resolve().parents[1] / "pi-home.json").read_text(encoding="utf-8"))
    assert "SDL_AUDIODRIVER" not in entry.get("environment", {})
