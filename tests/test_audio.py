"""Which way the sound takes to the loudspeakers. Nothing is played here."""

import os
import subprocess
import sys
import time

import pygame
import pytest

from motion_games import audio
from motion_games.audio import SoundEngine

NAMES = ("SDL_AUDIO_DEVICE_APP_NAME", "SDL_AUDIO_DEVICE_STREAM_NAME")


@pytest.fixture()
def tried(monkeypatch):
    """Every way that is tried on Linux, in turn. Those in ``broken`` do not work."""
    class Tried(list):
        broken = ()

    found = Tried()

    def init(*_how):
        driver = os.environ.get("SDL_AUDIODRIVER")
        found.append(driver)
        if driver in found.broken:
            raise pygame.error("no such device")

    for name in ("SDL_AUDIODRIVER", *NAMES):
        monkeypatch.setenv(name, "")      # so that everything is as before after the test
        monkeypatch.delenv(name)
    monkeypatch.setattr(audio.sys, "platform", "linux")
    monkeypatch.setattr(SoundEngine, "_trial", None)
    monkeypatch.setattr(pygame.mixer, "init", init)
    monkeypatch.setattr(pygame.mixer, "quit", lambda: None)
    monkeypatch.setattr(pygame.mixer, "set_num_channels", lambda _count: None)
    return found


def test_pipewire_comes_first_and_a_mixer_shows_the_name_of_the_app(tried, monkeypatch):
    monkeypatch.setattr(audio, "TRY", "pass")
    assert SoundEngine._open() and tried == ["pipewire"]
    assert {os.environ[name] for name in NAMES} == {"Motion Games"}


def test_everything_else_comes_after_it(tried, monkeypatch):
    monkeypatch.setattr(audio, "TRY", "pass")
    tried.broken = ("pipewire", "alsa")
    assert SoundEngine._open() and tried == ["pipewire", "alsa", "pulseaudio"]


def test_whoever_sets_a_way_decides(tried, monkeypatch):
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    SoundEngine.look_ahead()
    assert SoundEngine._trial is None, "nobody has to try anything"
    assert SoundEngine._open() and tried == ["dummy"]


@pytest.mark.parametrize("what_happens", ["import time; time.sleep(60)", "raise SystemExit(1)"])
def test_an_output_that_never_answers_does_not_stop_the_game(tried, monkeypatch, what_happens):
    """SDL waits without end for a PipeWire output that takes no sound. Tried with a real one: the game hung before its first picture."""
    monkeypatch.setattr(audio, "TRY", what_happens)
    monkeypatch.setattr(audio, "PATIENCE", 1.5)
    begin = time.monotonic()
    assert SoundEngine._open() and tried == ["alsa"], "it takes the next one"
    assert time.monotonic() - begin < 10
    tried.clear()
    tried.broken = ("alsa", "pulseaudio")
    monkeypatch.setenv("SDL_AUDIODRIVER", "alsa")
    assert not SoundEngine._open() and tried == ["alsa", "pulseaudio"], "and without any it plays in silence"


def test_the_trial_runs_while_everything_else_loads(tried, monkeypatch):
    monkeypatch.setattr(audio, "TRY", "import time; time.sleep(60)")
    monkeypatch.setattr(audio, "PATIENCE", 2.0)
    SoundEngine.look_ahead()
    trial = SoundEngine._trial[1]
    SoundEngine.look_ahead()
    assert SoundEngine._trial[1] is trial, "once is enough"
    time.sleep(2.1)
    begin = time.monotonic()
    assert SoundEngine._open() and tried == ["alsa"] and time.monotonic() - begin < 1, "it had its time already"
    assert trial.poll() is not None and SoundEngine._trial is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="only the PipeWire driver waits like this")
def test_the_program_ends_although_the_sound_cannot_be_closed():
    """The home screen waits for it, and only 0 is no error there. ``sleep`` of the C library stands for SDL: Python hears nothing while it waits."""
    program = "import ctypes, pygame; from motion_games import app; app.LAST = 1; pygame.quit = lambda: ctypes.PyDLL(None).sleep(60); app.leave()"
    begin = time.monotonic()
    assert subprocess.run([sys.executable, "-c", program], timeout=40, check=False, capture_output=True).returncode == 0
    assert time.monotonic() - begin < 30
