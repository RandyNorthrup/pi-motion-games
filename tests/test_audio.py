"""Which way the sound takes to the loudspeakers. Nothing is played here."""

import os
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
    monkeypatch.setattr(pygame.mixer, "init", init)
    monkeypatch.setattr(pygame.mixer, "quit", lambda: None)
    monkeypatch.setattr(pygame.mixer, "set_num_channels", lambda _count: None)
    return found


def test_alsa_comes_first_and_a_mixer_shows_the_name_of_the_app(tried):
    assert SoundEngine._open() and tried == ["alsa"]
    assert {os.environ[name] for name in NAMES} == {"Motion Games"}


def test_everything_else_comes_after_it(tried, monkeypatch):
    monkeypatch.setattr(audio, "TRY", "pass")
    tried.broken = ("alsa", "pulseaudio")
    assert SoundEngine._open() and tried == ["alsa", "pulseaudio", "pipewire"]


def test_whoever_sets_a_way_decides(tried, monkeypatch):
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    assert SoundEngine._open() and tried == ["dummy"]


@pytest.mark.parametrize("what_happens", ["import time; time.sleep(60)", "raise SystemExit(1)"])
def test_an_output_that_never_answers_does_not_stop_the_game(tried, monkeypatch, what_happens):
    """SDL waits without end for a PipeWire output that takes no sound. Tried with a real one: the game hung before its first picture."""
    monkeypatch.setattr(audio, "TRY", what_happens)
    monkeypatch.setattr(audio, "PATIENCE", 1.5)
    monkeypatch.setenv("SDL_AUDIODRIVER", "pipewire")
    begin = time.monotonic()
    assert SoundEngine._open() and tried == ["alsa"], "it takes the next one"
    assert time.monotonic() - begin < 10
    tried.clear()
    tried.broken = ("alsa", "pulseaudio")
    monkeypatch.setenv("SDL_AUDIODRIVER", "alsa")
    assert not SoundEngine._open() and "pipewire" not in tried, "and without any it plays in silence"
