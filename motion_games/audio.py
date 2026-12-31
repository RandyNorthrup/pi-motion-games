"""Plays the sounds and music in ``assets/audio`` (made by scripts/build_audio.py)."""

import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pygame

log = logging.getLogger(__name__)

AUDIO_DIR = Path(__file__).resolve().parent / "assets" / "audio"
RATE, BUFFER, VOICES = 44100, 1024, 24
REPEAT = 0.045          # seconds before the same sound may start again
MUSIC_LEVEL = 0.42
FADE = 0.7
PATIENCE = 4.0         # seconds for another process to try an output. It has to start Python and pygame first
TRY = f"import os, pygame; pygame.mixer.init({RATE}, -16, 2, {BUFFER}); os._exit(0)"


class SoundEngine:
    """Everything here is quick to call: files load in the background, music is streamed."""

    def __init__(self, enabled=True):
        self.enabled, self.music_on, self.volume = enabled, True, 0.8
        self._sounds, self._last = {}, {}
        self._wanted = self._playing = ""
        self._resume_at = 0.0
        self.available = self._open()
        if self.available:
            threading.Thread(target=self._load, daemon=True, name="sounds").start()

    @staticmethod
    def _outputs():
        """The ways to the loudspeakers, the best one first. None is what SDL would choose by itself."""
        wanted = os.environ.get("SDL_AUDIODRIVER")
        # On Linux SDL might choose PipeWire by itself, and that way needs a look first.
        usual = ("alsa", "pulseaudio", "pipewire") if sys.platform.startswith("linux") else (None,)
        return list(dict.fromkeys((*((wanted,) if wanted else ()), *usual)))

    @staticmethod
    def _answers(driver):
        """Whether this way can be opened without waiting for ever.

        The PipeWire driver of SDL 2 waits without end for an output that takes no sound, when it opens and again when it
        closes, and nothing can stop it then. So another process tries it first.
        """
        if driver != "pipewire":
            return True
        try:
            return subprocess.run([sys.executable, "-c", TRY], env={**os.environ, "SDL_AUDIODRIVER": driver}, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, timeout=PATIENCE, check=False).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    @classmethod
    def _open(cls):
        """Take the configured output, else whichever one works."""
        for name in ("SDL_AUDIO_DEVICE_APP_NAME", "SDL_AUDIO_DEVICE_STREAM_NAME"):
            os.environ.setdefault(name, "Motion Games")  # so a mixer does not call it "python3"
        for driver in cls._outputs():
            if not cls._answers(driver):
                log.info("audio output %s: it does not answer", driver)
                continue
            if driver:
                os.environ["SDL_AUDIODRIVER"] = driver
            else:
                os.environ.pop("SDL_AUDIODRIVER", None)
            try:
                pygame.mixer.quit()
                pygame.mixer.init(RATE, -16, 2, BUFFER)
                pygame.mixer.set_num_channels(VOICES)
                return True
            except pygame.error as error:
                log.info("audio output %s: %s", driver or "default", error)
        log.warning("no audio output, playing without sound")
        return False

    def _load(self):
        for path in sorted(AUDIO_DIR.glob("*.ogg")):
            if not path.stem.startswith("music_"):
                try:
                    self._sounds[path.stem] = pygame.mixer.Sound(str(path))
                except pygame.error as error:
                    log.warning("cannot load %s: %s", path.name, error)

    # -- effects -----------------------------------------------------------------
    def play(self, name, volume=1.0):
        sound = self._sounds.get(name)
        now = time.monotonic()
        if sound is None or not self.enabled or now - self._last.get(name, 0.0) < REPEAT:
            return
        self._last[name] = now
        channel = sound.play()
        if channel is not None:
            channel.set_volume(max(0.0, min(1.0, volume)) * self.volume)

    def play_chime(self, index):
        self.play(f"chime_{int(index) % 8}")

    def play_note(self, index):
        self.play(f"note_{int(index) % 10}")

    # -- music -------------------------------------------------------------------
    def music(self, name):
        """Name of the loop that should play, "" for none. Changes fade."""
        self._wanted = name

    def update(self):
        """Call once per frame."""
        if not self.available:
            return
        wanted = self._wanted if self.enabled and self.music_on else ""
        now = time.monotonic()
        if wanted != self._playing and self._playing:
            pygame.mixer.music.fadeout(int(FADE * 1000))
            self._playing, self._resume_at = "", now + FADE + 0.05
        elif wanted != self._playing and now >= self._resume_at:
            self._playing = wanted
            try:
                pygame.mixer.music.load(str(AUDIO_DIR / f"music_{wanted}.ogg"))
                pygame.mixer.music.play(-1, fade_ms=int(FADE * 1000))
            except pygame.error as error:
                log.warning("cannot play music %s: %s", wanted, error)
        level = MUSIC_LEVEL * self.volume
        if self._playing and abs(pygame.mixer.music.get_volume() - level) > 0.02:
            pygame.mixer.music.set_volume(level)
