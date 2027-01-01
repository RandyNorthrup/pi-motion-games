#!/bin/bash
# Runs the tests with the graphics that also draw on the Raspberry Pi: Linux, OpenGL ES from Mesa, and no display. The drivers of
# Windows accept shaders that Mesa refuses, so do this before anything goes to a device. On a PC with Windows it runs in WSL:
#   wsl bash scripts/check_linux.sh                         everything, about nine minutes
#   wsl bash scripts/check_linux.sh tests/test_bodies.py    what stands here goes to pytest
# It needs python3 with venv, and libEGL and libGLESv2 from Mesa. With gcc, the headers of libdrm and a graphics device it also finds
# out whether every shader fits into the chip of a Raspberry Pi 3 (tests/test_chip.py). It works in a copy and leaves the repository alone.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="${XDG_CACHE_HOME:-$HOME/.cache}/motion-games-check"
mkdir -p "$work/home" "$work/run"
chmod 700 "$work/run"
[ -x "$work/venv/bin/python" ] || python3 -m venv "$work/venv"
# The newest Python has no ready-made pygame, but it has pygame-ce, which is the same for this.
sed 's/^pygame\b/pygame-ce/' "$here/requirements.txt" > "$work/requirements.txt"
"$work/venv/bin/pip" install --quiet --disable-pip-version-check --only-binary :all: -r "$work/requirements.txt" pytest

copy="$(mktemp -d "$work/copy.XXXXXX")"
trap 'rm -rf -- "$copy"' EXIT
tar -C "$here" --exclude=__pycache__ --exclude=.git --exclude=.venv --exclude=node_modules -cf - . | tar -C "$copy" --no-same-owner -xf -
cd "$copy"

unset DISPLAY WAYLAND_DISPLAY
export HOME="$work/home" XDG_RUNTIME_DIR="$work/run" PYTHONDONTWRITEBYTECODE=1
export SDL_VIDEODRIVER=offscreen SDL_AUDIODRIVER=dummy MOTION_GAMES_NEEDS_GL=1
"$work/venv/bin/python" - <<'P'
import pygame

pygame.display.init()
for name, value in ((pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_ES), (pygame.GL_CONTEXT_MAJOR_VERSION, 2), (pygame.GL_CONTEXT_MINOR_VERSION, 0)):
    pygame.display.gl_set_attribute(name, value)
pygame.display.set_mode((64, 64), pygame.OPENGL)
from motion_games.engine import gl

context = gl.GLES2()
version = context.glGetString(0x1F02).decode()
print("graphics:", context.glGetString(gl.RENDERER).decode(), "|", version)
if "Mesa" not in version:
    raise SystemExit("This is not Mesa, so it proves nothing about the Raspberry Pi.")
P
"$work/venv/bin/python" -m pytest -q -rs -p no:cacheprovider "$@"
