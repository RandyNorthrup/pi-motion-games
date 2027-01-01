"""Every scene with the driver and the compiler of the Raspberry Pi 3, on a PC without its chip.

A shader may need more instructions or registers than that chip has. No program notices that: the driver only says so on the
error output and leaves out what the shader draws. ``no_vc4.c`` answers the driver like the kernel of a Raspberry Pi, so the
shaders are compiled for the chip. What they draw goes nowhere. Needs Linux with Mesa, see scripts/check_linux.sh.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
TOO_MUCH = """
precision mediump float; varying vec2 uv; uniform sampler2D t0;
void main() {
  vec4 a[40];
  for (int i = 0; i < 40; i++) a[i] = texture2D(t0, uv * float(i));
  vec4 all = vec4(0.0);
  for (int i = 0; i < 40; i++) for (int k = 0; k < 40; k++) all += sin(a[i] * a[k].wzyx + float(i * k));
  gl_FragColor = all;
}
"""


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    """What stands between the driver and the kernel."""
    if not sys.platform.startswith("linux") or not os.access("/dev/dri/renderD128", os.R_OK | os.W_OK):
        pytest.skip("needs Linux with a graphics device")
    if not shutil.which("gcc") or not Path("/usr/include/libdrm/vc4_drm.h").exists():
        pytest.skip("needs gcc and the headers of libdrm")
    library = tmp_path_factory.mktemp("driver") / "no_vc4.so"
    subprocess.run(["gcc", "-O1", "-shared", "-fPIC", "-I/usr/include/libdrm", "-o", library, HERE / "no_vc4.c", "-ldl"], check=True)
    return library


def draw(driver, what):
    """Run this file as a program, and return what it and the driver say."""
    result = subprocess.run([sys.executable, __file__, what], capture_output=True, text=True, timeout=600, check=False, env={
        **os.environ, "LD_PRELOAD": str(driver), "MESA_LOADER_DRIVER_OVERRIDE": "vc4", "SDL_VIDEODRIVER": "offscreen", "SDL_AUDIODRIVER": "dummy",
        "PYGAME_HIDE_SUPPORT_PROMPT": "1", "PYTHONPATH": str(HERE.parent)})
    assert result.returncode == 0, result.stderr[-2000:]
    if "VC4" not in result.stdout:
        pytest.skip("this Mesa has no driver for the Raspberry Pi 3")
    assert "all drawn" in result.stdout
    return result.stderr.strip()


def test_every_scene_fits_into_the_chip_of_a_raspberry_pi(driver):
    assert draw(driver, "scenes") == ""


def test_what_does_not_fit_is_noticed(driver):
    assert "Failed to" in draw(driver, "too much")


def main(what):
    import numpy as np

    from motion_games.cutout import HIGH, WIDE
    from motion_games.gfx import GfxEngine
    from motion_games.saver import EACH, SCENES as SAVERS, Saver
    from motion_games.scenes import SCENES
    from motion_games.simulation import SimulatedVision, figure, living_room
    from motion_games.stage import Game, Room

    class Silence:
        enabled = music_on = False
        volume = 0.0

        def __getattr__(self, _name):
            return lambda *_a, **_k: None

    gfx = GfxEngine(hidden=True, vsync=False)
    print(gfx.ren.description, flush=True)
    if what == "too much":
        gfx.ren.fullscreen(gfx.ren.shader(TOO_MUCH), gfx.white)
        gfx.ren.present()
    for name, kind in SCENES.items() if what == "scenes" else ():
        picture, mask = living_room(), np.zeros((HIGH, WIDE), np.uint8)
        figure(picture, mask, 320, 345, 280)
        for mirror in None, SimulatedVision.cut_out(picture, mask, 5.0), np.full((135, 240, 3), 90, np.uint8):
            scene, room = kind(gfx, Silence()), Room(players=2, present=9.0, view_mode="mirror" if mirror is not None else "wall", mirror=mirror)
            if isinstance(scene, Game):
                scene.start(room)
                scene.phase = "play"
            for _ in range(45):
                scene.advance(1 / 30, room)
                scene.glass.lead(1 / 30, [(640, 360, 400, 400)])
                if mirror is not None and hasattr(mirror, "stamp"):
                    mirror.stamp += 1 / 15
                gfx.ren.clear()
                scene.render(room)
                gfx.ren.present()
        print(name, flush=True)
    for number in range(len(SAVERS)) if what == "scenes" else ():
        gfx.ren.clear()
        Saver(gfx.ren, 1).draw(number * EACH + EACH / 2)
        gfx.ren.present()
    error = gfx.ren.gl.glGetError()
    print(f"all drawn, error {error}")
    return error


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
