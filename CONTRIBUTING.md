# Contributing

## Checks

```bash
pip install -r requirements-dev.txt
ruff check motion_games scripts tests
bandit -r motion_games -c pyproject.toml -ll
python -m pytest
```

CI runs the same. The tests draw every scene with the real renderer in a hidden window. Without OpenGL ES 2 those tests are skipped. On a Linux machine without a display, use `xvfb-run -a python -m pytest`.

Before anything goes to a device, run the tests with Mesa as well, which draws on the Raspberry Pi. It refuses shaders that the drivers of Windows accept, and its compiler for the chip of the Raspberry Pi 3 says which ones do not fit. On a PC with Windows that works in WSL, without a window:

```bash
wsl bash scripts/check_linux.sh
```

## Adding a scene

1. Write a subclass of `Scene`, or of `Game` for something with rounds and a score, in the fitting module under `motion_games/scenes/`, and add it to `SCENES` at the end of that module. The controls, the program and the tests pick it up from there. [`stage.py`](motion_games/stage.py) explains what a scene can fill in.
2. Ask `room.field` who is where. `room.blobs` holds single contacts with a velocity. Fingers and the markers of controllers are in both, so a scene works with them by itself. Four things can make it feel better:
   - `floats = True` if walking about would press everything on the way, as on a piano. Then only the button of a controller touches.
   - `gentle = True` if a touch should not have the force of a stomp or a slap.
   - `own_half = True` in a game for two teams that divides the picture.
   - `room.taps` for what should happen at once when somebody taps a place, without waiting for them to stay.
3. Put a 1280 × 720 backdrop into `assets/bg` and sprites into a sheet with [`scripts/build_art.py`](scripts/build_art.py).
4. Run `python scripts/capture_cards.py <scene>` to take its picture for the controls.

## Changing the cutout

`motion_games/cutout.c` cuts the players out of their room. Nobody should need a compiler to play, so `motion_games/lib` holds it ready to run for the Raspberry Pi and for PCs. After every change build all of them again, on any computer. A test fails if you forget it.

```bash
pip install ziglang==0.17.1
python scripts/build_cutout.py
```

## Keeping 60 frames per second

A Raspberry Pi 3 has about 16 ms for each frame, on one slow core and a small graphics chip.

- Move and draw objects as NumPy arrays with one `sheet.draw(...)`, not in a loop. Neighboring draws from one image are combined into one call.
- Reading textures is the bottleneck of the graphics chip. A full-screen picture costs almost 3 ms, one of half the size about half of that. Layer few of them, and use `gfx.backdrop(name, share)` for dim or blurred ones.
- The field only changes when the camera delivers or somebody plays by hand, about every second frame. Sample it when `room.news` is true and remember the result.
- Things that lie still can be drawn once with `ren.keep(paint)` and shown again with `ren.repeat(kept)`. If they cover much of the screen, paint them onto an offscreen backdrop, as Magic Garden does.
- Spread other expensive work over several frames.
- Try it on the device: `python3 -m motion_games.app --demo 2` there shows simulated players. The controls display the frame rate. With a camera there is a little less time for each frame, so test that as well.
