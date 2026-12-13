# Contributing to Pi 2 Motion Studio Pro

Thanks for your interest in contributing!

## Local Development Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Code Quality & Verification

Run all checks locally before opening a Pull Request (the exact same checks run in GitHub Actions CI):

```bash
ruff check motion_studio tests
ruff format --check motion_studio tests
bandit -r motion_studio -c pyproject.toml
pytest
```

## Adding a New Interactive Scene

1. Subclass `BaseScene` in the appropriate module under `motion_studio/scenes/` (`sports.py`, `arcade.py`, `pets.py`, `sandbox.py`, `zen.py`, or `creative.py`).
2. Add a crisp 1280×720 background JPEG in `motion_studio/assets/bg/` and map its key in `SCENE_THUMBS` inside `motion_studio/app.py`.
3. Register your scene class in `scene_classes` inside `motion_studio/app.py`.
4. Add a unit test in `tests/test_scenes_physics.py` verifying update/physics invariants and asset presence.
5. Keep rendering GPU-accelerated (`gfx.draw_tex`, `gfx.draw_rect`, `gfx.draw_text`) so Raspberry Pi 2 maintains 50–60 FPS.
