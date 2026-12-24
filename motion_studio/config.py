"""The settings file. Writes are atomic: pulling the plug must not lose a calibration."""

import json
import logging
import os
from pathlib import Path
import threading

log = logging.getLogger(__name__)

CONFIG_FILE = Path.home() / ".motion_studio_config.json"
_lock = threading.RLock()


def load():
    """Everything that was saved, or an empty dictionary."""
    with _lock:
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            log.warning("cannot read %s, using defaults", CONFIG_FILE)
            return {}
        return data if isinstance(data, dict) else {}


def update(**changes):
    """Save some entries and keep the rest. Returns whether that worked."""
    with _lock:
        data = load() | changes
        fresh = CONFIG_FILE.with_suffix(".new")
        try:
            with fresh.open("w", encoding="utf-8") as file:
                json.dump(data, file, indent=2)
                file.flush()
                os.fsync(file.fileno())
            fresh.replace(CONFIG_FILE)
        except OSError as error:
            log.warning("cannot save settings: %s", error)
            return False
        return True
