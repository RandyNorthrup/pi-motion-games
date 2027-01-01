"""Cuts the people out of the camera picture, for the view in which the players see themselves in the game.

The work is done by cutout.c. The folder lib has it ready to run for the Raspberry Pi and for PCs. On any other computer, or
after a change to cutout.c, a C compiler builds it once. That result stays in the cache folder of the user.
"""

import contextlib
import ctypes as C
import hashlib
import logging
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import cv2
import numpy as np

from .framing import FAINT, FALLS

log = logging.getLogger(__name__)

SOURCE = Path(__file__).with_name("cutout.c")
WEIGHTS = Path(__file__).with_name("assets") / "person.bin"
LIBRARIES = Path(__file__).with_name("lib")
CACHE = Path.home() / ".cache" / "motion_games"
SUFFIX = ".dll" if sys.platform == "win32" else ".so"
FLAGS = ["-O3", "-funsafe-math-optimizations", "-fno-math-errno", "-ffinite-math-only", "-shared"]
WIDE, HIGH = 640, 360              # the camera picture on the display
SMALL_W, SMALL_H = 128, 72         # the size of the mask
SOMEBODY = 24                      # points of the small picture that make a person
# A camera picture, ready for the graphics chip: brightness, colors, and what cutout.c says about the edges and the empty room.
PICTURE = np.dtype([("light", "u1", (HIGH, WIDE)), ("colors", "u1", (HIGH // 2, WIDE // 2, 2)), ("edges", "u1", (SMALL_H, SMALL_W, 4)),
                    ("room", "u1", (SMALL_H, SMALL_W, 4)), ("detail", "u1", (HIGH, WIDE))])


class CutoutError(RuntimeError):
    """People cannot be cut out on this computer."""


def stamp():
    """Which cutout.c this is. Each library carries the stamp of the one it was built from."""
    return hashlib.sha256(SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def shipped():
    """The library for this computer that comes with the program, or None. ``scripts/build_cutout.py`` makes them."""
    wide = C.sizeof(C.c_void_p) == 8
    machine = platform.machine().lower()
    if machine.startswith(("arm", "aarch64")):  # an operating system with 32 bits may run on a kernel with 64
        kind = "aarch64" if wide else "armv7"
        if not wide:
            with contextlib.suppress(OSError):
                facts = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").split()
                if "neon" not in facts and "asimd" not in facts:
                    return None  # the first Raspberry Pi and the Zero
    elif machine in ("x86_64", "amd64") and wide:
        kind = "x86_64"
    else:
        return None
    library = LIBRARIES / f"cutout-{'windows' if sys.platform == 'win32' else sys.platform}-{kind}{SUFFIX}"
    if library.is_file() and stamp().encode() in library.read_bytes():
        return library
    return None


def _compiler():
    found = next(filter(None, map(shutil.which, ("cc", "gcc", "clang"))), None)
    usual = Path(os.environ.get("PROGRAMFILES", "C:/Program Files")) / "LLVM/bin/clang.exe"
    if not found and usual.is_file():
        found = str(usual)
    if not found:
        raise CutoutError("there is no engine for this computer. With a C compiler it builds one: sudo apt install gcc")
    return found


def build():
    """Build the library for this computer, unless that has been done before. Returns its path."""
    library = CACHE / f"cutout-{stamp()}-{platform.machine().lower()}-{8 * C.sizeof(C.c_void_p)}{SUFFIX}"
    if library.is_file():
        return library
    CACHE.mkdir(parents=True, exist_ok=True)
    fresh = library.with_name(f"{os.getpid()}-{library.name}")
    command = [_compiler(), *FLAGS, str(SOURCE), "-o", str(fresh), *([] if sys.platform == "win32" else ["-fPIC", "-fvisibility=hidden", "-lm"])]
    log.info("building %s", SOURCE.name)
    # First for exactly this processor, then for any of its kind.
    for special in (["-mcpu=native"] if platform.machine().startswith(("arm", "aarch64")) else ["-march=native"]), []:
        done = subprocess.run(command + special, capture_output=True, text=True, timeout=300, check=False)
        fresh.with_suffix(".lib").unlink(missing_ok=True)  # Windows compilers add this for other programs
        if done.returncode == 0:
            try:
                fresh.replace(library)
            except OSError:  # a virus scanner looks at it, or another program was quicker
                return library if library.is_file() else fresh
            for old in CACHE.glob(f"cutout-*{SUFFIX}"):
                if old != library:
                    with contextlib.suppress(OSError):  # another program may still use it
                        old.unlink()
            return library
    fresh.unlink(missing_ok=True)
    raise CutoutError(f"cannot build {SOURCE.name}: {done.stderr.strip()[-500:]}")


def _load():
    """The engine: the one that comes with the program, otherwise one that is built here."""
    ready = shipped()
    if ready is not None:
        try:
            return C.CDLL(str(ready))
        except OSError as error:  # for example a system with another C library
            log.info("%s does not run here: %s", ready.name, error)
    try:
        return C.CDLL(str(build()))
    except (OSError, subprocess.SubprocessError) as error:
        raise CutoutError(f"cannot load the engine: {error}") from error


# -- camera pictures ------------------------------------------------------------------------------------------
class Decoder:
    """Turns a JPEG into planes of brightness and the two colors.

    Cameras send these planes, and the graphics chip can take them as they are. Turning them into red, green and blue in
    between costs the Pi more than unpacking the whole picture.
    """

    LAYOUTS = {0: (1, 1), 1: (2, 1), 2: (2, 2), 4: (1, 2)}  # how much smaller the colors are

    def __init__(self):
        self.handle, self.planes = None, None
        for name in ("libturbojpeg.so.0",) if sys.platform != "win32" else ():
            with contextlib.suppress(OSError):
                self.library = C.CDLL(name)
                self.library.tjInitDecompress.restype = C.c_void_p
                self.library.tjDestroy.argtypes = [C.c_void_p]
                self.library.tjDecompressHeader3.argtypes = [C.c_void_p, C.c_char_p, C.c_ulong] + [C.POINTER(C.c_int)] * 4
                self.library.tjDecompressToYUVPlanes.argtypes = [C.c_void_p, C.c_char_p, C.c_ulong, C.POINTER(C.c_void_p), C.c_int, C.c_void_p, C.c_int, C.c_int]
                self.handle = self.library.tjInitDecompress()

    def __call__(self, jpeg):
        """The planes of a picture, or None if it is damaged. They change with the next one."""
        if self.handle:
            planes = self._unpack(bytes(jpeg))
            if planes is not None:
                return planes
        picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        return None if picture is None else split(picture)

    def _unpack(self, jpeg):
        w, h, kind, space = (C.c_int() for _ in range(4))
        if self.library.tjDecompressHeader3(self.handle, jpeg, len(jpeg), w, h, kind, space) or kind.value not in self.LAYOUTS:
            return None
        across, down = self.LAYOUTS[kind.value]
        w, h = w.value, h.value
        if w % 16 or h % 8 or w * h > 1920 * 1088:
            return None
        sizes = (h, w), (h // down, w // across), (h // down, w // across)
        if self.planes is None or [p.shape for p in self.planes] != list(sizes):
            self.planes = [np.empty(size, np.uint8) for size in sizes]
        places = (C.c_void_p * 3)(*(p.ctypes.data for p in self.planes))
        # A camera now and then loses the end of a picture. What is there is still good enough to be shown.
        self.library.tjDecompressToYUVPlanes(self.handle, jpeg, len(jpeg), places, w, None, h, 0)
        return self.planes

    def __del__(self):
        if getattr(self, "handle", None):
            self.library.tjDestroy(self.handle)


def split(bgr):
    """The planes of an ordinary picture."""
    light, red, blue = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb))
    half = light.shape[1] // 2, light.shape[0] // 2
    return [light, cv2.resize(blue, half, interpolation=cv2.INTER_AREA), cv2.resize(red, half, interpolation=cv2.INTER_AREA)]


def fit(planes):
    """The middle of a picture in the shape and size of the display."""
    light, blue, red = planes
    h, w = light.shape
    if (w, h) == (WIDE, HIGH):
        return planes
    high, wide = min(h, w * HIGH // WIDE), min(w, h * WIDE // HIGH)
    parts = []
    for plane, size in (light, (WIDE, HIGH)), (blue, (WIDE // 2, HIGH // 2)), (red, (WIDE // 2, HIGH // 2)):
        ph, pw = plane.shape
        top, left, ph, pw = (h - high) // 2 * ph // h, (w - wide) // 2 * pw // w, high * ph // h, wide * pw // w
        part = plane[top:top + ph, left:left + pw]
        parts.append(np.ascontiguousarray(part) if part.shape == size[::-1] else cv2.resize(part, size, interpolation=cv2.INTER_LINEAR))
    return parts


# -- people -----------------------------------------------------------------------------------------------------


class Cutout:
    """Finds the people in the pictures of one camera, one after the other."""

    def __init__(self):
        self.library = library = _load()
        library.cut_new.restype, library.cut_new.argtypes = C.c_void_p, [C.c_void_p, C.c_int]
        library.cut_free.restype = library.cut_forget.restype = None
        library.cut_free.argtypes = library.cut_forget.argtypes = [C.c_void_p]
        library.cut_find.argtypes = [C.c_void_p] * 4 + [C.c_int] * 6 + [C.c_void_p]
        library.cut_look.argtypes = [C.c_void_p] * 4 + [C.c_int] * 4 + [C.c_void_p] * 7
        library.cut_cells.restype, library.cut_cells.argtypes = None, [C.c_void_p] + [C.c_int] * 4 + [C.c_void_p] * 3
        weights = np.fromfile(WEIGHTS, "<f4")
        self.handle = library.cut_new(weights.ctypes.data, len(weights))
        if not self.handle:
            raise CutoutError("the engine does not start")
        self.people = np.zeros((SMALL_H, SMALL_W), np.uint8)  # where people are, from 0 to 255
        self.levels = 0.0, 1.0, 1.0            # what gives the people the whole range from dark to bright, see ``mirror.People``
        self.calm = 1.0                        # less than 1 if the camera picture is noisy
        self._facts = (C.c_int * 11)()
        self._part = 0, SMALL_W                # where the network looks next

    @staticmethod
    def _planes(planes):
        light, blue, red = planes
        return light.ctypes.data, blue.ctypes.data, red.ctypes.data, WIDE, HIGH, blue.shape[1], blue.shape[0]

    def find(self, planes):
        """First step: what the network says about three planes that ``fit``. May run while ``look`` works on the picture before."""
        found = np.empty((SMALL_H, SMALL_W), np.uint8)
        self.library.cut_find(self.handle, *self._planes(planes), *self._part, found.ctypes.data)
        return found

    def look(self, planes, out, found=None):
        """Second step, for the same picture. ``out`` is a ``PICTURE`` that gets everything for the display.

        Returns the part of the picture that holds people as shares: left, top, right and bottom, or None if nobody is there.
        """
        if found is None:
            found = self.find(planes)
        out["light"][...] = planes[0]
        many = self.library.cut_look(self.handle, *self._planes(planes), found.ctypes.data, out["colors"].ctypes.data, out["edges"].ctypes.data,
                                     out["room"].ctypes.data, out["detail"].ctypes.data, self.people.ctypes.data, self._facts)
        left, top, right, bottom, noise, *tones, start, wide = self._facts
        self._part = start, wide
        if many < SOMEBODY:
            return None
        if min(tones) >= 0:
            self._level(*(tone / 25500 for tone in tones))
        self.calm = 1 / max(1.0, noise / 250)
        return max(0, left - 1) / SMALL_W, max(0, top - 1) / SMALL_H, min(SMALL_W, right + 1) / SMALL_W, min(SMALL_H, bottom + 1) / SMALL_H

    def cells(self, edges, flip, size):
        """The same as ``framing.cells``, in a fifth of the time."""
        alone, around = (np.empty((SMALL_H * SMALL_W // 8, 4), np.float32) for _ in range(2))
        many = (C.c_int * 2)()
        right, down = (int(way * size * points + 0.5) for way, points in zip(FALLS, (SMALL_W, SMALL_H), strict=True))
        self.library.cut_cells(np.ascontiguousarray(edges).ctypes.data, flip, right, down, int(FAINT * 255), alone.ctypes.data, around.ctypes.data, many)
        return alone[:many[0]].copy(), around[:many[1]].copy()

    def _level(self, dark, some, middle, bright):
        """Follow slowly how dark and how bright the people are: what 3, 25, 50 and 97 percent of them stay below."""
        factor = min(1.7, max(1.0, 0.9 / max(0.1, bright - dark)))
        # Only as much black as the darkest needs: a dark face must not lose what is in it.
        black = max(0.0, min(0.6 * dark, bright - 0.92 / factor))
        some, middle = (min(0.9, max(0.08, (at - black) * factor)) for at in (some, middle))
        # Neither the middle nor the darker quarter may stay in the dark.
        goal = black, factor, min(1.0, max(0.62, min(math.log(0.46) / math.log(middle), math.log(0.27) / math.log(some))))
        self.levels = tuple(old + (new - old) * 0.08 for old, new in zip(self.levels, goal, strict=True))

    def forget(self):
        """Another camera, another room."""
        self.library.cut_forget(self.handle)

    def __del__(self):
        if getattr(self, "handle", None):
            self.library.cut_free(self.handle)
