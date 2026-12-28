"""Builds motion_games/lib from motion_games/cutout.c: the engine that cuts out the players, for all computers at once.

    pip install ziglang==0.17.1
    python scripts/build_cutout.py

Zig brings a C compiler for every system, so this runs on any computer. Run it after each change to cutout.c. A test
compares the stamps in the libraries with the source.
"""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motion_games.cutout import FLAGS, LIBRARIES, SOURCE, stamp

# The oldest system and processor that can use each library: Raspberry Pi OS 10, and the Raspberry Pi 2 or 3.
TARGETS = {
    "cutout-linux-armv7.so": ("arm-linux-gnueabihf.2.28", "cortex_a7"),
    "cutout-linux-aarch64.so": ("aarch64-linux-gnu.2.28", "cortex_a53"),
    "cutout-linux-x86_64.so": ("x86_64-linux-gnu.2.28", "x86_64_v2"),
    "cutout-windows-x86_64.dll": ("x86_64-windows-gnu", "x86_64_v2"),
}


def main():
    LIBRARIES.mkdir(exist_ok=True)
    mark = stamp()
    with tempfile.TemporaryDirectory() as folder:
        # The same bytes on every computer: line ends as in the repository, and no path of this computer inside.
        source = Path(folder) / SOURCE.name
        source.write_bytes(SOURCE.read_bytes().replace(b"\r\n", b"\n"))
        for name, (target, processor) in TARGETS.items():
            command = [sys.executable, "-m", "ziglang", "cc", "-target", target, f"-mcpu={processor}", *FLAGS, "-fvisibility=hidden", "-s",
                       f'-DSTAMP="{mark}"', source.name, "-o", name]
            if "linux" in target:
                command += ["-fPIC", "-lm"]
            subprocess.run(command, cwd=folder, env=os.environ | {"ZIG_LOCAL_CACHE_DIR": folder}, check=True)
            data = (Path(folder) / name).read_bytes()
            (LIBRARIES / name).write_bytes(data)
            print(f"{name}: {len(data) // 1024} KB")


if __name__ == "__main__":
    main()
