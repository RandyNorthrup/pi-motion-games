#!/usr/bin/env python3
"""Draw every letter of the display font into one image. Run on a workstation.

Each letter is there twice, as a dark rounded rim with a drop shadow and as the
face itself. All rims of a word are drawn before its faces, so that no letter
covers its neighbor. The faces are gray and take their color when drawn.
"""

import json
from pathlib import Path
import unicodedata

import cv2
import numpy as np
from PIL import Image
import pygame

FONTS = Path(__file__).resolve().parent.parent / "motion_studio" / "assets" / "fonts"
SIZES = 28, 36, 48, 68, 100
CHARACTERS = "".join(map(chr, range(32, 127))) + "°»×–—’éèêëáàâãäåÅçíîïñóôöõøúûüÉÖÜßæ"
WIDE = 2048


def gray(font, text):
    return pygame.surfarray.array_alpha(font.render(text, True, (255, 255, 255))).T.copy(order="C")


def trimmed(image):
    """The painted part with one empty pixel around it, and where it was."""
    if not image.any():
        return None
    ys, xs = np.nonzero(image.any(1))[0], np.nonzero(image.any(0))[0]
    y, x = ys[0], xs[0]
    return x - 1, y - 1, np.pad(image[y:ys[-1] + 1, x:xs[-1] + 1], 1)


def main():
    pygame.init()
    cells, sizes = [], {}
    for size in SIZES:
        font = pygame.font.Font(str(FONTS / "LilitaOne-Regular.ttf"), size)
        high, rim, drop = font.get_height(), max(2, round(size * 0.075)), max(1, round(size * 0.05))
        pad = rim + drop + 2
        light = 255 * (0.8 + 0.2 * np.clip(np.linspace(1.35, 0.35, high + 2 * pad), 0.45, 1.0))
        letters = {}
        for char in CHARACTERS:
            if font.metrics(char)[0] is None:
                raise SystemExit(f"the font has no {unicodedata.name(char)}")
            # A neighbor on both sides keeps parts that reach beyond the letter's own width.
            face = np.pad(gray(font, char), pad)
            wide = cv2.dilate(face, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim + 1, 2 * rim + 1)))
            wide = cv2.GaussianBlur(cv2.max(wide, np.roll(wide, drop, 0)), (3, 3), 0)
            letters[char] = [font.size(char)[0]]
            for part, tone in ((wide, None), (face, light)):
                found = trimmed(part)
                if found is None:
                    letters[char].append(None)
                    continue
                x, y, alpha = found
                shade = alpha if tone is None else np.round(alpha * tone[np.clip(np.arange(y, y + len(alpha)), 0, len(tone) - 1), None] / 255)
                # Offsets from the pen and from the middle of the line.
                place = [int(x) - pad, float(y - pad - high / 2)]
                letters[char].append(place)
                cells.append((np.dstack((shade, alpha)).astype(np.uint8), place))
        kerning = {}
        if size == SIZES[-1]:
            for a in CHARACTERS:
                for b in CHARACTERS:
                    pull = font.size(a + b)[0] - font.size(a)[0] - font.size(b)[0]
                    if pull:
                        kerning[a + b] = round(pull / size, 3)
        sizes[size] = {"rim": rim + 2, "letters": letters}

    # Tall cells first, in rows.
    x = y = row = 0
    spots = []
    for image, place in sorted(cells, key=lambda c: -len(c[0])):
        h, w = image.shape[:2]
        if x + w > WIDE:
            x, y, row = 0, y + row, 0
        spots.append((x, y, image, place))
        x, row = x + w, max(row, h)
    sheet = np.zeros((y + row, WIDE, 2), np.uint8)
    for x, y, image, place in spots:
        h, w = image.shape[:2]
        sheet[y:y + h, x:x + w] = image
        place += [w, h, x, y]
    Image.fromarray(sheet, "LA").save(FONTS / "letters.png", optimize=True)
    lines = [f'  "{size}": {json.dumps(entry, separators=(",", ":"))}' for size, entry in sizes.items()]
    text = '{\n "kerning": ' + json.dumps(kerning, separators=(",", ":")) + ',\n "sizes": {\n' + ",\n".join(lines) + "\n }\n}\n"
    (FONTS / "letters.json").write_text(text, encoding="utf-8")
    print(sheet.shape, len(kerning), "kerning pairs")


if __name__ == "__main__":
    main()
