#!/usr/bin/env python3
"""Compute the seamless noise image that several effects sample. Run on a workstation.

red: soft cloud noise, green: light caustics, blue: a second, finer noise.
"""

from pathlib import Path

import cv2
import numpy as np

SIZE = 256
OUT = Path(__file__).resolve().parent.parent / "motion_studio" / "assets" / "noise.png"


def clouds(rng, slope):
    """Noise with a power-law spectrum. The Fourier transform makes it periodic."""
    f = np.hypot(np.fft.fftfreq(SIZE)[:, None], np.fft.fftfreq(SIZE)) * SIZE
    f = np.maximum(f, 2.5)  # no single huge blob
    spectrum = np.fft.fft2(rng.normal(size=(SIZE, SIZE))) / f ** slope
    spectrum[0, 0] = 0
    image = np.fft.ifft2(spectrum).real
    order = image.argsort(axis=None).argsort().reshape(image.shape) / image.size  # even histogram
    return order


def caustics(rng):
    """The web between scattered cells, bent by noise: sunlight on a pool floor."""
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    x = x + (cv2.GaussianBlur(np.tile(clouds(rng, 2.2), (3, 3)), (0, 0), 5)[SIZE:-SIZE, SIZE:-SIZE] - 0.5) * 46
    y = y + (cv2.GaussianBlur(np.tile(clouds(rng, 2.2), (3, 3)), (0, 0), 5)[SIZE:-SIZE, SIZE:-SIZE] - 0.5) * 46
    cells = 6
    gx, gy = np.meshgrid(np.arange(cells), np.arange(cells))
    seeds = (np.stack((gx.ravel(), gy.ravel()), 1) + rng.uniform(0.1, 0.9, (cells * cells, 2))) * SIZE / cells
    dx = np.abs(x[:, :, None] - seeds[:, 0]) % SIZE
    dy = np.abs(y[:, :, None] - seeds[:, 1]) % SIZE
    d = np.sort(np.hypot(np.minimum(dx, SIZE - dx), np.minimum(dy, SIZE - dy)), axis=2)
    edge = d[:, :, 1] - d[:, :, 0]
    return np.clip(np.exp(-edge / 3.2) + 0.45 * np.exp(-edge / 11), 0, 1.2) / 1.2


if __name__ == "__main__":
    generator = np.random.default_rng(7)
    layers = clouds(generator, 1.7), caustics(generator), clouds(generator, 1.4)
    cv2.imwrite(str(OUT), (np.dstack(layers[::-1]) * 255).astype(np.uint8))
