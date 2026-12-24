#!/usr/bin/env python3
"""Build the globe and map assets from public-domain sources. Run on a workstation, not on the Pi.

    build_world.py SOURCE_DIR

SOURCE_DIR holds:
  day.jpg             NASA Blue Marble, August (world.topo.bathy.200408.3x5400x2700.jpg)
  night.jpg           NASA Black Marble 2016 (BlackMarble_2016_01deg.jpg)
  countries50.geojson Natural Earth 1:50m admin 0 countries
"""

import json
from pathlib import Path
import sys

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "motion_studio" / "assets" / "world"
GLOBE = (2048, 1024)
MAP = (1280, 720)
NORTH, SOUTH = 83.5, -57.0
WEST = -169.0  # cut the map in the Bering Strait, so that Russia stays whole
PALETTE = [(245, 176, 84), (236, 120, 110), (120, 196, 122), (250, 214, 98), (170, 140, 220), (248, 226, 184), (240, 150, 180),
           (160, 206, 96), (226, 140, 76)]


def miller(lat):
    return 1.25 * np.log(np.tan(np.pi / 4 + 0.4 * np.radians(lat)))


TOP, BOTTOM = miller(NORTH), miller(SOUTH)


def to_globe(points):
    return np.stack(((points[:, 0] + 180) / 360 * GLOBE[0], (90 - points[:, 1]) / 180 * GLOBE[1]), 1)


def to_map(points):
    x = (points[:, 0] - WEST) / 360 * MAP[0]
    y = (TOP - miller(np.clip(points[:, 1], -85, 85))) / (TOP - BOTTOM) * MAP[1]
    return np.stack((x, y), 1)


def polygons(feature):
    shape = feature["geometry"]
    for polygon in shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]:
        yield [np.asarray(ring, np.float64)[:, :2] for ring in polygon]


def rasterize(features, size, project, wrap):
    """Country number per pixel, 0 for water, drawn at four times the size."""
    scale = 4
    image = np.zeros((size[1] * scale, size[0] * scale), np.uint8)
    for number, feature in enumerate(features, 1):
        for rings in polygons(feature):
            for turn in ((0, 360) if wrap else (0,)):
                shifted = [project(ring + (turn, 0)) * scale for ring in rings]
                if shifted[0][:, 0].max() < 0 or shifted[0][:, 0].min() > size[0] * scale:
                    continue
                cv2.fillPoly(image, [np.round(r).astype(np.int32) for r in shifted], number)
    return image[scale // 2::scale, scale // 2::scale], image


def edges(large, size, width):
    """Antialiased border strength 0..1 from the oversized raster."""
    k = np.ones((width, width), np.uint8)
    line = (cv2.dilate(large, k) != cv2.erode(large, k)).astype(np.float32)
    return cv2.resize(line, size, interpolation=cv2.INTER_AREA)


def shade_land(day):
    """Relief as a soft multiplier, without the photographic color."""
    light = cv2.cvtColor(day, cv2.COLOR_BGR2GRAY).astype(np.float32)
    detail = light - cv2.GaussianBlur(light, (0, 0), 6)
    return np.clip(1 + detail / 170, 0.86, 1.14)[:, :, None]


def clouds():
    """Noise in space, sampled on the sphere, so that the map has no seam and no pinched poles."""
    rng, n = np.random.default_rng(12), 96
    f = np.sqrt(sum(a ** 2 for a in np.meshgrid(*[np.fft.fftfreq(n) * n] * 3, indexing="ij")))
    field = np.fft.ifftn(np.fft.fftn(rng.normal(size=(n, n, n))) / np.maximum(f, 3) ** 2.05).real
    field = np.pad((field - field.min()) / np.ptp(field), 1, mode="wrap").astype(np.float32)
    lon, lat = np.meshgrid(np.linspace(-np.pi, np.pi, 1024, endpoint=False), np.linspace(np.pi / 2, -np.pi / 2, 512))

    def sample(lon, lat, scale):
        at = [((v * scale * 0.5 + 0.5) % 1) * n + 0.5 for v in (np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon))]
        i = [np.floor(a).astype(int) for a in at]
        t = [a - b for a, b in zip(at, i, strict=True)]
        return sum(field[i[0] + dx, i[1] + dy, i[2] + dz] * (t[0] if dx else 1 - t[0]) * (t[1] if dy else 1 - t[1]) * (t[2] if dz else 1 - t[2])
                   for dx in (0, 1) for dy in (0, 1) for dz in (0, 1))

    swirl = sample(lon, lat, 0.5) - 0.5
    bands = 0.10 * np.cos(lat * 6) - 0.06 * np.exp(-((np.abs(lat) - 0.42) / 0.16) ** 2)  # rain belts and dry belts
    image = sample(lon + swirl * 1.7, lat + swirl * 0.9, 0.97) + bands
    low, high = np.percentile(image, (56, 97))
    return np.clip((image - low) / (high - low), 0, 1) ** 1.15


def main(source):
    OUT.mkdir(parents=True, exist_ok=True)
    features = json.loads((source / "countries50.geojson").read_text(encoding="utf-8"))["features"]
    features.sort(key=lambda f: -f["properties"]["POP_EST"])
    day = cv2.resize(cv2.imread(str(source / "day.jpg")), GLOBE, interpolation=cv2.INTER_AREA)
    night = cv2.resize(cv2.imread(str(source / "night.jpg")), (1024, 512), interpolation=cv2.INTER_AREA)

    globe_ids, large = rasterize(features, GLOBE, to_globe, wrap=False)
    land = (cv2.resize((large > 0).astype(np.float32), GLOBE, interpolation=cv2.INTER_AREA))[:, :, None]
    # A painted look: smoothed color with more saturation, clear teal water.
    paint = cv2.bilateralFilter(day, 9, 38, 9)
    hsv = cv2.cvtColor(paint, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.45 + 8, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.35 + 26, 0, 255)
    ground = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    depth = np.clip(cv2.GaussianBlur(cv2.cvtColor(day, cv2.COLOR_BGR2GRAY), (0, 0), 2).astype(np.float32) / 95, 0, 1)[:, :, None]
    water = np.array([150, 92, 22], np.float32) * (1 - depth) + np.array([214, 186, 70], np.float32) * depth
    coast = cv2.GaussianBlur(land[:, :, 0], (0, 0), 5)[:, :, None]
    water += coast * np.array([46, 52, 30], np.float32)
    globe = ground * land + water * (1 - land)
    line = edges(large, GLOBE, 3)[:, :, None] * land * 0.42
    globe = globe * (1 - line) + 250 * line
    cv2.imwrite(str(OUT / "globe_day.jpg"), np.clip(globe, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    lights = np.clip((cv2.cvtColor(night, cv2.COLOR_BGR2GRAY).astype(np.float32) - 26) * 2.1, 0, 255).astype(np.uint8)
    cv2.imwrite(str(OUT / "globe_night.jpg"), lights, [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(str(OUT / "globe_ids.png"), globe_ids)
    cv2.imwrite(str(OUT / "clouds.jpg"), (clouds() * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])

    map_ids, large = rasterize(features, MAP, to_map, wrap=True)
    # The source cuts Russia at the date line. Close that seam.
    for image, reach in ((map_ids, 2), (large, 6)):
        at = round((180 - WEST) / 360 * image.shape[1])
        left, right = image[:, at - reach], image[:, at + reach]
        image[:, at - reach:at + reach][left == right] = left[left == right][:, None]
    lon = (np.arange(MAP[0]) + 0.5) / MAP[0] * 360 + WEST
    y = TOP - (np.arange(MAP[1]) + 0.5) / MAP[1] * (TOP - BOTTOM)
    lat = np.degrees(2.5 * (np.arctan(np.exp(0.8 * y)) - np.pi / 4))
    mx, my = np.meshgrid(((lon + 180) % 360 / 360 * GLOBE[0]).astype(np.float32), ((90 - lat) / 180 * GLOBE[1]).astype(np.float32))
    relief = cv2.remap(shade_land(day), mx, my, cv2.INTER_LINEAR)
    # Neighbors never share a color: Natural Earth supplies a 9 color scheme.
    lookup = np.zeros((256, 3), np.float32)
    for number, feature in enumerate(features, 1):
        lookup[number] = PALETTE[(feature["properties"]["MAPCOLOR9"] - 1) % 9][::-1]
    color = cv2.resize(lookup[large].astype(np.uint8), MAP, interpolation=cv2.INTER_AREA).astype(np.float32)
    cover = cv2.resize((large > 0).astype(np.float32), MAP, interpolation=cv2.INTER_AREA)
    solid = color / np.maximum(cover, 0.02)[:, :, None]
    line = edges(large, MAP, 5)[:, :, None] * 0.75
    solid = solid * relief[:, :, None] * (1 - line) + 252 * line
    alpha = np.clip(cover * 255, 0, 255)
    cv2.imwrite(str(OUT / "map_land.png"), np.dstack((np.clip(solid, 0, 255), alpha)).astype(np.uint8))
    cv2.imwrite(str(OUT / "map_ids.png"), map_ids)

    countries = []
    for number, feature in enumerate(features, 1):
        p = feature["properties"]
        label = np.array([[p["LABEL_X"], p["LABEL_Y"]]], np.float64)
        if label[0, 0] < WEST:
            label[0, 0] += 360
        x, y = to_map(label)[0]
        countries.append({
            "id": number, "name": p["NAME_LONG"], "code": p["ADM0_A3"], "continent": p["CONTINENT"], "population": int(p["POP_EST"]),
            "lon": round(p["LABEL_X"], 2), "lat": round(p["LABEL_Y"], 2), "x": round(float(x), 1), "y": round(float(y), 1),
            "pixels": int((map_ids == number).sum()),
        })
    (OUT / "countries.json").write_text(json.dumps(countries, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(len(countries), "countries,", sum(c["pixels"] > 150 for c in countries), "large enough to step on")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
