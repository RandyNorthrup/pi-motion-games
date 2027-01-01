"""Builds motion_games/assets/person.bin: the numbers of the network that finds people, in the order in which cutout.c reads them.

    pip install onnx onnxruntime
    python scripts/build_person.py model.onnx

The model is MediaPipe Selfie Segmentation (landscape) by Google, Apache License 2.0, as exported to ONNX in
https://huggingface.co/onnx-community/mediapipe_selfie_segmentation_landscape (onnx/model.onnx, SHA-256 below).

Also writes tests/person.npz: a drawn picture, and what the original says about it. A test compares cutout.c with that.
"""

import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np
import onnx
import onnxruntime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from motion_games.cutout import HIGH, SMALL_H, SMALL_W, WEIGHTS, WIDE, split
from motion_games.simulation import CLOTHES, figure, living_room

MODEL = "7a0adcfdb1715d3b0ff0f61486d8a181c33f4a208343a5abfccbc6540e872d24"
NET_W, NET_H = 256, 144
PARTS = (10, 72), (60, 56)               # which columns of the small picture the network looks at, apart from all of them


def weights(data):
    model = onnx.load_from_string(data)
    numbers = {tensor.name: onnx.numpy_helper.to_array(tensor) for tensor in model.graph.initializer}
    layers = [node for node in model.graph.node if node.op_type in ("Conv", "ConvTranspose")]
    return np.concatenate([numbers[name].astype("<f4").ravel() for node in layers for name in node.input[1:]])


def original(session, planes, left, wide):
    """What the original says about these columns, as ``cut_find`` puts it."""
    light, blue, red = (plane[:, left * plane.shape[1] // SMALL_W:(left + wide) * plane.shape[1] // SMALL_W] for plane in planes)
    y = cv2.resize(light, (NET_W, NET_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    u, v = (cv2.resize(plane, (SMALL_W, SMALL_H), interpolation=cv2.INTER_AREA).repeat(2, 0).repeat(2, 1).astype(np.float32) - 128 for plane in (blue, red))
    rgb = np.clip(np.floor(np.stack((y + 1.402 * v, y - 0.344 * u - 0.714 * v, y + 1.772 * u))), 0, 255) / 255
    mask = session.run(None, {session.get_inputs()[0].name: rgb[None].astype(np.float32)})[0][0, 0] * 255
    found = np.zeros((SMALL_H, SMALL_W), np.uint8)
    found[:, left:left + wide] = np.round(1 + cv2.resize(mask, (wide, SMALL_H), interpolation=cv2.INTER_AREA) * 254 / 255)
    return found


def main():
    data = Path(sys.argv[1]).read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL:
        sys.exit("This is another model.")
    weights(data).tofile(WEIGHTS)
    picture, mask = living_room().copy(), np.zeros((HIGH, WIDE), np.uint8)
    figure(picture, mask, 230, 350, 300, ((95, 150), None))
    figure(picture, mask, 440, 330, 230, (None, (490, 60)), CLOTHES[1])
    planes, session = split(picture), onnxruntime.InferenceSession(data)
    # The small picture has the size that the network wants. So nothing but the network itself makes a difference.
    small = split(cv2.resize(picture, (NET_W, NET_H), interpolation=cv2.INTER_AREA))
    np.savez_compressed(ROOT / "tests" / "person.npz", light=planes[0], blue=planes[1], red=planes[2], parts=PARTS,
                        found=np.stack([original(session, planes, *part) for part in PARTS]),
                        small_light=small[0], small_blue=small[1], small_red=small[2], small_found=original(session, small, 0, SMALL_W))


if __name__ == "__main__":
    main()
