"""The codes that bring a phone to the controls."""

import cv2
import numpy as np

from motion_studio.qr_util import build_wifi_qr_payload, make_qr_matrix, make_qr_png


def test_wifi_payload_escapes_special_characters():
    assert build_wifi_qr_payload("MotionStudio", "PASS;123:ABC") == r"WIFI:T:WPA;S:MotionStudio;P:PASS\;123\:ABC;;"


def test_code_is_square_and_can_be_read_back():
    payload = build_wifi_qr_payload("MotionStudio", "example-password")
    modules = make_qr_matrix(payload)
    assert modules.ndim == 2 and modules.shape[0] == modules.shape[1] >= 21
    png = make_qr_png(payload, 280)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    picture = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert cv2.QRCodeDetector().detectAndDecode(cv2.copyMakeBorder(picture, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255))[0] == payload
