"""QR Code generation helpers for Wi-Fi Auto-Connect & Portal URLs.

Generates crisp scannable QR matrices and PNG bytes for both:
- On-screen HDMI Connect Overlay (rendered via SDL2 GPU)
- Web Admin UI Connect / Share card
"""

from functools import lru_cache
from io import BytesIO
import numpy as np


def _escape_wifi(val: str) -> str:
    for ch in ("\\", ";", ",", ":", '"'):
        val = val.replace(ch, "\\" + ch)
    return val


def build_wifi_qr_payload(ssid: str, password: str = "") -> str:
    """Return standard Android/iOS Wi-Fi QR code string."""
    s = _escape_wifi(ssid or "MotionGames")
    if password:
        p = _escape_wifi(password)
        return f"WIFI:T:WPA;S:{s};P:{p};;"
    return f"WIFI:T:nopass;S:{s};;"


@lru_cache(maxsize=16)
def make_qr_matrix(data: str) -> np.ndarray | None:
    """Return a boolean 2D numpy array (True = black module) with 4-module quiet zone.

    A code takes a Raspberry Pi several frames, so the last ones are kept. Please do not change them.
    """
    try:
        import qrcode  # type: ignore

        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=1,
            border=3,
        )
        qr.add_data(data)
        qr.make(fit=True)
        mat = qr.get_matrix()
        return np.array(mat, dtype=bool)
    except Exception:
        return None


def make_qr_png(data: str, size_px: int = 260) -> bytes:
    """Render a crisp PNG QR code into memory (returns b'' if qrcode lib unavailable)."""
    mat = make_qr_matrix(data)
    if mat is None:
        return b""
    h, w = mat.shape
    scale = max(2, size_px // max(1, w))
    img_arr = np.where(mat, 12, 255).astype(np.uint8)
    big = np.repeat(np.repeat(img_arr, scale, axis=0), scale, axis=1)
    try:
        from PIL import Image

        im = Image.fromarray(big, mode="L").convert("RGB")
        buf = BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return buf.getvalue()
    except Exception:
        try:
            import cv2

            ok, enc = cv2.imencode(".png", big)
            return enc.tobytes() if ok else b""
        except Exception:
            return b""
