"""Secure Role-Based Authentication, Signed Sessions, CSRF & Rate Limiting.

Two roles:
- 'player': 1-tap Guest access (or optional Admin-configured Player PIN).
            Restricted strictly to browsing/launching scenes, pause, reset, audio & speed.
- 'admin':  Strong password (auto-generated on first boot, stored as salted scrypt hash).
            Full access to Setup Wizard, dual-camera assignment, calibration, tuning & settings.

Zero hardcoded credentials — secrets are generated locally with `secrets` and stored with 0600 perms.
"""

from collections import deque
import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import socket
import threading
import time

AUTH_FILE = Path.home() / ".motion_games_auth.json"
WIFI_META_FILE = Path("/etc/motion_studio/wifi.json")
LOCAL_WIFI_META_FILE = Path.home() / ".motion_studio_wifi.json"

SESSION_COOKIE = "ms_session"
SESSION_TTL_SEC = 60 * 60 * 12  # 12 hours
RATE_LIMIT_WINDOW = 60.0
RATE_LIMIT_MAX_FAILS = 6


def _hash_secret(plaintext: str, salt_hex: str | None = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.scrypt(
        plaintext.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32
    )
    return salt.hex(), dk.hex()


def _verify_secret(plaintext: str, salt_hex: str, expected_hex: str) -> bool:
    if not plaintext or not salt_hex or not expected_hex:
        return False
    try:
        _, got_hex = _hash_secret(plaintext, salt_hex)
        return hmac.compare_digest(got_hex, expected_hex)
    except Exception:
        return False


def generate_readable_password() -> str:
    """Generate a strong yet easy-to-type initial Admin password (e.g., K7M9-P4X2Q)."""
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    p1 = "".join(secrets.choice(alphabet) for _ in range(4))
    p2 = "".join(secrets.choice(alphabet) for _ in range(5))
    return f"{p1}-{p2}"


def _from_pi_home() -> dict | None:
    """What Pi Home says about the network, if it has started this program and looks after the network. None if not."""
    path = os.environ.get("PI_HOME_NETWORK")
    if not path:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    data = data if isinstance(data, dict) else {"ap_enabled": False}
    addresses = [address for address in data.pop("addresses", None) or [] if isinstance(address, str)]
    # Without any other network this is the only guess, and nobody sees it while the hotspot is on.
    return {**data, "addresses": addresses, "eth_url": addresses[0] if addresses else f"http://{socket.gethostname()}.local"}


def load_wifi_info() -> dict:
    """The hotspot, if there is one, and the addresses of the controls. Pi Home may change them at any time."""
    default = {
        "ssid": os.environ.get("MS_WIFI_SSID", "MotionGames"),
        "password": os.environ.get("MS_WIFI_PASS", ""),
        "portal_url": os.environ.get("MS_PORTAL_URL", "http://192.168.4.1"),
        "eth_url": "http://192.168.88.2:8080",
        "ap_enabled": False,
        "wifi": "",         # the name of the Wi-Fi that the Raspberry Pi has joined, if anybody knows it
        "addresses": [],    # of the controls in the networks of others
    }
    managed = _from_pi_home()
    if managed is not None:
        return default | managed
    for path in (WIFI_META_FILE, LOCAL_WIFI_META_FILE):
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    default.update(data)
                    break
            except Exception:
                pass
    return default


class AuthManager:
    def __init__(self, auth_path: Path | None = None):
        self.path = auth_path or AUTH_FILE
        self.lock = threading.Lock()
        self._failures: dict[str, deque[float]] = {}
        self.first_boot_admin_password: str | None = None
        self._data = self._load_or_init()

    def _load_or_init(self) -> dict:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                # A first password that nobody has used yet may never have been read. Show a new one.
                if "signing_key" in data and "admin_hash" in data and data.get("admin_seen", True):
                    return data
            except Exception:
                pass

        # First boot: generate cryptographic signing key & initial Admin password
        initial_pw = os.environ.get("MS_ADMIN_PASSWORD") or generate_readable_password()
        salt_hex, hash_hex = _hash_secret(initial_pw)
        data = {
            "signing_key": secrets.token_hex(32),
            "admin_salt": salt_hex,
            "admin_hash": hash_hex,
            "player_pin_required": False,
            "player_pin_salt": "",
            "player_pin_hash": "",
            "admin_password_changed": False,
            "admin_seen": False,
        }
        self.first_boot_admin_password = initial_pw
        self._persist(data)
        return data

    def _persist(self, data: dict):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Written aside and then moved, so that pulling the plug cannot leave half a file.
        fresh = self.path.with_suffix(".new")
        fresh.unlink(missing_ok=True)
        with open(os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
            file.flush()
            os.fsync(file.fileno())
        fresh.replace(self.path)

    @property
    def player_pin_required(self) -> bool:
        with self.lock:
            return bool(self._data.get("player_pin_required", False))

    def is_rate_limited(self, client_ip: str) -> bool:
        now = time.monotonic()
        with self.lock:
            q = self._failures.get(client_ip)
            if not q:
                return False
            while q and (now - q[0]) > RATE_LIMIT_WINDOW:
                q.popleft()
            return len(q) >= RATE_LIMIT_MAX_FAILS

    def _record_failure(self, client_ip: str):
        now = time.monotonic()
        with self.lock:
            q = self._failures.setdefault(client_ip, deque())
            q.append(now)
            while q and (now - q[0]) > RATE_LIMIT_WINDOW:
                q.popleft()

    def _clear_failures(self, client_ip: str):
        with self.lock:
            self._failures.pop(client_ip, None)

    def authenticate_admin(self, password: str, client_ip: str) -> tuple[bool, str]:
        if self.is_rate_limited(client_ip):
            return False, "Too many failed attempts. Please wait 60 seconds."
        with self.lock:
            salt = self._data.get("admin_salt", "")
            expected = self._data.get("admin_hash", "")
        if _verify_secret(password, salt, expected):
            self._clear_failures(client_ip)
            with self.lock:
                self.first_boot_admin_password = None
                if not self._data.get("admin_seen", True):
                    self._data["admin_seen"] = True
                    self._persist(self._data)
            return True, "ok"
        self._record_failure(client_ip)
        return False, "Invalid Admin password"

    def authenticate_player(self, pin: str, client_ip: str) -> tuple[bool, str]:
        if self.is_rate_limited(client_ip):
            return False, "Too many failed attempts. Please wait 60 seconds."
        with self.lock:
            req = bool(self._data.get("player_pin_required", False))
            salt = self._data.get("player_pin_salt", "")
            expected = self._data.get("player_pin_hash", "")
        if not req:
            return True, "ok"
        if _verify_secret(pin, salt, expected):
            self._clear_failures(client_ip)
            return True, "ok"
        self._record_failure(client_ip)
        return False, "Invalid Player PIN"

    def update_admin_password(self, new_password: str) -> tuple[bool, str]:
        pw = (new_password or "").strip()
        if len(pw) < 6:
            return False, "Admin password must be at least 6 characters"
        salt_hex, hash_hex = _hash_secret(pw)
        with self.lock:
            self._data["admin_salt"] = salt_hex
            self._data["admin_hash"] = hash_hex
            self._data["admin_password_changed"] = self._data["admin_seen"] = True
            self.first_boot_admin_password = None
            self._persist(self._data)
        return True, "Admin password updated"

    def update_player_pin(self, pin: str | None) -> tuple[bool, str]:
        cleaned = (pin or "").strip()
        with self.lock:
            if not cleaned:
                self._data["player_pin_required"] = False
                self._data["player_pin_salt"] = ""
                self._data["player_pin_hash"] = ""
                self._persist(self._data)
                return True, "Player PIN cleared (1-tap Guest access enabled)"
            if len(cleaned) < 4 or len(cleaned) > 12:
                return False, "Player PIN must be 4–12 characters"
            salt_hex, hash_hex = _hash_secret(cleaned)
            self._data["player_pin_required"] = True
            self._data["player_pin_salt"] = salt_hex
            self._data["player_pin_hash"] = hash_hex
            self._persist(self._data)
        return True, "Player PIN enabled"

    def issue_session(self, role: str) -> tuple[str, str]:
        """Return (signed_cookie_token, csrf_token)."""
        csrf = secrets.token_urlsafe(24)
        payload = {
            "role": role,
            "csrf": csrf,
            "exp": int(time.time()) + SESSION_TTL_SEC,
            "jti": secrets.token_hex(8),
        }
        raw = base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":")).encode("utf-8")
        ).decode("ascii")
        with self.lock:
            key = bytes.fromhex(self._data["signing_key"])
        sig = hmac.new(key, raw.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{raw}.{sig}", csrf

    def verify_session(self, token: str | None) -> dict | None:
        if not token or "." not in token:
            return None
        try:
            raw, sig = token.split(".", 1)
            with self.lock:
                key = bytes.fromhex(self._data["signing_key"])
            expected = hmac.new(key, raw.encode("ascii"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected):
                return None
            payload = json.loads(base64.urlsafe_b64decode(raw.encode("ascii")).decode("utf-8"))
            if int(payload.get("exp", 0)) < int(time.time()):
                return None
            if payload.get("role") not in ("player", "admin"):
                return None
            return payload
        except Exception:
            return None

    def verify_csrf(self, session: dict | None, header_token: str | None) -> bool:
        if not session or not header_token:
            return False
        expected = session.get("csrf", "")
        return bool(expected) and hmac.compare_digest(expected.encode(), header_token.encode("utf-8", "replace"))
