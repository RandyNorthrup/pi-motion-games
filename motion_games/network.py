"""How phones get to the controls at this moment. The hotspot, a Wi-Fi and a cable come and go at any time."""

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import socket
import struct
import threading
import time

from .qr_util import build_wifi_qr_payload, make_qr_matrix

log = logging.getLogger(__name__)

PORT = 8080
WIFI_META_FILE = Path("/etc/motion_studio/wifi.json")   # made by the setup script. It stays also while the hotspot is off
LOCAL_WIFI_META_FILE = Path.home() / ".motion_studio_wifi.json"
LINKS = Path("/sys/class/net")
OFF = ("down", "lowerlayerdown", "notpresent")
ADDRESS_OF = 0x8915     # the question to Linux for the address of a link (SIOCGIFADDR)
LOOK = 2.5              # seconds between two looks


# -- addresses -------------------------------------------------------------------------------------
def host_of(address):
    """The 192.168.1.20 in http://192.168.1.20:8080/."""
    return address.split("//")[-1].split("/")[0].split(":")[0]


def own_address():
    """Where this computer is in the network that leads to the internet, or "" without one."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))  # an address that nobody has. This only looks up the way and sends nothing
            return probe.getsockname()[0]
        except OSError:
            return ""


def is_here(address):
    """Whether this computer has that address at the moment."""
    if not address:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.bind((address, 0))
            return True
        except (OSError, ValueError):
            return False


def links():
    """{address: whether its link is up}, as far as Linux tells. Other systems say nothing."""
    try:
        import fcntl
    except ImportError:
        return {}
    found = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        for _, name in socket.if_nameindex():
            try:
                answer = fcntl.ioctl(probe, ADDRESS_OF, struct.pack("256s", name.encode()))
                found[socket.inet_ntoa(answer[20:24])] = (LINKS / name / "operstate").read_text(encoding="ascii").strip() not in OFF
            except OSError:
                pass  # a link without an address
    return found


def works(address):
    """The address of the setup script stays when its hotspot ends, and that of a cable may stay without the cable. Then nobody gets here."""
    return is_here(address) and links().get(address, True)


# -- the network -----------------------------------------------------------------------------------
def _read(path):
    """The facts in a file, or none if it is missing or damaged."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _told(data):
    """The addresses in other networks that Pi Home knows and that are still right, the best one first."""
    addresses = data.get("addresses")
    return [address for address in addresses if isinstance(address, str)] if isinstance(addresses, list) else []


def _found(data, portal):
    """The address in another network, if nobody has told it: on the way to the internet, or the one of the setup for a cable."""
    for own in own_address(), host_of(str(data.get("eth_url", ""))):
        if own != portal and works(own):
            return [f"http://{own}:{PORT}"]
    return []


def load_wifi_info():
    """The hotspot, if it is on, and the addresses of the controls. Only what is true at this moment.

    ``addresses`` are those in the networks of others. ``wifi`` is the name of the
    first one, if it is a Wi-Fi and anybody knows it."""
    managed = os.environ.get("PI_HOME_NETWORK")     # there if Pi Home has started this program and looks after the network
    data = _read(managed) if managed else _read(WIFI_META_FILE) or _read(LOCAL_WIFI_META_FILE)
    usual = {
        "ssid": os.environ.get("MS_WIFI_SSID", "MotionGames"), "password": os.environ.get("MS_WIFI_PASS", ""),
        "portal_url": os.environ.get("MS_PORTAL_URL", "http://192.168.4.1"), "wifi": "",
    }
    wifi = {name: data[name] if isinstance(data.get(name), str) else other for name, other in usual.items()}
    portal, told = host_of(wifi["portal_url"]), _told(data) if managed else []
    here = [address for address in told if is_here(host_of(address))]
    if not here or here[0] != told[0]:
        wifi["wifi"] = ""   # the name belongs to an address that is gone
    on = bool(data.get("ap_enabled") and wifi["ssid"]) and (is_here if managed else works)(portal)
    return {**wifi, "ap_enabled": on, "addresses": here or _found({} if managed else data, portal)}


def portal_address(wifi, own=""):
    """Of the controls, or "" without any network. ``own``: the address that a phone has used to get here. That one works in its network."""
    addresses = wifi.get("addresses") or []
    ways = [wifi["portal_url"], *addresses] if wifi.get("ap_enabled") else addresses
    best = next(iter(ways), "")
    if not own or own.startswith("127.") and best:
        return best
    return next((way for way in ways if host_of(way) == own), f"http://{own}:{PORT}")


def other_way(wifi):
    """(network, address) for phones that are not in the hotspot, or nothing if there is no such way."""
    addresses = wifi.get("addresses") if wifi.get("ap_enabled") else None
    return (wifi.get("wifi") or "the same network", addresses[0].replace("http://", "")) if addresses else None


# -- the codes on the picture --------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Ways:
    """What phones can scan at one moment. A new one means that something has changed."""

    wifi: dict      # of load_wifi_info
    near: str       # the page for phones in the other network beside the hotspot, or ""
    join: str       # the text that lets a phone join the hotspot, or ""
    page: str       # the page for all others. "" without any network
    codes: dict     # {text: the squares of its code}

    @classmethod
    def of(cls, wifi):
        other = other_way(wifi)
        near = f"http://{other[1]}" if other else ""
        join = build_wifi_qr_payload(wifi["ssid"], wifi.get("password", "")) if wifi.get("ap_enabled") else ""
        page = portal_address(wifi)
        return cls(wifi, near, join, page, {text: make_qr_matrix(text) for text in (near, join, page) if text})


class Lookout(threading.Thread):
    """Looks at the network and makes the codes, so that the display loop never waits for either. Tells it in ``studio.ways``."""

    def __init__(self, studio):
        super().__init__(daemon=True, name="network")
        self.studio = studio

    def run(self):
        while self.studio.running:
            self.look()
            time.sleep(LOOK)

    def look(self):
        try:
            wifi, before = load_wifi_info(), self.studio.ways
            if before is None or wifi != before.wifi:
                self.studio.ways = Ways.of(wifi)
        except Exception:
            log.exception("cannot look at the network")
            self.studio.ways = None     # no code is better than a wrong one
