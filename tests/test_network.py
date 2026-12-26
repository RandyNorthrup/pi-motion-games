"""How phones get here, whatever the Raspberry Pi is connected to. No test needs a network, and none of the addresses is real."""

import json
import socket
import sys
import threading
import time

import pytest

from motion_games import network
from motion_games.network import Lookout, Ways, load_wifi_info, other_way, portal_address

HOTSPOT = {"ssid": "TestNet", "password": "example-password", "portal_url": "http://192.168.4.1", "eth_url": "http://192.0.2.88:8080", "ap_enabled": True}
PORTAL = "http://192.168.4.1"


class Computer:
    """The addresses that this computer has, and what the files about the network say."""

    def __init__(self, folder):
        self.setup, self.pi_home = folder / "wifi.json", folder / "network.json"
        self.has, self.leads, self.off = set(), "", set()   # its addresses, the one to the internet, and those at a link that is down

    def write(self, file, **facts):
        file.write_text(json.dumps(facts), encoding="utf-8")


@pytest.fixture()
def computer(tmp_path, monkeypatch):
    """Without any network and without Pi Home."""
    computer = Computer(tmp_path)
    monkeypatch.delenv("PI_HOME_NETWORK", raising=False)
    monkeypatch.setattr(network, "WIFI_META_FILE", computer.setup)
    monkeypatch.setattr(network, "LOCAL_WIFI_META_FILE", tmp_path / "none.json")
    monkeypatch.setattr(network, "is_here", lambda address: address in computer.has)
    monkeypatch.setattr(network, "own_address", lambda: computer.leads)
    monkeypatch.setattr(network, "links", lambda: {address: address not in computer.off for address in computer.has})
    return computer


@pytest.fixture()
def managed(computer, monkeypatch):
    """With Pi Home, which has not said anything yet."""
    monkeypatch.setenv("PI_HOME_NETWORK", str(computer.pi_home))
    computer.write(computer.setup, **HOTSPOT | {"ssid": "Old"})     # it may still be there, and does not count any more
    return computer


# -- what is asked of the system -------------------------------------------------------------------
def test_which_addresses_are_here():
    assert network.is_here("127.0.0.1") and not network.is_here("192.0.2.1")
    assert not network.is_here("") and not network.is_here("not..a name")


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux tells")
def test_linux_tells_whether_a_link_is_up(monkeypatch, tmp_path):
    assert network.links()["127.0.0.1"]
    for name in (name for _, name in socket.if_nameindex()):
        (tmp_path / name).mkdir()
        (tmp_path / name / "operstate").write_text("down\n", encoding="ascii")
    monkeypatch.setattr(network, "LINKS", tmp_path)
    assert not network.links()["127.0.0.1"] and not network.works("127.0.0.1")


@pytest.mark.parametrize("address", ["http://192.168.1.20:8080/", "http://192.168.1.20", "192.168.1.20:8080", "192.168.1.20"])
def test_the_host_of_an_address(address):
    assert network.host_of(address) == "192.168.1.20"


# -- without Pi Home -------------------------------------------------------------------------------
def test_only_the_hotspot(computer):
    computer.write(computer.setup, **HOTSPOT)
    computer.has = {"192.168.4.1"}
    wifi = load_wifi_info()
    assert wifi["ap_enabled"] and wifi["ssid"] == "TestNet" and portal_address(wifi) == PORTAL and not other_way(wifi)


def test_a_hotspot_that_is_off_is_not_offered_although_its_file_stays(computer):
    computer.write(computer.setup, **HOTSPOT)
    computer.has, computer.leads = {"192.168.1.20"}, "192.168.1.20"
    assert not load_wifi_info()["ap_enabled"]
    computer.has, computer.off = {"192.168.1.20", "192.168.4.1"}, {"192.168.4.1"}
    wifi = load_wifi_info()
    assert not wifi["ap_enabled"] and portal_address(wifi) == "http://192.168.1.20:8080", "the setup script leaves its address behind"
    computer.off = set()
    assert load_wifi_info()["ap_enabled"]


def test_the_hotspot_beside_a_cable(computer):
    computer.write(computer.setup, **HOTSPOT)
    computer.has, computer.leads = {"192.168.1.20", "192.168.4.1"}, "192.168.1.20"
    wifi = load_wifi_info()
    assert portal_address(wifi) == PORTAL and other_way(wifi) == ("the same network", "192.168.1.20:8080")
    computer.leads = "192.168.4.1"
    assert not other_way(load_wifi_info()), "the hotspot is not another network"


def test_a_cable_without_a_router_has_the_address_of_the_setup(computer):
    computer.write(computer.setup, **HOTSPOT)
    computer.has = {"192.0.2.88"}
    assert portal_address(load_wifi_info()) == "http://192.0.2.88:8080"
    computer.off = {"192.0.2.88"}
    assert portal_address(load_wifi_info()) == "", "the cable has been pulled out"


def test_without_any_file_the_address_is_found(computer):
    computer.has, computer.leads = {"192.168.1.20"}, "192.168.1.20"
    assert portal_address(load_wifi_info()) == "http://192.168.1.20:8080"


def test_without_any_network_there_is_no_address(computer, managed):
    ways = Ways.of(load_wifi_info())
    assert (ways.near, ways.join, ways.page, ways.codes) == ("", "", "", {})


# -- with Pi Home ------------------------------------------------------------------------------------
FACTS = {"ssid": "Pi Home", "password": "EXAMPLE234", "portal_url": PORTAL, "ap_enabled": True, "addresses": ["http://192.168.1.20", "http://10.0.0.2"], "wifi": "Home"}


def test_pi_home_tells_about_the_network(managed):
    managed.has = {"192.168.4.1", "192.168.1.20", "10.0.0.2"}
    assert not load_wifi_info()["ap_enabled"], "Pi Home knows nothing yet, and the old file does not count"
    managed.write(managed.pi_home, **FACTS)
    wifi = load_wifi_info()
    assert wifi["ssid"] == "Pi Home" and portal_address(wifi) == PORTAL and other_way(wifi) == ("Home", "192.168.1.20")
    managed.write(managed.pi_home, **FACTS | {"ap_enabled": False})
    wifi = load_wifi_info()
    assert portal_address(wifi) == "http://192.168.1.20" and not other_way(wifi)
    managed.write(managed.pi_home, **FACTS | {"addresses": []})
    assert not other_way(load_wifi_info())


def test_an_address_that_is_gone_is_never_offered_even_before_pi_home_has_noticed(managed):
    managed.write(managed.pi_home, **FACTS)
    managed.has = {"192.168.4.1", "10.0.0.2"}
    wifi = load_wifi_info()
    assert other_way(wifi) == ("the same network", "10.0.0.2"), "and the name of the Wi-Fi has left with its address"
    managed.has = managed.has - {"10.0.0.2"}
    assert not other_way(load_wifi_info())
    managed.has, managed.leads = {"192.168.1.33"}, "192.168.1.33"
    wifi = load_wifi_info()
    assert not wifi["ap_enabled"] and portal_address(wifi) == "http://192.168.1.33:8080", "a new address is found"


@pytest.mark.parametrize("text", ["", "[]", "{", '{"ap_enabled": true, "ssid": "", "portal_url": "http://192.168.4.1"}', '{"ap_enabled": 1, "ssid": 5, "portal_url": null, "addresses": 5}',
                                  '{"addresses": [5, null, {}]}'])
def test_a_damaged_file_leaves_what_can_be_found(managed, text):
    managed.pi_home.write_text(text, encoding="utf-8")
    managed.has, managed.leads = {"192.168.1.20"}, "192.168.1.20"
    wifi = load_wifi_info()
    assert not wifi["ap_enabled"] and portal_address(wifi) == "http://192.168.1.20:8080"


# -- which address for whom -------------------------------------------------------------------------
def test_a_phone_stays_at_the_address_that_it_has_used():
    wifi = {"portal_url": PORTAL, "ap_enabled": True, "addresses": ["http://192.168.1.20", "http://10.0.0.2:8080"]}
    for own, address in {"192.168.4.1": PORTAL, "192.168.1.20": "http://192.168.1.20", "10.0.0.2": "http://10.0.0.2:8080", "192.0.2.5": "http://192.0.2.5:8080",
                         "": PORTAL, "127.0.0.1": PORTAL}.items():
        assert portal_address(wifi, own) == address
    assert portal_address({"addresses": []}, "127.0.0.1") == "http://127.0.0.1:8080"


# -- looking again ------------------------------------------------------------------------------------
@pytest.fixture()
def made(monkeypatch):
    """The texts of all codes that are computed."""
    import qrcode
    texts, add = [], qrcode.QRCode.add_data
    monkeypatch.setattr(qrcode.QRCode, "add_data", lambda code, text, *rest, **more: (texts.append(text), add(code, text, *rest, **more))[1])
    network.make_qr_matrix.cache_clear()
    return texts


def test_a_code_is_only_made_again_when_its_text_has_changed(computer, studio, made):
    lookout, join = Lookout(studio), "WIFI:T:WPA;S:TestNet;P:example-password;;"
    computer.write(computer.setup, **HOTSPOT)
    computer.has = {"192.168.4.1"}
    lookout.look()
    first = studio.ways
    lookout.look()
    assert studio.ways is first and made == [join, PORTAL], "nothing has changed, so there is nothing to draw"
    computer.has, computer.leads = {"192.168.4.1", "192.168.1.20"}, "192.168.1.20"
    lookout.look()
    assert list(studio.ways.codes) == ["http://192.168.1.20:8080", join, PORTAL] and made == [join, PORTAL, "http://192.168.1.20:8080"]


def test_a_change_is_seen_without_a_restart_and_away_from_the_display_loop(computer, studio, monkeypatch):
    lookers, load = set(), network.load_wifi_info
    monkeypatch.setattr(network, "LOOK", 0.02)
    monkeypatch.setattr(network, "load_wifi_info", lambda: (lookers.add(threading.current_thread().name), load())[1])
    Lookout(studio).start()
    try:
        for address in "192.168.1.20", "10.0.0.2", "":
            computer.has, computer.leads = {address} - {""}, address
            until = time.monotonic() + 5
            while studio.ways is None or studio.ways.page != (address and f"http://{address}:8080"):
                assert time.monotonic() < until, "this has taken too long"
                time.sleep(0.01)
    finally:
        studio.running = False
    assert lookers == {"network"}


def test_the_network_is_looked_at_every_few_seconds():
    assert 2 <= network.LOOK <= 3


def test_no_code_is_better_than_a_wrong_one(studio, ways, monkeypatch):
    def broken():
        raise RuntimeError

    studio.ways = ways()
    monkeypatch.setattr(network, "load_wifi_info", broken)
    Lookout(studio).look()
    assert studio.ways is None
