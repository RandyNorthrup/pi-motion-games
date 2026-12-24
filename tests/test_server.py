"""The controls over real HTTP: the captive portal, the two roles, and what is served to whom."""

import http.client
import json
from types import SimpleNamespace

import pytest

from motion_studio.app import catalog
from motion_studio.auth import AuthManager
from motion_studio.web import server as web

APPLE = "/hotspot-detect.html"


class Phone:
    """A browser: keeps its cookie and its token."""

    def __init__(self, port):
        self.port, self.cookie, self.token = port, "", ""

    def ask(self, method, path, data=None, host="127.0.0.1", **headers):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        if self.cookie:
            headers["Cookie"] = self.cookie
        if self.token:
            headers.setdefault("X-CSRF-Token", self.token)
        body = None if data is None else data if isinstance(data, bytes) else json.dumps(data).encode()
        connection.request(method, path, body, {"Host": host, **headers})
        answer = connection.getresponse()
        content = answer.read()
        connection.close()
        is_json = answer.headers["Content-Type"].startswith("application/json")
        return SimpleNamespace(code=answer.status, headers=answer.headers, content=content, json=json.loads(content) if is_json and content else None)

    def get(self, path, **options):
        return self.ask("GET", path, **options)

    def post(self, path, data=None, **options):
        return self.ask("POST", path, data if data is not None else {}, **options)

    def sign_in(self, **data):
        answer = self.post("/api/auth/login", data)
        assert answer.code == 200, answer.content
        self.cookie, self.token = answer.headers["Set-Cookie"].split(";")[0], answer.json["csrf"]
        return self


@pytest.fixture()
def auth(tmp_path):
    return AuthManager(auth_path=tmp_path / "auth.json")


@pytest.fixture()
def phone(studio, auth, monkeypatch):
    """Opens a new phone, not signed in."""
    monkeypatch.setattr(web, "load_wifi_info", lambda: {
        "ssid": "TestNet", "password": "example-password", "portal_url": "http://192.168.4.1", "eth_url": "http://192.168.88.2:8080", "ap_enabled": True})
    running = web.start_studio_server(studio, catalog(), auth, port=0, host="127.0.0.1")
    yield lambda: Phone(running.server_port)
    running.shutdown()
    running.server_close()


@pytest.fixture()
def guest(phone):
    return phone().sign_in(role="player")


@pytest.fixture()
def admin(phone, auth):
    return phone().sign_in(role="admin", password=auth.first_boot_admin_password)


# -- captive portal ---------------------------------------------------------------------------
@pytest.mark.parametrize("probe", sorted(web.PROBES))
def test_a_phone_that_joins_the_wifi_is_led_to_the_controls(phone, probe):
    answer = phone().get(probe, host="connectivity.example.com")
    assert answer.code == 302 and answer.headers["Location"] == "http://192.168.4.1/?captive=1"


def test_any_unknown_address_leads_to_the_controls(phone):
    assert phone().get("/news/today", host="www.example.com").code == 302
    for own in ("192.168.4.1", "192.168.88.2:8080", "motionstudio.local", "localhost:8080"):
        assert phone().get("/", host=own).code == 200


def test_an_iphone_stays_connected_once_the_controls_are_open(phone):
    device = phone()
    assert device.get(APPLE, host="captive.apple.com").code == 302
    assert device.get("/?captive=1", host="192.168.4.1").code == 200
    answer = device.get(APPLE, host="captive.apple.com")
    assert answer.code == 200 and b"<TITLE>Success</TITLE>" in answer.content


# -- roles --------------------------------------------------------------------------------------
@pytest.mark.parametrize("path", sorted(path for path, (_, roles) in web.Handler.POST.items() if roles))
def test_every_change_needs_a_session_a_role_and_a_token(phone, guest, path):
    assert phone().post(path).code == 401
    assert guest.post(path, **{"X-CSRF-Token": "wrong"}).code == 403
    if web.Handler.POST[path][1] == web.ADMIN:
        assert guest.post(path).code == 403


@pytest.mark.parametrize("path", ["/api/admin/cameras", "/api/admin/camera_snap.jpg", "/api/admin/wifi", "/api/qr/wifi.png", "/preview.jpg", "/stream.mjpg"])
def test_the_camera_and_the_wifi_password_are_only_for_the_admin(phone, guest, path):
    assert phone().get(path).code == 401
    assert guest.get(path).code == 403


def test_a_guest_can_play(guest, studio):
    assert guest.post("/api/play", {"scene": "soccer", "play_mode": "2p", "volume": 40}).code == 200
    assert (studio.scene_id, studio.play_mode, studio.volume) == ("soccer", "2p", 40)
    answer = guest.post("/api/play", {"scene": "nowhere", "volume": "loud"})
    assert answer.code == 400 and answer.json["refused"].keys() == {"scene", "volume"}
    assert guest.post("/api/play", {"display": "off"}).code == 400 and studio.display == "on"
    assert guest.post("/api/play", {"reset_scene": True, "clear_canvas": True}).code == 200
    assert studio.reset_scene_req and studio.clear_canvas_req


def test_the_admin_can_set_everything_up(admin, studio, auth):
    assert admin.post("/api/config", {"view_mode": "floor", "threshold": 32, "cam_exposure": "monitor", "playlist": ["soccer"]}).code == 200
    assert (studio.view_mode, studio.threshold, studio.cam_exposure, studio.playlist) == ("floor", 32, "monitor", ("soccer",))
    assert admin.post("/api/calibrate").code == 200 and studio.calib_request
    assert admin.post("/api/manual_quad", {"points": "nothing"}).code == 400
    assert admin.post("/api/manual_quad", {"points": [[20, 20], [300, 20], [300, 220], [20, 220]]}).code == 200
    assert studio.homography is not None
    assert admin.post("/api/clear_calib").code == 200 and studio.homography is None
    assert admin.post("/api/admin/clock", {"local_seconds": 1_800_000_000}).code == 200 and studio.minute_of_day() is not None
    assert admin.post("/api/admin/clock", {"local_seconds": "noon"}).code == 400
    assert admin.post("/api/admin/wizard_complete").code == 200 and studio.setup_complete
    assert admin.get("/api/admin/wifi").json["password"] == "example-password"
    assert admin.get("/api/qr/wifi.png").content.startswith(b"\x89PNG")
    assert admin.post("/api/admin/auth_settings", {"admin_password": "short"}).code == 400
    assert admin.post("/api/admin/auth_settings", {"player_pin": "4821"}).code == 200 and auth.player_pin_required


def test_the_first_password_leaves_the_screen_with_the_first_sign_in(phone, auth, studio):
    studio.first_password, studio.show_qr_overlay = auth.first_boot_admin_password, True
    phone().sign_in(role="player")
    assert studio.show_qr_overlay
    phone().sign_in(role="admin", password=studio.first_password)
    assert not studio.show_qr_overlay and not studio.first_password


def test_guests_need_the_pin_once_there_is_one(phone, auth):
    auth.update_player_pin("4821")
    assert phone().post("/api/auth/login", {"role": "player"}).code == 401
    assert phone().post("/api/auth/login", {"role": "player", "pin": "4821"}).code == 200


def test_guessing_the_password_is_slowed_down(phone):
    codes = [phone().post("/api/auth/login", {"role": "admin", "password": f"guess {i}"}).code for i in range(12)]
    assert codes[0] == 401 and codes[-1] == 429


def test_signing_out(guest):
    assert guest.get("/api/auth/me").json["role"] == "player"
    answer = guest.post("/api/auth/logout")
    assert "Max-Age=0" in answer.headers["Set-Cookie"]


def test_status_tells_guests_only_what_they_need(phone, guest, admin):
    for device in (phone(), guest):
        assert not {"calib_status", "screen_cam_id", "temp"} & device.get("/api/status").json.keys()
    assert "calib_status" in admin.get("/api/status").json


# -- content ----------------------------------------------------------------------------------------
def test_pages_and_pictures(phone):
    device = phone()
    for path, kind in (("/", "text/html"), ("/portal.css", "text/css"), ("/portal.js", "text/javascript"), ("/font.ttf", "font/ttf")):
        answer = device.get(path)
        assert answer.code == 200 and answer.headers["Content-Type"].startswith(kind) and len(answer.content) > 1000
        assert answer.headers["X-Content-Type-Options"] == "nosniff" and answer.headers["X-Frame-Options"] == "DENY"
        assert "default-src 'self'" in answer.headers["Content-Security-Policy"]
    listed = device.get("/api/catalog").json
    assert listed["scenes"] == json.loads(json.dumps(catalog()))
    for scene in listed["scenes"]:
        assert device.get(scene["thumb"]).content.startswith(b"\xff\xd8"), scene["id"]
    head = device.ask("HEAD", "/portal.js")
    assert int(head.headers["Content-Length"]) > 1000 and not head.content


def test_the_page_uses_nothing_from_outside(phone):
    """The content policy forbids inline code, and there is no internet behind the hotspot."""
    page = phone().get("/").content.decode()
    assert "http://" not in page.replace("http://www.w3.org", "") and "https://" not in page
    assert "<script>" not in page and " onclick=" not in page and " style=" not in page


@pytest.mark.parametrize("path", ["/thumb/..%2F..%2Fauth.py", "/thumb/../../auth.py", "/thumb/", "/../server.py", "/server.py", "/api/nothing"])
def test_nothing_else_is_served(phone, path):
    assert phone().get(path).code == 404


@pytest.mark.parametrize("body", [b"", b"{", b"[1, 2]", b"\xff\xfe", b"null", b'{"volume": Infinity}'])
def test_broken_requests_get_an_answer(guest, body):
    assert guest.post("/api/play", body).code in (200, 400)
