"""Security & Cryptography tests for AuthManager (scrypt, signed sessions, CSRF, rate limiting)."""

from motion_studio.auth import AuthManager, RATE_LIMIT_MAX_FAILS


def test_first_boot_generates_strong_password_and_hashes_it(tmp_path):
    auth_file = tmp_path / "auth.json"
    am = AuthManager(auth_path=auth_file)
    pw = am.first_boot_admin_password
    assert pw is not None and len(pw) >= 9
    raw = auth_file.read_text(encoding="utf-8")
    # Plaintext password must NEVER be stored on disk
    assert pw not in raw
    ok, _ = am.authenticate_admin(pw, "127.0.0.1")
    assert ok


def test_session_signing_tamper_rejection_and_csrf(tmp_path):
    am = AuthManager(auth_path=tmp_path / "auth.json")
    token, csrf = am.issue_session("admin")
    sess = am.verify_session(token)
    assert sess is not None
    assert sess["role"] == "admin"
    assert am.verify_csrf(sess, csrf) is True
    assert am.verify_csrf(sess, "wrong-csrf") is False

    # Tampered signature must be rejected
    bad_token = token[:-4] + ("0000" if not token.endswith("0000") else "ffff")
    assert am.verify_session(bad_token) is None


def test_admin_brute_force_rate_limiter(tmp_path):
    am = AuthManager(auth_path=tmp_path / "auth.json")
    ip = "192.168.4.55"
    for _ in range(RATE_LIMIT_MAX_FAILS):
        ok, _ = am.authenticate_admin("wrong-pass", ip)
        assert not ok
    # Next attempt must be rate limited even with correct password
    ok, msg = am.authenticate_admin(am.first_boot_admin_password, ip)
    assert not ok
    assert "wait" in msg.lower()


def test_player_pin_enable_verify_and_clear(tmp_path):
    am = AuthManager(auth_path=tmp_path / "auth.json")
    assert am.player_pin_required is False
    assert am.authenticate_player("", "192.168.4.20")[0] is True

    ok, _ = am.update_player_pin("4242")
    assert ok and am.player_pin_required is True
    assert am.authenticate_player("0000", "192.168.4.20")[0] is False
    assert am.authenticate_player("4242", "192.168.4.20")[0] is True

    ok, _ = am.update_player_pin("")
    assert ok and am.player_pin_required is False


def test_first_password_changes_until_somebody_has_used_it(tmp_path):
    path = tmp_path / "auth.json"
    lost = AuthManager(auth_path=path).first_boot_admin_password
    am = AuthManager(auth_path=path)
    assert am.first_boot_admin_password not in (None, lost), "nobody read the first one before the plug was pulled"
    assert not am.authenticate_admin(lost, "127.0.0.1")[0]
    password = am.first_boot_admin_password
    assert am.authenticate_admin(password, "127.0.0.1")[0]
    again = AuthManager(auth_path=path)
    assert again.first_boot_admin_password is None and again.authenticate_admin(password, "127.0.0.1")[0]
