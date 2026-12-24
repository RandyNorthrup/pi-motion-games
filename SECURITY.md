# Security Policy

## Architecture & Built-In Protections

Motion Studio is designed for safe standalone deployment on a dedicated Wi-Fi access point or local network:

- **No Hardcoded Secrets:** Admin passwords, session signing keys, and Wi-Fi AP passphrases are generated locally at first boot via Python's `secrets` module and persisted outside the repository, readable only by the user the studio runs as.
- **Role-Based Access Control (RBAC):**
  - `player` sessions can only browse/launch games, pause, reset, and change sound, speed and the number of teams via the strictly allow-listed `/api/play` endpoint.
  - `admin` sessions are required for calibration, dual-camera access/streams, sensitivity tuning, setup wizard, and security changes (`/api/config`, `/api/admin/*`, `/stream.mjpg`).
- **Cryptographic Authentication:** Passwords and PINs are hashed using salted `hashlib.scrypt` (`N=16384, r=8, p=1`) and verified in constant time via `hmac.compare_digest`.
- **Session, CSRF & Brute-Force Protection:** Signed `HttpOnly; SameSite=Lax` cookies, per-session CSRF tokens validated on every state-mutating `POST`, per-IP sliding-window login rate limiting (`429 Too Many Requests`), strict path-traversal validation on asset endpoints, and `CSP` / `X-Frame-Options: DENY` / `X-Content-Type-Options: nosniff` headers.
- **Least Privilege:** The application runs as an unprivileged user on port `8080`, using `iptables` NAT redirection (`80 → 8080`) strictly on `wlan0` so the web server never requires root privileges.

## Reporting a Vulnerability

If you discover a security vulnerability, please open a private GitHub Security Advisory via the **Security** tab of this repository rather than posting a public issue. We will respond promptly and coordinate a fix.
