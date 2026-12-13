#!/usr/bin/env bash
# Setup standalone Wi-Fi Access Point (MotionStudio) + Captive Portal on Raspberry Pi.
# Leaves eth0 untouched so wired management/development keeps working alongside wlan0 AP.
set -euo pipefail

SSID="${MS_WIFI_SSID:-MotionStudio}"
# Generate a clean 10-char WPA2 passphrase if not provided (stored locally in /etc/motion_studio/wifi.json)
if [[ -n "${MS_WIFI_PASS:-}" ]]; then
  PASS="$MS_WIFI_PASS"
else
  PASS="$(python3 -c 'import secrets; a="ABCDEFGHJKLMNPQRSTUVWXYZ23456789"; print("".join(secrets.choice(a) for _ in range(10)))')"
fi
AP_IP="192.168.4.1"
AP_IF="wlan0"

echo "[1/6] Configuring NetworkManager to leave ${AP_IF} unmanaged for hostapd..."
mkdir -p /etc/NetworkManager/conf.d
cat >/etc/NetworkManager/conf.d/99-motion-studio-ap.conf <<EOF
[keyfile]
unmanaged-devices=interface-name:${AP_IF}
EOF
systemctl reload NetworkManager 2>/dev/null || true

echo "[2/6] Configuring static IP ${AP_IP}/24 on ${AP_IF}..."
cat >/etc/systemd/system/motion-studio-ap-net.service <<EOF
[Unit]
Description=Configure static IP and port 80->8080 captive redirect on ${AP_IF}
Before=hostapd.service dnsmasq.service
After=sys-subsystem-net-devices-${AP_IF}.device

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/sbin/rfkill unblock wifi
ExecStart=/usr/sbin/ip link set ${AP_IF} up
ExecStart=/usr/sbin/ip addr replace ${AP_IP}/24 dev ${AP_IF}
ExecStart=/bin/sh -c '/usr/sbin/iptables -t nat -C PREROUTING -i ${AP_IF} -p tcp --dport 80 -j REDIRECT --to-port 8080 2>/dev/null || /usr/sbin/iptables -t nat -A PREROUTING -i ${AP_IF} -p tcp --dport 80 -j REDIRECT --to-port 8080'
ExecStart=/bin/sh -c '/usr/sbin/iptables -t nat -C PREROUTING -i ${AP_IF} -p tcp --dport 443 -j REDIRECT --to-port 8080 2>/dev/null || /usr/sbin/iptables -t nat -A PREROUTING -i ${AP_IF} -p tcp --dport 443 -j REDIRECT --to-port 8080'

[Install]
WantedBy=multi-user.target
EOF

echo "[3/6] Writing hostapd config for SSID '${SSID}'..."
cat >/etc/hostapd/hostapd.conf <<EOF
country_code=US
interface=${AP_IF}
driver=nl80211
ssid=${SSID}
hw_mode=g
channel=6
wmm_enabled=1
macaddr_acl=0
auth_algs=1
ignore_broadcast_ssid=0
wpa=2
wpa_passphrase=${PASS}
wpa_key_mgmt=WPA-PSK
rsn_pairwise=CCMP
EOF
chmod 600 /etc/hostapd/hostapd.conf
sed -i 's|^#\?DAEMON_CONF=.*|DAEMON_CONF="/etc/hostapd/hostapd.conf"|' /etc/default/hostapd 2>/dev/null || true

echo "[4/6] Writing dnsmasq DHCP + Captive Portal DNS hijack on ${AP_IF} ONLY..."
cat >/etc/dnsmasq.d/motion-studio-captive.conf <<EOF
interface=${AP_IF}
bind-interfaces
dhcp-range=192.168.4.20,192.168.4.120,255.255.255.0,12h
dhcp-option=3,${AP_IP}
dhcp-option=6,${AP_IP}
# Captive Portal RFC 8910 DHCP option 114 (modern iOS/Android instant portal launch!)
dhcp-option=114,http://${AP_IP}/
# Hijack all DNS lookups on wlan0 to trigger captive portal cleanly
address=/#/${AP_IP}
EOF

echo "[5/6] Saving Wi-Fi metadata for on-screen QR & Admin UI..."
mkdir -p /etc/motion_studio
cat >/etc/motion_studio/wifi.json <<EOF
{
  "ssid": "${SSID}",
  "password": "${PASS}",
  "portal_url": "http://${AP_IP}",
  "eth_url": "http://192.168.88.2:8080",
  "ap_enabled": true
}
EOF
chmod 644 /etc/motion_studio/wifi.json

echo "[6/6] Enabling USB 1.2A current boost & starting AP services..."
if [[ -f /boot/firmware/config.txt ]] && ! grep -q "^max_usb_current=1" /boot/firmware/config.txt; then
  echo "max_usb_current=1" >> /boot/firmware/config.txt
fi

systemctl daemon-reload
systemctl unmask hostapd 2>/dev/null || true
systemctl enable motion-studio-ap-net hostapd dnsmasq
systemctl restart motion-studio-ap-net
systemctl restart hostapd
systemctl restart dnsmasq

echo "AP_READY SSID=${SSID} IP=${AP_IP}"
