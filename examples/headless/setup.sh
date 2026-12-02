#!/bin/sh
# Headless server setup: user service, API key, health check. Run as the service user.
set -eu
command -v jafari-nano >/dev/null || { echo "install jafari-nano into PATH first"; exit 1; }
mkdir -p ~/.config/jafari-nano ~/.config/systemd/user
[ -f ~/.config/jafari-nano/config.toml ] || cp "$(dirname "$0")/config.toml" ~/.config/jafari-nano/config.toml
jafari-nano config validate
jafari-nano doctor || true

# Hardened user unit (see packaging/systemd/jafari-nano.service and docs/api/SERVICE.md).
cp "$(dirname "$0")/../../packaging/systemd/jafari-nano.service" ~/.config/systemd/user/
sed -i "s|^ExecStart=.*|ExecStart=$(command -v jafari-nano) serve|" ~/.config/systemd/user/jafari-nano.service
systemctl --user daemon-reload
systemctl --user enable --now jafari-nano.service
loginctl enable-linger "$(id -un)" 2>/dev/null || echo "note: enable lingering to keep the service running after logout"

# One key per client application; the secret is printed once.
jafari-nano api-keys create "${1:-app}" ${2:+--tenant "$2"}

sleep 1
jafari-nano status
curl -fsS http://127.0.0.1:8690/health && echo
