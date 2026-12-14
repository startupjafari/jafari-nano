#!/bin/sh
# deb postinst / rpm %post of jafari-nano and jafari-nano-desktop.
# The service is a systemd *user* unit: it is never enabled for anybody here.
set -e
case "$1" in
    configure | 1 | "")
        echo "jafari-nano: to run the daemon as a service for your user:"
        echo "  systemctl --user daemon-reload && systemctl --user enable --now jafari-nano"
        echo "  loginctl enable-linger \"\$USER\"   # keep it running without a login session"
        echo "  (server config template: /usr/share/doc/jafari-nano/examples/config.toml)"
        ;;
esac
exit 0
