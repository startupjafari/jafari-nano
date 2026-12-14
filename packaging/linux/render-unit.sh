#!/usr/bin/env bash
# Writes the systemd *user* unit shipped in the deb/rpm packages (CLI and Desktop):
# packaging/systemd/jafari-nano.service with the binary at /usr/bin/jafari-nano and the
# data dir created before the sandbox needs it (ReadWritePaths= must exist at start).
#
#   packaging/linux/render-unit.sh <output file>
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${1:?usage: render-unit.sh <output file>}"
src=packaging/systemd/jafari-nano.service

grep -q '^ExecStart=%h/.local/bin/jafari-nano serve$' "$src" ||
  { echo "render-unit: ExecStart in $src changed; update this script" >&2; exit 1; }

mkdir -p "$(dirname "$out")"
{
  echo "# Jafari Nano as a systemd *user* service, installed by the jafari-nano package."
  echo "#"
  echo "#   systemctl --user daemon-reload"
  echo "#   systemctl --user enable --now jafari-nano      # as the user that owns the data"
  echo "#   loginctl enable-linger \"\$USER\"                 # keep it running after logout"
  echo "#"
  echo "# Override settings with \`systemctl --user edit jafari-nano\`, not by editing this file."
  # Drop the source header (it describes ./deploy.sh), keep everything from [Unit] on.
  # shellcheck disable=SC2016 # the backquotes are literal text in the unit's comment
  sed -n '/^\[Unit\]/,$p' "$src" |
    sed -e 's|^# `./deploy.sh server` installs the binary here.$|# Installed by the jafari-nano package (deb/rpm).|' \
      -e 's|^ExecStart=%h/.local/bin/jafari-nano serve$|ExecStartPre=+/bin/mkdir -p %h/.local/share/jafari-nano\nExecStart=/usr/bin/jafari-nano serve|'
} >"$out"

grep -q '^ExecStart=/usr/bin/jafari-nano serve$' "$out" || { echo "render-unit: substitution failed" >&2; exit 1; }
