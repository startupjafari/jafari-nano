#!/usr/bin/env bash
# Prints the product version and checks that every place that carries it agrees:
#   Cargo.toml [workspace.package], desktop/package.json, desktop/src-tauri/Cargo.toml,
#   desktop/src-tauri/tauri.conf.json.
#
#   scripts/release/version.sh                # prints X.Y.Z, exit 1 on a mismatch
#   scripts/release/version.sh --tag vX.Y.Z   # also requires the tag to be vX.Y.Z
set -euo pipefail
cd "$(dirname "$0")/../.."

workspace=$(sed -n '/^\[workspace.package\]/,/^\[/s/^version = "\(.*\)"/\1/p' Cargo.toml)
desktop_pkg=$(sed -n 's/^  "version": "\(.*\)",$/\1/p' desktop/package.json | head -1)
shell_crate=$(sed -n '/^\[package\]/,/^\[/s/^version = "\(.*\)"/\1/p' desktop/src-tauri/Cargo.toml)
tauri_conf=$(sed -n 's/^  "version": "\(.*\)",$/\1/p' desktop/src-tauri/tauri.conf.json | head -1)

fail=0
[[ "$workspace" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "::error::Cargo.toml workspace version '$workspace' is not X.Y.Z" >&2; fail=1; }
for pair in "desktop/package.json=$desktop_pkg" "desktop/src-tauri/Cargo.toml=$shell_crate" \
  "desktop/src-tauri/tauri.conf.json=$tauri_conf"; do
  if [[ "${pair#*=}" != "$workspace" ]]; then
    echo "::error::${pair%%=*} has version '${pair#*=}', Cargo.toml has '$workspace'" >&2
    fail=1
  fi
done

if [[ "${1:-}" == "--tag" ]]; then
  tag="${2:?--tag needs a value}"
  if [[ "$tag" != "v$workspace" ]]; then
    echo "::error::tag '$tag' does not match the version v$workspace" >&2
    fail=1
  fi
fi

((fail == 0)) || exit 1
echo "$workspace"
