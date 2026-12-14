#!/usr/bin/env bash
# Packages an already built jafari-nano binary for one target triple.
#
#   scripts/release/package-cli.sh <target-triple> <path to jafari-nano[.exe]> <out dir>
#
# Output in <out dir>:
#   Linux:   jafari-nano-<V>-<triple>.tar.gz, jafari-nano_<V>_<arch>.deb,
#            jafari-nano-<V>-1.<arch>.rpm (deb/rpm need nfpm on PATH)
#   macOS:   jafari-nano-<V>-<triple>.tar.gz
#   Windows: jafari-nano-<V>-<triple>.zip
# The archive holds the binary, README.md, docs/SERVICE.md and, on Linux, the systemd user
# unit and server config template exactly as ./deploy.sh server installs them.
# Signing (Authenticode, Developer ID) happens before this script, on the binary.
set -euo pipefail
cd "$(dirname "$0")/../.."
target="${1:?usage: package-cli.sh <target-triple> <binary> <out dir>}"
bin="${2:?binary path}"
out="${3:?out dir}"
version="$(scripts/release/version.sh)"
mkdir -p "$out"
out="$(cd "$out" && pwd)"

name="jafari-nano-$version-$target"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
dir="$stage/$name"
mkdir -p "$dir/docs"

case "$target" in
  *windows*) exe=jafari-nano.exe ;;
  *) exe=jafari-nano ;;
esac
cp "$bin" "$dir/$exe"
chmod 755 "$dir/$exe"
cp README.md "$dir/"
cp docs/api/SERVICE.md "$dir/docs/SERVICE.md"

case "$target" in
  *linux*)
    mkdir -p "$dir/systemd"
    cp packaging/systemd/jafari-nano.service packaging/systemd/config.toml "$dir/systemd/"
    tar -C "$stage" -czf "$out/$name.tar.gz" "$name"

    if ! command -v nfpm >/dev/null; then
      echo "package-cli: nfpm not found, skipping deb/rpm" >&2
    else
      case "$target" in
        x86_64-*) arch=amd64 ;;
        aarch64-*) arch=arm64 ;;
        *) echo "package-cli: no deb arch for $target" >&2; exit 1 ;;
      esac
      # nfpm.yaml takes the binary and the unit from target/nfpm/ (fixed paths).
      pkg=target/nfpm
      rm -rf "$pkg" && mkdir -p "$pkg"
      cp "$bin" "$pkg/jafari-nano"
      packaging/linux/render-unit.sh "$pkg/jafari-nano.service"
      for packager in deb rpm; do
        VERSION="$version" NFPM_ARCH="$arch" \
          NFPM_MAINTAINER="${NFPM_MAINTAINER:-Mehman Jafari <startupjafari@users.noreply.github.com>}" \
          nfpm package --config packaging/linux/nfpm.yaml --packager "$packager" --target "$out/"
      done
    fi
    ;;
  *apple*)
    tar -C "$stage" -czf "$out/$name.tar.gz" "$name"
    ;;
  *windows*)
    # Windows runners have 7-Zip; Compress-Archive would also do.
    (cd "$stage" && 7z a -tzip -bso0 "$out/$name.zip" "$name")
    ;;
  *)
    echo "package-cli: unknown target $target" >&2
    exit 1
    ;;
esac

ls -l "$out"
