#!/usr/bin/env bash
# CycloneDX SBOMs of what the release ships:
#   jafari-nano-<V>.cdx.json                 Rust: the jafari-nano CLI/daemon (all its crates)
#   jafari-nano-desktop-shell-<V>.cdx.json   Rust: the Tauri shell (desktop/src-tauri)
#   jafari-nano-desktop-ui-<V>.cdx.json      npm: the Desktop web UI, production deps only
# Dependencies are listed for every target platform (--target all): one SBOM covers the
# Linux, Windows and macOS builds.
#
#   scripts/release/sbom.sh <out dir>
# Needs cargo-cyclonedx (cargo install cargo-cyclonedx) and pnpm >= 11 (`pnpm sbom`).
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${1:?usage: sbom.sh <out dir>}"
version="$(scripts/release/version.sh)"
mkdir -p "$out"
out="$(cd "$out" && pwd)"

cdx() { # <workspace manifest> <crate dir> <crate name> <output file>
  # Writes <member>.cdx.json next to every workspace member's Cargo.toml; keep one.
  cargo cyclonedx --manifest-path "$1" --format json --spec-version 1.5 --target all --all
  mv "$2/$3.cdx.json" "$4"
  find crates desktop/src-tauri -name '*.cdx.json' -not -path '*/target/*' -delete
}

cdx Cargo.toml crates/jafari-nano jafari-nano "$out/jafari-nano-$version.cdx.json"
cdx desktop/src-tauri/Cargo.toml desktop/src-tauri jafari-nano-desktop \
  "$out/jafari-nano-desktop-shell-$version.cdx.json"
pnpm --dir desktop sbom --sbom-format cyclonedx --prod --lockfile-only --sbom-type application \
  --sbom-supplier "Mehman Jafari" --out "$out/jafari-nano-desktop-ui-$version.cdx.json"

for f in "$out"/*.cdx.json; do
  # Every file is a CycloneDX document with at least one component.
  n=$(node -e 'const b=JSON.parse(require("fs").readFileSync(process.argv[1]));
    if(b.bomFormat!=="CycloneDX") throw new Error("not CycloneDX");
    console.log((b.components||[]).length)' "$f")
  ((n > 0)) || { echo "sbom: $f has no components" >&2; exit 1; }
  echo "$(basename "$f"): $n components"
done
