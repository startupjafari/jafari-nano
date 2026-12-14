#!/usr/bin/env bash
# Builds the Desktop installers for the current OS with the daemon as a Tauri sidecar.
#
#   scripts/release/build-desktop.sh <path to jafari-nano[.exe]> <out dir>
#
# 1. copies the daemon to desktop/src-tauri/binaries/jafari-nano-<host triple>[.exe]
#    (Tauri `externalBin`; installed next to the Desktop binary as jafari-nano[.exe], where
#    paths::find_binary looks first);
# 2. on Linux renders the systemd user unit the deb/rpm install (packaging/linux);
# 3. `tauri build` with tauri.bundle.conf.json merged over tauri.conf.json, plus signing:
#    - Windows: WINDOWS_CERT_THUMBPRINT (certificate already in CurrentUser\My) → signtool
#      signs the binaries and installers (WINDOWS_TIMESTAMP_URL, default DigiCert);
#    - macOS: APPLE_SIGNING_IDENTITY (certificate already in a keychain) → Developer ID
#      signature with hardened runtime; APPLE_ID + APPLE_PASSWORD + APPLE_TEAM_ID →
#      notarization and stapling by Tauri. Without an identity the app is signed ad hoc;
# 4. copies the installers to <out dir> with names without spaces.
# Bundles: Linux deb, rpm, AppImage; Windows NSIS, MSI; macOS app (→ dmg).
set -euo pipefail
cd "$(dirname "$0")/../.."
sidecar="${1:?usage: build-desktop.sh <jafari-nano binary> <out dir>}"
out="${2:?out dir}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
version="$(scripts/release/version.sh)"

triple="$(rustc -vV | sed -n 's/^host: //p')"
ext=""
case "$triple" in *windows*) ext=".exe" ;; esac
mkdir -p desktop/src-tauri/binaries
cp "$sidecar" "desktop/src-tauri/binaries/jafari-nano-$triple$ext"
chmod 755 "desktop/src-tauri/binaries/jafari-nano-$triple$ext"

mkdir -p target/packaging
args=(--config src-tauri/tauri.bundle.conf.json)
case "$triple" in
  *linux*)
    packaging/linux/render-unit.sh target/packaging/jafari-nano.service
    args+=(--bundles "deb,rpm,appimage")
    ;;
  *windows*)
    if [[ -n "${WINDOWS_CERT_THUMBPRINT:-}" ]]; then
      cat >target/packaging/tauri.sign.conf.json <<EOF
{ "bundle": { "windows": {
  "certificateThumbprint": "$WINDOWS_CERT_THUMBPRINT",
  "digestAlgorithm": "sha256",
  "timestampUrl": "${WINDOWS_TIMESTAMP_URL:-http://timestamp.digicert.com}"
} } }
EOF
      args+=(--config ../target/packaging/tauri.sign.conf.json)
      echo "build-desktop: Authenticode signing with certificate $WINDOWS_CERT_THUMBPRINT"
    else
      echo "build-desktop: WINDOWS_CERT_THUMBPRINT not set, installers are NOT signed"
    fi
    args+=(--bundles "nsis,msi")
    ;;
  *apple*)
    # Tauri notarizes as soon as APPLE_ID is in the environment, even when empty (GitHub
    # passes absent secrets as empty strings): notarize only with all three set and a
    # signing identity, otherwise drop them.
    if [[ -z "${APPLE_SIGNING_IDENTITY:-}" || -z "${APPLE_ID:-}" || -z "${APPLE_PASSWORD:-}" || -z "${APPLE_TEAM_ID:-}" ]]; then
      unset APPLE_ID APPLE_PASSWORD APPLE_TEAM_ID
    fi
    if [[ -n "${APPLE_SIGNING_IDENTITY:-}" ]]; then
      echo "build-desktop: signing with '$APPLE_SIGNING_IDENTITY'"
      [[ -n "${APPLE_ID:-}" ]] || echo "build-desktop: APPLE_ID/APPLE_PASSWORD/APPLE_TEAM_ID not all set, the app is NOT notarized"
    else
      echo '{ "bundle": { "macOS": { "signingIdentity": "-" } } }' >target/packaging/tauri.sign.conf.json
      args+=(--config ../target/packaging/tauri.sign.conf.json)
      echo "build-desktop: APPLE_SIGNING_IDENTITY not set, the app is signed ad hoc (not notarized)"
    fi
    args+=(--bundles "app,dmg")
    ;;
  *)
    echo "build-desktop: unsupported host $triple" >&2
    exit 1
    ;;
esac

(cd desktop && pnpm tauri build "${args[@]}")

bundle="${CARGO_TARGET_DIR:-desktop/src-tauri/target}/release/bundle"
found=0
while IFS= read -r -d '' f; do
  base="$(basename "$f")"
  cp "$f" "$out/${base//Jafari Nano Desktop/jafari-nano-desktop}"
  found=$((found + 1))
done < <(find "$bundle" -maxdepth 2 -type f \( -name '*.deb' -o -name '*.rpm' -o -name '*.AppImage' \
  -o -name '*-setup.exe' -o -name '*.msi' -o -name '*.dmg' \) \
  \( -name "*_${version}_*" -o -name "*-${version}-*" \) -print0)
((found > 0)) || { echo "build-desktop: no installers under $bundle" >&2; exit 1; }
ls -l "$out"
