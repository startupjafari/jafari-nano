#!/usr/bin/env bash
# Developer ID signing on a macOS CI runner. Used only when the secrets exist
# (docs/release/SIGNING.md); without them the release is built unsigned.
#
#   scripts/release/macos-sign.sh import
#       APPLE_CERTIFICATE (base64 .p12 with the "Developer ID Application" certificate and
#       its key) + APPLE_CERTIFICATE_PASSWORD → a temporary keychain on the search list;
#       exports APPLE_SIGNING_IDENTITY to $GITHUB_ENV when it is not set already.
#   scripts/release/macos-sign.sh sign <binary>
#       codesign with hardened runtime and a secure timestamp; with APPLE_ID,
#       APPLE_PASSWORD (app-specific password) and APPLE_TEAM_ID also notarizes it
#       (a bare binary cannot be stapled: Gatekeeper checks the ticket online).
set -euo pipefail

case "${1:-}" in
  import)
    : "${APPLE_CERTIFICATE:?}" "${APPLE_CERTIFICATE_PASSWORD:?}"
    keychain="$RUNNER_TEMP/jafari-signing.keychain-db"
    kc_pass="$(openssl rand -base64 24)"
    p12="$RUNNER_TEMP/jafari-signing.p12"
    printf '%s' "$APPLE_CERTIFICATE" | base64 --decode >"$p12"
    security create-keychain -p "$kc_pass" "$keychain"
    security set-keychain-settings -lut 21600 "$keychain"
    security unlock-keychain -p "$kc_pass" "$keychain"
    security import "$p12" -P "$APPLE_CERTIFICATE_PASSWORD" -A -t cert -f pkcs12 -k "$keychain"
    rm -f "$p12"
    security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$kc_pass" "$keychain" >/dev/null
    # shellcheck disable=SC2046 # the existing search list, one keychain per word
    security list-keychains -d user -s "$keychain" $(security list-keychains -d user | tr -d '"')
    if [[ -z "${APPLE_SIGNING_IDENTITY:-}" ]]; then
      identity="$(security find-identity -v -p codesigning "$keychain" |
        sed -n 's/.*"\(Developer ID Application: .*\)"/\1/p' | head -1)"
      [[ -n "$identity" ]] || { echo "macos-sign: no Developer ID Application identity in the certificate" >&2; exit 1; }
      echo "APPLE_SIGNING_IDENTITY=$identity" >>"$GITHUB_ENV"
      echo "macos-sign: identity $identity"
    fi
    ;;
  sign)
    bin="${2:?usage: macos-sign.sh sign <binary>}"
    : "${APPLE_SIGNING_IDENTITY:?}"
    codesign --force --options runtime --timestamp --sign "$APPLE_SIGNING_IDENTITY" "$bin"
    codesign --verify --strict --verbose=2 "$bin"
    if [[ -n "${APPLE_ID:-}" && -n "${APPLE_PASSWORD:-}" && -n "${APPLE_TEAM_ID:-}" ]]; then
      zip="$RUNNER_TEMP/$(basename "$bin")-notarize.zip"
      ditto -c -k --keepParent "$bin" "$zip"
      xcrun notarytool submit "$zip" --apple-id "$APPLE_ID" --password "$APPLE_PASSWORD" \
        --team-id "$APPLE_TEAM_ID" --wait
      rm -f "$zip"
    else
      echo "macos-sign: APPLE_ID/APPLE_PASSWORD/APPLE_TEAM_ID not set, $bin is signed but NOT notarized"
    fi
    ;;
  *)
    echo "usage: macos-sign.sh import | sign <binary>" >&2
    exit 2
    ;;
esac
