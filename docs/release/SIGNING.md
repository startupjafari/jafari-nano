# Подпись релизных пакетов

Подпись включается **только если в репозитории есть секреты** (Settings → Secrets and
variables → Actions) и только в `release.yml` (тег `vX.Y.Z` или ручной dry run). Без них
`packages.yml` собирает всё неподписанным и пишет об этом в лог; CI (`desktop.yml`) не
подписывает никогда. Сертификаты заводит и хранит владелец; в репозиторий они не попадают.

| Что | Секреты | Чем подписывается |
|---|---|---|
| Windows: `jafari-nano.exe` (zip), Desktop `.exe` (NSIS), `.msi` и всё внутри | `WINDOWS_CERTIFICATE` — base64 от `.pfx` (сертификат подписи кода + закрытый ключ); `WINDOWS_CERTIFICATE_PASSWORD` — пароль `.pfx` | Authenticode, SHA-256, метка времени RFC 3161 (`scripts/release/windows-sign.ps1`; Desktop — Tauri по отпечатку сертификата) |
| macOS: `jafari-nano` (tar.gz), Desktop `.app` в `.dmg`, sidecar внутри | `APPLE_CERTIFICATE` — base64 от `.p12` с «Developer ID Application» и ключом; `APPLE_CERTIFICATE_PASSWORD`; опционально `APPLE_SIGNING_IDENTITY` (иначе берётся первая «Developer ID Application» из `.p12`) | `codesign` с hardened runtime и secure timestamp (`scripts/release/macos-sign.sh`; Desktop — Tauri) |
| macOS: нотаризация | `APPLE_ID`, `APPLE_PASSWORD` (app-specific password аккаунта), `APPLE_TEAM_ID` | `notarytool submit --wait`; Tauri нотаризует и степлит `.app`. Голый бинарник CLI степлить нельзя — Gatekeeper проверит тикет онлайн |
| Linux и все файлы: `SHA256SUMS` | `RELEASE_GPG_PRIVATE_KEY` — ASCII-armored закрытый ключ; `RELEASE_GPG_PASSPHRASE` | `SHA256SUMS.asc` (detached, armored) |
| Происхождение всех файлов | — (GitHub OIDC) | `actions/attest-build-provenance`: SLSA provenance на каждый файл из `SHA256SUMS`; проверка `gh attestation verify <файл> --repo startupjafari/jafari-nano` |

Переменная (Variables, не секрет) `WINDOWS_TIMESTAMP_URL` меняет сервер меток времени
(по умолчанию `http://timestamp.digicert.com`).

## Как подготовить секреты

```bash
# Windows: .pfx от CA (OV/EV code signing). Ключ на токене/HSM или Azure Trusted Signing
# в .pfx не выгружается — тогда нужен bundle.windows.signCommand Tauri и свой шаг вместо
# windows-sign.ps1 (не реализовано).
base64 -w0 codesign.pfx | gh secret set WINDOWS_CERTIFICATE
gh secret set WINDOWS_CERTIFICATE_PASSWORD

# macOS: Keychain Access → «Developer ID Application: …» → Export → .p12
base64 -i DeveloperID.p12 | gh secret set APPLE_CERTIFICATE
gh secret set APPLE_CERTIFICATE_PASSWORD
gh secret set APPLE_ID           # e-mail аккаунта Apple Developer
gh secret set APPLE_PASSWORD     # appleid.apple.com → App-Specific Passwords
gh secret set APPLE_TEAM_ID      # 10 символов, developer.apple.com → Membership

# GPG
gpg --armor --export-secret-keys <KEYID> | gh secret set RELEASE_GPG_PRIVATE_KEY
gh secret set RELEASE_GPG_PASSPHRASE
gpg --armor --export <KEYID>     # публичный ключ — опубликовать (README/сайт)
```

## Что без секретов

- **Windows:** SmartScreen предупреждает о неизвестном издателе («Подробнее → Выполнить
  в любом случае»).
- **macOS:** приложение подписано ad hoc (`signingIdentity: "-"`), не нотаризовано.
  Gatekeeper блокирует первый запуск скачанного `.dmg`: «Системные настройки →
  Конфиденциальность и безопасность → Всё равно открыть» или
  `xattr -dr com.apple.quarantine "/Applications/Jafari Nano Desktop.app"`. CLI:
  `xattr -d com.apple.quarantine ./jafari-nano`.
- **Linux:** проверка только по `SHA256SUMS` и attestation; deb/rpm не подписаны
  (подпись репозитория пакетов — когда появится репозиторий apt/dnf).

## Не сделано

- Подпись обновлений Tauri (updater) — в Desktop нет автообновления.
- Подпись deb/rpm (nfpm `deb.signature` / `rpm.signature`) — не нужна, пока нет
  apt/dnf-репозитория.
- Intel macOS (`x86_64-apple-darwin`) и Windows ARM64 не собираются.
