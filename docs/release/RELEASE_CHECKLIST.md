# Release checklist

Выпуск версии `X.Y.Z` (Phase 14). Ничего не публикуется без явного решения владельца:
тег создаёт только **черновик** GitHub Release. Отмечайте пункты в PR/issue релиза;
«—» в колонке значит «неприменимо».

## Что собирается

Workflow `Packages` (`.github/workflows/packages.yml`), его вызывают `Desktop` (CI,
без подписи) и `Release` (тег, с подписью при наличии секретов).

| Файл | Платформа | Содержимое |
|---|---|---|
| `jafari-nano-X.Y.Z-x86_64-unknown-linux-gnu.tar.gz`, `…-aarch64-unknown-linux-gnu.tar.gz` | Linux (glibc ≥ 2.35) | `jafari-nano`, README, `docs/SERVICE.md`, `systemd/` (unit и шаблон конфига для `./deploy.sh server`) |
| `jafari-nano_X.Y.Z-1_amd64.deb`, `…_arm64.deb`, `jafari-nano-X.Y.Z-1.x86_64.rpm`, `….aarch64.rpm` | Debian/Ubuntu, RHEL/Fedora | `/usr/bin/jafari-nano`, user unit `/usr/lib/systemd/user/jafari-nano.service`, `/usr/share/doc/jafari-nano/` (SERVICE.md, `examples/config.toml`) |
| `jafari-nano-X.Y.Z-x86_64-pc-windows-msvc.zip` | Windows x64 | `jafari-nano.exe`, README, SERVICE.md |
| `jafari-nano-X.Y.Z-aarch64-apple-darwin.tar.gz` | macOS arm64 | `jafari-nano`, README, SERVICE.md |
| `jafari-nano-desktop_X.Y.Z_amd64.deb`, `jafari-nano-desktop-X.Y.Z-1.x86_64.rpm`, `jafari-nano-desktop_X.Y.Z_amd64.AppImage` | Linux x86_64 | Desktop + daemon (`/usr/bin/jafari-nano`, sidecar) + тот же user unit; deb/rpm замещают пакет `jafari-nano` |
| `jafari-nano-desktop_X.Y.Z_x64-setup.exe` (NSIS, для текущего пользователя), `jafari-nano-desktop_X.Y.Z_x64_en-US.msi` | Windows x64 | Desktop + `jafari-nano.exe` рядом |
| `jafari-nano-desktop_X.Y.Z_aarch64.dmg` | macOS 11+, arm64 | `Jafari Nano Desktop.app`, daemon в `Contents/MacOS/jafari-nano` |
| `jafari-nano-X.Y.Z.cdx.json`, `jafari-nano-desktop-shell-X.Y.Z.cdx.json`, `jafari-nano-desktop-ui-X.Y.Z.cdx.json` | — | SBOM CycloneDX: крейты CLI/daemon и оболочки Tauri (все целевые платформы), npm-зависимости UI (production) |
| `SHA256SUMS` (+ `SHA256SUMS.asc` с GPG-ключом) | — | SHA-256 всех файлов выше |

Каждый файл получает attestation происхождения (SLSA build provenance) от GitHub.

## 1. Подготовка (ветка `develop`)

- [ ] Все PR версии влиты в `develop`, CI зелёный: `CI` (fmt + clippy, cargo-deny,
      build + test на трёх ОС, doctor в контейнерах), `Quality gates`, `Desktop`.
- [ ] Ручной прогон `Desktop` (Actions → Desktop → Run workflow) на `develop` зелёный:
      пакеты всех ОС собираются, тесты оболочки с настоящим daemon проходят на каждой ОС.
- [ ] Версия `X.Y.Z` в четырёх местах: `Cargo.toml` (`[workspace.package]`),
      `desktop/package.json`, `desktop/src-tauri/Cargo.toml`,
      `desktop/src-tauri/tauri.conf.json`; затем `cargo update -w` и
      `(cd desktop/src-tauri && cargo update -w)`. Проверка: `scripts/release/version.sh`.
- [ ] (Если ведётся) `CHANGELOG.md`: раздел `## [X.Y.Z]` — он попадёт в начало заметок релиза.
- [ ] `cargo deny check advisories bans licenses sources` и `(cd desktop && pnpm audit --prod)`
      без находок.
- [ ] Гейты качества и производительности зелёные на реальном железе профилей A–C
      (Phase 10, `docs/quality/README.md`; `Quality gates` вручную, профиль `nightly`).
- [ ] Soak-тест 24 ч (`jafari-nano serve` под нагрузкой) без утечек и падений — Phase 14.
- [ ] Подпись: секреты из [SIGNING.md](SIGNING.md) заведены или осознанно выпускаем без
      подписи (тогда в заметках релиза — как обойти SmartScreen/Gatekeeper).
- [ ] Dry run: Actions → Release → Run workflow на `develop`. Итог: артефакт
      `jafari-nano-release-vX.Y.Z` со всеми файлами таблицы, в логах «signing with …»
      там, где ожидается подпись.

## 2. Проверка пакетов (чистая машина/VM каждой ОС, файлы из dry run)

| Проверка | deb | rpm | AppImage | tar.gz | Win NSIS | Win MSI | Win zip | macOS dmg | macOS tar.gz |
|---|---|---|---|---|---|---|---|---|---|
| `sha256sum -c SHA256SUMS --ignore-missing`, `gh attestation verify` | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| Установка без ошибок; подпись видна (Свойства → Цифровые подписи; `spctl -a -vv`) | [ ] | [ ] | — | — | [ ] | [ ] | [ ] | [ ] | [ ] |
| `jafari-nano --version` = X.Y.Z, `jafari-nano doctor` | [ ] | [ ] | — | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| `systemctl --user enable --now jafari-nano`, `jafari-nano status` отвечает, `systemctl --user stop` — graceful (SERVICE.md) | [ ] | [ ] | — | — | — | — | — | — | — |
| Desktop: окно открывается, «Запустить daemon» стартует встроенный sidecar, все 11 разделов без ошибок | [ ] | [ ] | [ ] | — | [ ] | [ ] | — | [ ] | — |
| Desktop: выход останавливает свой sidecar (на Windows — вместе с llama-server), внешний daemon не трогается | [ ] | [ ] | [ ] | — | [ ] | [ ] | — | [ ] | — |
| Импорт GGUF и ответ модели в Playground (llama.cpp скачивается `runtime install`) | [ ] | — | — | — | [ ] | — | — | [ ] | — |
| Обновление поверх предыдущей версии: данные и конфиг на месте | [ ] | [ ] | [ ] | — | [ ] | [ ] | — | [ ] | — |
| Удаление: программа удалена, `~/.local/share/jafari-nano` (`%LOCALAPPDATA%\jafari-nano`) остался | [ ] | [ ] | — | — | [ ] | [ ] | — | [ ] | — |
| deb CLI ↔ deb Desktop заменяют друг друга без конфликта файлов | [ ] | [ ] | — | — | — | — | — | — | — |

## 3. Выпуск (только с разрешения владельца)

- [ ] PR `develop → main` влит (правило ветки `main`).
- [ ] Тег на коммите `main`: `git tag -s vX.Y.Z -m "Jafari Nano X.Y.Z" && git push origin vX.Y.Z`.
      Workflow `Release` проверяет, что тег = версия и коммит в `main`, собирает и
      подписывает пакеты, создаёт **черновик** релиза со всеми файлами.
- [ ] Черновик: файлы на месте (сверить с таблицей), заметки отредактированы
      (известные ограничения, требования к железу, как проверить подпись).
- [ ] Публикация черновика — вручную владельцем. Теги неизменны (ruleset «Релизы»):
      исправление = новая версия.

## 4. После выпуска

- [ ] Smoke с опубликованных файлов на одной машине каждой ОС.
- [ ] `./deploy.sh server update vX.Y.Z` на тестовом сервере.
- [ ] Открыть следующую версию (`X.Y.Z+1` в четырёх местах) в `develop`.

## Что проверяется автоматически

- **Каждый PR:** fmt/clippy, cargo-deny, сборка и тесты workspace на Linux/Windows/macOS,
  doctor в контейнерах Profile A/A1, детерминированные гейты качества.
- **PR, меняющий desktop/, packaging/, scripts/release/ (и еженедельно):** типы, линтер,
  формат, vitest и сборка UI; сборка daemon для 4 целей; тесты оболочки Tauri на трёх ОС
  с настоящим daemon как sidecar; установщики Desktop трёх ОС; установка deb CLI на
  runner и `systemd-analyze verify` unit'а; SBOM; `SHA256SUMS`.
- **Не проверяется автоматически:** запуск окна Desktop (GUI), установка Desktop-пакетов,
  подпись и нотаризация без секретов, железо профилей A–C, soak 24 ч.
