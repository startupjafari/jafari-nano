# Jafari Nano как сервис

`jafari-nano serve` — это daemon: один процесс на data dir, HTTP API на `127.0.0.1:8690`.
CLI, Desktop и SDK работают как его клиенты. Сам daemon не уходит в фон, этим занимается
менеджер сервисов ОС.

## Linux: systemd user service

Hardened unit лежит в `packaging/systemd/jafari-nano.service`. Сценарий со всеми шагами —
`examples/headless/setup.sh`.

```bash
install -Dm644 packaging/systemd/jafari-nano.service ~/.config/systemd/user/jafari-nano.service
sed -i "s|^ExecStart=.*|ExecStart=$(command -v jafari-nano) serve|" ~/.config/systemd/user/jafari-nano.service
systemctl --user daemon-reload
systemctl --user enable --now jafari-nano
loginctl enable-linger "$USER"        # сервис работает и без активной сессии
jafari-nano status                    # тот же daemon: CLI находит его через daemon.json
journalctl --user -u jafari-nano -f   # логи (stderr daemon'а)
```

Что настроено в unit'е:

- **Остановка.** `SIGTERM` запускает graceful shutdown:
  1. новые соединения больше не принимаются;
  2. in-flight запросы дорабатывают до 10 с, оставшиеся отменяются;
  3. движок останавливается, модели выгружаются.

  `TimeoutStopSec=45` перекрывает drain, остановку движка и выгрузку. `jafari-nano stop` делает то же самое: шлёт SIGTERM по pid из `daemon.lock` и ждёт освобождения lock'а.
- **Один daemon на data dir.** Второй `serve` с тем же `XDG_DATA_HOME` не стартует: lock занят, ошибка `resource_exhausted` называет pid и адрес первого. Несколько инстансов на одной машине = разные data dir и порты (`--port`).
- **Песочница.**
  - `ProtectSystem=strict` + `ProtectHome=read-only`; на запись открыт только `~/.local/share/jafari-nano`. Если `inference.models_dir` / `runtime_dir` лежат в другом месте, добавьте их в `ReadWritePaths`. Модели, импортированные в режиме `in_place`, только читаются, им хватает read-only.
  - Ещё: `NoNewPrivileges`, `PrivateTmp`, `PrivateDevices`, `Protect*`, `RestrictNamespaces`, `RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX`, `UMask=0077`.
- **GPU.** Для GPU-сборки llama.cpp (Vulkan/CUDA) удалите `PrivateDevices=yes`, иначе `/dev/dri` и `/dev/nvidia*` не будут видны.
- **Ресурсы.** `MemoryHigh`/`CPUQuota` закомментированы. Собственные лимиты движка задаются в `resources.*` в `config.toml`: профиль, параллельность, `min_free_ram_mb`.

### Доступ извне

По умолчанию API слушает только loopback. Чтобы открыть его во внутреннюю сеть:

```toml
[api]
bind = "0.0.0.0"
allow_external = true     # без этого не-loopback bind отклоняется
require_auth = true       # без этого тоже: внешний bind без ключей запрещён
```

```bash
jafari-nano api-keys create studenthub --tenant studenthub   # секрет показывается один раз
```

Если API смотрит наружу, ставьте перед ним обратный прокси (TLS, ограничение по IP). Ключи хранятся в `<data_dir>/api_keys.json` как sha256 с солью, режим файла `0600`.

## Windows

- Сигнала SIGTERM нет. Варианты остановки:
  - Ctrl-C в консоли `jafari-nano serve` — тот же graceful shutdown;
  - `jafari-nano stop --force` — завершает процесс без drain'а.
- Как сервис: Планировщик заданий («При входе в систему», действие `jafari-nano.exe serve`) или обёртка вроде WinSW/NSSM. Graceful-остановку они делают через Ctrl-C/Ctrl-Break, поэтому настройте сигнал остановки именно так.
- Data dir: `%LOCALAPPDATA%\jafari-nano`.
- Нативного Windows-сервиса (SCM) нет, это задача на Phase 12 (Desktop).

## macOS

LaunchAgent `~/Library/LaunchAgents/dev.jafari.nano.plist`:

```xml
<plist version="1.0"><dict>
  <key>Label</key><string>dev.jafari.nano</string>
  <key>ProgramArguments</key><array><string>/usr/local/bin/jafari-nano</string><string>serve</string></array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ExitTimeOut</key><integer>45</integer>
</dict></plist>
```

`launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/dev.jafari.nano.plist`. При остановке launchd шлёт SIGTERM, daemon завершается штатно. Песочницы уровня systemd здесь нет.

> Windows и macOS вручную не проверялись (стенд — Linux/WSL2).
