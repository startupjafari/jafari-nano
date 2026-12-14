# Jafari Nano как сервис

`jafari-nano serve` — это daemon: один процесс на data dir, HTTP API на `127.0.0.1:8690`.
CLI, Desktop и SDK работают как его клиенты. Сам daemon не уходит в фон, этим занимается
менеджер сервисов ОС.

## Linux: systemd user service

Hardened unit лежит в `packaging/systemd/jafari-nano.service`, шаблон конфига сервера —
`packaging/systemd/config.toml`. Ставит и обновляет их `./deploy.sh server` по ssh, от имени
пользователя на сервере, без sudo. Хост задаётся `--host user@host` или `DEPLOY_HOST`; без
хоста ни одна команда `server` не выполняется.

```bash
./deploy.sh server install --host nano@203.0.113.10   # бинарник, unit, конфиг (если его нет), llama.cpp b12859, enable --now
./deploy.sh server update  --host nano@203.0.113.10   # новый бинарник из текущего checkout'а, рестарт
./deploy.sh server update v0.2.0                       # то же из тега/ветки/коммита (сборка во временном worktree)
./deploy.sh server status                              # systemctl is-active + jafari-nano status
./deploy.sh server logs [--no-follow]                  # journalctl --user -u jafari-nano
./deploy.sh server backup                              # data dir + конфиг → .deploy/backups/*.tar.gz
./deploy.sh server down                                # disable --now; данные остаются
```

- **Что куда.** Бинарник — `~/.local/bin/jafari-nano` (в unit'е `ExecStart=%h/.local/bin/jafari-nano serve`),
  unit — `~/.config/systemd/user/`, конфиг — `~/.config/jafari-nano/config.toml`, данные —
  `~/.local/share/jafari-nano`. Существующий конфиг `install` не трогает.
- **Сборка.** Бинарник собирается локально (`cargo build --release`) и загружается как есть:
  машина сборки и сервер — Linux одной архитектуры, glibc на сервере не старее, чем у машины
  сборки. `install` и `update` проверяют `uname -sm` сервера.
- **Обновление без потери данных.** `update` заменяет только бинарник и unit, предыдущий
  бинарник остаётся в `~/.local/bin/jafari-nano.prev`. Если после рестарта daemon не отвечает
  60 с, `update` возвращает старый бинарник и перезапускает сервис.
- **Ключи API.** Шаблон конфига включает `require_auth = true`. Ключ создаётся на сервере:
  `ssh nano@203.0.113.10 '~/.local/bin/jafari-nano api-keys create studenthub --tenant studenthub'`.
- **Lingering.** `install` вызывает `loginctl enable-linger`, чтобы сервис работал без
  активной сессии. Если это запрещено политикой хоста, попросите администратора.
- **Резервная копия.** `backup` на время архивации останавливает сервис (согласованная копия
  `nano.db`) и запускает его снова. Модели и рантаймы не входят в архив (их можно скачать
  заново); `DEPLOY_BACKUP_MODELS=1` включает и их.
- **Проверка без сервера.** `DEPLOY_DRY_RUN=1 ./deploy.sh server install --host …` печатает
  все команды ssh и скрипты, ничего не выполняя.

### Из пакета deb/rpm

Пакеты релиза (`jafari-nano_<V>-1_amd64.deb` / `arm64.deb`, `.rpm`;
[RELEASE_CHECKLIST](../release/RELEASE_CHECKLIST.md)) ставят бинарник в `/usr/bin/jafari-nano`
и тот же unit как **user unit** `/usr/lib/systemd/user/jafari-nano.service`
(`ExecStart=/usr/bin/jafari-nano serve`, плюс `ExecStartPre` создаёт data dir до старта
песочницы). Шаблон серверного конфига — `/usr/share/doc/jafari-nano/examples/config.toml`.
Пакет ничего не включает сам: сервис запускает тот пользователь, которому принадлежат данные.

```bash
sudo apt install ./jafari-nano_0.1.0-1_amd64.deb      # или: sudo dnf install ./jafari-nano-0.1.0-1.x86_64.rpm
install -Dm600 /usr/share/doc/jafari-nano/examples/config.toml ~/.config/jafari-nano/config.toml   # для сервера
systemctl --user daemon-reload && systemctl --user enable --now jafari-nano
loginctl enable-linger "$USER"                        # работать без активной сессии
```

Desktop-пакет (`jafari-nano-desktop`) содержит тот же бинарник и unit, поэтому пакеты
взаимоисключающие: Desktop замещает `jafari-nano` (`Provides/Conflicts/Replaces`).
Обновление пакета не перезапускает сервис: `systemctl --user restart jafari-nano`.

Что настроено в unit'е:

- **Остановка.** `SIGTERM` запускает graceful shutdown:
  1. новые соединения больше не принимаются;
  2. in-flight запросы дорабатывают до 10 с, оставшиеся отменяются;
  3. движок останавливается, модели выгружаются.

  `TimeoutStopSec=45` перекрывает drain, остановку движка и выгрузку. `jafari-nano stop` (локально — `./deploy.sh down`) делает то же самое: шлёт SIGTERM по pid из `daemon.lock` и ждёт освобождения lock'а.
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
