# Jafari Terminal × Jafari Nano

Терминал управляет локальным daemon'ом: запускает, останавливает, показывает статус и
системную панель. Код на Rust лежит в `crates/nano-client/examples/terminal.rs` — его
можно перенести в Tauri-команду как есть.

```bash
cargo run -p nano-client --example terminal -- start    # jafari-nano serve в фоне
cargo run -p nano-client --example terminal -- status   # GET /health + /api/v1/system
cargo run -p nano-client --example terminal -- stop     # SIGTERM → graceful shutdown
```

- **Поиск daemon'а.** Daemon находится через `<data_dir>/daemon.json` (pid, адрес), порт в код не зашит. Если daemon уже запущен, `start` не стартует второй: один daemon на data dir.
- **Переменные окружения.** `JAFARI_NANO_BIN` — путь к бинарнику. `JAFARI_NANO_API_KEY` — ключ, если включён `api.require_auth`.
- **Статус в UI.** Для «живого» статуса опрашивайте `/ready` (там `capabilities.router`, `notes`) и `/api/v1/stats`: запросы, латентность, очередь.
