# Примеры интеграции (TD-029)

Все примеры работают с запущенным `jafari-nano serve` (по умолчанию `http://127.0.0.1:8690`) и
используют SDK из `sdk/` или `crates/nano-client`. Адрес меняется через `NANO_URL`, ключ —
через `JAFARI_NANO_API_KEY`.

| Каталог | Для чего | Как запустить |
|---|---|---|
| `streaming/` | SSE-стрим чата: curl, Node (`@jafari/nano-client`), Python (stdlib) | `sh curl.sh`, `node stream_chat.mjs`, `python3 stream_chat.py` |
| `storage/` | Jafari Storage: эмбеддинги файлов через `/v1/embeddings` | `python3 storage/embed_files.py <files…>` |
| `terminal/` | Jafari Terminal: start/stop/status daemon'а | `cargo run -p nano-client --example terminal -- status` |
| `studenthub/` | StudentHub: очередь + пул воркеров на несколько инстансов, backoff по `Retry-After` | см. `studenthub/README.md` |
| `charts/` | Jafari Charts: `/metrics` и результаты бенчмарков в формате `data + xKey + series` | `python3 charts/export_for_charts.py` |
| `headless/` | Сервер без GUI: конфиг, systemd user unit, ключ API | `sh headless/setup.sh <app> [tenant]` |
| `cli/` | Тур по CLI: модели, run/chat, знания, бенчмарк, daemon | `sh cli/tour.sh` |
