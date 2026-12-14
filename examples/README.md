# Примеры интеграции (TD-029)

Все примеры работают с запущенным API: `./deploy.sh up` (по умолчанию `http://127.0.0.1:8690`) и
используют SDK из `sdk/` или `crates/nano-client`. Адрес меняется через `NANO_URL`, ключ —
через `JAFARI_NANO_API_KEY`.

| Каталог | Для чего | Как запустить |
|---|---|---|
| `streaming/` | SSE-стрим чата: curl, Node (`@jafari/nano-client`), Python (stdlib) | `sh curl.sh`, `node stream_chat.mjs`, `python3 stream_chat.py` |
| `storage/` | Jafari Storage: эмбеддинги файлов через `/v1/embeddings` | `python3 storage/embed_files.py <files…>` |
| `terminal/` | Jafari Terminal: start/stop/status daemon'а | `cargo run -p nano-client --example terminal -- status` |
| `studenthub/` | StudentHub: очередь + пул воркеров на несколько инстансов, backoff по `Retry-After` | см. `studenthub/README.md` |
| `charts/` | Jafari Charts: `/metrics` и результаты бенчмарков в формате `data + xKey + series` | `python3 charts/export_for_charts.py` |

Сервер без GUI (systemd user unit, конфиг, ключи API) ставится `./deploy.sh server install`,
см. [docs/api/SERVICE.md](../docs/api/SERVICE.md).

## Тур по CLI

Каждая команда принимает `--json` (один JSON-документ на stdout; ошибки — `{"error": {...}}`) и
возвращает стабильные коды: 0 ok, 2 неверный ввод, 4 не найдено, 5 лимит ресурсов,
6 не поддерживается, 7 не готово/backend, 8 таймаут, 9 нет прав, 130 отменено.
`./deploy.sh cli` — тот же `jafari-nano`, направленный на data dir, которым управляет `deploy.sh`.

```bash
./deploy.sh doctor
./deploy.sh model add ~/Downloads/SmolLM2-135M-Instruct-Q4_K_M.gguf --id demo   # хэширует и копирует в models dir
./deploy.sh cli models list
./deploy.sh cli models inspect demo                       # лицензия, оценка памяти, влезает ли

./deploy.sh cli run --local --model demo --explain "What is 17 * 23?"   # в этом процессе: загрузить, ответить, выгрузить

./deploy.sh up                                            # daemon: модель остаётся загруженной, команды ниже идут к нему
./deploy.sh cli status
./deploy.sh cli run --model demo --stream "Write a haiku about CPUs."
./deploy.sh seed                                          # демо-база знаний (seed.json)
./deploy.sh cli knowledge search "отпуск ночная смена" -k 3
./deploy.sh cli benchmark run micro --rounds 3
./deploy.sh cli cache stats
./deploy.sh cli diagnose --out /tmp/nano-support.json      # обезличенный пакет для поддержки
./deploy.sh down
```
