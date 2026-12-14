# Phase 11 — CLI и HTTP API: отчёт

- **Дата:** 2026-12-02, ветка `feat/phases-1-12`.
- **Объём работ:**
  - `crates/nano-api` — сервер API v1;
  - `crates/jafari-nano` — CLI и daemon;
  - `crates/nano-client` — Rust SDK;
  - `sdk/typescript`, `sdk/python`;
  - `examples/`;
  - `packaging/systemd/`;
  - `docs/api/`: `openapi.json`, `README.md`, `SERVICE.md`;
  - этот документ.
- **Что не менялось:** `nano-core`, корневой `Cargo.toml`, `nano-engine`, `nano-router`, `nano-algo`. В других crate'ах тоже ничего не менялось.
- **Стенд:** i5-12400, WSL2, 4 vCPU, без GPU. Стенд **шумный**: параллельно работали llama-server'ы и сборки других агентов, loadavg 6–7. Замеры латентности — верхняя оценка.

## 1. Что сделано

### 1.1 `nano-api`: сервер (axum 0.8)

**Слои**, снаружи внутрь:

1. CORS (по умолчанию выключен);
2. лимит тела;
3. `X-Request-Id`;
4. метрики;
5. auth + rate limit;
6. лимит параллельности;
7. таймаут;
8. обработчик.

**Безопасность.**

- **Bind.** Только loopback. Не-loopback bind отклоняется без `allow_external` и `require_auth` (`check_bind`, тест `external_bind_is_refused`).
- **Ключи.** Формат `jnk_<id>_<secret>`. Хранится только sha256 с солью, файл `0600`, сравнение за постоянное время, секрет показывается один раз. Отзыв действует без рестарта.
  - У ключа есть tenant: изоляция знаний, памяти, задач и истории решений.
  - Ключ может быть admin: доступ к ключам, логам, конфигу, рекомендациям.
- **Rate limit.** Token bucket на ключ или IP: `429` + `Retry-After`.
- **Лимиты и ошибки.** `413`, `415`, `503` при превышении параллельности, `504` по таймауту. Ошибки — структурный конверт с кодом, `retryable`, `request_id`.

**SSE в формате OpenAI.**

- Последовательность чанков: роль → дельты → финальный чанк с расширением `nano` → `usage` → `[DONE]`.
- Ошибка посреди стрима приходит событием, затем `[DONE]`.
- **Отмена:** разрыв соединения, `POST /api/v1/requests/{id}/cancel` или таймаут.

**Фоновые задачи (jobs).** Ограниченный реестр, видимость по tenant'у, отмена. Через задачи идут:

- регистрация и загрузка моделей;
- ingestion знаний (PDF разбирается в дочернем процессе `jafari-nano __pdf-worker`);
- `benchmark/run micro`.

**Метрики.** Prometheus `/metrics`: запросы и латентность по маршрутам, отказы по причинам, in-flight, RSS процесса, загруженные модели, очередь инференса, кэш.

**Graceful shutdown** по SIGINT/SIGTERM:

1. новые соединения не принимаются;
2. задачи отменяются;
3. in-flight запросы дорабатывают до 10 с, оставшиеся отменяются;
4. останавливается движок и выгружаются модели.

**OpenAPI 3.1** (`docs/api/openapi.json`): 42 пути, 46 операций. Спецификацию генерирует `docs/api/gen_openapi.py`. Контрактный тест сверяет таблицу маршрутов со спецификацией в обе стороны, проверяет `$ref`, уникальность `operationId` и объявление path-параметров.

### 1.2 Движок: Nano engine (Phase 6) и fallback

- **`attach_orchestrator`** (`src/orchestrator.rs`) собирает `nano_engine::Engine` из частей daemon'а:
  - **тот же** `ModelManager` — одна копия модели, одна очередь допуска для API load/unload и инференса;
  - ленивый RETRIEVAL-исполнитель: хранилище знаний открывается при первом retrieval-шаге, так что эмбеддер не грузится в простое;
  - `nano.db` для кэша и памяти;
  - снимки ресурсов с кэшем на 1 с.
- **Что получает API:**
  - `model: "auto"`, `nano.force_route`, `nano.collections`;
  - решения роутера в `provenance`;
  - `GET /api/v1/stats` (`EngineStats`);
  - `GET /api/v1/router/stats` (`{router, recent}`).

  Это проверено на mock-бэкенде и на реальном llama-server.
- **Отмена.** Токен API превращается в `Engine::cancel(request_id)`. Будущее `run` опрашивается первым (`biased`), поэтому id успевает зарегистрироваться до отмены. После отмены ожидание ограничено 30 с.
- **Fallback.** `PinnedModelEngine` используется, **только если движок не собрался**. Тогда:
  - работают только закреплённые модели, `auto` отвечает `unsupported`;
  - `/ready` показывает `router: false` и причину в `notes`;
  - `/api/v1/system` показывает `engine = "pinned-model"`.

### 1.3 CLI `jafari-nano`

**Команды:**

- `serve`, `stop [--force]`, `status`;
- `models list|add|remove|inspect|load|unload|accept-license`;
- `runtimes list|status`;
- `chat` (REPL: `/reset`, `/exit`);
- `run [--mode] [--model] [--explain] [--json] [--stream]`;
- `benchmark …` — проброс в nano-bench с `--out-dir`;
- `knowledge add|list|search`;
- `cache stats`, `memory stats`;
- `logs [--follow]`, `diagnose`;
- `api-keys create [--admin]|list|revoke`;
- `optimize …` (nano-optimize);
- скрытая `__pdf-worker`.

Команды Phase 1 не изменились.

**Daemon.**

- Один daemon на data dir: `daemon.lock` (`File::try_lock`, внутри pid) и `daemon.json` (`0600`, публикуется после bind). Устаревший файл распознаётся по свободному lock'у.
- `stop` посылает SIGTERM командой `kill`, без unsafe. В Windows нужен `--force`.

**Режим клиента.**

- Daemon находится по `JAFARI_NANO_URL` или `daemon.json`, после чего `run`, `chat`, `models`, `knowledge`, `benchmark list/micro`, `cache` и `memory` идут к нему по HTTP. Второй llama-server не поднимается (тест `run_through_daemon_uses_one_model_instance`: у daemon'а ровно один дочерний llama-server).
- Без daemon'а те же команды работают in-process с тем же движком.
- Коды выхода одинаковы в обоих режимах: 2, 3, 4, 5, 6, 7, 8, 9, 130.

**Остальное.**

- **TLS.** Ring-провайдер rustls ставится один раз при старте `main`, в `Services::open` и в SDK. reqwest собран с `rustls-no-provider`: без провайдера любой HTTP-клиент паниковал бы. Тест `http_clients_can_be_created_in_the_binary`.
- **`--explain`** печатает маршрут, исполнителя, модель, решение (класс, уверенность, стадия, причины), кэш, эскалации, degraded и статистику.

### 1.4 SDK (TD-028)

- **Rust, `nano-client`:**
  - все эндпоинты, стрим `EventStream<T>`, `wait_job`, `DaemonInfo`;
  - `ClientError` с `code()`, `status()`, `is_retryable()`, `retry_after_secs`;
  - фича `tls`; пример `examples/terminal.rs`.
- **TypeScript, `sdk/typescript`:** без зависимостей, `fetch`, Node ≥ 20. Стрим — async-генератор, `break` отменяет запрос. Есть типы `.d.ts`.
- **Python, `sdk/python/jafari_nano.py`:** один файл, только stdlib (`http.client`). Стрим — генератор, `close()` отключает соединение.

### 1.5 Примеры (TD-029) и сервис

- **`examples/`:**
  - `streaming/` — curl, Node, Python;
  - `storage/` — эмбеддинги;
  - `terminal/` — start/stop/status;
  - `charts/` — `/metrics` и бенчмарки в формате Jafari Charts;
  - `headless/` — конфиг (проверен `config validate`) и `setup.sh`; позже конфиг переехал в `packaging/systemd/config.toml`, а `setup.sh` заменён `./deploy.sh server install`;
  - `cli/tour.sh` (позже заменён разделом «Тур по CLI» в `examples/README.md`);
  - `studenthub/` — очередь + пул воркеров на несколько инстансов, backoff по `Retry-After`.

  В StudentHub-примере прямо сказано: **не** один слабый инстанс на тысячи пользователей, а масштабирование числом инстансов.
- **`packaging/systemd/jafari-nano.service`** — hardened user unit:
  - `ProtectSystem=strict`, `ProtectHome=read-only`, запись только в data dir;
  - `PrivateDevices`, `NoNewPrivileges`, `RestrictAddressFamilies`;
  - `UMask=0077`, `TimeoutStopSec=45`.

  `systemd-analyze --user verify` проходит чисто (systemd 255).
- **`docs/api/SERVICE.md`** — Linux, Windows (Ctrl-C или `stop --force`), macOS (launchd).

## 2. Эндпоинты

Все эндпоинты из задания и все запросы Phase 12 реализованы на реальных данных. Полная таблица — в `docs/api/README.md`.

**Работают при условии:**

- `/v1/chat/completions`, `/v1/completions`, `/api/v1/stats`, `/api/v1/router/stats` — нужен движок. В fallback stats отвечают `501`.
- `/v1/embeddings` — нужен установленный статический эмбеддер, иначе `unsupported`.
- `POST /api/v1/benchmark/run` — только `micro`. Наборы с llama-server запускаются из CLI: второй llama-server рядом с daemon'ом исказил бы замер, поэтому через API — `unsupported`.
- `GET /api/v1/logs` — нужен `logging.to_file = true`, иначе `unsupported` с подсказкой.

**Добавлено по запросу Phase 12:**

- `GET /api/v1/stats`; `recent` в `router/stats`; полные схемы `RouterStats` / `EngineStats` / `DecisionRecord`;
- `GET/POST/DELETE /api/v1/keys`;
- `GET /api/v1/logs`;
- `GET /api/v1/config` (только чтение, PATCH не делался);
- `GET /api/v1/memory/sessions[/{id}]`, `DELETE /api/v1/memory/sessions/{id}`, `GET/DELETE /api/v1/memory/facts[/{id}]`, `POST /api/v1/memory/clear`;
- `DELETE /api/v1/knowledge/documents/{id}`, `GET /api/v1/knowledge/collections`, `DELETE /api/v1/knowledge/collections/{name}`;
- `GET /api/v1/optimize/recommendations`.

## 3. Критерии выхода (ROADMAP)

| Критерий | Статус | Чем подтверждено |
|---|---|---|
| e2e-тесты API | ✅ | `crates/nano-api/tests/{api,admin,contract,tls}.rs` (36) + `e2e_real.rs` на реальной модели; `crates/jafari-nano/tests/daemon.rs` (10, бинарник + daemon + реальная модель) |
| По умолчанию API недоступен снаружи | ✅ | `external_bind_is_refused`: `0.0.0.0` без `allow_external` — `permission_denied`, без auth — тоже; default bind `127.0.0.1` |
| Документация сгенерирована и проверена | ✅ | `openapi.json` из `docs/api/gen_openapi.py`, контрактный тест (маршруты = спецификация в обе стороны, `$ref`, path-параметры); `README.md`, `SERVICE.md` |
| systemd unit | ✅ | `systemd-analyze --user verify` чисто |

## 4. Тесты и проверки

Все команды запускались с `CARGO_BUILD_JOBS=2`.

| Команда | Результат |
|---|---|
| `cargo test -p nano-api` | 20 unit + 26 api + 6 admin + 3 contract + 1 tls — ok |
| `NANO_TEST_LLAMA_DIR=… NANO_TEST_MODELS_DIR=… cargo test -p nano-api --test e2e_real` | ok: движок + реальный llama-server (SmolLM2-135M) |
| `cargo test -p jafari-nano` (с теми же переменными) | 14 unit + 11 cli + 10 daemon — ok |
| `cargo test -p nano-client` | 6 unit + 1 doc — ok; пример `terminal` проходит clippy |
| `cargo clippy -p {nano-api,nano-client,jafari-nano} --all-targets --all-features -- -D warnings` | чисто, в том числе с зависимостями |
| `node --test test/` (`sdk/typescript`, Node 20.20.2) | 10/10 |
| `python3 -I -m unittest discover -s sdk/python/tests` | 8/8 |
| `systemd-analyze --user verify packaging/systemd/jafari-nano.service` | чисто |
| `jafari-nano config validate examples/headless/config.toml` (теперь `packaging/systemd/config.toml`) | valid |

**Что проверяют тесты.**

- **Безопасность:** auth (нет ключа, неверный, отозван); tenant-изоляция задач, памяти, знаний и решений роутера; admin-only эндпоинты (403); отказ внешнего bind.
- **Лимиты:** rate limit `429` + `Retry-After`; тело `413`; `415`; параллельность `503`; таймаут `504` и событие `timeout` в стриме; порт занят — `resource_exhausted`.
- **Формат:** форма OpenAI-ответа и SSE; ошибка посреди стрима.
- **Отмена и задачи:** отмена разрывом соединения и через endpoint (`499`); задачи (загрузка/выгрузка модели, отмена до старта).
- **Shutdown:** graceful (drain, затем cancel; короткие запросы успевают).
- **Движок:** fallback и его объяснение в `/ready`; `auto`-маршрутизация (247 через `algo.arith` без загрузки модели); `recent` по tenant'ам.
- **Админ-эндпоинты:** редактирование логов и конфига; ключи (create, use, revoke); память и знания (удаление, коллекции); рекомендации.
- **CLI:** один daemon на data dir, клиентский режим, одна копия модели.

## 5. Замеры

Release-сборка: `cargo build -p jafari-nano --release`, бинарник 27.9 МБ.

- **Скрипт:** свой daemon во временном data dir, остановка через `jafari-nano stop` (exit 0, daemon exit 0).
- **Клиент:** Python `http.client` с keep-alive.
- **Модель:** SmolLM2-135M-Instruct Q4_K_M.
- **Нагрузка стенда:** loadavg 4.7–6.2.

**Память daemon'а (RSS)**

Первые замеры (2026-12-02) и повторные после исправлений (2026-12-15, раздел 5.1). До/после
2026-12-15 — один и тот же метод на одном стенде, оба бинарника замерены в один прогон.

| Что | 2026-12-02 | 2026-12-15, до | 2026-12-15, после |
|---|---|---|---|
| Голый бинарник, `jafari-nano version` (max RSS) | 9.1 МиБ | — | — |
| `serve` в простое (2 с после старта, движок подключён, runtime есть, модели нет) | 21.9 МиБ | 22.4 МиБ | **9.3 МиБ** (9.3–9.4) — цель < 15 выполнена |
| то же без runtime (как в регрессионном тесте) | — | 20.9 МиБ | 7.9 МиБ, на CI 8.5 МиБ |
| после `/health`×300, `/ready`, `/system` | 23.0 МиБ | 23.2 МиБ | 10.8–11.0 МиБ |
| после 50 запросов `auto` (ALGORITHMIC, роутер и классификатор в работе) | 25.1 МиБ | 25.1 МиБ | 14.7–14.8 МиБ |
| с загруженной моделью | 26.0 МиБ + 322.6 МиБ у llama-server | — | — |

Эмбеддер (~64 МБ) и хранилище знаний в простое не грузятся (так было и раньше).

**Задержки, release**

| Что | p50 | p95 |
|---|---|---|
| `GET /health` (round trip) | 0.089 мс | 0.131 мс |
| `auto` + арифметика: весь запрос | 0.49 мс | 0.66 мс |
| … из них движок (`nano.stats.total_ms`) | 0.14 мс | 0.20 мс |
| **Накладные расходы API** на закреплённую модель, 1 токен (wall − `total_ms` движка, n = 20) | **0.73 мс** | **0.77 мс** |
| 1 токен на SmolLM2 через API целиком | 61.6 мс | — |

**Debug-сборка** (`e2e_real`, движок + реальный llama-server):

- накладные расходы API — p50 1.19 мс, p95 1.62 мс;
- первый вызов с загрузкой модели — 1008 мс;
- от разрыва соединения до отмены в движке — **12 мс**, llama-server сразу в простое (подтверждено по CPU за два окна по 200 мс).

### 5.1 RSS daemon'а в простое: диагностика и исправления (2026-12-15)

**Метод.** `cargo build --release -p jafari-nano` (символы оставлены: на отображаемые
сегменты это не влияет). `jafari-nano serve --port 0` с пустым временным data dir,
runtime llama.cpp из `~/.cache/jafari-nano/runtimes` (probe проходит), модели нет. Перед
стартом файл бинарника выбрасывается из page cache (`posix_fadvise(DONTNEED)`) и читается
заново. Через 2 с после строки `listening` читаются `VmRSS`, `RssAnon`, `RssFile` из
`/proc/<pid>/status`, разбивка — по `/proc/<pid>/smaps` и `pagemap`. 3 прогона на бинарник,
бинарники чередуются. Ядро WSL2 6.18, ext4.

**Куда уходила память (22.4 МиБ до исправлений).**

| Часть | МиБ | Что это |
|---|---|---|
| Код бинарника (`r-xp`) | 10.3 | ~170 окон по 64 КиБ из 276: ядро при каждом page fault отображает окно целиком (fault-around), если страницы есть в page cache. Исполняется ~1.8k функций на 1.7 МиБ, но они разбросаны по всем 17 МиБ `.text` |
| Read-only данные (`r--p`) | 5.0 | из них ~3 МиБ — веса классификатора роутера: `Classifier::builtin()` считал контрольную сумму по всему встроенному файлу; ~1 МиБ — таблица релокаций `.rela.dyn` (45k записей), её читает загрузчик |
| Анонимная память | 4.7 | из них 2.9 МиБ — копия весов классификатора в куче (`Vec<i8>` + `Vec<f32>`); 0.85 МиБ — `.data.rel.ro` после релокаций; куча ~0.7 МиБ; стеки потоков — десятки КиБ |
| libc, libm, ld.so | ~2 | общие библиотеки |

Куча, потоки tokio (2 воркера), SQLite и арены аллокатора в простое малы: аллокатор и число
воркеров настраивать незачем. RSS — это почти целиком отображённые страницы файла
бинарника. Поэтому помогает не «освободить память», а не трогать лишний код и данные при
старте.

**Что сделано** (вклад — по замерам с чередованием, точность ±0.3 МиБ: раскладка page cache
меняет результат):

| Изменение | Где | Вклад |
|---|---|---|
| Веса классификатора читаются на месте: из `.rodata` для встроенных, из прочитанного файла для `router.classifier_path`. Для встроенных не пересчитывается контрольная сумма всего файла: она лежит в самом файле, совпадение проверяет тест `builtin_weights_checksum_matches`. Строки весов подгружаются в память по мере запросов | `nano-router/src/classifier.rs` | −5.8 МиБ |
| Ключи линковки (`crates/jafari-nano/build.rs`, только Linux/glibc): `-z keep-text-section-prefix` выносит холодный код в `.text.unlikely`; `-z pack-relative-relocs` (DT_RELR) заменяет 1 МиБ `.rela.dyn` битовой картой в 14 КиБ. DT_RELR требует glibc ≥ 2.36, поэтому включается, только если glibc сборочной машины его поддерживает (сборки под Ubuntu 22.04 его не получают) | `jafari-nano/build.rs` | −1.0 МиБ |
| `serve` разбирается отдельной маленькой clap-структурой: полное дерево команд (вместе с деревьями `benchmark` и `optimize`) строится только для остальных команд, `--help`, `--version` и ошибок разбора | `jafari-nano/src/cli.rs` | −0.4…−1.4 МиБ |
| HTTP-клиент к llama-server (reqwest, hyper, rustls) создаётся при первом обращении к модели | `nano-infer/src/llama.rs` | −0.4 МиБ |
| Горячие функции рядом. Функции, которые `serve` вызывает при старте, а затем на первых запросах, линкуются подряд в секцию `.text.jn_hot` перед `.text`. Работает только в оптимизированных сборках под Linux/glibc. Список `crates/jafari-nano/link/hot-functions.txt` строит `scripts/hot-functions.py`, build.rs превращает его в linker script | `jafari-nano/build.rs`, `link/hot-functions.txt` | −5.0 МиБ |

**Как строится список горячих функций.** Скрипт запускает daemon под ptrace и ставит int3 на
первый байт каждой функции бинарника. Первый вызов функции записывается, байт
восстанавливается. Сценарии:

- пустой data dir без runtime;
- повторный старт на том же data dir, с runtime.

В каждом сценарии daemon 3 с стоит в простое, потом получает `/health`, `/ready`,
`/system`, `/v1/models`, `/metrics` и 5 запросов `auto`. Результат: 1 923 функции старта и
858 функций запросов, вместе 2.8 МиБ кода.

В шаблонах заменены на `*` части имён, которые меняются между сборками и версиями
toolchain: дизамбигуаторы крейтов и обратные ссылки v0-манглинга, суффикс ThinLTO
`.llvm.<n>`. Устаревшая строка ни с чем не совпадает. Это стоит только RSS и сборку не
ломает. Регенерация:

```bash
CARGO_PROFILE_RELEASE_STRIP=false cargo build --release -p jafari-nano
python3 scripts/hot-functions.py target/release/jafari-nano
```

Нужна после обновления toolchain или крупного рефакторинга пути запуска. Тест ниже
сообщает об этом сам.

Итог: 22.4 → **9.3 МиБ** в простое с runtime и 7.9 МиБ без него. Анонимной памяти из этого
1.7 МиБ, код бинарника в памяти — 2.4–2.9 МиБ вместо 10.3.

Функциональность не менялась:

- классификатор даёт те же логиты (тест сравнивает с проверенной загрузкой);
- ошибки и справка CLI те же (тест сравнивает с полным деревом);
- раскладка кода меняет только адреса функций.

**Регрессионный тест** `crates/jafari-nano/tests/idle_rss.rs` (только Linux): daemon без
runtime в пустом data dir, бинарник предварительно перечитан в page cache, `VmRSS` через
2 с.

- Анонимная память ≤ 4 МиБ проверяется всегда, в том числе в debug. Ловит жадные
  аллокации при старте: копия весов давала 4.6 МиБ, сейчас 1.7 МиБ в release и 2.8 МиБ в
  debug.
- `VmRSS` < 11 МиБ проверяется только для оптимизированного бинарника: `cargo test
  --release` или `JAFARI_NANO_RSS_BIN=<путь>`.
  - Сейчас 7.9 МиБ локально и 8.5 МиБ на CI.
  - Без раскладки горячих функций — 13.6–15.9 МиБ, исходный бинарник — 20.9 МиБ. В обоих
    случаях тест падает.
  - Порог ниже цели в 15 МиБ намеренно: устаревший список функций виден раньше, чем
    цель окажется под угрозой. Сообщение теста подсказывает, как пересобрать список.
- В CI проверка идёт в job'е `doctor in Profile A/A1 containers`, где release-бинарник
  уже собран.

**Ограничения.**

- Число зависит от ядра и состояния page cache. На ядре 6.18 (WSL2) fault-around
  отображает большие folio целиком. Без раскладки горячих функций один и тот же бинарник
  давал от 12 до 16 МиБ. С раскладкой разброс 7.7–8.2 МиБ.
- Сборки пакетов под Ubuntu 22.04 (glibc 2.35) не получают DT_RELR, это примерно +0.7 МиБ.
  Раскладка горячих функций у них работает.
- Под нагрузкой RSS растёт: запросы подгружают код вне списка и строки весов
  классификатора. После 50 запросов `auto` — 14.7 МиБ, раньше было 25.1. Это страницы
  файла, ядро может их вытеснить.
- Дальше резерв — только откладывание инициализации: SQLite (реестр моделей и хранилище
  кэша/памяти, ~1.6 МиБ кода) и сборка Nano engine (~1 МиБ). Это переносит ошибки
  `nano.db` со старта на первый запрос, поэтому не делалось.

## 6. Зависимости

Новых внешних crate'ов нет: всё из workspace или уже было в графе.

- **`nano-api`:**
  - `axum` (без default-фич: http1, json, matched-path, query, tokio);
  - `tower-http` (cors), `futures-util`, `tokio-util` (CancellationToken);
  - `sha2` (хеши ключей);
  - `uuid` (getrandom, CSPRNG для секретов);
  - `rustls 0.23` ring — та же версия и фичи, что у nano-infer; нужен, чтобы поставить провайдер;
  - `nano-engine` (движок), `nano-optimize` (рекомендации).
- **`jafari-nano`:** `nano-api`, `nano-client` (tls), `nano-infer`, `nano-knowledge`, `nano-bench`, `nano-optimize`, `tokio`, `futures-util`.
- **`nano-client`:** `reqwest` (+ фича `query`), `futures-util`, `serde`, `serde_json`, `thiserror`, `tokio`; опционально `rustls` (фича `tls`).
- **SDK TS/Python:** зависимостей нет.
- Сборка обходится без cmake.

## 7. Черновики TD

- **TD-новый «API: admin-ключи».**
  - Управление ключами, логи, конфиг и рекомендации доступны только admin-ключу.
  - При `require_auth = false` вызывающий с loopback без ключа — admin: он и так читает data dir.
  - `last_used_at` хранится в памяти daemon'а, без записи в файл на каждый запрос.
- **TD-новый «История решений видна только своему tenant'у».** `DecisionRecord.preview` содержит начало текста запроса. Ключ без admin получает только свои записи, агрегаты общие.
- **TD-новый «Fallback движка явный».**
  - Если Nano engine не собрался, daemon работает с закреплёнными моделями.
  - Причина видна в `/ready.notes` и в `system.engine`.
  - Ни один ответ не заявляет маршрутизацию, которой не было: `decision: null`.
- **TD-новый «Бенчмарки с llama-server — только из CLI».** Через API запускается только `micro`. Второй llama-server рядом с daemon'ом исказил бы замер.
- **TD-новый «Daemon: lock + daemon.json».**
  - Один daemon на data dir.
  - Клиенты находят его по `daemon.json` (`0600`), порт в код не зашит.
  - Устаревший файл распознаётся по свободному lock'у.

## 8. Риски и ограничения

- **Отмена в движке.** При отмене или таймауте шага `nano-engine` **роняет** future исполнителя (`select!` в `engine.rs`), а не даёт ему увидеть `step_cancel`. Поэтому путь nano-infer «graceful cancel → подтверждение простоя → kill» не срабатывает: счётчики `graceful_cancels` / `cancel_kills` остаются 0.

  На практике llama-server останавливается, когда закрывается HTTP-стрим: CPU в простое сразу, проверено в e2e. Но подтверждения и kill-эскалации на случай зависшего вычисления нет. Запрос — §9.
- **Windows и macOS** вручную не проверялись. На Windows для `stop` нужен `--force`, graceful-остановка — только через Ctrl-C.
- **Нагрузка на стенд.** Замеры шли при loadavg 6–7 и с llama-server'ами других агентов: задержки — верхняя оценка.
- **`GET /api/v1/optimize/recommendations`** хеширует файл модели для поиска autotune: первый вызов на большой модели занимает секунды. Эндпоинт только для admin.

### 8.1 Исправлено при финальной проверке (координатор, 2026-12-02)

- **Клиенты без системных CA-сертификатов.** reqwest 0.13 с rustls проверяет сертификаты
  через `rustls-platform-verifier`, которому нужны системные корни даже для клиента,
  ходящего только по `http://`. В минимальном контейнере без `ca-certificates`
  клиентский режим CLI падал с `invalid input: builder error`, а `nano-bench` в
  Docker-профилях — с той же ошибкой. Исправление: у клиентов только для plain HTTP
  (loopback в `nano-infer`, `http://` в `nano-client`, `nano-bench`) пустой набор корней
  `tls_certs_only([])`, так что `https` по-прежнему отклоняется, а не принимается молча.
  Регрессионный тест `clients_work_without_system_ca_certificates`
  (`crates/jafari-nano/tests/daemon.rs`) без исправления падает.
- **`nano-bench` без crypto-провайдера.** При сборке вместе с `jafari-nano` reqwest
  унифицируется с `rustls-no-provider`, и создание клиента паниковало. `nano-bench` теперь
  явно включает TLS и ставит провайдер `ring`.

## 9. Запросы к другим владельцам

1. **nano-engine.** При отмене и таймауте шага сначала вызывать `step_cancel.cancel()` и дождаться `exec.execute` с ограничением по времени (как делает nano-infer), а не ронять future. Тогда у llama-server будет подтверждённая остановка или kill.
2. **Корневой `Cargo.toml`.** Workspace-зависимость `tower` никем не используется (предупреждение cargo). nano-api обходится `tower-http` и axum.

## 10. Что осталось

- `PATCH /api/v1/config` — по заданию необязателен, не делался.
- Нативный Windows-сервис (SCM) — Phase 12 / упаковка.
- Ручная проверка systemd unit под реальной user-сессией с lingering: на стенде WSL2 проверена только статическая верификация.
