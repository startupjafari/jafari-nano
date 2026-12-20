# Jafari Nano HTTP API v1

Контракт — [`openapi.json`](openapi.json) (OpenAPI 3.1), генерируется `python3 docs/api/gen_openapi.py docs/api/openapi.json`. Тест `crates/nano-api/tests/contract.rs`
проверяет, что таблица маршрутов сервера и спецификация совпадают в обе стороны. Тот же
документ отдаёт сам сервер: `GET /openapi.json`.

- **Сервер:** `jafari-nano serve` — один daemon на data dir, адрес по умолчанию `http://127.0.0.1:8690`.
- **Как сервис:** [SERVICE.md](SERVICE.md).
- **Клиенты:**
  - Rust — `crates/nano-client`;
  - TypeScript — `sdk/typescript`, без зависимостей, Node ≥ 20 и браузер;
  - Python — `sdk/python/jafari_nano.py`, только stdlib;
  - CLI — тоже клиент: если daemon запущен, команды идут к нему.

## Безопасность по умолчанию

| Что | По умолчанию | Ключ конфигурации |
|---|---|---|
| Адрес | `127.0.0.1`. Не-loopback отклоняется без `allow_external = true` **и** `require_auth = true` | `api.bind`, `api.allow_external` |
| Ключи API | выключены (loopback). `Authorization: Bearer jnk_<id>_<secret>` | `api.require_auth`, `api.api_keys_file` |
| CORS | пусто (браузерные origin'ы запрещены). Без ключей (`require_auth = false`) daemon отвечает `403` на чужой `Host` (защита от DNS rebinding) и на `Origin`, которого нет в списке и который не совпадает с адресом самого daemon'а; `"*"` без ключей не действует | `api.cors_origins` |
| Тело запроса | 1 МиБ (загрузка документов — `knowledge.max_file_mb`) → `413` | `api.max_body_kb` |
| Rate limit | 120/мин на ключ (без ключа — на IP), token bucket → `429` + `Retry-After` | `api.rate_limit_per_minute` (0 = выкл.) |
| Параллельность | 16 запросов → `503 resource_exhausted` + `Retry-After` | `api.max_concurrent_requests` |
| Потоки событий (SSE задач и загрузок) | 64 всего, 8 на ключ/IP → `503 resource_exhausted` + `Retry-After`; слот `max_concurrent_requests` не занимают | `api.max_event_streams`, `api.max_event_streams_per_client` |
| Таймаут | 300 с → `504` или событие `timeout` в стриме | `api.request_timeout_secs` |
| Web-интерфейс | выключен. Статика из `api.web_ui_dir` раздаётся без ключа (кроме dot-файлов, с запретом встраивания во фрейм), `/api/*` и `/v1/*` — по прежним правилам | `api.web_ui`, `api.web_ui_dir` |

**Ключи.**

- Хранится только `sha256(salt‖secret)` с солью на каждый ключ. Файл `0600`, запись атомарная. Сравнение — за постоянное время. Секрет показывается один раз.
- Создание: `jafari-nano api-keys create <name> [--tenant T] [--admin]` или `POST /api/v1/keys`. Отзыв действует сразу, daemon перечитывает файл.
- **Tenant** ключа изолирует данные: знания, память, задачи, история решений роутера.
- **Admin** — ключ с `--admin`. Только он может вызывать `/api/v1/keys`, `/logs`, `/config`, `/optimize/recommendations`. При `require_auth = false` администратором считается вызывающий с loopback без ключа: у него и так есть доступ к data dir.
- `/health`, `/ready` и `/metrics` ключа не требуют.

## Ошибки

Тело ошибки всегда одинаковое:

```json
{"error": {"code": "resource_exhausted", "message": "...", "retryable": true, "type": "server_error", "request_id": "..."}}
```

Некоторые ошибки несут ещё `reason` — `{code, message, params}` для перевода на клиенте (ошибки ввода изображений `vision.*`, см. ниже); `message` от этого не меняется.

Каждый ответ несёт `X-Request-Id`. Свой id можно передать в запросе: 1–128 символов `[A-Za-z0-9._:-]`.

| `code` | HTTP | `retryable` | Когда |
|---|---|---|---|
| `invalid_input` | 400 (415 — неверный Content-Type, 413 — большое тело) | нет | неверные параметры |
| `not_applicable`, `integrity_failed` | 422 | нет | маршрут не применим; файл модели не совпал с sha256 |
| `not_found` | 404 | нет | модель, задача, документ, сессия, маршрут |
| `permission_denied` | 401 (нет ключа / неверный), 403 (не admin; лицензия запрещает операцию) | нет | |
| `license_confirmation_required` | 409 | нет | лицензия требует подтверждения: повторить с `accept_license: true`; в теле — поле `license` (вердикт nano-license) |
| `rate_limited` | 429 + `Retry-After` | да | |
| `resource_exhausted` | 503 + `Retry-After` | да | лимит параллельности, очередь движка, RAM |
| `not_ready` | 503 | да | daemon останавливается, нет рантайма |
| `unsupported` | 501 | нет | функции нет в этой конфигурации (честный отказ вместо выдуманных данных) |
| `backend_error` | 502 | да | ошибка llama-server / удалённого провайдера |
| `timeout` | 504 | да | |
| `cancelled` | 499 | нет | клиент отключился, `.../cancel` или shutdown |
| `internal`, `io_error` | 500 | нет | |

## Движок: роутер и закреплённые модели

`serve`, `run` и `chat` подключают **Nano engine**: роутер, Adaptive Compute, валидацию и эскалацию (Phase 6).

- `model: "auto"` — маршрут выбирает роутер: ALGORITHMIC, RETRIEVAL, NEURAL или HYBRID. Решение лежит в `nano.provenance.decision`.
- Id зарегистрированной модели закрепляет модель. Роутер и валидация при этом работают, но модель не заменяется.

Если движок не собрался, daemon переходит в fallback `pinned-model`:

- работают только закреплённые модели, `auto` отвечает `unsupported`;
- `/ready` показывает `capabilities.router = false` и причину в `notes`;
- `/api/v1/system` показывает `engine = "pinned-model"`.

Модель всегда одна на daemon: Model Manager общий у API, движка и CLI-клиентов, второй llama-server не поднимается.

## OpenAI-совместимость

`POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `POST /v1/embeddings`.

- **Поддерживается:** `model`, `messages` (system/developer/user/assistant, текст или текстовые parts), `stream`, `stream_options.include_usage`, `max_tokens` / `max_completion_tokens`, `user`.
- **Tool calling (ТЗ-3 §23):** `tools` (тип `function`, до 64), `tool_choice` (`auto` | `none` | `required` | `{"type":"function","function":{"name"}}`), `parallel_tool_calls`, сообщения `assistant` с `tool_calls` и `tool` с `tool_call_id`. Нужна **закреплённая** локальная модель (llama-server или Jafari runtime); `model: auto` → `unsupported`. Инструменты рендерятся в коде под семейство модели (Hermes `<tool_call>` для ChatML/Qwen, JSON Llama 3, generic), вызовы разбираются из ответа: `message.tool_calls`, `finish_reason: "tool_calls"`, в стриме — `delta.tool_calls` (каждый вызов целиком одним чанком; разметка вызова в `delta.content` не попадает). С `tools` применяются `temperature`, `top_p`, `seed`, `stop`. `strict` при генерации не навязывается (аргументы должны быть JSON-объектом). Формат — в `nano.tool_format`. Подробно: [agents-mcp.md](../platform/agents-mcp.md).
- **Изображения (TD-053):** части `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` в сообщениях `user` для модели со зрением (`capabilities.vision` в `/api/v1/models`, `vision` в `nano.capabilities` у `/v1/models`). Только `data:` URL (ссылки не скачиваются), PNG/JPEG/WebP по сигнатуре, до `[vision] max_images` (4) штук по `[vision] max_image_mb` (10 МБ); сервер поворачивает по EXIF, удаляет метаданные и уменьшает до `[vision] max_side_px`. `model: auto` выбирает модель со зрением; закреплённая без зрения → `400` с `error.reason.code` `vision.*`. С `tools` изображения пока не принимаются. В ответе `nano.images` — что сделано с каждым. Лимит тела этого маршрута увеличен на размер изображений. Подробно: [vision.md](../platform/vision.md).
- **Отказ `unsupported`:** `n > 1`, устаревшие `functions`/`function_call`, `logprobs`, нетекстовый контент кроме изображений, `response_format` кроме `text`.
- **Принимается, но не применяется** (сэмплинг выбирает движок по маршруту): `temperature`, `top_p`, `stop`, `seed`, `*_penalty`, `logit_bias`. Список таких параметров приходит в заголовке `X-Nano-Ignored-Params` и в `nano.ignored_params`.
- **Расширение `nano`** в запросе: `mode` (`fast` | `standard` | `deep`), `collections` (RAG по базе знаний), `session_id` (память сессии), `use_memory`, `force_route`, `allow_neural`, `max_latency_ms`, `attachments` (до 8 id из `POST /api/v1/chat/attachments`: текст файла уходит в модель как недоверенные данные — целиком, если помещается в бюджет режима, иначе подходящие к вопросу фрагменты; маршрут — всегда модель, `decided_by: detector:attachments`; вместе с `tools` → `unsupported`).

  В ответе: `nano.provenance` (route, executor, model, decision, escalations, degraded, cache_layer), `nano.stats` (total/ttft/queue ms, токены, tok/s, cpu_ms), `nano.request_id`.
- `/v1/embeddings` — встроенный статический эмбеддер (`model: "static"`), если он установлен. Иначе `unsupported`.

### SSE

С `stream: true` приходят события `data: <chunk JSON>`:

1. роль;
2. фрагменты `delta.content`;
3. финальный чанк с `finish_reason` и `nano`;
4. при `include_usage` — чанк с `usage`;
5. `data: [DONE]`.

Ошибка посреди стрима приходит событием `data: {"error": {...}}` и затем `[DONE]`.

В режиме `fast` токены идут вживую. В `standard`/`deep`, если возможна эскалация, ответ буферизуется до валидации и приходит одним фрагментом: клиент не увидит текст, который потом заменят.

### Отмена

- Закрыть соединение — генерация останавливается. На стенде отмена доходит до движка за 12 мс, llama-server сразу перестаёт считать.
- Или `POST /api/v1/requests/{X-Request-Id}/cancel`. Блокирующий запрос тогда завершится `499 cancelled`.

## Фоновые задачи (jobs)

Долгие операции возвращают `202` и объект `Job`: регистрация и загрузка модели, добавление документов, `benchmark/run`, `models/{id}/clone|move|export`, `genome/verify|convert`, `fusion/merge`. Загрузки из хаба — не задачи, а записи Download Manager (`/api/v1/downloads`).

- Статус: `GET /api/v1/jobs/{id}` — `queued` → `running` → `succeeded` | `failed` | `cancelled`, с `progress` и `result`.
- Отмена: `POST /api/v1/jobs/{id}/cancel`.
- Задачи видны только своему tenant'у. Реестр ограничен: старые завершённые задачи вытесняются.

## Эндпоинты

**Сервис и OpenAI**

| Метод и путь | Что | Примечание |
|---|---|---|
| `GET /health`, `/ready`, `/metrics`, `/openapi.json` | liveness; readiness с capabilities и notes; Prometheus | без ключа |
| `GET /v1/models` | модели в формате OpenAI | `auto` — только с роутером |
| `POST /v1/chat/completions`, `/v1/completions` | генерация, SSE | нужен движок |
| `POST /v1/embeddings` | эмбеддинги | нужен эмбеддер |

**Система, модели, рантаймы**

| Метод и путь | Что | Примечание |
|---|---|---|
| `GET /api/v1/system`, `/hardware` | статус daemon'а, профиль, лимиты; железо | |
| `GET/POST /api/v1/models`, `GET/DELETE /api/v1/models/{id}`, `POST .../load`, `.../unload` | реестр моделей | `POST` и `load` создают задачу; `POST` и `DELETE` — admin; `POST` принимает `projector` (mmproj) |
| `POST /api/v1/models/{id}/vision` | зрение GGUF-модели: `enabled`, связать `projector`, `unlink` | admin; несовпавший загруженный экземпляр выгружается |
| `GET /api/v1/runtimes`, `/runtimes/status` | рантаймы llama.cpp, супервизор | |

**Библиотека моделей (ТЗ-3)** — форматы GGUF, safetensors (каталог), `.jng`. Пути в запросах — пути **сервера** внутри `inference.models_dir`, `inference.allowed_dirs` или `downloads.dir`; иначе `403`.

| Метод и путь | Что | Примечание |
|---|---|---|
| `GET /api/v1/models/{id}/files`, `.../provenance` | файлы с размерами и SHA-256; происхождение, лицензия с исходным текстом, операции | |
| `POST /api/v1/models/{id}/rename` | новое отображаемое имя | admin |
| `POST /api/v1/models/{id}/clone`, `.../move`, `.../export` | копия под новым id; перенос файлов; выгрузка в `<destination>/<id>/` (`.jng` → safetensors по `format`) | admin, задача |

**Хаб и загрузки**

| Метод и путь | Что | Примечание |
|---|---|---|
| `GET /api/v1/hub/sources` | источники и есть ли токен (сам токен — никогда) | токены только из env (`hub.*_token_env`) |
| `GET /api/v1/hub/search?source=&q=&author=&task=&format=&sort=&limit=&cursor=` | поиск в каталоге | |
| `GET /api/v1/hub/models/{source}/{id}?revision=` | карточка, варианты, лицензия с вердиктами | `id` URL-кодируется целиком; `source=url` — admin (daemon ходит по любому адресу) |
| `POST /api/v1/hub/plan` | план загрузки: файлы, размер, свободное место | `source=url` — admin |
| `GET/POST /api/v1/downloads`, `GET/DELETE /downloads/{id}`, `POST .../pause`, `.../resume` | очередь загрузок; по завершении модель регистрируется автоматически (`registration`) | запись — admin; лицензия → `409 license_confirmation_required` |
| `GET /api/v1/downloads/events` | SSE: `state`, `file_state`, `progress`, `removed` | |
| `GET/POST /api/v1/downloads/settings` | лимит скорости и параллельность на время работы daemon'а | admin |

**Лицензии, железо, Genome, Fusion**

| Метод и путь | Что | Примечание |
|---|---|---|
| `POST /api/v1/license/evaluate` | вердикт для операции над одной или несколькими моделями (совместимость лицензий) | только чтение |
| `POST /api/v1/license/accept`, `GET /license/acceptances` | записать подтверждение; список решений | admin |
| `GET /api/v1/hardware/report?bandwidth=&disk=` | полный отчёт Hardware Analyzer | `disk` — каталог сервера |
| `GET /api/v1/hardware/recommend?model=&context=` | помещается ли модель и с какими настройками | |
| `GET /api/v1/genome/inspect/{model}`, `POST /genome/verify/{model}` | состав `.jng`; полная проверка целостности | verify — задача |
| `POST /api/v1/genome/convert` | safetensors → `.jng` с одной политикой кодека | admin, задача; лицензия (`quantize` для lossy) |
| `POST /api/v1/genome/optimize` | Jafari Nano Optimization: профиль → `.jng` → Quality Guard → отчёт; регистрируется только прошедшая модель | admin, задача `genome_optimize` с полем `stage`; лицензия (`quantize`, `modify_weights`, `create_derivative`); отчёт — в `result.report` |
| `POST /api/v1/fusion/analyze`, `/fusion/merge` | совместимость для слияния; слияние в новую модель | merge — admin, задача; лицензии `merge` + `create_derivative` |

Подробности и решения — [docs/platform/integration.md](../platform/integration.md); соответствие команд CLI — [CLI_MAP.md](CLI_MAP.md).

**Движок и бенчмарк**

| Метод и путь | Что | Примечание |
|---|---|---|
| `GET /api/v1/stats` | `EngineStats`: запросы, ошибки по кодам, маршруты, латентность p50/p95, tok/s, очередь, кэш, загруженные модели | 501 в fallback |
| `GET /api/v1/router/stats?recent=N` | `{router, recent}`: статистика решений и последние решения | ключ без admin видит только свой tenant; 501 в fallback |
| `GET /api/v1/benchmark`, `POST /api/v1/benchmark/run` | результаты nano-bench; запуск | через API запускается только `micro`. Наборы с llama-server — из CLI: второй llama-server рядом с daemon'ом исказит замер |

**Знания, кэш, память**

| Метод и путь | Что | Примечание |
|---|---|---|
| `GET /api/v1/knowledge`, `/knowledge/search`, `POST /knowledge/documents` | обзор, поиск; добавление (JSON или raw-файл) | добавление создаёт задачу |
| `DELETE /api/v1/knowledge/documents/{id}` | удалить документ | |
| `POST /api/v1/knowledge/documents/{id}/digest` | прочитать документ целиком локальной моделью (map-reduce): `{instruction?, mode?, lang?, model?}` | задача `knowledge_digest`: прогресс в `details`, итог `{text, parts, tokens_in, tokens_out, elapsed_ms, …}`; отмена — `POST /jobs/{id}/cancel`; см. [long-documents.md](../platform/long-documents.md) |
| `GET /api/v1/knowledge/collections`, `DELETE .../collections/{name}` | коллекции | 404, если коллекция пуста |
| `POST /api/v1/chat/attachments?name=…&mode=…` | вложение к сообщениям чата (raw-файл: txt/md/html/docx/pdf) → `{id, name, bytes, tokens, kind: inline\|indexed, expires_at, …}`, 201 | скрытая коллекция `_chat`, TTL 24 ч от последнего использования; изображения — 501 (их шлют частями `image_url`). Id передаётся в `nano.attachments` чата. См. [chat-attachments.md](../platform/chat-attachments.md) |
| `DELETE /api/v1/chat/attachments/{id}` | удалить вложение | только документы `_chat` своего tenant'а, иначе 404 |
| `GET /api/v1/cache/stats`, `/memory/stats` | счётчики кэша и памяти движка | |
| `GET /api/v1/memory/sessions`, `GET/DELETE .../sessions/{id}` | сессии памяти и их сообщения | |
| `GET /api/v1/memory/facts`, `DELETE .../facts/{id}`, `POST /api/v1/memory/clear` | факты; очистка памяти tenant'а | |

**Задачи и отмена**

| Метод и путь | Что | Примечание |
|---|---|---|
| `GET /api/v1/jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel` | задачи | |
| `POST /api/v1/requests/{id}/cancel` | отмена генерации | |

**Агенты, инструменты, MCP (ТЗ-3 §23)** — см. [agents-mcp.md](../platform/agents-mcp.md)

| Метод и путь | Что | Примечание |
|---|---|---|
| `GET /api/v1/tools` | встроенные инструменты: схема, `admin_only`, `available` для вызывающего | только существующие возможности daemon'а |
| `GET/POST /api/v1/agents`, `GET/PUT/DELETE /api/v1/agents/{id}` | агенты (модель, системный промпт, инструменты, `max_steps ≤ 16`, температура) | изменения — admin; пресеты при первом старте |
| `POST /api/v1/agents/{id}/runs` | запуск: SSE событий `run/step/delta/tool_call/tool_result/final/error/cancelled` или JSON (`stream:false`) | заголовок `X-Nano-Run-Id`; закрытие стрима отменяет |
| `GET /api/v1/agents/{id}/runs`, `GET …/runs/{run}`, `POST …/runs/{run}/cancel` | история и транскрипты | не-admin видит только свой tenant |
| `GET /api/v1/mcp` | сведения для подключения MCP-клиентов | |
| `POST/GET/DELETE /mcp` | MCP 2025-06-18, Streamable HTTP (`Mcp-Session-Id`) | те же ключи, проверка Origin; GET → 405 |

**Админ (admin)**

| Метод и путь | Что | Примечание |
|---|---|---|
| `GET/POST /api/v1/keys`, `DELETE /api/v1/keys/{id}` | ключи: секрет только в ответе на создание; список — id, prefix, tenant, admin, created/revoked, `last_used_at` | `last_used_at` хранится в памяти daemon'а |
| `GET /api/v1/logs?tail=N` | хвост лог-файла, редактированный | 501, если `logging.to_file = false` |
| `GET /api/v1/config` | эффективная конфигурация и источник каждого значения: default / file / env / cli | только чтение |
| `GET /api/v1/optimize/recommendations?model=&workload=` | рекомендации nano-optimize для этой машины | только чтение, применяет `jafari-nano optimize apply` |

Редактирование вывода (`/logs`, `/config`, `diagnose`):

- домашний каталог заменяется на `~`;
- `user:pass@` в URL удаляется;
- секрет `jnk_…` маскируется;
- значения полей `*key*`, `*token*`, `*secret*`, `*password*` скрываются (кроме ссылок вида `*_env` / `*_file`).

## Примеры

```bash
curl -s localhost:8690/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Сколько будет 19*13? Ответь только числом."}]}'
# → "247", nano.provenance.route = "algorithmic", модель не загружалась
```

Ещё примеры:

- `examples/streaming/` — SSE на curl, Node и Python;
- `examples/storage/` — эмбеддинги;
- `examples/terminal/` и `crates/nano-client/examples/terminal.rs` — start/stop/status из Jafari Terminal;
- `examples/studenthub/` — очередь и пул воркеров;
- `examples/charts/` — метрики и бенчмарки в формате Jafari Charts;
- сервер без GUI — `./deploy.sh server install` ([SERVICE.md](SERVICE.md));
- тур по CLI — [`examples/README.md`](../../examples/README.md#тур-по-cli).
