# Волна D, инфраструктура: SSE задач, S3 SigV4, контракты

Агент D-infra, ветка `wave-d/infra`. Закрывает из FINAL_REPORT §21 «нет SSE для задач» и
«Hub: нет S3 SigV4», запросы optimize-wiring §8 (план рантайма в `CompatibilityReport`,
429 при слежении за задачей) и часть пробелов ui.md §4.

## 1. События задач (SSE)

**Маршруты.**

- `GET /api/v1/jobs/{id}/events` — одна задача. Первым всегда идёт `snapshot` (задача целиком)
  и сохранённые строки статуса (`log`, без `id`), затем `state`, `progress`, `log`, и `done`
  (конечное состояние с результатом или ошибкой) — после него поток закрывается. Если задача
  уже завершена, поток — это `snapshot` + `done`.
- `GET /api/v1/jobs/events` — все задачи, видимые ключу (тот же фильтр по tenant, что у
  `GET /api/v1/jobs`). Первым — `snapshot` со списком (новые первыми, до 100), `state`
  приходит и при создании задачи; поток не закрывается.

Кадр: `event: <тип>`, `id: <номер>`, `data: {"type": "<тип>", …}` — тип продублирован в JSON,
как у потока загрузок, поэтому клиент на `fetch` (EventSource не умеет `Authorization`)
читает только `data`. Keep-alive — комментарии раз в 15 с (`ServerOptions::sse_keep_alive`).

**Как устроено** (`crates/nano-api/src/jobs.rs`). Каждое изменение задачи публикуется в
`tokio::broadcast` (ёмкость 512) с номером из общего для демона счётчика. Номер увеличивается
под тем же мьютексом, что и состояние задачи, поэтому снимок и поток согласованы: обработчик
сначала подписывается, затем снимает снимок с номером `N` и отбрасывает события с номером
`≤ N` — ничего не теряется и не дублируется. Изменение `message` становится строкой `log`;
последние 64 строки (до 1000 символов) хранятся у задачи.

- **Медленный клиент.** Если подписчик отстал больше чем на 512 событий, он получает
  `lagged` (`missed`) и свежий `snapshot` (плюс строки лога новее последнего доставленного).
  Ничто не ждёт медленного клиента; память ограничена каналом и кольцом лога.
- **Частый прогресс.** Пачка событий, уже лежащих в канале, сворачивается: из нескольких
  `progress` одной задачи уходит последний.
- **Возобновление.** `Last-Event-ID: N` — после снимка повторяются строки лога новее `N`
  (дёшево: кольцо в памяти). Номер больше текущего (демон перезапущен, счётчик с нуля)
  игнорируется.
- **Завершение.** Поток заканчивается на `done`, при закрытии канала и при остановке демона
  (`take_until(shutdown)`).

**Лимиты соединений** (`crates/nano-api/src/streams.rs`, security-review A-05). Потоки
событий не держат слот `api.max_concurrent_requests`: многочасовой поток занимал бы слот
обычных запросов. Вместо этого отдельный счётчик: не больше `api.max_event_streams` (64)
всего и `api.max_event_streams_per_client` (8) на клиента — ключ API или IP без ключа (тот же
идентификатор, что у rate limiter; middleware кладёт его в расширение запроса `ClientKey`).
Сверх лимита — `503 resource_exhausted` + `Retry-After: 5`, клиент переходит на опрос. Место
освобождается, когда поток уничтожен (клиент отключился, `done`, остановка). Лимит общий для
задач и загрузок. Открытие потока проходит rate limit как обычный запрос (один токен).

**Поток загрузок.** `GET /api/v1/downloads/events` теперь первым кадром отдаёт `snapshot`
(тело `GET /api/v1/downloads` + `"type": "snapshot"`) и повторяет его после `lagged`; учтён
в тех же лимитах.

**Клиенты.**

- `nano-client`: `job_events(id, last_event_id)`, `jobs_events()`, `download_events()`,
  `follow_job(job, poll, on_update)` — поток, при недоступности (старый демон, 503, обрыв)
  опрос с ожиданием `Retry-After` на 429. Тип `JobEvent`.
- CLI: `genome optimize/convert/verify/merge`, `models clone/move/export`, `models load`,
  `benchmark` следят через `follow_job`; `pull` (без `--no-wait`) — через поток загрузок
  (прогресс складывается в запись, при смене состояния запись перечитывается), опрос — запасной
  путь. Раньше `follow` опрашивал раз в 600 мс: optimize на 10 минут = ~1000 запросов, теперь
  один поток.
- Desktop (`desktop/src/api/jobs.ts`): `waitForJob` идёт по потоку, при сетевом обрыве
  переподключается с `Last-Event-ID` (до 2 раз), при HTTP-ошибке (503/404) — опрос; 429 при
  опросе больше не прерывает слежение, а ждёт `Retry-After` (или отступ 1→30 с). Поток
  загрузок использует `snapshot`; GET — только для старого демона и как запасной путь.

## 2. S3 SigV4 для источника «бакет»

**Подпись** (`crates/nano-hub/src/sigv4.rs`) — своя реализация по спецификации AWS:
канонический запрос (кодирование URI по правилам SigV4, без двойного кодирования для S3),
строка для подписи, ключ `AWS4+secret → date → region → service → aws4_request`.
HMAC-SHA256 собран на `sha2` (новых зависимостей нет), проверен векторами RFC 4231.
Проверено официальными векторами `aws-sig-v4-test-suite` (`get-vanilla`,
`get-vanilla-query-order-key-case`, `get-vanilla-query-order-value`,
`get-vanilla-query-unreserved`, `get-utf8`, `get-vanilla-utf8-query`) и примерами S3 из
документации AWS (GET Object с Range, List Objects, presigned GET) — все 9 подписей
совпадают бит в бит.

**Источник** (`crates/nano-hub/src/source/bucket.rs`):

- доступ: анонимный, bearer (шлюзы) или SigV4 (access key + secret + необязательный session
  token); bearer и SigV4 взаимоисключающие;
- адресация: path-style (`{endpoint}/{bucket}/{key}`, по умолчанию; MinIO, Jafari Storage) и
  virtual-hosted (`{bucket}.{host}/{key}`, имя бакета обязано быть DNS-меткой);
- запросы самого хаба (ListObjectsV2 с пагинацией, `config.json`, `README.md`) подписываются
  заголовками (`x-amz-date`, `x-amz-content-sha256`, `authorization`); ключи объектов и
  query кодируются по SigV4, поэтому сервер раскодирует ровно то, что подписано;
- учётные данные по plain HTTP разрешены только на loopback; иначе `https` или явный
  `allow_plain_http = true` (доверенная сеть).

**Загрузки и presigned URL.** `RemoteFile.url` — **неподписанный** URL объекта; именно он
уходит в `downloads.db`. В `nano-download` добавлен `UrlSigner`: перед **каждым** HTTP-запросом
файла (первая попытка, повтор, докачка с `Range`, возобновление после рестарта) worker
спрашивает подписанный URL. Демон ставит `HubUrlSigner` → `S3Signer::presign_get`: presigned
GET со сроком `presign_expiry_secs` (900 с по умолчанию; должен пережить только время до
первого байта — S3 проверяет подпись при начале запроса). Подпись привязана к хосту и пути
эндпоинта (`S3Signer::covers`), чужие URL не подписываются. Подписанный URL нигде не
сохраняется: ошибки называют `t.url` (неподписанный), `reqwest`-ошибки идут через
`without_url()` (S-04). Тест `signed_urls_are_made_per_request_and_never_stored` проверяет:
каждый запрос подписан заново, запись хранит неподписанный URL, в файлах БД нет подписи.
После рестарта загрузка из S3 не ждёт «token required» — подпись берётся из конфигурации.

**Секреты** — как у остальных токенов хаба: в конфиге только **имена** переменных окружения,
значения читаются при старте и живут в памяти (`Token`: без `Display`, `Debug` = `***`),
в API не возвращаются (`GET /api/v1/hub/sources` показывает только `token_configured`).

```toml
[hub.bucket]
endpoint = "http://127.0.0.1:9100"   # Jafari Storage dev-стенд (path-style)
region = "us-east-1"
addressing = "path"                   # или "virtual"
access_key_env = "JAFARI_NANO_S3_ACCESS_KEY_ID"        # по умолчанию
secret_key_env = "JAFARI_NANO_S3_SECRET_ACCESS_KEY"    # по умолчанию
session_token_env = "JAFARI_NANO_S3_SESSION_TOKEN"     # по умолчанию, необязательно
# token_env = "…"                     # bearer-шлюз вместо SigV4
presign_expiry_secs = 900
allow_plain_http = false
```

Репозиторий источника — `bucket/prefix`: `jafari-nano search` не работает (поиска у S3
нет), `GET /api/v1/hub/models/bucket/<bucket>/<prefix>` и `jafari-nano pull bucket:<bucket>/<prefix>`.

**Jafari Storage (ТЗ §23).** По README и `crates/storage-auth` репозитория
`~/projects-me/jafari-storage` (не изменялся): S3 API path-style и virtual-hosted, SigV4
(заголовки и presigned), регион `us-east-1`; virtual-hosted требует
`server.virtual_host_domains`. Подключение — блок выше, ключ — ключ доступа Jafari Storage
(консоль или `seed`), переменные окружения демона.

Живая проверка 18.12.2026 (только чтение, стенд `deploy.sh` на 9100, ключ dev-стенда, бакет
`documents`): анонимный `ListObjectsV2` → 403; подписанный листинг — 67 объектов;
presigned GET наименьшего непустого объекта — 200, размер совпал с листингом; тот же URL без
подписи — 403 (тест `nano-hub/tests/live_s3.rs`, `--ignored`). Virtual-hosted на стенде не
проверялся (нужны DNS-имена бакетов).

## 3. Контракты

**(a) `CompatibilityReport.runtime_plan`** (`nano-core`, необязательное поле, у старых
демонов отсутствует): `weights_bytes` (веса в RAM), `native_tensors` / `decoded_tensors`,
`decoded_codecs`, `formats` (формат → тензоры, байты: `q4gN`, `q8gN`, `bf16`, `f32`,
`f32-vector`), `peak_load_bytes` (`.jng`), `kv_bytes_per_token`, `kv_dtype` (`f32`).
Заполняет `Probe::runtime_plan` (`nano-infer/src/neural/probe.rs`) для `.jng` из плана
`nano_runtime::jng` и для float-safetensors по тем же правилам, что `runtime_weight_bytes`.
Остальные бэкенды — `None`. Сумма байтов по форматам = `weights_bytes` = footprint
(тест `symmetric_rtn4_jng_loads_natively_and_matches_the_runtime`). Desktop: блок «План
рантайма» в карточке модели (kk/ru/en).

**(b) Оценка памяти хаба.** `ModelCard::requirements` считала KV как f16 для любого
варианта. Теперь по рантайму варианта: GGUF → llama.cpp, f16 (2 байта); float-safetensors
поддержанной архитектуры → Jafari runtime, **f32 (4 байта)** — то же, что
`Probe::kv_bytes_per_token`; f16-веса на Jafari runtime считаются ×2 (рантайм держит их в
f32). Новые поля `Requirements.runner`, `kv_bytes_per_element`. Для SmolLM2-135M при 8192
токенах KV был 180 МиБ, стал 360 МиБ (как в рантайме). `GET /api/v1/hardware/recommend` для
модели, которую исполняет Jafari runtime, берёт веса и KV из пробы рантайма (поле
`kv_dtype`), а не размер файла и KV из GGUF-метаданных.

**(c) Пробелы ui.md §4.**

- §4.1 закрыт: `GET /api/v1/storage/dirs` (admin) — каталог моделей, `downloads.dir`,
  действующие `inference.allowed_dirs` (реестр канонизирует их при старте; каталог, которого
  тогда не было, корнем не считается и не показывается) с `exists`, `free_bytes`,
  `total_bytes`; Desktop подсказывает их в полях серверного пути.
- §4.2 частично: свободное место показано для этих каталогов (не для произвольного пути).
- §4.4 закрыт: снимок в SSE загрузок, SSE задач.

## 4. Не сделано / ограничения

- Задачи и их лог — в памяти: после рестарта демона задач нет (как и раньше), `Last-Event-ID`
  от прошлого запуска игнорируется.
- Поток `GET /api/v1/jobs/events` в Desktop пока не используется экранами (дашборд опрашивает
  `GET /api/v1/jobs`); метод клиента есть.
- `Requirements.runner/kv_bytes_per_element` в Desktop не показаны (у Desktop нет типа
  требований хаба).
- Демон с `[hub.bucket]` и SigV4 строит каталог при открытии менеджера загрузок (нужен
  подписчик) — HTTP-клиенты источников создаются раньше, чем без бакета.
- Подписываются все загрузки на хост эндпоинта, включая источник «прямой URL» на тот же хост
  (он только для admin). Путь, отличный от эндпоинта, не подписывается.
- Сквозного теста «демон + бакет SigV4» нет: учётные данные читаются из окружения, а менять
  окружение в тестах нельзя (`set_var` — `unsafe`, запрещён). Цепочка проверена по частям:
  фейковый S3 с проверкой подписи по полученному запросу (`nano-hub/tests/remote.rs`),
  подписчик в `nano-download`, живой стенд (§5).
- S3: не поддержаны STS/AssumeRole (сессионный токен — только готовый), chunked upload не
  нужен (только чтение), редиректы на другой регион не обрабатываются.

## 5. Проверка

```bash
export CARGO_TARGET_DIR=$HOME/.cache/jafari-nano/target-infra
ncargo test -p nano-hub -- --test-threads=2            # SigV4 векторы, фейковый S3
ncargo test -p nano-download -- --test-threads=2       # UrlSigner
ncargo test -p nano-api --test events -- --test-threads=2
ncargo test -p nano-infer --test neural_runtime -- --test-threads=2
# Живой S3 (только чтение), например Jafari Storage dev-стенд на 9100:
NANO_LIVE_S3_ENDPOINT=http://127.0.0.1:9100 NANO_LIVE_S3_ACCESS_KEY_ID=… \
NANO_LIVE_S3_SECRET_ACCESS_KEY=… NANO_LIVE_S3_REPO=<bucket> \
ncargo test -p nano-hub --test live_s3 -- --ignored --nocapture
cd desktop && pnpm typecheck && pnpm lint && pnpm test && pnpm build
```
