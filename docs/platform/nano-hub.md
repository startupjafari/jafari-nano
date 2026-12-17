# nano-hub — Jafari Model Hub (ТЗ-3 §4)

Крейт `crates/nano-hub` — библиотека каталога моделей. Без UI/API/CLI: подключение к
демону, командам `search`/`pull`/`import` и разделам Desktop/Web — волна B.

## Что делает

1. **Источники** (`ModelSource`: `search`, `details`, `resolve_file`):

   | Источник | Поиск | Детали | Файл для загрузки |
   |---|---|---|---|
   | Hugging Face | `GET /api/models` (search, author, pipeline_tag, filter, sort, limit, курсор из `Link`) | `GET /api/models/{id}/revision/{rev}?blobs=true` + `config.json` + начало `README.md` | `{base}/{id}/resolve/{commit}/{path}` — коммит закреплён |
   | ModelScope | `PUT /api/v1/dolphin/models` (эндпоинт сайта, **не** документирован; фильтры автор/задача/теги/формат — по странице) | API v1: карточка + `repo/files?Recursive=true` (размеры, sha256) + `config.json` | `/api/v1/models/{id}/repo?Revision=&FilePath=` (как в SDK) |
   | GitHub releases | нет (`Unsupported`) | `/repos/{o}/{r}`, релиз (тег или latest), `/repos/{o}/{r}/license` (SPDX) | `browser_download_url`; для приватных — API-URL ассета + `Accept: application/octet-stream` |
   | Прямой URL | нет | `HEAD` (или `GET Range: bytes=0-0` при 405): размер, `Accept-Ranges`, имя из `Content-Disposition` | сам URL (presigned допустим) |
   | S3-совместимый бакет | нет | `ListObjectsV2` (`list-type=2`, пагинация), анонимно, bearer или **SigV4** | `{endpoint}/{bucket}/{key}` или `{bucket}.{host}/{key}`; с SigV4 — presigned GET на каждый запрос загрузки ([infra-wave-d](infra-wave-d.md)) |
   | Локальный путь / сетевой диск | имена в корнях | обход с ограничением глубины и числа записей, заголовки safetensors/GGUF | `file://` |

   Все базовые URL настраиваются (зеркала, GitHub Enterprise, тесты).
2. **Обогащение** `ModelCard::from_details`: имя, автор, описание (первый абзац README без
   front matter, заголовков, бейджей и оглавлений), ревизия/коммит, архитектура и
   `model_type`, число параметров **с источником** (`reported` — хаб, `counted` — заголовки
   файлов, `computed` — формула по config, `estimate`, `unknown`), активные параметры MoE
   (оценка), варианты весов (GGUF-кванты с учётом шардов `-0000i-of-0000N`, наборы
   safetensors по каталогам, прочие форматы), номинальная и **измеренная** битность
   (байты × 8 / параметры), размеры, лицензия (сырой id — толкует `nano-license`), языки,
   контекст, возможности (по `pipeline_tag`/тегам/наличию `mmproj`), `runnable_by`,
   `optimizable`, `merge_family`, оценка памяти.
3. **План загрузки** `plan_download`: вариант + компоненты (config, generation config,
   токенизатор, LICENSE, README, проектор) + glob include/exclude → список файлов с
   размерами и sha256, сумма, число файлов с неизвестным размером. Сама загрузка —
   `nano-download`.
4. **`Hub`** — фасад над источниками с TTL-кэшем поиска (120 с) и деталей (600 с),
   ограниченным по числу записей. Локальные пути и прямые URL не кэшируются.

## Решения

- **Нет зависимости от `nano-infer`.** Свой минимальный ограниченный читатель заголовка
  GGUF (архитектура, имя, лицензия, контекст, `general.file_type`, параметры по формам
  тензоров), чтобы Registry в волне B мог зависеть от хаба без цикла.
- **TLS** как в `nano-infer`: фича `tls` (по умолчанию) = `reqwest/rustls-no-provider` +
  `rustls` с `ring`, провайдер ставится один раз. Проверка сертификатов —
  `rustls-platform-verifier`, т. е. **нужны системные корневые сертификаты** (в
  контейнере — пакет `ca-certificates`).
- **Токены.** Тип `Token` без `Display`, `Debug` = `Token(***)`, не сериализуется. Токен
  привязан к `host:port` базового URL источника и добавляется только к запросам на этот
  хост. На редиректах к другому хосту (CDN HF, S3) reqwest удаляет `Authorization`
  (проверено тестом: 127.0.0.1 → localhost). В ошибках URL обрезается до схемы/хоста/пути
  (`redact_url`): presigned-подпись в query не попадает ни в ошибки, ни в `Debug`
  (`RepoFile`, `RemoteFile` печатают URL без query). `RemoteFile.auth_host` говорит
  загрузчику, какому хосту можно отдать токен.
- **Gated/private** не обходятся: HF `gated: "auto" | "manual"` → `Gate::Auto/Manual`,
  `requires_auth`; `config.json`/README закрытой модели (401) пропускаются, остаётся
  минимальный config из API. Ответ 401/403 → `PermissionDenied` без тела ответа.
- **Ошибки:** 404 → `NotFound`, 429 → `RateLimited` (`Retry-After`), битый JSON/XML/GGUF/
  safetensors → `Integrity`, ответ больше лимита (JSON 32 МиБ, листинг 8 МиБ) →
  `ResourceExhausted`, таймаут → `Timeout`.
- **Параметры по config** — только для известных плотных семейств (`llama`, `mistral`,
  `qwen2` с bias q/k/v, `qwen3` с q/k-norm). Это *логическое* число: связанный `lm_head`
  учитывается один раз. `reported`/`counted` считают *хранимые* тензоры: Qwen3-0.6B хранит
  `lm_head` при `tie_word_embeddings` — 751 632 384 против логических 596 049 920.
- **sha256** — только настоящий: LFS sha256 HF, `Sha256` ModelScope, `digest` ассета GitHub.
  Git blob id (sha1) и S3 ETag (MD5/multipart) не выдаются за sha256.
- **`runnable_by`:** `llama_cpp` — любой GGUF; `nano_runtime` — float-safetensors и
  архитектура из `NANO_RUNTIME_ARCHITECTURES = ["LlamaForCausalLM","Qwen2ForCausalLM",
  "Qwen3ForCausalLM"]` (волна B держит список синхронным с рантаймом).
  **`optimizable`** — есть safetensors с float-весами и без `quantization_config`.
  **`merge_family`** = `архитектура:h<hidden>:l<layers>:v<vocab>`.
- **Оценка памяти** = веса + KV (f16, `HfConfig::kv_bytes_per_token(2)` × контекст) +
  накладные расходы. Накладные — **эвристика** (256 МиБ + 5 % весов), не измерение.
  Контекст по умолчанию — min(контекст модели, 4096).
- **Локальные пути:** при непустом списке `roots` путь канонизируется (симлинки, `..`)
  и обязан лежать под одним из корней — иначе `PermissionDenied`. Пустой список — для CLI.
  Обход: глубина 2, не более 20 000 записей, скрытые каталоги (`.git`) пропускаются.

## Ограничения (честно)

- **S3 SigV4** реализован (волна D, [infra-wave-d.md](infra-wave-d.md)): access key + secret
  (+ session token), path-style и virtual-hosted, подписанные `ListObjectsV2`, presigned GET
  для загрузок (в БД — неподписанный URL). Настройка — `[hub.bucket]`. Нет STS/AssumeRole.
- **Оценка памяти** (`Requirements`): KV по рантайму варианта — f16 для llama.cpp (GGUF),
  f32 для Jafari runtime (float-safetensors), поле `kv_bytes_per_element`.
- Поиск ModelScope идёт через недокументированный эндпоинт сайта; при его изменении
  поиск сломается, детали и файлы (API v1) — нет. Фильтры автора/задачи/формата
  применяются к странице, поэтому страница может быть короче `limit`.
- Поиск HF не сообщает gate — в `ModelSummary.gate` будет `None` до запроса деталей.
- GitHub: поиска моделей нет; приватные ассеты требуют токен с доступом к репозиторию.
- Варианты safetensors без `torch_dtype` и без отчёта хаба получают `quantization = None`
  и не считаются float (не утверждаем то, чего не знаем).
- Сетевые диски не имеют особой обработки: это обычные пути ОС; таймауты — системные.
- Загрузка, докачка, проверка sha256 скачанного — в `nano-download`.

## Что измерено / проверено

- Формула параметров совпадает **точно** с заголовками safetensors SmolLM2-135M
  (134 515 008 — то же сообщает HF), Qwen2.5-0.5B (494 032 768) и Qwen3-0.6B (596 049 920
  логических) — тест `params::tests::matches_local_research_models_when_present`.
- Измеренная битность SmolLM2-135M bf16 по отчёту HF: 269 060 552 Б × 8 / 134 515 008 =
  16,002 бит/вес (заголовок safetensors даёт +0,002).
- Оценка MoE для Qwen3-30B-A3B: ≈3,35 млрд активных (в карточке модели — 3,3 млрд).
- Тесты: 26 модульных, 11 сетевых (локальный axum-сервер на 127.0.0.1:0 с фикстурами,
  снятыми с реальных API, см. `crates/nano-hub/tests/fixtures/README.md`), 3 на локальный
  сканер (временные каталоги, safetensors через `nano_tensor::SafetensorsWriter`, GGUF-
  заголовки). Интернет в тестах не используется.

Воспроизведение:

```bash
export CARGO_TARGET_DIR=$HOME/.cache/jafari-nano/target
cargo test -p nano-hub
cargo clippy -p nano-hub --all-targets -- -D warnings
cargo clippy -p nano-hub --no-default-features -- -D warnings
```
