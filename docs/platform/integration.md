# Интеграция платформы: библиотека, API v1, CLI (ТЗ-3, роли 05 / 20 / 21)

Волна B связывает готовые крейты платформы (`nano-hub`, `nano-download`, `nano-license`,
`nano-jng`, `nano-genome`, `nano-fusion`, `nano-resources`) с реестром моделей, daemon'ом,
`nano-client` и CLI. Контракт API — [`docs/api/openapi.json`](../api/openapi.json), обзор —
[`docs/api/README.md`](../api/README.md), команды — [`docs/api/CLI_MAP.md`](../api/CLI_MAP.md).

## 1. Библиотека моделей (`nano-infer`)

- **Форматы.** `ModelFormat` получил `Safetensors` (каталог: `config.json`, `*.safetensors`,
  токенизатор, лицензия) и `Jng` (набор томов `.jng`). `runtime_pending()` = `true` для обоих:
  llama-server их не запускает, роутер (`nano-engine` catalog) их не выбирает, `load` отвечает
  `unsupported`, совместимость показывает `runtime: "nano-runtime (pending)"`.
- **Импорт.** `ModelSet::detect` определяет формат по пути (файл GGUF, файл/набор `.jng`,
  каталог safetensors). Размещение — через staging-каталог `.partial-<uuid>` и `rename`;
  между дисками — копия + удаление. SHA-256 набора: для одного файла — его хеш, для нескольких —
  `sha256` от отсортированных строк `"<sha>  <имя>\n"`.
- **Режимы установки.** К прежним добавлены `downloaded` и `derived` (результат конвертации
  или слияния). Оба — «свои» файлы: `remove --delete-file` удаляет их.
- **Хранение.** Схема не менялась по версии, добавлены таблицы
  `infer_model_extra` (JSON: происхождение, идентификация лицензии, файл лицензии, файлы)
  и `infer_license_acceptances` (ключ лицензии × операция × контекст). Старые БД открываются
  без миграции, новые поля конфигурации имеют serde-умолчания.
- **Лицензия.** `nano-infer::license` — мост к `nano-license`: тег карточки
  (`README.md` front matter), файл `LICENSE*`/`LICENCE*`/`COPYING*` (≤ 1 МиБ), имя/ссылка.
  Ключ решений — хеш текста лицензии; если лицензия неизвестна — `model-sha256:<sha>`,
  чтобы подтверждение относилось к конкретным весам.
- **Операции.** `rename`, `clone_model`, `move_model` (только внутрь models dir /
  `inference.allowed_dirs`; проверка до создания каталога), `export_model` (копия или
  `.jng` → safetensors), `add_derived` (с происхождением родителей).

## 2. Сервисы daemon'а (`nano-api::platform`)

- **`Platform`** создаётся вместе с `Services`. Каталог (`Hub` с источниками HF, ModelScope,
  GitHub, URL, Local) строится **при первом обращении**: каждый удалённый источник держит
  HTTP-клиент с корнями TLS, а daemon без обращений к каталогу не должен за это платить
  (тест idle RSS, PHASE-11 §5). Источник, который не собрался (например, нет CA в
  минимальном контейнере), исключается с пояснением в `GET /hub/sources → note`.
- **Токены.** Только из переменных окружения, названных в `[hub]`
  (`huggingface_token_env = "HF_TOKEN"`, `modelscope_token_env`, `github_token_env`).
  Хранятся в памяти, уходят только на свой хост, не сериализуются; API показывает лишь
  `token_configured`.
- **Download Manager** (`<data_dir>/downloads.db`) открывается при первом использовании,
  а при старте daemon'а — только если БД уже есть (продолжение прерванных загрузок).
  Хук `OnComplete` регистрирует модель: формат определяется по каталогу назначения,
  известные хеши из хаба сверяются, происхождение `Source::Hub`/`Url` с ревизией и
  исходным текстом лицензии сохраняется; если лицензию подтвердили при постановке в очередь —
  записывается решение `local_use`.
- **Пути клиента — пути сервера.** `platform::paths::allowed_path`: только абсолютные,
  без `..`, ближайший существующий предок канонизируется и должен лежать внутри
  models dir / `inference.allowed_dirs` / `downloads.dir`; иначе `403 permission_denied`.
- **Лицензионный шлюз** (`ops::license_gate`). Перед загрузкой, конвертацией и слиянием:
  `Forbidden` → `403`, `RequiresConfirmation` → `409 license_confirmation_required` с полным
  вердиктом в поле `license`. Повтор с `accept_license: true` сохраняет решение и продолжает.
  Слияние проверяет `merge` и `create_derivative` по комбинации лицензий; lossy-конвертация —
  `quantize`, lossless — `local_use`.
- **Genome.** `inspect` (≤ 4096 тензоров в ответе), `verify` (контрольные суммы блобов и
  дайджест набора `.jng`; для остальных — SHA-256), `convert` — safetensors → `.jng` с одной
  политикой кодека: `raw-bf16`, `lossless`, `rtn{bits,group,symmetric,search}`,
  `hadamard-rtn{…}`; векторы всегда raw. Прогресс и отмена — по тензорам.
- **Fusion.** `analyze` (2–8 моделей, выборка 65 536 элементов на тензор), `merge` —
  `nano_fusion::merge_with`, затем NOTICE, LICENSE (если текст один), лицензия комбинации,
  происхождение с родителями. Отмена — до и после прохода слияния.
- **Web UI** (TD-050): при `api.web_ui = true` daemon раздаёт `api.web_ui_dir` (SPA-фолбэк на
  `index.html`, защита от выхода за каталог). Статика без ключа, `/api/*` и `/v1/*` — по
  прежним правилам auth.

## 3. API v1

Новые маршруты: `models/{id}/files|provenance|rename|clone|move|export`, `hub/*`,
`downloads/*` (включая SSE `downloads/events`), `license/*`, `hardware/report|recommend`,
`genome/inspect|verify|convert`, `fusion/analyze|merge`. Изменяющие — только admin (TD-042).
Долгие — задачи (`Job`). Таблица маршрутов сверяется со спецификацией тестом
`crates/nano-api/tests/contract.rs`; спецификацию генерирует `docs/api/gen_openapi.py`
(68 путей, 75 операций).

`nano-client` получил методы для всех новых маршрутов (`hub_*`, `downloads`,
`enqueue_download`, `pause/resume/remove_download`, `license_*`, `hardware_*`, `genome_*`,
`fusion_*`, `model_files`, `model_provenance`, `rename/clone/move/export_model`).

## 4. CLI

Соответствие ТЗ-3 §22 → [`CLI_MAP.md`](../api/CLI_MAP.md). Принципы:

- одна реализация на daemon и процесс: CLI без daemon'а вызывает те же `platform::ops`;
- `pull` и `downloads` требуют daemon; `pull` показывает прогресс (байты, скорость, ETA)
  в stderr и ждёт регистрации; `--no-wait` возвращается сразу;
- ошибки daemon'а отображаются в те же `NanoError`/коды выхода; лицензионные отказы
  (`license_confirmation_required`, `permission_denied` от лицензии) — без подсказки про
  API-ключ, с подсказкой `--accept-license`;
- локальный реестр открывается с `inference.allowed_dirs` и `downloads.dir`
  (`nano_api::services::library_dirs`).

## 5. Решения

| Решение | Почему |
|---|---|
| Каталог строится лениво, источники с ошибкой исключаются | idle RSS daemon'а и запуск без CA-корней |
| Ключ решения для неизвестной лицензии — `model-sha256:<sha>`; до загрузки — `hub:<source>:<repo>@<sha>` | подтверждение не должно переноситься на другие веса |
| Загрузка — в `<root>/<name>/`, каталог должен быть пуст | никакой перезаписи чужих файлов |
| safetensors/`.jng` регистрируются, но не запускаются | рантайм делает другой агент; роутер не должен выбирать то, что нельзя загрузить |
| Lossless-конвертация записывается как `local_use` | веса не меняются; `quantize` — только для lossy |
| Настройки загрузок через API действуют до перезапуска | конфигурация остаётся источником истины |
| Статика Web UI без ключа | браузер должен загрузить интерфейс, чтобы спросить ключ; данные — только через `/api` |

## 6. Не сделано / ограничения

- Запуск safetensors/`.jng` — ждёт `nano-runtime`.
- `genome optimize` подключён в волне C — см. [optimize-wiring.md](optimize-wiring.md).
- GitHub: приватные ассеты (нужны дополнительные заголовки на файл) не поддерживаются —
  в `nano-download` нет заголовков на файл.
- Отмена слияния — только до/после прохода (`nano-fusion` без хука прогресса/отмены).
- Токены — только из env; хранилище секретов не подключено.
- Строки CLI — только английский (локализация kk/ru/en для CLI требует отдельного решения).
- `hardware analyze|recommend` в CLI всегда считает локальную машину, даже при удалённом
  daemon'е (`JAFARI_NANO_URL`); для удалённой — `GET /api/v1/hardware/*`.

## 7. Проверка

```bash
export CARGO_TARGET_DIR=$HOME/.cache/jafari-nano/target-integration
cargo test -j 2 -p nano-api -p jafari-nano -p nano-infer -p nano-core -p nano-client
cargo clippy -j 2 -p jafari-nano -p nano-client -p nano-api -p nano-infer -p nano-core --all-targets -- -D warnings
```

Сквозные тесты без интернета: `crates/nano-api/tests/platform.rs` (фикстура «Hugging Face»
на `127.0.0.1:0` с Range: поиск → план → загрузка → авто-регистрация; подтверждение
лицензии; пути вне разрешённых; продолжение после перезапуска; слияние и конвертация как
задачи; Web UI) и `crates/jafari-nano/tests/platform.rs` (бинарник: импорт, операции
библиотеки, лицензии, `genome convert/inspect/verify/merge`, экспорт с побайтовой сверкой
тензоров; `search`/`pull`/`downloads`/`genome convert` через daemon).
