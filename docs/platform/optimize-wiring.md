# Проводка оптимизации: `.jng` в рантайме, `genome optimize` в API/CLI/UI (ТЗ-3 §9, §17, §18, §21, §22)

- Дата: 2026-12-17. Ветка `platform/optimize-wiring`. Агент C-wiring.
- Что связано: библиотека `nano-pipeline` (Jafari Nano Optimization + Quality Guard) и путь
  загрузки `.jng` в `nano-runtime` — с daemon'ом, API v1, CLI и экраном «Оптимизация».

## 1. `.jng` в бэкенде `jafari-runtime` — через `nano_runtime::jng`

- `neural::load_model` для `Container::Jng` вызывает `nano_runtime::jng::open_reader`
  (у `open` выделены `plan` / `plan_reader` — план без чтения данных тензоров):
  - симметричный `rtn` 4/8 бит с группой 32/64/128 перепаковывается **побитово точно** в
    `q4gN`/`q8gN` и остаётся сжатым в RAM; остальное декодируется в bf16/f32;
  - формы тензоров — из `config.json`, декодирование ограничено (R-01);
  - **предел памяти**: `RuntimeLimits::ram_limit_bytes`, но не больше `MemAvailable` в момент
    загрузки (`load_memory_limit`); плановый пик весов сравнивается до декодирования →
    `resource_exhausted`;
  - **отмена**: флаг загрузки (отмена/таймаут менеджера) — `JngRunOptions::cancel`, проверяется
    перед каждым тензором.
- **Футпринт и совместимость** (`probe.rs`): `weights_bytes` = `runtime_weight_bytes` плана
  (нативные матрицы — по размеру ядра), пик загрузки = самая большая декодируемая матрица.
  Отчёт совместимости пишет, например: «.jng weights in RAM ≈ 87 MiB (file 87 MiB, 5.45
  bits/param): 211 matrices run natively on the int4/int8 kernels (q4g32 ×10 (…), q4g64 ×176
  (…), q8g64 ×25 (…))», а для декодируемых кодеков — что экономии памяти нет.
- **Потензорное представление** — в `GET /api/v1/genome/inspect/{model}` → `runtime`
  (формат в RAM, `native`, причина декодирования, байты; сводка по форматам). В
  `CompatibilityReport` (контракт `nano-core`) отдельного поля нет — только сводка в
  `warnings`.
- Тест: `crates/nano-infer/tests/neural_runtime.rs::symmetric_rtn4_jng_loads_natively_and_matches_the_runtime`
  — крошечная Llama, `rtn` 4 бит sym g32: все матрицы нативные, футпринт весов < ½ bf16 и
  равен `Model::mem_stats()`, greedy-токены бэкенда совпадают с `jng::open` + `Session`
  напрямую, предел RAM ниже плана отклоняет загрузку.

## 2. `genome optimize` — задача daemon'а

`POST /api/v1/genome/optimize` (только admin, TD-042) → `202` + задача `genome_optimize`.

| Поле | Смысл |
|---|---|
| `model` | зарегистрированная safetensors-модель |
| `profile` | `lossless`, `maximum-quality`, `balanced`, `maximum-performance`, `maximum-compression`, `auto`, `custom` |
| `custom` | только при `custom` (иначе 400): `target_bits` (0,5…32), `max_kl` ≥ 0, `max_ppl_ratio` ≥ 1, `min_top1` 0…1, `native_only`, `embeddings` (`lossless`/`int8`/`int4`, по умолчанию `int8`), `families` (по умолчанию все с потерями) |
| `calibration`, `evaluation` | **пути сервера** внутри models dir / `inference.allowed_dirs` (иначе 403); по умолчанию `<data_dir>/optimize/texts/calibration.txt` и `evaluation.txt`. В репозитории текстов нет: их кладёт пользователь; если файла нет — 400 с ожидаемым путём. Это должны быть **разные** файлы (оценка — отложенная) |
| `calibration_tokens`, `evaluation_tokens` | 128…65536, по умолчанию 8192 |
| `sensitivity_tokens`, `context` | 32…4096, по умолчанию 256 и 512 |
| `name`, `display_name`, `destination` | id новой модели (по умолчанию `<model>-<profile>`), каталог внутри разрешённых |
| `accept_license`, `commercial` | как у convert/merge |

- **Лицензия**: `quantize`, `modify_weights`, `create_derivative` через `license_gate`
  (`Forbidden` → 403, `RequiresConfirmation` → 409 `license_confirmation_required`). Решение
  реестра передаётся стадии `license` конвейера как принятия для её собственного ключа
  лицензии. `Forbidden` в самом конвейере всё равно останавливает работу.
- **Прогресс**: у `Job` новое необязательное поле `stage {name, index, count = 11, fraction}`.
  `progress` = `(index + fraction) / 11`, `message` — строка стадии.
- **Отмена**: `POST /jobs/{id}/cancel` → `CancelToken` конвейера. Остановка — на следующей
  единице работы, задача `cancelled`, staging удаляется.
- **Возобновление**: рабочий каталог `<data_dir>/optimize/work/<model>-<sha256[..16]>`.
  Статистика, эталон, Гессианы, меню и чувствительности инвалидируются по отпечаткам конвейера.
  Повтор (любой профиль той же модели) берёт готовое. Одновременно — одна задача на каталог,
  вторая получает `resource_exhausted`.
- **Результат** — встроен в результат задачи. Отдельного маршрута `…/report` нет: задачи
  хранятся `keep_finished` штук, но файлы отчёта остаются.

  ```json
  { "passed": true, "status": "passed" | "failed-quality-guard",
    "model": ModelRecord | null, "report_json": "...", "report_md": "...", "work_dir": "...",
    "report": { …полный отчёт nano-pipeline §5… } }
  ```

  Отчёты пишутся в `<data_dir>/optimize/reports/<name>-<unix>.report.{json,md}` при любом исходе.
- **Регистрация** — только при `passed`: производная `.jng` (`install: derived`).
  Происхождение: родитель и операция `quantize` с `params_json` (профиль, `custom`, путь
  отчёта, отчёт без потензорной таблицы — в нём вердикт Quality Guard и все попытки).
  Если ни одна попытка не прошла, ничего не регистрируется, staging удаляется, а в
  результате — истинные числа всех попыток.
- OpenAPI: `GenomeOptimize`, `GenomeOptimizeResult`, `JobStage`; `openapi.json`
  перегенерирован (69 путей, 76 операций), `tests/contract.rs` зелёный.
- `nano-client`: `genome_optimize`, `Job::stage`.

## 3. CLI

`jafari-nano genome optimize MODEL --profile … [--target-bits B --max-kl K --max-ppl-ratio R
[--min-top1 T] [--native-only] [--embeddings …]] [--calib FILE] [--eval FILE] [--calib-tokens N]
[--eval-tokens N] [--name ID] [--display-name] [--out DIR] [--accept-license] [--commercial]`

- Если daemon запущен — работа идёт через него: задача, в stderr `[i/11 stage] % сообщение`.
- Без daemon'а — в процессе: те же `optimize_preflight` / `run_optimize`, Ctrl-C отменяет
  (рабочий каталог остаётся).
- Код выхода **10** — Quality Guard не пройден, ничего не зарегистрировано. JSON с числами
  выводится всё равно.
- Флаги целей без `--profile custom` → код 2.
- Исправлено попутно: `follow` опрашивал задачу каждые 200 мс (300 запросов/мин) и на
  многоминутной задаче упирался в лимит API (120/мин, `rate_limited`). Теперь опрос раз в
  600 мс, а на `rate_limited` ждём `retry_after`.

## 4. Desktop / Web

Экран «Оптимизация» (`desktop/src/features/optimization/OptimizePanel.tsx`,
`OptimizeResult.tsx`, `optimize.ts`):

- **Форма**: профиль с короткими описаниями из таблицы §2 nano-pipeline.md, цели `custom`,
  пути текстов на сервере, имя, каталог, коммерческое использование, подтверждение лицензии.
- **Ход задачи**: 11 стадий с текущей долей, общий прогресс, отмена.
- **Результат**:
  - вердикт Quality Guard;
  - KL, ppl × и top-1 против порогов;
  - эффективные биты и биты тела;
  - размер против исходника;
  - нативные и декодированные тензоры и RAM весов;
  - скорость до и после;
  - попытки и время стадий;
  - пути отчётов.
  При успехе — переход к модели в «Мои модели». При провале — «ничего не зарегистрировано»
  и числа последней попытки.
- Заглушка «позже» удалена. Конвертация, inspect и verify остались.
- Строки на kk/ru/en. Казахский требует вычитки.
- UI ограничивает `target_bits` диапазоном 2…16, сервер принимает 0,5…32: это запас UI, а не
  контракт.

## 5. Попутная находка: базовые модели в движке

Модель рантайма без шаблона чата (SmolLM2-135M — базовая) отвечала `unsupported` на любой
запрос через движок, в том числе `/v1/completions`. Причина: `NeuralExecutor` всегда слал
сообщения чата.

Исправлено в `nano-engine/src/neural.rs`. Модели safetensors/`.jng` с `completion`, но без
`chat`, теперь получают сырой `prompt` — содержимое сообщений через пустую строку. Модели
llama-server не затронуты.

Тест: `crates/nano-api/tests/runtime_backend.rs::base_model_without_chat_template_completes_through_the_engine`.

## 6. Живой прогон (17.12.2026)

Условия:

- **Машина**: i5-12400 под WSL2, 2 физических ядра / 4 потока, 12 ГиБ RAM. Пока шла
  задача, других тяжёлых процессов не было.
- **Сборка**: release `jafari-nano` этой ветки. Каталог данных изолирован.
- **Модель**: `models add …/SmolLM2-135M --id smol` — копия, 269 МБ bf16.
- **Тексты**: `wikitext2-train.txt` и `wikitext2-test.txt` скопированы в `<models>/texts/`
  (внутри разрешённого каталога).
- **Запрос**: `POST /api/v1/genome/optimize` с
  `{"model":"smol","profile":"maximum-performance","calibration":…,"evaluation":…,"name":"smol-maxperf"}`.
  Значения по умолчанию: 8192 + 8192 токенов, ctx 512.

| Что | Значение |
|---|---|
| Время задачи (стена / CPU) | **462 с** / 686 CPU·с |
| По стадиям, с | эталон 27, калибровка 55, меню 76, чувствительность 254, Quality Guard 46 (1 попытка), бенчмарк/отчёт 2 |
| Пиковая RSS daemon'а во время задачи | 608 МиБ (VmHWM); после задачи 304 МиБ (удержание glibc, см. runtime-backend.md §4) |
| Quality Guard | **прошёл с первой попытки**: KL 0,0810 (≤ 0,15), ppl × 1,089 (≤ 1,15; 26,48 против 24,32), top-1 agreement 0,845 (≥ 0,80); предсказанная KL 0,057 |
| Биты | тело 4,500, **эффективные по файлу 5,451** бит/параметр |
| Файл | 87,4 МиБ (91 660 340 Б) против 256,6 МиБ исходника |
| Представление в рантайме | 211 матриц нативно (`q4g64` ×176, `q4g32` ×10, `q8g64` ×25), 0 декодировано; веса 87,9 МиБ |
| Скорость в конвейере (128 prefill / 32 decode, 2 потока) | decode 70,3 ток/с (42,7 ток/CPU·с) против 49,6 (28,8) у bf16; prefill 310 против 454 ток/с |

Затем — **свежий daemon** на том же каталоге данных. Сценарий: загрузка → один SSE-запрос
`/v1/completions` (`"The capital of France is"`, 32 токена, temperature 0) → выгрузка → остановка.

| | `smol-maxperf` (`.jng`, int4/int8) | `smol` (bf16) |
|---|---|---|
| `footprint.weights_bytes` | 87,9 МиБ | 256,6 МиБ |
| RSS daemon'а: простой → после загрузки → после ответа | 10 → **121** → 130 МиБ | 10 → **296** → 305 МиБ |
| Загрузка | ≈ 1 с (по секундам задачи) | ≈ 1 с |
| TTFT (сервер) | 31 мс | 31 мс |
| Декодирование (сервер, `nano.stats`) | **69,3 ток/с** | 52,6 ток/с |
| Ответ | « a city of 10 million inhabitants. It is the capital of France, and it is the country's cultural and economic center. It has a rich history» | « Paris.\n\nThe name of the city is derived from the Latin word for "city" and "Paris" means "the place where people live". It» |

Один прогон, машина общая: числа шумные (TD-040). Ответ 4,5-битной модели отличается от
исходной («Paris» не названо). Один запрос — не оценка качества; оценка — это метрики
Quality Guard на 8176 токенах отложенного текста.

## 7. Как проверить

```bash
export CARGO_TARGET_DIR=$HOME/.cache/jafari-nano/target-wiring
cargo test -j 3 -p nano-api -p jafari-nano -p nano-infer -p nano-pipeline -p nano-runtime -p nano-client -p nano-engine
cargo clippy -j 3 -p nano-runtime -p nano-infer -p nano-api -p nano-client -p jafari-nano -p nano-engine --all-targets -- -D warnings
cd desktop && pnpm typecheck && pnpm lint && pnpm test && pnpm build
```

Ключевые тесты:

- `crates/nano-api/tests/optimize.rs` — проверки до старта (тексты, пути, профиль), стадии в
  задаче, успешный прогон с регистрацией, происхождением и планом рантайма, повтор с
  возобновлением и провалом Quality Guard (ничего не зарегистрировано), отмена, лицензия 409 → 202;
- `crates/jafari-nano/tests/platform.rs::genome_optimize_in_process_and_through_the_daemon`;
- `crates/nano-api/src/jobs.rs` (поле `stage`);
- `desktop/src/features/optimization/OptimizationView.test.tsx` и `src/api/platform-client.test.ts`.

Живой прогон §6: скрипт повторяет шаги из runtime-backend.md §5 — изолированные `HOME` и
`JAFARI_NANO_ENGINE__DATA_DIR`, `models add`, копирование текстов в `<data>/models/texts/`,
`serve --port 0`, затем `curl -X POST …/api/v1/genome/optimize` с телом выше и опрос
`/api/v1/jobs/{id}` раз в 3 с. После задачи — новый `serve`, `POST /api/v1/models/smol-maxperf/load`,
`/v1/completions` с `stream: true` и `kill` daemon'а.

## 8. Не сделано / ограничения

- **Потензорное представление** есть только в `genome inspect`. В `CompatibilityReport` —
  сводкой в `warnings` и (волна D) структурным полем `runtime_plan` — форматы, байты, KV
  ([infra-wave-d.md](infra-wave-d.md) §3).
- **Тяжёлые задачи и RAM.** Оптимизация идёт в процессе daemon'а: пик 608 МиБ на SmolLM2,
  на Qwen2.5-0.5B — больше. Резервирования памяти под задачу нет: менеджер моделей о ней не
  знает. Параллельность ограничивает только `max_running` задач.
- ~~Нет SSE задач.~~ Закрыто в волне D ([infra-wave-d.md](infra-wave-d.md) §1):
  `GET /api/v1/jobs/{id}/events`; CLI и Desktop следят по потоку, опрос — запасной путь, и
  `rate_limited` при опросе больше не прерывает слежение (ждёт `Retry-After`).
- **Ручная проверка Web UI** против живого daemon'а не делалась. Экран проверен vitest-тестами.
