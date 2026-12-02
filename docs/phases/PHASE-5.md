# Phase 5 — Inference Engine: отчёт

- Дата: 2026-12-02, ветка `feat/phases-1-12`.
- Объём: новый crate `crates/nano-infer` (библиотека), его тесты и пример-замерщик,
  этот файл. Контракты `nano-core` (`InferenceBackend`, `ModelSpec`, `ModelState`,
  `Footprint`, `CompatibilityReport`, `NanoError`, конфиг) не менялись — запросы к ним в
  разделе 7.
- Стенд: Intel i5-12400 под WSL2, 4 vCPU (2 ядра × 2 потока), 11.7 GiB RAM, **без GPU**.
  Стенд не изолирован: параллельно компилировали другие агенты, шли чужие бенчмарки
  эмбеддеров, fuzz-тест и чужой llama-server. Load average записан у каждого замера; прогоны с loadavg ≥ 2.0
  помечены «шумный».
- Рантайм: закреплённая сборка llama.cpp **b12859** (CPU-only, `libggml-cpu-*.so`
  варианты), `~/.cache/jafari-nano/runtimes/llama-b12859/`.

## 1. Архитектура

Четыре понятия ТЗ §2.3 разведены по модулям:

| Понятие | Где | Что делает |
|---|---|---|
| **Model** | `registry`, `gguf`, `license`, `footprint` | веса + метаданные: реестр в SQLite, чтение GGUF, лицензионная политика, оценка памяти |
| **Runtime** | `runtime` | программа, исполняющая модель: обнаружение закреплённых сборок llama.cpp, версия, GPU-API сборки, устройства |
| **Backend** | `llama`, `openai`, `mock` | адаптеры Nano к рантайму, реализуют `nano_core::InferenceBackend` |
| **Provider** | `openai` + `ProviderConfig` | удалённая или внешняя точка, доступная через `OpenAiCompatBackend` |

Поверх них — `manager::ModelManager` (один на процесс демона): жизненный цикл,
общий экземпляр, очередь, admission, LRU и выгрузка по простою. Выбор устройства —
`device`, проверка CPU-времени и памяти детей — `proc_stats`.

### 1.1 Модули

| Модуль | Публичный API (главное) |
|---|---|
| `gguf` | `read_file`, `parse_bytes`, `parse(reader, len)` → `GgufFile { version, tensor_count, metadata, parameters, header_bytes }`; `GgufFile::summary()` → `GgufSummary` (архитектура, контекст, слои, головы, `kv_bytes_per_token`, квантизация, лицензия, chat template, pooling) |
| `license` | `classify(id, name, link) -> License { requires_acceptance, … }` |
| `footprint` | `EstimatorParams`, `estimate(spec, limits, gpu_layers, &p) -> Footprint`, `MeasuredFootprint`, `refine(...)`, `limits_key(limits)` |
| `registry` | `ModelRegistry::open(db, models_dir, allowed_dirs)`; `add_local`, `register_endpoint`, `get`, `list`, `remove`, `verify`, `accept_license`, `record_footprint`, `set_state` (с проверкой переходов) |
| `runtime` | `discover(dir) -> Vec<RuntimeInfo>`, `probe(dir)`; `RuntimeInfo { version, build, commit, gpu_apis_built, devices, cpu_variants, … }` |
| `device` | `select(pref, layers, backend_apis, snapshot, max_vram, spec, footprint) -> DeviceChoice` |
| `llama` | `LlamaServerBackend::new(LlamaServerConfig)`, `generate_detailed` (+ тайминги сервера), `stats()`, `instance_pid/phase`, `last_error`, `last_cancel`; `CancelPolicy`, `CancelReport` |
| `openai` | `OpenAiCompatBackend::new(OpenAiCompatConfig)`, `probe() -> ProviderProbe`, `is_remote()` |
| `manager` | `ModelManager::builder(cfg, registry).local_backend(..).provider(..).admission(..).snapshots(..).build()`; `load`, `acquire -> ModelLease`, `generate`, `tokenize`, `unload`, `switch`, `unload_idle`, `spawn_idle_reaper`, `shutdown`, `compatibility`, `loaded`, `list`; трейты `Admission`, `SnapshotSource`, `ProcessIntrospect` |
| `lifecycle` | `can_transition(from, to)` — таблица переходов `ModelState` |
| `proc_stats` | `proc_mem`, `tree_mem`, `cpu_ns` (schedstat, нс), `cpu_ticks`, `has_stopped`, `is_alive`, `descendants` |
| `mock`, `contract`, `testing` | только с feature `test-util` (и в собственных тестах crate'а) |

### 1.2 `LlamaServerBackend` — супервизор дочернего llama-server

- **Явные флаги (TD-015).** Каждый запуск передаёт: `-m -t -tb -c -np --cache-ram
  -fit off -b -ub -fa auto --no-webui --host 127.0.0.1 --port --api-key-file
  --threads-http --log-colors off -ngl N --device none|<имя> --no-repack|--repack
  -ctk -ctv` (+ `--embeddings` для моделей-эмбеддеров). Unit-тест
  `every_flag_is_explicit` проверяет полный набор; интеграционный — что в
  `/proc/<pid>/cmdline` реального процесса есть `--cache-ram 0`, `-fit off`,
  `-ngl 0 --device none` и нет `--api-key`.
- **Секреты.** API-ключ генерируется на каждый процесс и пишется в файл `0600` в
  каталоге `0700`, в командную строку не попадает (`--api-key-file`); файл удаляется
  после готовности. Окружение ребёнка очищается (`env_clear`) и заполняется по белому
  списку: `PATH`, `HOME`, `LANG`, `LC_ALL`, `TMPDIR`, `LD_LIBRARY_PATH`,
  `*_VISIBLE_DEVICES`. HTTP-клиент к loopback игнорирует прокси.
- **Без сирот.** Ребёнок — лидер своей группы процессов (`process_group(0)`); при
  наличии `setpriv` запускается как `setpriv --pdeathsig KILL -- llama-server …`, так
  что ядро убивает его при смерти демона, даже по `SIGKILL`. Поскольку pdeathsig
  привязан к *потоку*-родителю, spawn выполняется на отдельном долгоживущем потоке
  `nano-infer-spawner`, а не на рабочем потоке tokio. `Drop` экземпляра и backend'а
  убивает группу; `unload` шлёт группе `SIGTERM`, через 1.5 с — `SIGKILL`. Сигналы
  группе — через `kill(1)` (в workspace запрещён `unsafe`). Проверено: после `SIGKILL`
  процесса-владельца llama-server умирает через ≈ 10 мс.
- **Готовность.** Ожидание `/health` с опросом 25 мс и таймаутом
  `limits.load_timeout_ms`; при занятом порте — до трёх попыток с новым портом.
- **Падения.** Монитор на экземпляр (раз в 250 мс или по пробуждению) замечает выход
  процесса. Неожиданный выход: счётчик `crashes`, `last_error` = «llama-server for
  `<id>` crashed (<статус>); stderr: <хвост 40 строк>», пауза 200 мс и перезапуск.
  Больше 3 падений за 300 с → фаза `Failed(сообщение)`, демон продолжает работать,
  запросы к модели получают ошибку. В `ModelManager` ошибка `Backend` при генерации
  запускает `health()`; при провале модель переходит в `Error(..)` с текстом.
- **Стриминг.** Сырой промпт → нативный `/completion`, сообщения →
  `/v1/chat/completions`. SSE-декодер с ограничениями (строка ≤ 4 MiB, событие ≤ 8 MiB),
  pull-чтение с проверкой отмены, закрытого приёмника и дедлайна.
- **Метрики Nano.** TTFT, полное время и decode t/s считаются Nano по моментам
  прихода чанков: decode = (n − 1) / (t_last − t_first). Тайминги сервера
  (`predicted_per_second` и т. п.) возвращаются отдельно через `generate_detailed` —
  только для сравнения.
- **Отмена — см. 1.3.** `tokenize` — через `/tokenize` (`add_special: false`).
  `embed` — только если модель запущена в режиме эмбеддингов, иначе `Unsupported`.
  `health` — `/health`.

### 1.3 Отмена, освобождающая CPU

Проверено на b12859, а не предположено:

| Ситуация | Поведение llama-server при закрытии соединения |
|---|---|
| Decode (токены уже идут) | замечает обрыв на 2-й записи после него — ≈ 2 токена, затем простаивает |
| Prompt processing (до первого токена) | **не прерывается**: длинный промпт Qwen3-0.6B досчитывался 10.4 с |

Механизм (`ensure_stopped`):
1. Отмена закрывает HTTP-поток.
2. Nano сэмплирует CPU-время ребёнка каждые 5 мс по сумме `/proc/<pid>/task/*/schedstat`
   (наносекунды; запасной вариант — `utime+stime`, 10 мс). «Простаивает» = два окна
   подряд с CPU < 20 % одного ядра.
3. Льгота: в decode `clamp(2.5 × межтокенный интервал + 15 мс, 20, 60 мс)`, в prompt
   processing — 20 мс.
4. Если после льготы ребёнок ещё считает и экземпляр не обслуживает другие запросы —
   `SIGKILL` (после его доставки ни один поток ребёнка не исполняет код в user space —
   это момент «вычисления остановлены»), затем ожидание полного выхода (процесс пожат
   или зомби без живых потоков, т. е. ядро уже сняло адресное пространство) и
   немедленный перезапуск монитором. Если экземпляр делят другие запросы, убийство
   пропускается (`skipped_shared`), ставится предупреждение.
5. `generate` возвращает `Cancelled` только после подтверждения (а при убийстве — после
   полного выхода); итог доступен в `last_cancel()` (`CancelReport { during_decode,
   grace_ms, stopped_after_ms, exited_after_ms, confirmed_after_ms, killed,
   skipped_shared }`).

Цена убийства — перезапуск сервера (см. замеры) и потеря prompt-кэша. Ограничение:
если отменённый запрос делит экземпляр с другими, его prompt processing доработает до
конца (раздел 8).

### 1.4 `OpenAiCompatBackend`

- Настраивается `ProviderConfig` (`name`, `base_url`, `api_key_env`, `models`).
  Включается, только если провайдер есть в конфиге.
- Удалённый (не loopback) URL без `inference.allow_remote = true` → `PermissionDenied`
  при создании. Ключ по plain HTTP на удалённый хост → `PermissionDenied`; `https`
  без feature `tls` → `Unsupported`.
- Ключ читается из переменной окружения, хранится в `Secret` с редактированным
  `Debug`, в логи и ошибки не попадает.
- `probe()`: `GET /models` (список моделей), пробный `POST {root}/tokenize`
  (llama-server-совместимые) → возможности. `load` проверяет, что модель есть в списке
  (`NotFound` иначе). `tokenize` — только если проба прошла; `embed` — `POST /embeddings`.
- Стриминг и отмена — тот же SSE-читатель; footprint нулевой (память не наша).
- HTTP-ошибки отображаются в коды `NanoError`: 401/403 → `PermissionDenied`, 404/501 →
  `Unsupported`, 400/422 → `InvalidInput`, 429 → `RateLimited`, 503 → `NotReady`.

### 1.5 GGUF-ридер

Чистый Rust, только чтение заголовка (метаданные + таблица тензоров для числа
параметров), все длины и смещения проверяются, паники нет. Лимиты: ≤ 65 536 KV-пар,
≤ 2²⁰ тензоров, ключ ≤ 64 KiB, хранимая строка ≤ 1 MiB, хранимый массив ≤ 4096
элементов (длинные — только длина), всего хранимого ≤ 16 MiB, ≤ 4 измерения, вложенные
массивы и GGUF v1/big-endian — `Unsupported`. KV на токен считается и для поуровневых
массивов голов (LFM2), и для `full_attention_interval` (Qwen3.5).

Проверка на всех 12 моделях кэша (пример `gguf_inspect`): заголовки до ≈ 10 MiB
(Qwen3.5 со словарём), разбор 15–150 мс. KV/токен: Qwen3-0.6B 114 688 Б, SmolLM2 23 040,
Qwen3.5-0.8B/2B 12 288, Qwen3.5-4B 32 768, LFM2 12 288, gemma-3-1b 26 624.

### 1.6 Model Registry

- SQLite (rusqlite, bundled), таблицы с префиксом `infer_` в общем `nano.db`:
  `infer_meta` (schema_version = 1), `infer_models`, `infer_footprints`. WAL,
  `busy_timeout` 5 с, внешние ключи.
- `add_local(path, ImportOptions { mode: Copy | Hardlink | Move | InPlace, … })`:
  - источник канонизируется (симлинки разрешаются) и должен быть обычным файлом с
    GGUF-заголовком; с `restrict_sources` — только из разрешённых каталогов;
  - `InPlace` — только внутри `models_dir` или `allowed_dirs`; принадлежность
    перепроверяется при каждом разрешении пути, так что подмена файла симлинком наружу
    ловится; копии/hardlink/move попадают в `models_dir` под очищенным именем через
    временный файл + rename и не перезаписывают чужой файл;
  - sha256 потоково (буфер 1 MiB), сверка с `expected_sha256`;
  - id — из имени файла или явный, проверка символов (без `/`, `..`, управляющих).
- `verify(id, Stat | Full)`: `Stat` — размер + mtime + inode; `Full` — пересчёт sha256.
  Несовпадение → состояние `Error`, ошибка `Integrity`; загрузка невозможна.
- Лицензия (TD-004): `requires_acceptance` для Gemma, LFM, Llama, NC и неизвестных
  (в том числе отсутствующих в метаданных — например, Unsloth-сборки Qwen3);
  `check_license()` блокирует загрузку до `accept_license`.
- `register_endpoint(provider, remote_model)` → запись `provider/model` без файла.
- `remove(id, delete_file)` удаляет файл, только если реестр им владеет (Copy/Move).

### 1.7 Model Manager

- Состояния `ModelState`; переходы проверяются `lifecycle::can_transition`.
  Постоянные (`Ready`, `Error`, `NotInstalled`) пишутся в реестр, рабочие (`Loading`,
  `Loaded`, `Busy`, `Unloading`) живут в памяти менеджера.
- Один экземпляр на модель для всех клиентов: `acquire` → `ModelLease` со счётчиком
  ссылок; `Busy`, пока идёт хотя бы одна генерация. Загрузка — single-flight под
  `load_lock`; гонку «выгрузка ↔ новая аренда» закрывает флаг `unloading` + счётчик
  (SeqCst).
- Очередь: глобальный семафор `max_parallel_inference` + ограничение длины
  `queue_capacity` → `ResourceExhausted` при переполнении.
- LRU: при нехватке места выгружается давно не использованная модель без аренд в
  пределах `max_loaded_models`. Выгрузка по простою — `unload_idle`/`spawn_idle_reaper`.
- Порядок загрузки: лицензия → запрет удалённых без `allow_remote` → `verify` (в
  `spawn_blocking`) → план лимитов → admission (с циклом LRU-вытеснения) →
  `backend.load` → замер RSS ребёнка (`ProcessIntrospect`) → `record_footprint` в
  реестр; следующая оценка для тех же лимитов — по замеру.
- Admission — трейт `Admission`; реализация `BudgetAdmission`: отказ, если
  `in_use + estimate > ram_budget` или `estimate > available − min_free`, или
  превышен `max_loaded_models`. Отказ — **до** запуска процесса.

### 1.8 Footprint

`ram_bytes = weights + kv + compute + overhead − vram`. Откалибровано по Phase 0:
база рантайма 32 MiB; compute 64 MiB + 6 % весов (+8 MiB на слот); repack +55 % весов;
KV = байт/токен × ctx × коэффициент типа (q8_0 = 34/64); запас 10 %; `--cache-ram` — в
overhead. Unit-тест: оценка ≥ измеренного и ≤ 1.35× на пяти случаях Phase 0 (ctx 4096).
После первой загрузки берётся замер: пик RSS × 1.10 + cache_ram, уверенность `Measured`.

### 1.9 Compatibility Report и GPU-стратегия (TD-022)

- `compatibility()` перечисляет блокеры (формат, файл, лимиты, устройство,
  «insufficient RAM / exceeds the profile RAM budget: needs ~N MiB…») и предупреждения
  (`ram_limit_bytes` не может быть применён; GPU не проверен на железе).
- Выбор устройства, CPU-first: `auto` → GPU, только если обнаруженный GPU (из
  `ResourceSnapshot`) поддержан API сборки рантайма (`gpu_apis_built` +
  `--list-devices`); иначе CPU. Число слоёв для offload — по бюджету VRAM
  (`min(свободная VRAM, max_vram_mb)` минус резерв `max(compute, 256 MiB)`); если не
  помещается ни один слой — CPU с пояснением. `gpu:N` — ошибка, если такого GPU нет
  или сборка его не поддерживает; `gpu_layers = 0` — CPU. На CPU всегда `-ngl 0
  --device none`.
- Покрыто unit-тестами на синтетических снимках (CUDA/Vulkan/Metal, нехватка VRAM,
  явный индекс, отсутствие поддержки).
- **GPU path not hardware-tested**: на стенде нет GPU, сборка b12859 CPU-only. Каждый
  отчёт с GPU-выбором несёт предупреждение `GPU offload path is not hardware-tested in
  this build of Nano`.

### 1.10 Обнаружение рантаймов

`runtime::discover` ищет `llama-server` на глубину ≤ 2, запускает `--version` и
`--list-devices` с очищенным окружением и таймаутом 10 с, разбирает версию
(`b12859`, коммит), список устройств и CPU-варианты `libggml-cpu-*`. Ошибка пробы
сохраняется в `probe_error`; непригодная сборка не выбирается.

## 2. Критерии выхода Phase 5

| Критерий (ROADMAP) | Статус | Числа |
|---|---|---|
| Накладные расходы против llama-bench ≤ 5 % по decode | ⚠️ **Nano: ✅ ≤ 0.21 %**; сквозной путь через llama-server — как в Phase 0 | Decode t/s, измеренный Nano по приходу чанков, против таймера самого llama-server на тех же запросах: max отклонение **0.204 %** (50 генераций по 128 токенов). Против `llama-bench tg128` (тот же `-t 2`, repack, прогон сразу перед): SmolLM2 −11.1 % / +1.0 % (repack / no-repack), Qwen3-0.6B −5.9 % — при loadavg 2.3–3.8. Phase 0 видел тот же разрыв llama-server ↔ llama-bench (SmolLM2 −9.3 %, Qwen3-0.6B −2.4 %): это поштучная цена сервера (сэмплер, цикл слотов, HTTP), заметная на 135M-модели с 7 мс на токен, а не слой Nano. На тихом стенде не подтверждено (раздел 3.1) |
| Отмена останавливает генерацию < 100 ms, освобождается CPU | ✅ | 76 отмен (38 в decode, 38 в prompt processing), loadavg 2.3–7.9: остановка вычислений **max 65.8 мс** (decode: медиана 37.5 мс SmolLM2 / 62.0 мс Qwen3-0.6B; prompt processing: медиана 25 мс, max 28.9 мс — убийством). Независимая проверка в тесте: CPU старого процесса за следующие 100 мс — 0.00–0.27 мс. Полный выход убитого процесса (ядро снимает память): медиана 39 мс / 124 мс, max 184 мс при loadavg 7.5 |
| Загрузка сверх бюджета отклоняется до старта | ✅ | Бюджет 150 MiB, оценка SmolLM2 ~269 MiB → `ResourceExhausted` («needs ~269 MiB; RAM budget 150 MiB with 0 MiB already in use»), `spawns == 0`, модель остаётся `Ready`; unit-тест на mock — backend не вызывается |
| Числа совпадают со спайком Phase 0 (±10 %) | ✅ **память ✅; скорость ✅ при повторе координатором** (2026-12-02, `phase5_measure`, t=2, loadavg ≈ 2.0 — не тихо): decode через Nano SmolLM2 155.8 t/s против 157.1 в Phase 0 (−0.8 %), Qwen3-0.6B 50.1 против 49.6 (+1.0 %); Nano = таймер сервера (155.8/155.8, 50.1/50.1); [JSON](../bench/results/phase5/phase5-measure-20261202T171026Z.json). Первая попытка ниже | Память (не зависит от нагрузки CPU): Qwen3-0.6B anon после загрузки 709.0 MiB против 709.2 (−0.03 %), no-repack 504.2 против 504.4 (−0.04 %), RSS HWM 1102.9 против 1128.3 (−2.3 %), file 390.1 против 380.2 (+2.6 %); SmolLM2 RSS HWM 240.4 против 256.6 (−6.3 %). Скорость: стенд был занят чужими бенчмарками (loadavg 2.3–8.1); сам `llama-bench` дал SmolLM2 61.8–107.0 t/s против 157.1 в Phase 0, т. е. эталон сместился на −32…−61 % при той же нагрузке. Нужно перемерить на тихом стенде командой из раздела 4 |
| Контрактные тесты backend | ✅ | `run_backend_contract` (16 проверок) зелёный против `MockBackend`, `OpenAiCompatBackend` (фейковый SSE-сервер) и реального `LlamaServerBackend` (SmolLM2-135M, b12859) |

Дополнительно проверено на реальном llama-server: без сирот при `unload`, при `drop`
и при `SIGKILL` демона (ребёнок умирает через ≈ 10 мс); падение → перезапуск и
сообщение с хвостом stderr; общий экземпляр для 3 параллельных запросов
(`spawns == 1`); замер RSS ребёнка записан в реестр и заменил оценку.

## 3. Замеры

Пример `examples/phase5_measure.rs` (release), настройки как в Phase 0 Profile B:
`-t 2 -tb 2 -c 4096 -np 1 --cache-ram 0 -fit off -ngl 0 --device none`, KV f16,
repack и no-repack. Промпт для decode — `"1, 2, 3, 4, 5,"` (модель продолжает счёт
до лимита, 128 токенов во всех прогонах), температура 0. `llama-bench -t 2 -p 0 -n 128
-ngl 0 --repack 0|1` запускается сразу перед сервером. **Все прогоны шумные**
(loadavg ≥ 2.0): параллельно шли бенчмарк эмбеддеров другого агента (160–190 % CPU),
fuzz-тест, сборки и чужой llama-server. На 2 физических ядрах с HT любая чужая
нагрузка делит исполнительные блоки с нашими потоками.

### 3.1 Decode: Nano против llama-server и llama-bench (медианы 3–5 прогонов, t/s)

| Модель | repack | loadavg | Nano | llama-server | llama-bench tg128 (±σ) | Nano vs bench | Phase 0 B: server / bench |
|---|---|---|---|---|---|---|---|
| SmolLM2-135M Q4_K_M | да | 2.33→3.15 | 95.1 | 95.1 | 107.0 ± 3.0 | −11.1 % | 142.5 / 157.1 |
| SmolLM2-135M Q4_K_M | нет | 3.15→3.69 | 99.5 | 99.5 | 98.6 ± 2.0 | +1.0 % | — |
| Qwen3-0.6B Q4_K_M | да | 3.75→6.07 | 15.4 | 15.4 | 16.4 ± 2.1 | −5.9 % | 48.4 / 49.6 |
| SmolLM2-135M Q4_K_M | да | 6.72→6.38 | 97.7 | 97.7 | 105.2 ± 13.6 | −7.1 % | |
| SmolLM2-135M Q4_K_M | нет | 6.38→6.09 | 94.6 | 94.6 | 102.7 ± 9.1 | −7.9 % | |
| Qwen3-0.6B Q4_K_M | нет | 7.48 | 9.7 | 9.6 | 14.6 ± 3.2 | −34 % (шум) | diag no-repack: 44.8 |

Ещё шесть прогонов при loadavg 3.45–8.1 отброшены как непригодные: у `llama-bench`
σ до 28 t/s, SmolLM2 bench 59.5–70.0 t/s; Qwen3-0.6B: bench 16.1 ± 10.4 ниже Nano 28.9,
no-repack — Nano 3.0–30.9 t/s от прогона к прогону. Во всех шести Nano = сервер. Вывод:
слой Nano не теряет скорость (Nano = сервер с точностью 0.2 %), а абсолютные числа на
этом стенде сейчас не сравнимы с Phase 0.

### 3.2 Отмена (`CancelReport`, мс от закрытия соединения)

| Модель | Где | n | Остановка вычислений: медиана / max | Убито | Полный выход после kill: медиана / max | Перезапуск после kill: медиана / max |
|---|---|---|---|---|---|---|
| SmolLM2-135M | decode | 30 | 37.5 / 63.7 | 11 | — | — |
| SmolLM2-135M | prompt processing | 30 | 25.0 / 28.9 | 30 | 39.2 / 81.2 (вместе с decode) | 257 / 899 |
| Qwen3-0.6B | decode | 8 | 62.0 / 65.8 | 6 | — | — |
| Qwen3-0.6B | prompt processing | 8 | 25.5 / 26.3 | 8 | 124 / 184 (вместе с decode) | 1250 / 1623 |

- Loadavg 2.3–7.9. При loadavg ≈ 3.0 (тест `cancel_frees_cpu…`, Qwen3-0.6B):
  decode — штатная остановка через 49–52 мс без убийства; prompt processing —
  убийство на 26 мс, полный выход на 55 мс, следующий запрос обслужен через 0.7–0.8 с.
- `generate` возвращает `Cancelled` после подтверждения: max 184 мс (худший случай —
  ожидание выхода убитого процесса под нагрузкой 7.5).
- В decode убийство нужно, когда 2 токена не укладываются в льготу 60 мс, т. е. при
  decode медленнее ≈ 35 t/s. Под нагрузкой это 6 из 8 отмен Qwen3-0.6B; на тихом
  стенде (≈ 48 t/s) — штатная остановка. Для 4B-моделей (≈ 7 t/s) каждая отмена в
  decode будет стоить перезапуска (раздел 8).

### 3.3 Загрузка и память ребёнка

| Модель | repack | Холодная загрузка, мс | Тёплая, мс | RSS после загрузки | anon | file | RSS HWM после decode | Phase 0 |
|---|---|---|---|---|---|---|---|---|
| SmolLM2-135M | да | 681 (loadavg 7.1) | 168–272 | 238.2 | 120.1 | 118.0 | 240.4 | B: cold 1.1 с, warm 0.7 с; HWM 256.6 |
| SmolLM2-135M | нет | 735 (7.9) | 164–247 | 230.4 | 112.5 | 117.9 | 232.4 | |
| Qwen3-0.6B | да | — | 765–1045 | 1099.1 | 709.0 | 390.1 | 1102.9 | B: cold 2.2 с, warm 1.1 с; HWM 1128.3; diag anon 709.2 |
| Qwen3-0.6B | нет | 2556 (7.5) | 569–791 | 895.9 | 504.2 | 391.7 | 899.7 | diag anon 504.4 |

- «Холодная» = файл модели вытеснен из page cache перед загрузкой
  (`dd iflag=nocache count=0` = `posix_fadvise(DONTNEED)`, без root; проверено: чтение
  файла Qwen3-0.6B 124 мс из кэша против 1151 мс после вытеснения). Библиотеки
  рантайма остаются в кэше. «Тёплая» — новый процесс, файл в кэше. Время — от spawn до
  ответа `/health` (опрос 25 мс).
- Методики Phase 0 и Phase 5 для времени загрузки различаются (Phase 0 — Docker и свой
  харнесс), поэтому сравнение времени — ориентир, а не критерий.
- Оценка footprint до первой загрузки: SmolLM2 при ctx 2048 — 269 MiB при замеренных
  185 MiB RSS; после замера слот считает 203 MiB (`Measured`).

### 3.4 Прочее

- GGUF-заголовки 12 моделей: до ≈ 10 MiB, разбор 15–150 мс (debug-сборка).
- Unit-тесты: 64 за ≈ 4 с; реальные тесты: 7 за ≈ 10 с.

## 4. Тесты

Команды (всегда `-p nano-infer`, `CARGO_BUILD_JOBS=2`):

```text
cargo test -p nano-infer                                   # 64 unit + 2 контракт (mock, openai) + 7 real (skip без env)
NANO_TEST_LLAMA_DIR=~/.cache/jafari-nano/runtimes/llama-b12859/llama-b12859 \
NANO_TEST_MODELS_DIR=~/.cache/jafari-nano/models \
cargo test -p nano-infer --test llama_real -- --test-threads=1 --nocapture
cargo clippy -p nano-infer --all-targets --all-features -- -D warnings   # чисто
cargo clippy -p nano-infer --lib --no-default-features -- -D warnings    # чисто, без rustls/ring
cargo run -p nano-infer --release --example phase5_measure > out.json
cargo run -p nano-infer --example gguf_inspect -- ~/.cache/jafari-nano/models
```

| Набор | Что проверяет |
|---|---|
| unit (64) | GGUF: разбор, все типы, лимиты, обрезанные/повреждённые файлы, рандомизированные мутации (fuzz-style, без паник), сводка llama/LFM2/qwen35; лицензии; footprint против замеров Phase 0; таблица переходов; выбор устройства на синтетических снимках; реестр (импорт copy/in-place, sha-несовпадение, побег симлинком, подмена файла, не-GGUF, лицензия, footprint, endpoints, id); SSE-декодер (разрывы строк, CRLF, многострочные события, лимиты), часы стрима; валидация запросов, явные параметры в телах, разбор чанков llama/OpenAI; флаги llama-server, валидация лимитов, белый список env, права файла ключа, индексация GPU по API; обнаружение рантайма (версия, устройства, вложенные каталоги); OpenAI: loopback/remote, `allow_remote`, ключ из env и редактирование `Debug`, запрет ключа по plain HTTP, порядок эмбеддингов; менеджер (10 async-тестов на mock + правила `BudgetAdmission`: общий экземпляр, Busy, отказ сверх бюджета без вызова backend'а, LRU, арендованная модель не вытесняется, переполнение очереди, простой и switch, unload отменяет генерацию, гейт лицензии и целостности, падение рантайма → Error и перезагрузка) |
| `contract_mock_and_openai` (2) | контрактный набор `run_backend_contract` против `MockBackend` и против `OpenAiCompatBackend` с встроенным фейковым SSE-сервером (+ проба `/v1/models`, `NotFound` для модели вне списка) |
| `llama_real` (7 + 1 helper, нужен env) | контракт против реального llama-server; жизненный цикл (pid жив → RSS → unload → pid мёртв; `drop` без unload убивает; ключ не в cmdline; `--cache-ram 0`, `-fit off`, `-ngl 0 --device none`); **демон убит `SIGKILL`** (тест перезапускает свой бинарник как helper, тот загружает модель, helper убивается без деструкторов) → llama-server умирает через ≈ 10 мс (pdeathsig); падение (`kill -KILL` → монитор перезапускает, `last_error` содержит «crashed», `crashes == 1`, генерация работает); отмена в decode и в prompt processing (< 100 мс, CPU старого процесса в следующие 100 мс < 10 мс); менеджер отклоняет сверх бюджета **без запуска процесса** (`spawns == 0`); 3 параллельных запроса делят один процесс (`spawns == 1`), замер footprint записан, `shutdown` не оставляет процессов |

Контрактный набор (`contract::run_backend_contract`, 16 проверок + обязательный load): идентичность,
отмена до загрузки, load, handle, health, базовая генерация, стрим == текст,
`max_tokens`, отмена посреди стрима, закрытый приёмник останавливает генерацию,
работа после отмены, параллельные запросы к одному экземпляру, неверный запрос,
tokenize, эмбеддинги по capability, unload, ошибки после unload.

Без переменных окружения `llama_real` печатает `skipped: set NANO_TEST_LLAMA_DIR and
NANO_TEST_MODELS_DIR …` и проходит.

## 5. Зависимости и TLS

Все версии — из `[workspace.dependencies]`, кроме `rustls` (его нет в корне; добавлен
в `crates/nano-infer/Cargo.toml` с той же мажорной версией, что тянет `reqwest`).
Normal-граф `nano-infer` — 127 crate'ов (у `nano-core` — 44).

| Crate | Зачем | Альтернатива и почему нет |
|---|---|---|
| `nano-core` | контракты | — |
| `tokio` (+ `tokio-util`) | процессы, таймеры, `CancellationToken`, mpsc для стрима | — (рантайм всего workspace) |
| `reqwest` 0.13 (`json`, `stream`, без default-features) | HTTP к llama-server и провайдерам, потоковое тело для SSE | `hyper` напрямую — больше своего кода (пулы, TLS, редиректы); `ureq` — блокирующий |
| `futures-util` | `StreamExt` для потока байтов | — (уже в графе reqwest) |
| `rusqlite` (bundled) | реестр в общем `nano.db` | `sqlx` — async-макросы и тяжёлый граф ради одной таблицы; bundled исключает расхождение с системной SQLite, собирается `cc` без cmake |
| `sha2` | потоковый sha256 весов | `ring::digest` — тянуло бы ring и без TLS |
| `serde`, `serde_json` | JSON-тела, SSE-чанки, спеки в реестре | — |
| `uuid` | случайный API-ключ дочернего процесса (2 × v4 = 244 бит) | `getrandom` напрямую — ещё одна зависимость с тем же результатом |
| `async-trait` | реализация `InferenceBackend` из `nano-core` | — (трейт так объявлен) |
| `tracing` | события супервизора (падения, kill, restart), TD-013 | — |
| `rustls` 0.23 (`ring`, `std`, `tls12`; optional, feature `tls`) | TLS для удалённых провайдеров | см. ниже |
| `tempfile` (dev) | изолированные `nano.db`/`models_dir` в тестах | — |

**Решение по TLS.** `reqwest` 0.13 по умолчанию тянет `rustls` с провайдером
`aws-lc-rs`, а `aws-lc-sys` требует cmake (и NASM на Windows). Поэтому:
`reqwest/rustls-no-provider` + `rustls` с `ring` и явная установка
`ring::default_provider()` один раз при создании первого клиента. `ring` собирается
`cc` (C + ассемблер в комплекте), без cmake. `cargo tree -e normal,build` не содержит
`aws-lc-*`, `cmake`, `openssl-sys`, `native-tls`; есть только `openssl-probe` (чистый
Rust: ищет каталоги сертификатов для `rustls-platform-verifier`, OpenSSL не линкует).
Проверка сертификатов — системным хранилищем через `rustls-platform-verifier`. Feature
`tls` включён по умолчанию; без него собирается только HTTP (локальные провайдеры),
а `https`-провайдер отклоняется с `Unsupported`. Цена `ring` против `aws-lc-rs`: нет
FIPS-режима и немного медленнее рукопожатие — для клиента к API это не важно.

## 6. Черновики TD (номера присвоит координатор)

**E-1. Отмена = проверка CPU ребёнка + эскалация до SIGKILL.**
- Контекст: llama-server b12859 не прерывает prompt processing при обрыве соединения
  (10.4 с досчёта), а в decode останавливается через ≈ 2 токена.
- Решение: после отмены — сэмплирование CPU ребёнка (schedstat, 5 мс), льгота
  20–60 мс; если ребёнок ещё считает и экземпляр не делится — `SIGKILL`, ожидание
  фактического выхода, немедленный перезапуск. `generate` возвращает `Cancelled` после
  подтверждения.
- Последствия: отмена prompt processing стоит перезапуска сервера и prompt-кэша
  (замеры: SmolLM2 медиана 0.26 с, Qwen3-0.6B 0.7–0.8 с на тихом стенде и 1.25 с под
  нагрузкой). В decode то же происходит, если модель медленнее ≈ 35 t/s (2 токена не
  укладываются в 60 мс). На общем экземпляре убийство не делается.
  `CancelPolicy { escalate: false }` отключает убийство: тогда CPU освобождается
  через ≈ 2 токена в decode и после конца батча в prompt processing.
- Пересмотр: если llama.cpp начнёт проверять отмену между батчами prompt processing,
  убрать убийство на этом пути (тест `cancel_frees_cpu_in_decode_and_prefill` покажет
  `killed: false`).

**E-2. TLS: rustls + ring без cmake.** См. раздел 5.

**E-3. «Без сирот» без unsafe: группа процессов + `setpriv --pdeathsig KILL`.**
- Решение: `process_group(0)`; если в PATH есть `setpriv` (util-linux), запуск через
  него с `--pdeathsig KILL`; spawn — на выделенном долгоживущем потоке (pdeathsig
  срабатывает при смерти *потока*-родителя). Сигналы группе — через `kill(1)`.
- Последствия: если `setpriv` нет (минимальные контейнеры, не-Linux), при `SIGKILL`
  демона ребёнок может остаться; при обычном завершении и панике его убивает `Drop`.
  Альтернатива с `prctl(PR_SET_PDEATHSIG)` через `pre_exec` требует `unsafe`.

**E-4. API-ключ дочернего процесса — только через файл.**
- Решение: ключ на процесс, `--api-key-file` (файл 0600 в каталоге 0700, удаляется
  после готовности), очищенное окружение ребёнка по белому списку.
- Причина: `--api-key` виден всем пользователям в `/proc/<pid>/cmdline`.

**E-5. Проверка целостности весов: stat по умолчанию, полный sha256 по запросу.**
- Решение: при импорте — полный sha256; перед каждой загрузкой — сравнение размера,
  mtime и inode (`VerifyPolicy::Stat`), полный пересчёт — `VerifyPolicy::Full` или при
  изменении stat. Несовпадение → `Error`, загрузка запрещена.
- Причина: полный sha256 4-ГБ модели — секунды CPU и чтения на каждую загрузку.
- Риск: подмена содержимого с сохранением размера, mtime и inode не ловится в режиме
  `Stat` (нужен доступ на запись к файлу и `touch -d`).

**E-6. Оценка footprint: калиброванная формула → замер.**
- Решение: формула раздела 1.8 до первой загрузки; после — пик RSS × 1.10 +
  `cache_ram` по ключу лимитов в `infer_footprints`.
- Последствия: первая оценка консервативна (SmolLM2 при ctx 2048: 269 MiB против
  185 MiB RSS), что может отказать в загрузке, которая бы поместилась; после первой
  загрузки — точнее.

## 7. Запросы к `nano-core` (контракт; не правил — зона координатора)

1. **Нет хука для процесса рантайма.** Менеджеру нужен pid ребёнка для замера RSS и
   проверки отмены. Сейчас — локальный трейт `nano_infer::ProcessIntrospect`
   (реализован `LlamaServerBackend`). Предложение: `fn process_id(&self, &ModelHandle)
   -> Option<u32>` с реализацией по умолчанию `None` в `InferenceBackend`.
2. **`GenParams.ignore_eos`** — для бенчмарков с фиксированной длиной вывода (сейчас
   замер опирается на промпт, который модель продолжает до лимита).
3. **`RuntimeLimits.batch` / `ubatch`** — сейчас в `LlamaServerConfig` (2048/512),
   а они влияют на compute-буферы и TTFT, т. е. на footprint.
4. **Тайминги рантайма в `GenStats`** (опционально: `runtime_decode_tps`,
   `runtime_prompt_ms`) — сейчас только через `LlamaServerBackend::generate_detailed`.
5. **`ram_limit_bytes`** нельзя применить без cgroup; backend сообщает это
   предупреждением в `CompatibilityReport`. Стоит документировать в контракте как
   «если платформа может».
6. **`CancelReport`** (или его аналог) полезно иметь в `GenOutput`/ошибке
   `Cancelled`, чтобы API мог показать, был ли перезапуск.

## 8. Риски и что не проверено

- **GPU-путь не проверен на железе.** Выбор устройства и offload по бюджету VRAM
  покрыты только unit-тестами на синтетических снимках; сборка b12859 на стенде
  CPU-only, GPU нет. Флаги `-ngl N --device <имя>` для GPU не запускались ни разу.
- **Отмена на общем экземпляре.** Если отменённый запрос в prompt processing делит
  экземпляр с другими, убийство пропускается: CPU освободится, только когда
  llama-server досчитает батч. При `-np 1` (A/B) такие запросы идут последовательно,
  поэтому это касается в основном профилей с несколькими слотами.
- **Цена отмены через убийство** — перезапуск сервера. Это всегда так для prompt
  processing и для decode медленнее ≈ 35 t/s (Qwen3.5-4B ≈ 7 t/s — каждая отмена).
  На больших моделях перезапуск занимает секунды, и следующий запрос ждёт. Требование
  «< 100 мс» и поведение llama-server b12859 не оставляют другого способа без
  `unsafe`/патча рантайма. Политику стоит выбирать по профилю (E-1): например,
  убивать только в prompt processing, а в decode ждать ≈ 2 токена.
- **`setpriv` может отсутствовать** — тогда при `SIGKILL` демона ребёнок переживёт его
  (E-3). Windows/macOS: группа процессов и `/proc` недоступны, проверка отмены по CPU
  отключается (остаётся только обрыв соединения); не собиралось и не запускалось.
- **Скорость не сверена с Phase 0**: все прогоны шли при loadavg 2.3–8.1 (бенчмарк
  эмбеддеров другого агента, fuzz-тест, сборки, чужой llama-server); сам `llama-bench`
  показывал на 32–61 % меньше, чем в Phase 0. Нужен прогон на тихом стенде:
  `cargo run -p nano-infer --release --example phase5_measure` (раздел 4).
- **«Холодная» загрузка** вытесняет из page cache только файл модели; библиотеки
  рантайма остаются в кэше. Методика времени загрузки отличается от харнесса Phase 0.
- **Первая оценка памяти консервативна** (E-6), особенно на маленьком контексте.
- **Лицензия `unknown` → требует принятия**: Unsloth-сборки Qwen3 без лицензии в
  метаданных потребуют явного `accept_license` (или указания лицензии при импорте).
- Не проверено: `OpenAiCompatBackend` против настоящих Ollama/удалённого API (только
  против встроенного фейкового SSE-сервера и в коде — против llama-server-совместимых
  путей), эмбеддинги через llama-server (`--embeddings`) на модели-эмбеддере,
  сборка без default features на других платформах.
