# Бэкенд `jafari-runtime` — safetensors и `.jng` в Chat, API и CLI (ТЗ-3 §13, §30 шаги 6 и 13)

- Дата: 2026-12-17. Ветка `platform/runtime-backend`. Владелец: агент C-rtbackend.
- Код: `crates/nano-infer/src/neural/` (`mod.rs` — бэкенд и цикл генерации, `probe.rs` — что
  известно о модели до загрузки, `chat.rs` — ChatML без Jinja, `stop.rs` — стоп-строки);
  проводка — `nano-infer` (`manager.rs`, `library.rs`, `registry.rs`), `nano-engine`
  (`catalog.rs`), `nano-api`, `jafari-nano`; `nano-core` — `ModelSpec::runtime_pending()`.

## 1. Что делает

`NeuralRuntimeBackend` (id `jafari-runtime`) — реализация `InferenceBackend` поверх
`nano-runtime` **внутри процесса** daemon'а/CLI. Модель в формате safetensors (каталог HF) или
`.jng` загружается и отвечает через тот же Model Manager, что и GGUF: `models load/unload`,
`/v1/chat/completions` (JSON и SSE), `/v1/completions`, `jafari-nano run/chat --model`,
маршрутизатор Nano Engine.

| Что | Как |
|---|---|
| Архитектуры | ровно то, что принимает `nano_runtime::ModelConfig`: плотные `LlamaForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM`; нужен `tokenizer.json` |
| Неподдерживаемые | отчёт совместимости называет причину (архитектура, `rope_scaling`, MoE, sliding window, нет `tokenizer.json`, нет тензора/не та форма); такие модели остаются `runtime_pending` |
| Возможности модели | определяются **при регистрации** (`library::build_spec`): `chat` (если шаблон распознан), `completion`, `streaming`, `tokenize`; записи старых сборок без возможностей перепроверяются при открытии реестра |
| Память | веса в представлении рантайма (`WeightMode::Auto`: bf16 → bf16, прочие float → f32, связанный `lm_head` не копируется) + f32 KV × контекст + активации одного чанка префилла + токенизатор + пик загрузки |
| Потоки | `RuntimeLimits::threads` — у менеджера по умолчанию физические ядра доступного набора CPU (TD-014); rayon-пул принадлежит загруженной модели: появляется при загрузке, исчезает при выгрузке |
| Загрузка | на blocking-потоке; отмена и таймаут загрузки прерывают её на следующем чтении тензора (блок строк) |
| Генерация | отдельный поток ОС на запрос; префилл чанками по 32 токена, затем по токену; отмена, закрытый sink, брошенный future запроса и выгрузка останавливают цикл на следующем чанке/токене |
| Шаблон чата | ChatML кодом (`chat.rs`), без Jinja |
| `.jng` | открывается `nano_runtime::jng::open_reader` (с 17.12, [optimize-wiring.md](optimize-wiring.md)): симметричный `rtn` 4/8 бит с группой ядра перепаковывается побитово точно в `q4gN`/`q8gN` и остаётся сжатым в RAM, остальное декодируется в bf16/f32; предел памяти весов — `RuntimeLimits::ram_limit_bytes`, но не больше `MemAvailable`; отмена — перед каждым тензором; футпринт и отчёт совместимости берут план рантайма (`jng::plan_reader`) |

## 2. Решения

- **Бэкенд внутри процесса, а не отдельный процесс.** Рантайм — библиотека на Rust без C-кода;
  дочерний процесс дал бы изоляцию сбоев ценой второго адресного пространства и IPC токенов.
  Стоимость простоя — ноль: `NeuralRuntimeBackend::new()` ничего не читает и не запускает,
  пул потоков создаётся `nano_kernels::Exec` при загрузке модели. Тест idle RSS daemon'а
  (`crates/jafari-nano/tests/idle_rss.rs`) проходит (см. §4).
- **Менеджер получает бэкенд по умолчанию.** `ModelManager::builder` сразу содержит
  `jafari-runtime` для safetensors/`.jng` (`neural_backend(None)` отключает). Поэтому daemon,
  CLI без daemon'а, `registry_manager` (отчёты совместимости в CLI) и `nano-engine` видят один и
  тот же бэкенд без дополнительной проводки.
- **«Pending» — свойство модели, а не формата.** `ModelSpec::runtime_pending()` = формат
  safetensors/`.jng` **и** пустой список возможностей. Возможности выставляет рантайм при
  регистрации по заголовкам и маленьким JSON (config, tokenizer_config, generation_config,
  шаблон) — без чтения весов и без разбора токенизатора. `ModelFormat::runtime_pending()`
  оставлен (это «формат исполняет Jafari runtime», нужен для выбора бэкенда и набора файлов).
- **Политика маршрутизации не менялась.** В `nano-engine::catalog::usable` проверка формата
  заменена проверкой модели: принятые рантаймом safetensors/`.jng` участвуют на тех же правах,
  что GGUF (закреплённая модель; `models_by_class/tier`, `default_model`; любая установленная
  модель нужного уровня — сначала загруженные, затем по id). Отвергнутые — не выбираются никогда.
  Следствие той же политики: если у одного уровня есть и GGUF, и safetensors, шаг 5 выберет по
  id — CPU-рантайм на bf16 медленнее llama.cpp на квантованном GGUF; закрепляйте модель
  (`default_model`/`models_by_tier`), если нужен конкретный бэкенд.
- **Загрузка отменяется на чтении тензора.** Бэкенд оборачивает источник весов
  (`Interruptible`): после отмены/таймаута следующий `read_rows_f32` возвращает `Cancelled`, и
  рантайм бросает недособранную модель. Все слои декодируются при загрузке (`Model::preload`):
  первый запрос не платит за это, а память после загрузки — та, что посчитал допуск.
- **Генерация — свой цикл поверх публичного API рантайма** (`Model::forward/next_logits`,
  `KvCache`, `Sampler`), а не `Session::generate`: нужны проверка отмены между чанками префилла,
  KV-кэш, живущий между запросами (переиспользование общего префикса при `cache_prompt`),
  presence penalty и стоп-строки. Сессия (KV + токены) одна на экземпляр, запросы к одной
  модели идут по очереди (параллелизм ограничивает менеджер).
- **Детокенизация потока** — схема prefix/read offset (как в HF TGI): на токен декодируется
  короткое окно, текст отдаётся, только если не кончается незавершённым UTF-8. Стоп-строки
  удерживают лишь хвост, который может быть началом стоп-строки. Сумма дельт потока всегда
  равна итоговому тексту.
- **Стоп-токены**: `eos_token_id` из `config.json` и `generation_config.json`, `eos_token` из
  `tokenizer_config.json`, для ChatML — `<|im_end|>`. `ignore_eos` их отключает.
- **Сэмплинг** из `GenParams`: temperature (0 = greedy), top_k (0 = все), top_p (вне (0, 1] →
  1), seed (нет → от часов), presence penalty — вычитается из логитов уже сгенерированных
  токенов (не токенов промпта). `json_schema` → `unsupported` (возможность `grammar` не
  заявлена).

### Шаблон чата без Jinja

Семейства, которые исполняет рантайм, используют **ChatML**
(`<|im_start|>{role}\n{content}<|im_end|>\n` … `<|im_start|>assistant\n`). Различия читаются
из текста шаблона `tokenizer_config.json` (`chat_template`: строка или список с `default`;
также `chat_template.jinja` / `chat_template.json`):

1. **Системный промпт по умолчанию** — литерал `<|im_start|>system\n…<|im_end|>` внутри
   строки шаблона (без `'`, `"`, `+`, `{`, `}` — иначе это выражение из сообщения).
   SmolLM2-Instruct: «You are a helpful AI assistant named SmolLM, trained by Hugging Face»;
   Qwen2.5: «You are a helpful assistant.»; Qwen3: нет.
2. **Переключатель размышлений Qwen3** (`enable_thinking` в шаблоне): при `thinking = false`
   к приглашению ассистента добавляется пустой блок `<think>\n\n</think>\n\n`, из прошлых
   ответов ассистента вырезается рассуждение до `</think>`.

Рендер сверен побайтно с `apply_chat_template` для SmolLM2 (тест `chat.rs`). Другие шаблоны
(заголовки Llama-3, `[INST]`, Gemma) не угадываются: модель доступна для completion, чат
отвечает `unsupported` с причиной; без шаблона (базовые модели, например SmolLM2-135M) —
тоже только completion. Ветки tools шаблонов не нужны: в `GenRequest` нет инструментов.

### Оценка памяти (`Footprint`)

- `weights_bytes` — сумма по всем тензорам, которые прочитает рантайм, в его представлении
  (точно, сверено с `Model::mem_stats()` после загрузки на трёх семействах — тест
  `footprint_weights_equal_what_the_runtime_holds`).
- `kv_bytes` = `2 × слои × kv_dim × 4 Б × контекст` (KV рантайма — f32).
- `compute_bytes` — активации одного чанка (32 токена), оценки внимания чанка на весь
  контекст, строка логитов и кандидаты сэмплера (`vocab × 20 Б`).
- `overhead_bytes` — токенизатор (`4 × размер tokenizer.json`), 16 МиБ постоянных расходов и
  пик загрузки (буфер блока строк; для `.jng` с кодеком не `raw` — целый декодированный тензор).
- `confidence = estimated`: daemon и модель — один процесс, RSS модели отдельно не измерить
  (у менеджера нет pid для замера, как у llama-server).

## 3. Ограничения (честно)

- Только CPU; GPU-предпочтение даёт предупреждение. Только плотные Llama/Qwen2/Qwen3.
- ~~`.jng` исполняется декодированным~~ — исправлено 17.12: загрузка через
  `nano_runtime::jng`, нативные int4/int8 остаются сжатыми (замер — в
  [optimize-wiring.md](optimize-wiring.md)). Кодеки без раскладки ядра (асимметричный `rtn`,
  повороты, VQ, lossless) по-прежнему декодируются: память как у bf16. Замеры §4 ниже сняты
  до переключения.
- Одна последовательность на экземпляр: параллельные запросы к одной модели ждут друг друга.
- `threads_batch` не используется: у пула рантайма одно число потоков.
- Возврат памяти ОС после выгрузки зависит от аллокатора (glibc); см. замер в §4.
- Desktop (`desktop/src/features/models/library.ts`, `isRuntimePending`) по-прежнему считает
  «pending» по формату — нужно заменить на «формат safetensors/jng и пустые `capabilities`»
  (вне моей зоны, см. отчёт).
- Оценка требований в каталоге хаба (`nano-hub`, `Runner::NanoRuntime`) считает KV в f16, а
  рантайм держит f32 — в 2 раза меньше реального KV.

## 4. Измерения (17.12.2026, один короткий прогон)

Машина: Intel Core i5-12400 под WSL2, процессу видно 4 логических / **2 физических** ядра →
`threads = 2`, ISA `avx2`. Release-сборка `jafari-nano` этой ветки. Отдельный каталог данных,
без llama.cpp runtime; **для каждой модели — свежий daemon** (`serve --port 0`), загрузка →
один SSE-запрос → выгрузка → остановка daemon'а. Модель —
`~/.cache/jafari-nano/research-models/SmolLM2-135M-Instruct` (bf16, 135 M параметров),
`.jng` — `genome convert smol --codec rtn --bits 4` (group 128, 4.31 бит/вес, 72 МБ против
269 МБ; конвертация 1.6 с).

Запрос: `POST /v1/chat/completions`, `model` закреплён, `stream: true`,
`stream_options.include_usage`, `max_tokens: 64`, одно сообщение пользователя
«What is the capital of France?» (+ системный промпт SmolLM2 по умолчанию из шаблона,
итого 37 токенов промпта). TTFT клиента — от отправки запроса до первого контентного чанка SSE;
tok/s — `(completion_tokens − 1) / (последний чанк − первый чанк)`.

| | safetensors bf16 | `.jng` rtn 4-bit |
|---|---|---|
| Совместимость | `jafari-runtime`, compatible, без предупреждений | `jafari-runtime`, compatible, «.jng codecs rtn are decoded to floats at load: no memory saving over the source model yet» |
| `required_ram_bytes` (контекст 8192) | 683 МиБ (веса 257, KV 360, вычисления 11, накладные 56) | 791 МиБ (накладные +108 МиБ: декодированный тензор эмбеддингов при загрузке) |
| Загрузка (`load_ms`) | 317 мс | 778 мс (декодирование rtn) |
| RSS daemon'а до загрузки | 11 МиБ | 12 МиБ |
| RSS после загрузки / после ответа | 297 / 309 МиБ | 303 / 315 МиБ |
| RSS после выгрузки | 64 МиБ | 170 МиБ |
| TTFT (клиент / сервер) | 130.5 / 115.5 мс | 123.2 / 108.2 мс |
| Декодирование | 47.3 ток/с | 49.8 ток/с |
| Токенов ответа | 53 (`finish: stop`) | 64 (`finish: length`) |

Ответы дословно:

- safetensors bf16: «The capital of France is Paris. It is a city that has been the seat of
  power and culture for centuries, and it is home to iconic landmarks like the Eiffel Tower,
  Louvre Museum, Notre-Dame Cathedral, and Arc de Triomphe.»
- `.jng` rtn 4-bit: «Bonjour, bonjour, I am a helpful AI assistant named Mademe. The capital of
  France is Paris, it's the city that is the most visited place in Europe and one of the most
  popular tourist destinations in the world. \n\nParis attracts millions of tourists every year,
  it is the second most visited»

Что видно:

- `.jng` исполняется **декодированным**: RSS с моделью такой же, как у исходника (веса снова
  bf16/f32, 256 МиБ), скорость та же. Ответ 4-битной версии (round-to-nearest без поиска
  масштабов) отличается от исходного и хуже («Mademe»); один запрос — не оценка качества.
  Экономия памяти и скорость int4 — задача пути перепаковки в рантайме.
- KV-кэш f32 на полный контекст 8192 не занимает RSS, пока контекст не заполнен (нетронутые
  страницы): после загрузки RSS ≈ веса + 30 МиБ и растёт по мере заполнения контекста; оценка
  допуска (683 МиБ) — для полного контекста.
- После выгрузки память возвращается не вся. Пять циклов загрузка/выгрузка на одном daemon'е:
  после выгрузки RSS колеблется (safetensors 125 → 125 МиБ, `.jng` 239 → 178 → 252 МиБ) и не
  растёт от цикла к циклу. Это удержание памяти аллокатором glibc (арены потоков
  rayon), а не утечка. `malloc_trim` вызвать нельзя без `unsafe`/FFI (запрещено вне TD-046);
  варианты — в отчёте.
- Простой daemon'а без модели: rayon-пул и рантайм не стартуют до загрузки. Новый код
  сдвинул раскладку функций release-сборки, и `idle_rss` с release-бинарём сначала дал
  11.7 МиБ (> 11 МиБ). Список `crates/jafari-nano/link/hot-functions.txt` перегенерирован
  `scripts/hot-functions.py` (сценарий без llama.cpp runtime — его на машине нет), а шаблоны
  сценария «с runtime» из прежнего списка дописаны в конец своих секций. После этого
  `JAFARI_NANO_RSS_BIN=…/release/jafari-nano cargo test -p jafari-nano --test idle_rss`:
  8.5 / 8.7 / 8.9 МиБ в трёх прогонах (anon 2.0 МиБ). В таблице выше daemon собран до
  перегенерации (11–12 МиБ до загрузки).

Те же модели отвечают из CLI без daemon'а (`jafari-nano chat --model smol`,
`jafari-nano run --model smol-q4 --stream …`).

## 5. Как проверить

Замеры §4 (каталог данных изолирован; daemon только свой; модель не изменяется — `models add`
копирует её в каталог данных):

```bash
export CARGO_TARGET_DIR=$HOME/.cache/jafari-nano/target-rtbackend
cargo build -j 2 --release -p jafari-nano
BIN=$CARGO_TARGET_DIR/release/jafari-nano
D=$(mktemp -d)
export HOME=$D/home XDG_CONFIG_HOME=$D/config JAFARI_NANO_ENGINE__DATA_DIR=$D/data \
       JAFARI_NANO_INFERENCE__RUNTIME_DIR=$D/no-runtime NO_PROXY=127.0.0.1,localhost
mkdir -p $HOME
$BIN models add /home/<user>/.cache/jafari-nano/research-models/SmolLM2-135M-Instruct --id smol --json
$BIN genome convert smol --codec rtn --bits 4 --name smol-q4 --json
$BIN serve --port 0 &          # адрес и pid — в $D/data/daemon.json
PORT=$(python3 -c "import json;print(json.load(open('$D/data/daemon.json'))['port'])")
$BIN models load smol --json
curl -sN http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"smol","stream":true,"stream_options":{"include_usage":true},"max_tokens":64,
       "messages":[{"role":"user","content":"What is the capital of France?"}]}'
grep -E 'VmRSS|RssAnon' /proc/$(python3 -c "import json;print(json.load(open('$D/data/daemon.json'))['pid'])")/status
$BIN models unload smol --json
kill %1
```

В последнем кадре SSE (`nano.stats`) сервер сообщает `ttft_ms` и `decode_tokens_per_s`.
Повторить с `smol-q4` в свежем daemon'е.

Тесты:

```bash
export CARGO_TARGET_DIR=$HOME/.cache/jafari-nano/target-rtbackend
cargo test -j 2 -p nano-infer -p nano-engine -p nano-api -p jafari-nano -p nano-hub
cargo clippy -j 2 -p nano-core -p nano-infer -p nano-engine -p nano-api -p jafari-nano -p nano-hub --all-targets -- -D warnings
```

Ключевые тесты: `crates/nano-infer/tests/neural_runtime.rs` (контракт бэкенда на крошечной
Llama, детерминизм greedy, поток = текст, стоп-строки и стоп-токен, `ignore_eos`,
переиспользование префикса, presence penalty, `.jng` raw-bf16 и lossless дают те же greedy-
токены, что исходник, rtn 4-bit исполняется, три семейства и переключатель Qwen3, отказ
неподдерживаемых с причиной, нехватка RAM, отмена загрузки, менеджер и обновление старых
записей), `crates/nano-api/tests/runtime_backend.rs` (регистрация → совместимость → загрузка →
чат JSON и SSE → completion → выгрузка), `crates/jafari-nano/tests/platform.rs`
(`safetensors_and_jng_run_on_the_jafari_runtime`: `models add`, `run --model`,
`genome convert --codec rtn`, daemon `models load/unload`), `crates/nano-engine/src/catalog.rs`
(принятая модель маршрутизируется, отвергнутая — нет), `crates/nano-hub/tests/runtime_architectures.rs`
(`NANO_RUNTIME_ARCHITECTURES` = то, что принимает рантайм).
