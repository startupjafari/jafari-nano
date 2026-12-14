# Jafari Nano — архитектура

- Статус: **Accepted** (Phase 0 подтверждён 2026-12-02). Дополнения по новому ТЗ — §12 и
  [GAP_ANALYSIS](GAP_ANALYSIS.md).
- Связанные документы: [RESEARCH](RESEARCH.md) · [TECHNICAL_DECISIONS](TECHNICAL_DECISIONS.md) ·
  [PERFORMANCE_STRATEGY](PERFORMANCE_STRATEGY.md) · [BENCHMARK_PLAN](BENCHMARK_PLAN.md) · [ROADMAP](ROADMAP.md) · [RISKS](RISKS.md)

Документ описывает **целевую** архитектуру. Код создаётся по фазам. Модуль появляется только
в той фазе, где он реально реализуется (см. §8).

---

## 1. Что мы строим

Jafari Nano — локальный движок, который решает каждый запрос **самым дешёвым путём, дающим
достаточное качество**. Нейросеть здесь — один из исполнителей, а не центр системы. Центр —
маршрутизатор и планировщик вычислений. Они опираются на измеренные таблицы
«качество / стоимость» для каждого класса задач и каждого маршрута.

Главная метрика — **качество на единицу ресурса**. Канонические формы метрики:
- CPU-секунды на правильный ответ;
- пиковая RAM как жёсткое ограничение профиля;
- латентность p50/p95.

Определения — в [BENCHMARK_PLAN §3](BENCHMARK_PLAN.md).

## 2. Принципы

1. **Каскад «дешёвое сначала».** Порядок исполнителей: cache → алгоритм → специалист →
   малая модель → большая модель. Переход к более дорогому шагу (эскалация) происходит
   по сигналу валидации или низкой уверенности. Предсказание «на всякий случай» эскалацию
   не запускает.
2. **Нейросеть предлагает, алгоритм проверяет и вычисляет.** Там, где можно, модель
   переводит запрос в формальное представление: выражение, JSON по схеме, параметры
   поиска. Считает и проверяет детерминированный код.
   Обоснование. Пилот Phase 0 показывает, что малые модели ошибаются на арифметике,
   датах и строковых преобразованиях, где алгоритм точен по построению
   ([RESULTS](../research/phase0-spike/RESULTS.md)).
3. **Решения маршрутизатора основаны на данных.** Маршрут выбирается по таблице
   ожидаемого качества и стоимости, которую наполняют Benchmark/Quality Engine.
   Неявных порогов «на глаз» нет.
4. **Один движок — много клиентов.** Модели загружаются в память один раз. CLI, API и
   Desktop — клиенты одного процесса-движка. На 2–4 GB RAM две копии модели недопустимы.
5. **Ресурсы — часть контракта запроса.** Каждый запрос несёт `Budget`. Движок знает
   реальные лимиты среды: cgroup, cpuset, физические ядра, а не только `/proc/meminfo`.
6. **Рантаймы заменяемы.** Инференс работает за трейтом. Первый backend — llama.cpp,
   собственный runtime появится позже ([TD-002](TECHNICAL_DECISIONS.md#td-002)).
7. **Local-first и offline.** В рантайме нет сетевых зависимостей и нет Python.
   Интернет нужен только для явной загрузки моделей.
8. **Простота важнее широты.** Никаких микросервисов, внешних векторных БД и
   обязательного GPU. Новая зависимость появляется только с обоснованием.

## 3. Контекст системы

```
   ┌──────────────┐  ┌──────────────┐  ┌─────────────────────┐
   │ jafari-nano  │  │   Desktop    │  │ HTTP-клиенты (curl,  │
   │     CLI      │  │ (Tauri 2)    │  │ OpenAI-совм. SDK)   │
   └──────┬───────┘  └──────┬───────┘  └──────────┬──────────┘
          │  in-process     │ HTTP/SSE (localhost) │
          ▼  или HTTP       ▼                      ▼
   ┌───────────────────────────────────────────────────────────┐
   │                  Nano API (axum, 127.0.0.1)               │
   ├───────────────────────────────────────────────────────────┤
   │                    Engine (оркестратор)                   │
   │  ┌──────────┐   ┌────────────────┐   ┌─────────────────┐  │
   │  │  Cache   │──▶│ Router +       │──▶│ Plan executor   │  │
   │  │ (exact)  │   │ Adaptive       │   │ + Validation +  │  │
   │  └──────────┘   │ Compute policy │   │ escalation      │  │
   │                 └────────────────┘   └───────┬─────────┘  │
   │        ┌───────────────┬──────────────┬──────┴─────────┐  │
   │        ▼               ▼              ▼                ▼  │
   │  ┌───────────┐  ┌────────────┐  ┌───────────┐  ┌────────┐ │
   │  │Algorithmic│  │ Specialist │  │ Knowledge │  │ Neural │ │
   │  │  Engine   │  │ (classif., │  │ (ingest,  │  │ (gen.) │ │
   │  │           │  │ embedders) │  │ retrieval)│  │        │ │
   │  └───────────┘  └────────────┘  └───────────┘  └───┬────┘ │
   │  ┌───────────┐  ┌────────────┐  ┌──────────────────┴─────┐│
   │  │  Memory   │  │  Resource  │  │ Inference Engine       ││
   │  │  + Cache  │  │  Monitor   │  │ (Model Registry,       ││
   │  │ (SQLite)  │  │ (cgroup)   │  │  Runtime supervisor)   ││
   │  └───────────┘  └────────────┘  └──────────┬─────────────┘│
   └────────────────────────────────────────────┼──────────────┘
                                                │ HTTP (loopback)
                                   ┌────────────▼────────────┐
                                   │ llama-server (дочерний  │
                                   │ процесс, pinned build)  │
                                   └─────────────────────────┘
```

## 4. Жизненный цикл запроса

```
request ─▶ normalize ─▶ exact cache? ──hit──▶ response (provenance: cache)
              │              │miss
              ▼              ▼
        language, Budget   Router: детекторы (грамматики/regex) → классификатор
                             │ TaskClass + confidence + complexity
                             ▼
                     Adaptive Compute: план = шаги + параметры (модель, контекст,
                             │         max_tokens, retrieval k, проверки)
                             ▼
                     Executor: шаги по очереди, стриминг, cancel, таймауты
                             │
                             ▼
                     Validation ──fail & бюджет позволяет──▶ re-plan на уровень выше
                             │ ok
                             ▼
                 запись в cache/memory, телеметрия (маршрут, время, CPU, RAM, исход)
```

1. **Normalize.** Шаги: NFKC, обрезка пробелов, ё→е (только для ключей cache и поиска,
   текст запроса не меняется), детекция языка (дешёвая, по символам и n-граммам), сборка
   `Budget` из режима, профиля и параметров запроса.
2. **Exact cache.** Ключ = хеш от (нормализованный запрос, модель + ревизия, параметры
   сэмплинга, хеш системного промпта, версия индекса знаний). Semantic cache сюда не
   входит, см. §6.9.
3. **Router** определяет класс задачи (§5) и уверенность. Сначала работают
   детерминированные детекторы, потом обученный лёгкий классификатор. LLM в пути
   маршрутизации по умолчанию нет.
4. **Adaptive Compute** превращает класс, `Budget` и снимок ресурсов в план исполнения
   (`ExecutionPlan`).
5. **Executor** исполняет шаги и стримит токены. `CancellationToken` прокидывается во
   все шаги. Каждый шаг имеет таймаут.
6. **Validation** проверяет результат по правилам класса задачи. При провале план
   переисполняется на следующем уровне. Число эскалаций ограничено режимом: Fast — 0,
   Standard — 1, Deep — 2.
7. **Post.** Запись в cache (если класс кэшируемый), обновление памяти сессии,
   событие телеметрии.

## 5. Маршруты

| Маршрут | Исполнитель | Типичная цена (оценка на Profile B; уточняется в Phase 2/6) | Когда |
|---|---|---|---|
| **ALGORITHMIC** | Algorithmic Engine | мкс – единицы мс, без модели | Детектор распознал формальную задачу: арифметику, даты, единицы, JSON, сортировку и фильтрацию, regex-извлечение, преобразования строк |
| **SPECIALIST** | классификатор / эмбеддер / экстрактор | 0.1–20 мс | Классификация (тональность, intent, язык), similarity, извлечение сущностей узким средством |
| **RETRIEVAL** | Knowledge Engine | 1–50 мс (без reranker) | Поиск по локальным документам. Ответ — найденные фрагменты с источниками, без генерации |
| **FAST NEURAL** | tiny/small LM (≤ 0.8B) | 0.2–3 с | Короткие ответы, перефразирование, extraction с грамматикой. Контекст ≤ 2K |
| **STANDARD NEURAL** | small/standard LM (0.8–2B) | 1–10 с | Обычный чат RU/EN, суммаризация коротких текстов. Контекст ≤ 4K |
| **HYBRID** | комбинация | сумма шагов | LM как парсер → алгоритм (program-aided); retrieval → LM с цитатами; LM → валидатор → алгоритм |
| **DEEP COMPUTE** | крупнейшая доступная модель (2–4B) + проверки | 10–120 с | Сложные рассуждения, многошаговые задачи. Только при явном режиме Deep или после эскалации, и только если ресурсы позволяют |

Таксономия классов задач (стартовая, уточняется в Phase 4):
- `arith`, `date_time`, `unit_convert`, `json_ops`, `text_transform`, `regex_extract` — алгоритмические;
- `classify`, `extract_structured`, `similarity` — специалисты или FAST с грамматикой;
- `doc_qa`, `search` — RETRIEVAL / HYBRID;
- `chat_simple`, `rewrite`, `summarize`, `translate` — FAST / STANDARD;
- `reasoning`, `math_word`, `code`, `multi_step` — HYBRID / DEEP.

`math_word` идёт по HYBRID: модель извлекает выражение, алгоритм его вычисляет.

## 6. Компоненты

Ниже — каждый компонент из ТЗ: ответственность, место в коде, фаза. Несколько компонентов
ТЗ сознательно объединены в один модуль, если их разделение не даёт отдельной
ответственности. Это прямое требование «не создавать чрезмерно сложную архитектуру».

### 6.1 Core, Configuration, Logging (`nano-core`, Phase 1)
- **Типы домена:** `Request`, `Response`, `TaskClass`, `RouteKind`, `ExecutionPlan`,
  `Step`, `Budget`, `ResourceSnapshot`, `Provenance`, `NanoError`.
- **Трейты исполнителей** (§7).
- **Configuration:** TOML-файл и встроенные профили (A/B/C/D). Переопределение через
  `JAFARI_NANO_*`. Валидация при загрузке, ошибки с указанием поля. Конфиг неизменяем в
  рантайме. Изменение означает новую версию конфига, а в Phase 9 — ещё и откат.
- **Logging:** `tracing` со структурированными событиями (JSON или человекочитаемый формат).
  Внешней телеметрии нет.

### 6.2 Resource Monitor (`nano-engine::resources`, Phase 2)
- **Источники данных.** cgroup v2: `memory.max`, `memory.current`, `memory.peak`,
  `cpu.max`, `cpu.stat`. Также `sched_getaffinity`, топология ядер, `/proc/meminfo` как
  fallback, loadavg.
- **Физические ядра.** Определяются явно. В Phase 0 на 2C/4T 4 потока оказались худшим
  вариантом у всех 12 моделей: decode примерно вдвое ниже лучшего (3 потока)
  ([RESULTS](../research/phase0-spike/RESULTS.md), [TD-014](TECHNICAL_DECISIONS.md#td-014)).
- **Выход:** `ResourceSnapshot` (доступная RAM с учётом лимита cgroup, доступные ядра,
  фоновая нагрузка) — для планировщика и Optimization Engine.

### 6.3 Benchmark Engine (`nano-bench` + `research/`, Phase 2)
- Сценарии (micro, runtime, service, end-to-end, stress, cold start) с JSON-результатами
  по схеме v1. Сравнение с baseline и полосами шума. Подробно — в
  [BENCHMARK_PLAN](BENCHMARK_PLAN.md).
- Профили A–D эмулируются через cgroup v2 (Docker), как в спайке Phase 0.

### 6.4 Algorithmic Engine + Validation (`nano-algo`, Phase 3)
- **Модули:**
  - `arith` — точная арифметика: рациональные и десятичные числа, big-int, проценты,
    степени; парсер выражений с RU/EN-словами;
  - `datetime` — даты RU/EN, разности, дни недели, сдвиги, часовые пояса через
    встроенную tzdb;
  - `units`;
  - `json` — parse, validate по JSON Schema, transform, pretty/minify;
  - `text` — сортировка, фильтрация, уникальность, регистр, reverse, подсчёты;
  - `extract` — regex/грамматики: email, телефоны, URL, числа, даты.
- **Validation:** детерминированные валидаторы для всех маршрутов:
  - JSON по схеме;
  - пересчёт чисел, заявленных моделью;
  - соответствие языка ответа языку запроса;
  - формат и длина;
  - для RAG — опора цитат на найденные фрагменты (лексическое перекрытие).
- **Контракт.** Алгоритм либо возвращает точный ответ, либо `NotApplicable`. «Примерно»
  не бывает. Неуверенный парсинг означает `NotApplicable`, а не догадку.

### 6.5 Nano Router (`nano-router`, Phase 4)
- **Stage 1 — детекторы.** Грамматики и regex с полной уверенностью. Пример: строка
  целиком — арифметическое выражение → `arith`. Покрывают только однозначные случаи.
- **Stage 2 — классификатор.** Линейная модель над хешированными символьными n-граммами
  или статическими эмбеддингами. Размер — единицы MB, время — доли мс. Выход: класс,
  вероятность, оценка сложности (длина, число шагов, наличие кода или формул).
- **Stage 3 — политика.** Передаёт результат в Adaptive Compute.
- **Критичная метрика:** доля ложных отправок в ALGORITHMIC. Неверный детерминированный
  ответ звучит уверенно, поэтому порог для алгоритмического маршрута консервативный
  ([RISKS R-04](RISKS.md)).

### 6.6 Adaptive Compute (`nano-router::policy`, каркас в Phase 4, полностью в Phase 6)
- **Вход:** класс задачи, уверенность, сложность, `Budget`, `ResourceSnapshot`, таблица
  `quality[route, class]` и `cost[route, class, profile]` из измерений.
- **Выход:** `ExecutionPlan`, то есть маршрут и параметры: модель, контекст, `max_tokens`,
  retrieval-k, reranker вкл/выкл, проверки, лимит эскалаций, reasoning budget.
- **Режимы** с измеримыми отличиями, не только названиями:

| Параметр | Nano Fast | Nano Standard | Nano Deep |
|---|---|---|---|
| Максимальный уровень модели | tiny/small (≤ 0.8B) | standard (≤ 2B) | крупнейшая, что помещается (2–4B) |
| Контекст | ≤ 1–2K | ≤ 4K | ≤ 8K+ (по RAM) |
| Retrieval | BM25 + dense, k ≤ 3, без reranker | гибрид, k ≤ 5 | гибрид, k ≤ 8, reranker (если доступен) |
| Reasoning/thinking | выкл | выкл | вкл с бюджетом токенов |
| Валидация и эскалации | дешёвые проверки, 0 эскалаций | все валидаторы, 1 эскалация | все валидаторы + повторная проверка, 2 эскалации |
| Self-consistency (math) | нет | нет | n = 3 для program-aided |

- **Downgrade под давлением ресурсов.** Если план не помещается в доступную RAM,
  выбирается следующий по стоимости план с отметкой `degraded` в ответе. Своп не
  используется.

### 6.7 Inference Engine, Model Runtime, Model Loader, Model Registry, Tokenizer (`nano-infer`, Phase 5)
- **Трейт `InferenceBackend`.** Операции: `load`, `unload`, `generate` (стриминг + cancel),
  `tokenize`, `detokenize`, `embed` (опционально), `footprint`.
- **Первая реализация — `LlamaServerBackend`.** Супервизор дочернего `llama-server` из
  зафиксированной сборки. Флаги задаются явно, без значений по умолчанию:
  `--cache-ram` по бюджету (по умолчанию сервер берёт до 8 GiB), `-fit off`, `-np`,
  `-t` = физические ядра, `--no-webui`, bind 127.0.0.1 + API key.
- **Почему подпроцесс, а не FFI:**
  - изоляция падений и разбора GGUF в отдельном процессе;
  - официальные сборки с выбором CPU-варианта в рантайме;
  - лимит памяти на процесс;
  - все функции сразу.
  FFI остаётся вторым backend'ом ([TD-002](TECHNICAL_DECISIONS.md#td-002)).
- **Model Registry** (SQLite + манифесты). Для каждой модели хранится:
  - id, файл, sha256, лицензия (+ флаг «требует согласия»);
  - архитектура, контекст, квантизация, словарь;
  - KV на токен (из метаданных GGUF);
  - **измеренный footprint** по профилям;
  - результаты бенчмарков и качества.
  Загрузка разрешена только для моделей с совпавшим sha256.
- **Model Loader.** Порядок:
  1. проверка, что модель помещается в бюджет: веса + KV(ctx) + compute-буферы +
     запас;
  2. при необходимости выгрузка давно не использованной модели;
  3. старт дочернего процесса;
  4. ожидание health.
  Cold и warm start измеряются (§ BENCHMARK_PLAN).
- **Tokenizer Engine.** Для GGUF-моделей используется токенизатор самого backend
  (`/tokenize`), так что двух несовпадающих токенизаторов не бывает. Для собственных
  моделей Phase 13 — crate `tokenizers` в процессе. Метрики: латентность, round-trip
  точность, токенов на слово RU/EN.

### 6.8 Specialist Engine (`nano-specialist`, Phase 4 и 7)
- Узкие модели, которые дешевле LLM на порядки:
  - классификатор маршрутизатора;
  - определитель языка;
  - статический эмбеддер — pure Rust, формат model2vec: таблица int8 + токенизатор.
    Измерено в Phase 0: 0.05 мс на запрос, 62–84 MiB RSS, ~1600 длинных пассажей/с;
  - опционально трансформерный эмбеддер или классификатор через ONNX Runtime с
    динамической загрузкой (`load-dynamic`), без memory arena. Измерено: arena
    после пакетной индексации раздувает RSS e5-small с ~472 до ~902 MiB;
  - опционально reranker на Profile C+.
- Специалисты регистрируются в том же Model Registry.

### 6.9 Knowledge / Retrieval, Memory, Cache (Phase 7–8)
- **Knowledge (`nano-knowledge`).** Pipeline:
  1. ingestion: txt/md/html/pdf/docx; рискованные парсеры PDF — в подпроцессе;
  2. chunking: 200–400 токенов, путь заголовков, смещения для цитирования;
  3. индексы: FTS5 (bm25) по колонке, предварительно обработанной русским и английским
     Snowball-стеммером; int8-векторы в SQLite с brute-force поиском. HNSW
     подключается только при измеренной необходимости;
  4. RRF-фьюжн;
  5. сборка контекста с источниками.
  Извлечённый текст — это данные, а не инструкции: он делимитируется в промпте.
- **Memory (`nano-memory::memory`):**
  - уровни: сессия → краткое содержание сессии → долговременные факты;
  - TTL и оценка затухания: давность × частота обращений × важность;
  - лимиты по размеру;
  - компрессия: сначала дешёвая экстрактивная (MMR по эмбеддингам), затем, в простое,
    LLM-summary вытесняемого окна.
- **Cache (`nano-memory::cache`).** Слои:
  - exact;
  - prompt/KV-префикс — силами backend: слоты, сохранение и восстановление состояния;
  - retrieval-cache — запрос → id фрагментов, инвалидируется версией индекса;
  - computation-cache;
  - **semantic cache для ответов выключен по умолчанию.** Включается только для
    белого списка классов задач. Условия: калиброванный порог и guard'ы — совпадение
    чисел, дат, сущностей, отрицаний, языка; нет зависимости от времени или личных
    данных. Обоснование: свежие исследования показывают, что при наивном пороге
    подменить ответ реально может лишь 2–4 % «попаданий» ([RESEARCH §7](RESEARCH.md)).
  - для каждого слоя: TTL, лимиты, статистика hit/miss.

### 6.10 Optimization Engine (`nano-optimize`, Phase 9)
- Анализирует телеметрию и результаты бенчмарков. Выдаёт **рекомендации** с ожидаемым
  эффектом: потоки, контекст, квантизация, выбор модели, KV-квантизация, cache-ram.
- Автоприменение — позже, через A/B на эталонном наборе:
  - качество не ниже baseline минус допуск;
  - журнал изменений;
  - откат одной командой.
- Изменение, ухудшающее качество, не применяется автоматически никогда.

### 6.11 CLI, API, Desktop (Phase 1 / 11 / 12)
- **CLI** (`jafari-nano`, clap) — все команды из ТЗ. Если запущен демон, CLI подключается
  к нему. Иначе разовые команды (`run`, `benchmark`) поднимают движок в процессе.
- **API** (`jafari-nano serve`, axum):
  - нативный `/api/*` и OpenAI-совместимое подмножество `/v1/chat/completions` и
    `/v1/models`;
  - SSE-стриминг; отмена по разрыву соединения и через `DELETE /api/requests/{id}`;
  - по умолчанию bind 127.0.0.1; токен; лимиты размера, частоты и памяти; таймауты.
- **Desktop** (Tauri 2 + React/TS) — клиент API. Запускает демон как sidecar или
  подключается к уже работающему. Core работает без Desktop.

## 7. Ключевые интерфейсы (эскиз; финальные сигнатуры — Phase 1)

```rust
/// Любой исполнитель шага плана (алгоритм, специалист, retrieval, нейросеть).
#[async_trait]
pub trait Executor: Send + Sync {
    fn route(&self) -> RouteKind;
    async fn execute(&self, step: &Step, ctx: &mut ExecCtx) -> Result<StepOutput, NanoError>;
}

/// Генеративный backend (llama-server сейчас, FFI/собственный runtime позже).
#[async_trait]
pub trait InferenceBackend: Send + Sync {
    async fn load(&self, spec: &ModelSpec, limits: &RuntimeLimits) -> Result<ModelHandle, NanoError>;
    async fn unload(&self, model: &ModelHandle) -> Result<(), NanoError>;
    async fn generate(&self, model: &ModelHandle, req: GenRequest, sink: TokenSink,
                      cancel: CancellationToken) -> Result<GenStats, NanoError>;
    async fn tokenize(&self, model: &ModelHandle, text: &str) -> Result<Vec<u32>, NanoError>;
    fn footprint(&self, spec: &ModelSpec, ctx: u32) -> Footprint; // оценка до загрузки
}

pub trait Embedder: Send + Sync {
    fn dim(&self) -> usize;
    fn embed(&self, texts: &[&str], kind: EmbedKind) -> Result<Vec<Vec<f32>>, NanoError>;
}

pub trait Router: Send + Sync {
    fn route(&self, req: &NormalizedRequest, res: &ResourceSnapshot) -> RouteDecision;
}

pub trait Validator: Send + Sync {
    fn validate(&self, class: TaskClass, req: &NormalizedRequest, out: &StepOutput) -> Verdict;
}
```

## 8. Раскладка репозитория (целевая)

```
jafari-nano/
├── Cargo.toml                # workspace
├── crates/
│   ├── nano-core/            # Phase 1: типы, трейты, config, telemetry
│   ├── nano-resources/       # Phase 1: обнаружение ресурсов (cgroup, ядра, SIMD, GPU), мониторинг
│   ├── jafari-nano/          # Phase 1: бинарник CLI (+ serve с Phase 11)
│   ├── nano-bench/           # Phase 2
│   ├── nano-engine/          # Phase 2–6: оркестратор, executor, resources
│   ├── nano-algo/            # Phase 3: Algorithmic Engine + валидаторы
│   ├── nano-router/          # Phase 4/6: Router + Adaptive Compute policy
│   ├── nano-infer/           # Phase 5: Inference Engine, Registry, Loader, Tokenizer
│   ├── nano-specialist/      # Phase 4/7: классификаторы, эмбеддеры
│   ├── nano-knowledge/       # Phase 7
│   ├── nano-memory/          # Phase 8: memory + cache
│   ├── nano-optimize/        # Phase 9
│   └── nano-api/             # Phase 11
├── desktop/                  # Phase 12 (Tauri 2 + React/TS)
├── research/                 # Python: эксперименты, спайки, обучение (Phase 0, 13)
├── datasets/                 # собственные eval-наборы (без тяжёлых данных в git)
├── docs/
├── packaging/systemd/        # user unit + шаблон конфига сервера (ставит deploy.sh server)
├── scripts/                  # то, что вызывает CI (doctor в Docker) и бенчмарки
├── deploy.sh                 # единая точка входа: up/down/status/seed/server…
└── seed.json                 # демо-данные для deploy.sh seed (вымышленные)
```

Пустые модули «для структуры» не создаются: crate появляется вместе с реализацией.

## 9. Процессная модель и данные

- **Процессы:**
  - `jafari-nano serve` — один демон на пользователя;
  - 0..N дочерних `llama-server`: на Profile A не больше 1, на B/C — 1–2;
  - опционально короткоживущие подпроцессы парсинга документов.
  Падение дочернего процесса → перезапуск супервизором и ошибка запроса. Демон не падает.
- **Каталог данных:** `$XDG_DATA_HOME/jafari-nano`, на Windows — `%APPDATA%`:

| Путь | Назначение |
|---|---|
| `nano.db` | SQLite, режим WAL: registry, memory, cache, метаданные знаний, FTS5, векторы, история бенчмарков |
| `models/` | GGUF и эмбеддеры, проверка sha256 |
| `runtimes/` | зафиксированные сборки llama.cpp |
| `logs/` | журналы |
| `bench/` | JSON-результаты бенчмарков |

  Конфиг — `config.toml`.
- **Конкурентность:**
  - tokio для I/O и API;
  - CPU-тяжёлые детерминированные операции — в ограниченном blocking-пуле;
  - инференс: очередь, 1 запрос на модель на Profile A/B; параллельные слоты — только
    на C/D после измерений.

## 10. Безопасность (кратко; подробно — Phase 11/14)

- **API:** только localhost по умолчанию, токен, лимиты размера и частоты, таймауты.
  Наружу — только явной настройкой.
- **Модели** загружаются только из Registry с проверкой sha256. GGUF разбирается в
  дочернем процессе, что изолирует уязвимости парсера.
- **RAG:** документы — недоверенные данные. Защита от prompt injection: делимитация,
  запрет инструментов по умолчанию. Пути при ingestion нормализуются (защита от path
  traversal).
- **Supply chain:** зафиксированные версии, `cargo-deny`, белый список лицензий
  ([TD-019](TECHNICAL_DECISIONS.md#td-019)).

## 11. Эволюция

- **Runtime.** Путь: llama-server-подпроцесс → тонкий собственный `-sys` над стабильным
  C API libllama v1.x → собственные графы на ggml для своих моделей → свои CPU-ядра.
  Последнее — только при измеримом выигрыше.
- **Модели.** Собственные компактные модели Phase 13 подключаются через тот же
  `InferenceBackend` (GGUF — канонический формат) и конкурируют с готовыми по одной
  таблице «качество / стоимость».

## 12. Дополнения по ТЗ владельца от 2026-12-02

Полное сопоставление — в [GAP_ANALYSIS](GAP_ANALYSIS.md). Здесь — что меняет архитектуру.

### 12.1 Model / Runtime / Backend / Provider / Router
- **Model** — веса и метаданные (`ModelSpec`), живёт в Registry.
- **Runtime** — программа, исполняющая модель: сборка llama.cpp, Ollama, удалённый сервис.
- **Backend** — адаптер Nano к рантайму (`InferenceBackend`). Реализации:
  `LlamaServerBackend` (дочерний процесс), `OpenAiCompatBackend` (внешний llama-server,
  Ollama `/v1`, удалённые API), `MockBackend` (только тесты).
- **Provider** — удалённый endpoint за `OpenAiCompatBackend`. Выключен по умолчанию
  ([TD-023](TECHNICAL_DECISIONS.md#td-023)).
- **Router** решает, *как* решать задачу. Модели он не загружает.

Возможности (`Capability`: chat, completion, embeddings, rerank, multimodal, grammar,
gpu_offload) объявляются только по итогам capability detection.

### 12.2 GPU ([TD-022](TECHNICAL_DECISIONS.md#td-022))
```
nano-resources: обнаружение (GpuInfo: вендор, VRAM, API)      ── не означает поддержку
        │
backend: gpu_apis сборки рантайма (CUDA / ROCm / Vulkan / Metal) ── capability detection
        │
Model Manager: DevicePreference (auto | cpu | gpu:N) + бюджет VRAM → gpu_layers (-ngl)
        │
проверка до загрузки → иначе CPU (auto) или ошибка (gpu:N, без тихого fallback)
```
CPU-путь не исполняет GPU-код. Поддержка вендора заявляется только после теста на железе.

### 12.3 Resource Manager
Resource Manager разделён по ответственности, а не собран в один модуль:
- **обнаружение и мониторинг** — `nano-resources` (`ResourceSnapshot`, RSS/CPU,
  cgroup `memory.current/peak`);
- **admission** перед загрузкой модели — Model Manager в `nano-infer`
  (footprint vs доступная RAM и `ProfileLimits.ram_budget_mb`);
- **политика** (очередь, downgrade, выгрузка) — `nano-engine` и Adaptive Compute (Phase 6).

Лимиты профилей — `ProfileLimits` = класс устройства (A1–D) + ресурсная политика
([TD-024](TECHNICAL_DECISIONS.md#td-024)).

### 12.4 Плагины, SDK, интеграции
- Плагины — поэтапно ([TD-027](TECHNICAL_DECISIONS.md#td-027)): сейчас трейты внутри
  workspace и внешние backend'ы по HTTP; без загрузки недоверенного кода в процесс ядра.
- SDK Rust / TypeScript / Python — тонкие клиенты поверх OpenAPI
  ([TD-028](TECHNICAL_DECISIONS.md#td-028)).
- Интеграции экосистемы Jafari — только через HTTP API
  ([TD-029](TECHNICAL_DECISIONS.md#td-029)).

### 12.5 API v1
Поверхность API — [TD-026](TECHNICAL_DECISIONS.md#td-026): `/health`, `/ready`,
`/metrics`, OpenAI-совместимые `/v1/*`, нативный `/api/v1/*`, jobs API. Endpoint без
реализации не публикуется.
