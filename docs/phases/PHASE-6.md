# Phase 6 — Adaptive Compute и `nano-engine`: отчёт

- Дата: 2026-12-02, ветка `feat/phases-1-12`.
- Объём отчёта:
  - `crates/nano-router/src/policy`: таблица качества/стоимости, каталог моделей, `AdaptivePlanner`;
  - `crates/nano-router/data/quality_cost.json` и `research/router/build_quality_table.py`;
  - `crates/nano-engine`: оркестратор, `NeuralExecutor`, `EngineBuilder`, статистика, тесты, пример `engine_eval`;
  - `docs/bench/results/phase6/*`;
  - этот документ.
- `nano-core`, корневой `Cargo.toml`, `nano-algo`, `nano-knowledge` и `nano-specialist` не менялись. Retrieval и специалисты подключаются через общий `nano_core::Executor`.
- Стенд: i5-12400, WSL2, 4 vCPU, без GPU. Стенд **шумный**: параллельно шли сборки и бенчмарки других агентов. loadavg записан в каждом результате.

## 1. Политика Adaptive Compute (`nano_router::policy`)

### 1.1 Таблица качества и стоимости

- `QualityCostTable` хранит:
  - `sources` — провенанс каждой группы чисел: файлы, модель, профиль, сплит, `noisy`, примечания;
  - `entries` — ячейки `(class, option)`.

  Поля ячейки: `n`, `quality`, `ci95` (Wilson), `coverage`, `cpu_s_per_task`, `latency_ms_p50/p95`, `completion_tokens_p99`, `source`.
- Варианты (`PlanOption`): `algorithmic`, `specialist`, `retrieval`, `neural:<tier>`, `formalize:<tier>` (program-aided), `rag:<tier>`.
- Таблица **генерируется только из файлов измерений**: `research/router/build_quality_table.py`.
  - Источник 1 — B-0 smoke Phase 2: 0.8B → `neural:small`, 2B → `neural:standard`, по классам.
  - Источник 2 — фрагменты `engine_eval --table-out`: `algorithmic` и `formalize:<tier>`, которые B-0 измерить не может. Более поздний источник перекрывает более ранний в той же ячейке.
- Встроена в бинарник (`QualityCostTable::builtin`); можно подменить через `EngineBuilder::quality_table`. Текущая версия: 3 источника — B-0 smoke 0.8B и 2B на Mix v0 (26 ячеек `neural:*`) и фрагмент официального `engine_eval` 2026-12-02 (`algorithmic`, `formalize:*`; §3.2a), всего 46 ячеек. Планировщик сравнивает точечные оценки `quality`, а не границы CI. Ячейки фрагмента с n ≤ 5 везде ниже нейронной альтернативы и выбор не меняют; formalize выигрывает только у `math_word` (n = 13: 0.54 против 0.36 на small, 0.77 против 0.28 на standard). Учёт CI при малых n — в открытых вопросах.
- Порогов «на глаз» нет: планировщик сравнивает измеренные числа между собой, а лимиты берёт из `Budget::for_mode` и снимка ресурсов. Там, где измерений нет, действует архитектурное правило по умолчанию, и это пишется в `reasons`.

### 1.2 `AdaptivePlanner: nano_core::Planner`

Правила (каждое пишет причину в `plan.reasons`):

- **Уровень по режиму.**
  - Fast — наименьший установленный уровень.
  - Deep — наибольший, разрешённый бюджетом.
  - Standard — уровень с лучшим *измеренным* качеством для класса; при равенстве более дешёвый. Если измерены не все уровни, берётся наибольший разрешённый.
- **Program-aided HYBRID** для числовых классов (`math_word`, а также arith/units/dates, которые не прошли алгоритмический порог): модель пишет выражение (`formalize`), Algorithmic Engine считает, валидатор `arith_recompute` проверяет.
  - Выбирается, если таблица измеряет `formalize:<tier>` не хуже `neural:<tier>`.
  - Без измерений действует правило ARCHITECTURE §5 (`math_word` → HYBRID).
- **Retrieval-планы.**
  - `search` → `Retrieval{k, rerank, collections}`.
  - `doc_qa` → `Retrieval` + `Neural` (RAG), `k` и `rerank` из бюджета.
  - Rerank ставится, только если реранкер есть, иначе пишется причина.
  - Без Knowledge Engine: `doc_qa` → прямой NEURAL, `search` → ошибка с объяснением.
- **Лимиты режима** из `Budget`. `max_tokens` = min(2 × измеренный `completion_tokens_p99` класса, бюджет), но не меньше 64, — **только если пользователь явно просит короткий ответ** (`answer_style = short`, с 2026-12-03, [TD-045](../TECHNICAL_DECISIONS.md#td-045)); иначе полный бюджет режима. До этого правило действовало для всех запросов и обрезало живые ответы. Ещё из `Budget` берутся `context_tokens`, `thinking` (+ `thinking_budget_tokens`), `max_latency_ms` (таймаут шага) и `self_consistency`.
- **Downgrade под давлением ресурсов.** Если модель не помещается по RAM (`available + reclaimable(idle loaded) − min_free_ram`) или её измеренный p95 превышает бюджет латентности, берётся следующий уровень вниз, `degraded = true`. Если не подходит ничего, возвращается `ResourceExhausted` с причиной.
- **Эскалация** (`escalate`, ≤ `max_escalations`: Fast 0, Standard 1, Deep 2):
  1. следующий уровень тем же методом;
  2. смена метода на том же уровне (program-aided ↔ прямой).

  Вариант, который уже пробовали (`attempt: …` в причинах), не повторяется. Закреплённую модель не заменяют.
- **Повторное планирование** после `NotApplicable`: движок ставит `decided_by = "replan:<route>"`, и планировщик строит прямой NEURAL-план без formalize.

## 2. `nano-engine`

### 2.1 Конвейер `Engine::run(request, sink)`

1. **Допуск.**
   - `shutdown` → `NotReady`.
   - `queue_capacity + max_parallel_inference` занято → `ResourceExhausted`.
   - Дубликат `request_id` → `InvalidInput`.
2. **Нормализация** (`nano_core::normalize`). Бюджет режима с override'ами; дедлайн = t0 + `max_latency_ms`.
3. **Память** (если включена): `build_context(tenant, session, min(max_session_tokens, ctx/2))`.
4. **Точный кэш** (если включён и маршрут не forced). Ключ включает:
   - нормализованный запрос;
   - закреплённую модель;
   - отпечаток движка (версия + id классификатора + версия таблицы);
   - хеш контекста памяти.

   При попадании ответ отдаётся без маршрутизации, с `provenance.cache_layer`.
5. **Маршрут** (`Router::route`, запись в историю), затем семантический кэш, если включён и есть эмбеддер.
6. **План** (`Planner::plan`), затем исполнение шагов:
   - `ExecCtx{previous}` передаёт выходы предыдущих шагов (formalize → compute, retrieval → RAG);
   - **отмена**: у каждого шага свой дочерний токен запроса; источники отмены — `cancel(request_id)` и корневой токен при shutdown. При отмене или таймауте движок отменяет токен шага и **дожидается** исполнителя до `CANCEL_GRACE` = 2 с, а не бросает его future. Так nano-infer подтверждает остановку и при необходимости убивает llama-server, застрявший в prompt processing (PHASE-5, «отмена»). Наружу возвращаются `Cancelled`/`Timeout`, как раньше;
   - **дедлайн** запроса и **таймаут шага** = min(остаток, `step.timeout_ms`);
   - нейронные шаги ждут семафор `max_parallel_inference`, ожидание считается в `queue_ms`.
7. **Валидация** (`nano_algo::validate::all()`: `json_schema`, `arith_recompute`, `language_match`, `format_length`) → **эскалация** по плану планировщика. В provenance пишутся `Escalation{from, to, reason}`.
8. **`NotApplicable`** → повторное планирование на следующий маршрут (`replan:<route>`, ≤ 3 раз). Не перепланируются:
   - forced route;
   - явный retrieval (collections/детектор/`search`) — модель не выдумывает результаты поиска;
   - план, который уже был прямым NEURAL.
9. **Стриминг.**
   - Токены идут в `sink` вживую, только если эскалация невозможна (Fast или нет валидаторов) и шаг не formalize.
   - Иначе ответ буферизуется и отдаётся одним куском после валидации, чтобы клиент не увидел текст, который потом заменят.
10. **Self-consistency** (Deep, `samples > 1`) — для program-aided пар:
    - k семплов formalize → compute;
    - голосование по точному результату;
    - ранняя остановка, когда большинство уже набрано.

    Семпл 0 жадный (temperature 0), остальные — temperature 0.7 с разными seed.
11. **После ответа.**
    - Точный кэш пишется **только** для чисто алгоритмического ответа: маршрут ALGORITHMIC, все исполнители `algo.*`, валидация не падала. Ответы моделей не кэшируются (TD-017).
    - Семантический кэш пишется, если включён.
    - Ход сохраняется в память.
    - Обновляется статистика.

**Честный provenance:**
- `route` — маршрут плана, который дал ответ;
- `executor` — исполнитель последнего шага (`algo.arith`, `llama.cpp:<model>`);
- `model` — модель, участвовавшая в ответе (formalize-модель для HYBRID);
- `decision.reasons` дополнены причинами всех планов;
- `escalations`, `degraded`, `cache_layer`.

`finish_reason = Length` выводится из `completion_tokens ≥ max_tokens`, потому что в `StepOutput` нет `finish_reason` (§7).

**Учёт CPU.** `cpu_ms` — это user+system время процесса движка плюс llama-server'ов, загруженных моделей (`CpuMeter`, `/proc`). Он пишется, только если запрос выполнялся один (проверка эпохи). При параллельных запросах разделить CPU нельзя, и поле остаётся `None`.

### 2.2 `NeuralExecutor` поверх `ModelManager`

- **Выбор модели** (`ManagerCatalog: ModelCatalog`) — по классу и уровню из конфига и реестра, **никогда только по размеру**. Порядок:
  1. закреплённая в запросе;
  2. `inference.models_by_class`;
  3. `inference.models_by_tier`;
  4. `inference.default_model` (если уровень совпадает);
  5. реестр: usable-модели нужного уровня, загруженные первыми.

  Уровень записи — `spec.tier`, иначе `registry::tier_for(params)`. RAM берётся из `compatibility().required_ram_bytes`.
- **Промпты.**
  - Прямой путь отправляет переписку запроса **без изменений** и без системного промпта — так же, как B-0.
  - Память идёт как данные в `<memory id=…>` внутри системного сообщения.
  - RAG: инструкция + `<documents id=…><doc id=n source=…>…</doc></documents>` + «Вопрос:/Question:».
  - Недоверенные фрагменты нейтрализуются: открывающие `<doc`/`<documents`/`<memory` и nonce блока экранируются, поэтому фрагмент не может закрыть блок.
- **Formalize.** Короткий системный промпт RU/EN с двумя примерами. Из ответа извлекается выражение, а инструкция формата («Ответь только числом.») прикрепляется отдельной строкой, чтобы Algorithmic Engine отдал значение в нужном виде.
- **Стриминг** через `TokenSink`; `<think>` вырезается.
- `executor = "<backend>:<model>"`; `confidence` 0 означает «неизвестно» (калиброванной оценки у рантайма нет).

### 2.3 Конкурентность и жизненный цикл

- Ограниченная очередь: допуск `queue_capacity + max_parallel_inference`, семафор `max_parallel_inference` на нейронные шаги.
- `cancel(request_id) -> bool`.
- `shutdown()`: отказ новым запросам, отмена всех, ожидание до 10 с, затем `ModelManager::shutdown()` (все llama-server останавливаются).
- `stats() -> EngineStats`:
  - запросы, успехи, ошибки по кодам;
  - маршруты, попадания в кэш, эскалации, повторные планирования, degraded;
  - латентность p50/p95 (окно 1024);
  - токены, tok/s, средний CPU;
  - in-flight и глубина очереди;
  - статистика кэша, загруженные модели, `RouterStats`.
- `explain(request)` возвращает решение и план без исполнения и без записи в историю (для `--explain`).

### 2.4 `EngineBuilder`

- `EngineBuilder::from_config(cfg)` — продакшн:
  - валидация конфига;
  - снимок ресурсов (кэш 1 с), эффективные лимиты профиля;
  - реестр в `nano.db`, закреплённый рантайм llama.cpp (если его нет, NEURAL недоступен, сборка не падает);
  - `Storage` для кэша и памяти.
- `EngineBuilder::new(cfg)` + сеттеры для тестов и встраивания:
  - `limits`, `snapshots`, `model_manager`, `neural_executor`;
  - `retrieval_executor(exec, rerank)`, `specialist(class, exec)`;
  - `planner`, `catalog`, `quality_table`, `classifier`, `clock`;
  - `storage`, `cache`, `memory`, `embedder`, `validators`.
- `Availability` маршрутизатора выводится из того, что подключено.

### 2.5 Тесты

`cargo test -p nano-engine`: 8 unit (prompt, cpu, snapshot) + 13 интеграционных на `MockBackend` и фейковых исполнителях + 1 e2e с реальной моделью.

| Тест | Что проверяет |
|---|---|
| `algorithmic_answer_needs_no_model` | 19*13 → 247 через `algo.arith`, модель не грузится; нейронный запрос без моделей → понятная ошибка |
| `neural_path_streams_and_reports_provenance` | Fast: стрим вживую совпадает с ответом, provenance (маршрут, модель), одна загруженная модель |
| `math_word_is_program_aided` | HYBRID: модель пишет `5+3*4`, движок считает 17, `executor = algo.arith`, модель в provenance |
| `refused_compute_step_replans_to_direct_neural` | мусорное выражение → `NotApplicable` → `replan:` → прямой NEURAL |
| `validation_failure_escalates_to_the_next_tier` | «только числом» нарушено small → эскалация на standard; в Fast эскалации нет |
| `plan_is_downgraded_under_memory_pressure` | Deep при 1200 MiB свободной RAM → small, `degraded` |
| `cancel_stops_a_running_request` | `cancel(id)` → `Cancelled`, реестр очищен, счётчик ошибок |
| `cancel_and_timeout_reach_the_backend` | отмена во время генерации и таймаут дедлайна доходят до cancel-токена backend'а (счётчик `cancels` мока); к возврату `run()` генерация уже завершена |
| `deadline_is_enforced` | бюджет 150 мс: планировщик отказывает сразу по измеренному p95; без измерений движок обрывает по дедлайну < 2 с |
| `full_queue_is_rejected` | parallel 1 + queue 1: третий запрос → `ResourceExhausted`; shutdown отменяет оба; после — `NotReady` |
| `repeated_algorithmic_request_hits_the_exact_cache` | повтор алгоритмического → `cache_layer = exact`; нейронные ответы не кэшируются |
| `memory_is_isolated_per_tenant` | одна сессия у двух tenant'ов не смешивается |
| `explain_plans_without_running` | `search` без Knowledge Engine → объяснимая ошибка плана; Deep → thinking; история не пишется |
| `real_model_end_to_end` (gated) | реальный llama-server + Qwen3.5-0.8B: алгоритмика без загрузки модели, стрим перевода, `cpu_ms > 0`, shutdown останавливает процесс |

e2e запускается так:

```bash
NANO_TEST_LLAMA_DIR=~/.cache/jafari-nano/runtimes/llama-b12859/llama-b12859 \
NANO_TEST_MODELS_DIR=~/.cache/jafari-nano/models \
CARGO_BUILD_JOBS=2 cargo test -p nano-engine --test real_model -- --nocapture
```

Результат: пройден, 4.3 с. Перевод «Cat sleeps on the sofa.», 8 токенов, 35.8 tok/s, `cpu_ms` 1530.

## 3. Замер Phase 6: движок против B-0 на Jafari Mix

### 3.1 Как устроен замер

- Пример `crates/nano-engine/examples/engine_eval.rs`. В одном процессе на одних моделях и одном стенде:
  1. **повтор B-0**: прямые вызовы `ModelManager` с параметрами B-0 (одно user-сообщение, temperature 0, max_tokens 256, seed 42, thinking off, cache_prompt off);
  2. **движок** по режимам Fast / Standard / Deep с `NanoConfig::default()`; точный/семантический кэш и память выключены, чтобы считался каждый запрос.
- Задачи: `datasets/quality/jafari-mix`, сплит dev. `--per-class N` выбирает ровно то же, что `nano-bench quality --split dev --limit-per-class N` (RU/EN по очереди в порядке файла). Deep идёт на подвыборке `--deep-per-class`.
- Модели регистрируются с явными уровнями: Qwen3.5-0.8B / 2B / 4B Q4_K_M = small / standard / deep. Лимиты профиля C (две модели резидентны), 2 потока как в B-0. Перед каждым прогоном модели прогреваются.
- Чекеры — `nano_bench::checker::check`, те же, что у B-0.
- CPU — `proc_tree`, тот же метод, что в nano-bench: user+system процесса, собранных детей и живых llama-server, до и после каждого запроса.
- Задачи, которым нужен корпус знаний (`collection` без `context`), показаны отдельно. B-0 вставляет первые KB корпуса, а движку нужен Knowledge Engine, который этот пример не подключает (`nano-knowledge` вне зависимостей по условию).
- Результат пишется после каждого прогона: поздний сбой не теряет данные. В конце — фрагмент таблицы качества (`--table-out`).

### 3.2 Результат (частичный, **noisy**)

Файл: [`docs/bench/results/phase6/engine-eval-dev-20261202T155603Z.json`](../bench/results/phase6/engine-eval-dev-20261202T155603Z.json), `"complete": false`.
- Jafari Mix **v1**, dev, 20 задач на класс = **380 задач**.
- loadavg до 7.97 / 6.08 / 4.40, при остановке 5.61 / 6.09 / 6.30 на 4 vCPU: одновременно шли три прогона с llama-server.
- Выполнены повтор B-0 0.8B, повтор B-0 2B и **Fast**. Standard и Deep **не запускались**: прогон остановлен по просьбе координатора, официальный прогон будет сделан в тихом окне (§3.3).

Без 20 задач, которым нужен корпус знаний (360 задач):

| Прогон | n | точность [95 % CI] | CPU-s всего | CPU-s/задачу | **CPU-s/верный** | p50, с |
|---|---|---|---|---|---|---|
| B-0 Qwen3.5-0.8B | 360 | 50.3 % [45.1–55.4] | 1353 | 3.76 | **7.48** | 1.56 |
| B-0 Qwen3.5-2B | 360 | 68.3 % [63.4–72.9] | 2173 | 6.04 | **8.83** | 2.36 |
| движок Fast | 360 | 65.0 % [59.9–69.7] | 966 | 2.68 | **4.13** | 0.99 |

Все 380 задач: B-0 0.8B — 48.7 % / 7.60 CPU-s на верный, B-0 2B — 66.1 % / 8.86, Fast — 62.6 % / 4.29.

Откуда разница. Fast по первой попытке плана, все 380 задач:

| Первая попытка | n | движок верно | B-0 0.8B верно | CPU-s движок | CPU-s B-0 0.8B |
|---|---|---|---|---|---|
| ALGORITHMIC | 73 | 68 | 21 | 9.4 | 152.9 |
| NEURAL small (прямой) | 269 | 154 | 154 | 834.6 | 1110.0 |
| HYBRID formalize:small → algo | 37 | 16 | 10 | 161.9 | 113.8 |
| ошибка плана/таймаут | 1 | 0 | 0 | 15.1 | 28.8 |

- **ALGORITHMIC.** 66 ответов Algorithmic Engine, **все верные**. 7 отказов (решение классификатора с p ≥ 0.98 без детектора) перепланированы в NEURAL, `replan:`. Ложных уверенных ответов нет.
- **Прямой NEURAL** даёт **ровно те же** 154 верных, что и B-0 на тех же задачах. Это проверка честности сравнения: тот же промпт, та же модель, жадная генерация.

  CPU ниже на 25 %. Причины: `max_tokens` = 2 × измеренный p99 класса вместо 256 и шум нагрузки. Ни одной из двух причин в одиночку не приписываю.
- **Program-aided** даёт +6 верных из 37 (16 против 10), но стоит на 42 % больше CPU: длинный промпт formalize плюс иногда отказ и повторный прямой вызов.
- Один таймаут: `code` в Fast, бюджет 10 с при загруженном стенде.

Против гипотезы BENCHMARK_PLAN §7 (качество не ниже B-0 при ≥ 3× меньших CPU-s на верный):

| Сравнение (360 задач) | Качество | CPU-s/верный |
|---|---|---|
| Fast против B-0 0.8B | **+14.7 п.п.** (65.0 против 50.3, CI не пересекаются) | в **1.81×** меньше |
| Fast против B-0 2B (лучшая модель профиля B) | −3.3 п.п. (65.0 против 68.3, CI пересекаются) | в **2.14×** меньше |

**Гипотеза на этом прогоне не подтверждена:** при качестве ≥ B-0 выигрыш 1.8×, а не 3×. Это записано как результат, без подгонки (R-03).

Ожидания для официального прогона — это оценки, не измерения:
- **Standard** (2B для классов, где 2B измерен лучше, плюс алгоритмика) должен дать качество ≥ B-0 2B. Выигрыш по CPU там примерно равен доле алгоритмических задач, ~1.3–1.5×.
- Главный рычаг к 3× — **покрытие Algorithmic Engine**. Пример: на `json_ops` лишь 2 из 20 ушли в ALGORITHMIC, на `regex_extract` — 6 из 20. Каждая такая задача стоит ~0 CPU-s вместо 2–7 CPU-s модели.

Ограничения замера:
- CPU-s при loadavg 6–8 на 4 vCPU завышены соседями по SMT, и абсолютные числа выше, чем в B-0 smoke Phase 2. Относительное сравнение корректнее: повтор B-0 шёл в том же процессе и окне, но нагрузка менялась во времени.
- Mix v1 отличается от v0, на котором собран B-0 smoke Phase 2 и встроенная таблица. Поэтому сравнение идёт с **повтором** B-0 на v1, а не с числами Phase 2.
- Фрагмент таблицы качества (`algorithmic`, `formalize:*`) пишется в конце прогона и здесь не получен.

### 3.2a Официальный прогон (координатор, 2026-12-02)

Файл: [`engine-eval-dev-20261202T171026Z.json`](../bench/results/phase6/engine-eval-dev-20261202T171026Z.json), `"complete": true`, 59 мин.
- Те же 380 задач dev (20 на класс), 2 потока, модели 0.8B / 2B / 4B Q4_K_M.
- loadavg до прогона 0.79 / 1.32 / 2.61 — **почти тихо** (порог TD-040 — 0.5); другие
  бенчмарки не шли.

| Прогон | n | точность [95 % CI] | CPU-s всего | CPU-s/задачу | **CPU-s/верный** | p50 / p95, с |
|---|---|---|---|---|---|---|
| B-0 Qwen3.5-0.8B | 380 | 48.7 % [43.7–53.7] | 811 | 2.13 | **4.38** | 0.47 / 3.03 |
| B-0 Qwen3.5-2B | 380 | 66.1 % [61.2–70.6] | 1643 | 4.32 | **6.55** | 1.07 / 6.06 |
| движок **Fast** | 380 | 62.6 % [57.7–67.3] | 767 | 2.02 | **3.22** | 0.46 / 2.99 |
| движок **Standard** | 380 | **76.6 % [72.1–80.6]** | 1515 | 3.99 | **5.20** | 1.12 / 5.55 |
| движок **Deep** (1 задача на класс) | 19 | 78.9 % [56.7–91.5] | 2345 | 123.4 | **156.3** | 42.2 / 180.1 |
| B-0 2B на тех же 19 задачах | 19 | 73.7 % | 74 | 3.90 | 5.29 | — |

Без 20 задач, которым нужен корпус знаний (360): B-0 0.8B 50.3 % / 4.33, B-0 2B
68.3 % / 6.49, Fast 65.0 % / 3.15, Standard 79.4 % / 5.12 CPU-s на верный.

Против гипотезы BENCHMARK_PLAN §7 (качество ≥ B-0 при ≥ 3× меньших CPU-s на верный):

| Сравнение (380 задач) | Качество | CPU-s/верный |
|---|---|---|
| Standard против B-0 2B | **+10.5 п.п.** (CI не пересекаются) | в **1.26×** меньше |
| Fast против B-0 2B | −3.5 п.п. (CI пересекаются) | в **2.03×** меньше |
| Fast против B-0 0.8B | **+13.9 п.п.** (CI не пересекаются) | в **1.36×** меньше |

**Гипотеза ≥ 3× на Jafari Mix v1 не подтверждена.** Причина структурная, а не в
маршрутизаторе:
- Экономия сосредоточена в классах, где отвечает Algorithmic Engine. Standard против
  B-0 2B: `arith` 90 % / 0.12 CPU-s против 45 % / 1.75; `date_time` 75 % / 1.24 против
  15 % / 8.16; `text_transform` 80 % / 0.61 против 45 % / 1.64; `unit_convert` 70 % / 0.76
  против 30 % / 1.77.
- В нейронных классах (`code`, `doc_qa`, `summarize`, `extract_structured`, `translate`,
  `classify`, `similarity`, `rewrite`) движок вызывает ту же модель с тем же промптом и
  стоит столько же, сколько B-0 (в пределах ±5 %).
- Алгоритмические классы занимают **26.6 %** CPU B-0 2B на этом наборе. Даже при нулевой
  их стоимости потолок выигрыша по CPU при той же точности ≈ 1.36×. 3× достижимо только
  на потоке, где формальных и повторяющихся (кэш) задач больше, или с меньшими моделями
  для нейронных классов без потери качества. Кэш в этом замере выключен.

**Deep на CPU непрактичен в текущем виде.** Бюджет Deep включает thinking: 4B генерирует
230–1000 токенов при ≈ 7 t/s на 2 потоках. 3 из 19 задач упали по таймауту 180 с,
p50 42 с. Точность 78.9 % против 73.7 % у B-0 2B на тех же задачах — CI перекрываются, а
CPU в ~30× больше. Для профилей A–C нужен лимит токенов thinking или Deep без thinking.

### 3.3 Официальный прогон (для координатора, тихое окно)

```bash
CARGO_BUILD_JOBS=2 cargo build -p nano-engine --release --example engine_eval
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
NANO_TEST_LLAMA_DIR=~/.cache/jafari-nano/runtimes/llama-b12859/llama-b12859 \
NANO_TEST_MODELS_DIR=~/.cache/jafari-nano/models \
target/release/examples/engine_eval --per-class 20 --modes fast,standard,deep \
    --baseline small,standard --deep-per-class 1 --threads 2 \
    --out docs/bench/results/phase6/engine-eval-dev-$STAMP.json \
    --table-out docs/bench/results/phase6/quality-fragment-$STAMP.json
# затем влить фрагмент в таблицу планировщика и пересобрать:
python3 research/router/build_quality_table.py --fragment docs/bench/results/phase6/quality-fragment-$STAMP.json
CARGO_BUILD_JOBS=2 cargo test -p nano-router -p nano-engine
```

- Время на шумном стенде: B-0 0.8B ≈ 20 мин, B-0 2B ≈ 24 мин, Fast ≈ 11 мин. Standard и Deep не измерены, оценка ≈ 30 + 30 мин.
- В тихом окне всё должно быть в разы быстрее.
- `--per-class 40` даёт выборку B-0 nano-bench с `--limit-per-class 40`.
- Сводка печатается в stderr (`SUMMARY <mode>`). В JSON есть `summary` и `summary_self_contained` по режимам и `baseline_same_tasks` (для Deep — те же задачи у B-0).

## 4. Критерии выхода

| Критерий | Цель | Результат | Статус |
|---|---|---|---|
| Бенчмарк режимов: Fast — меньше латентность и CPU | Fast < Standard | §3.2a: Fast p50 0.46 с, 2.02 CPU-s/задачу; Standard p50 1.12 с, 3.99 CPU-s/задачу | ✅ |
| Deep — выше качество на сложном срезе | Deep > Standard | §3.2a: 78.9 % на 19 задачах против 73.7 % у B-0 2B на тех же; CI перекрываются; 3 таймаута, ~30× CPU | ❌ не показано |
| Пайплайн сравнён с B-0 на Jafari Mix | сравнение есть | Fast / Standard / Deep против B-0 0.8B и 2B, 380 задач, §3.2a | ✅ |
| Цель брифа: ≥ 3× меньше CPU-s на верный при качестве ≥ B-0 | ≥ 3× | §3.2a (почти тихо): Standard 1.26× при +10.5 п.п. к B-0 2B; Fast 1.36× при +13.9 п.п. к B-0 0.8B; потолок на Mix v1 ≈ 1.36× по CPU | ❌ на Mix v1 |
| Политика: таблица качества/стоимости с провенансом, режимы, эскалация, downgrade | реализовано | `AdaptivePlanner` + тесты (§1, §2.5) | ✅ |
| Оркестратор: конвейер, очередь, отмена, дедлайн, shutdown, статистика | реализовано | `Engine` + 13 тестов на моке + e2e на реальной модели | ✅ |

## 5. Зависимости

- `nano-engine`:
  - `nano-core`, `nano-router`, `nano-algo`, `nano-infer`, `nano-memory`, `nano-resources`;
  - `tokio`, `tokio-util` (отмена), `async-trait`, `serde`, `serde_json`, `tracing`.

  Всё это workspace-зависимости, новых внешних нет.
- dev-зависимости: `nano-infer` с `test-util` (mock только в тестах), `nano-bench` (чекеры для `engine_eval`), `tempfile`, `tokio/test-util`.
- `nano-knowledge` и `nano-specialist` не подключены (по условию). Их исполнители подключаются через `EngineBuilder::retrieval_executor` / `specialist`.

### Исправления в завершённых crate'ах

- `crates/nano-bench/src/micro.rs`: в инициализатор `Task` добавлены `collection: None, sources: vec![], reference: None`.

  `nano-bench` перестал компилироваться, когда другой агент добавил эти поля в `dataset::Task`, а `nano-engine` зависит от него в dev-зависимостях. Минимальная правка, поведение не меняется.

## 6. Черновики TD и риски

- **TD-новый «Кэш ответов: только детерминированные».** Точный кэш пишет только чисто алгоритмические ответы. Ответы моделей зависят от модели, семплинга и памяти и не кэшируются точным слоем (дополнение к TD-017).
- **TD-новый «Стриминг против эскалации».** Если план может эскалировать, токены буферизуются до валидации. Иначе клиент увидел бы текст, который потом заменят. Fast стримит вживую.
- **TD-новый «Учёт CPU на запрос».** `cpu_ms` пишется только для запроса, который шёл один. Это честнее, чем делить CPU общих процессов llama-server между параллельными запросами.
- **TD-новый «Латентность из таблицы — жёсткое ограничение планировщика».** Если измеренный p95 ни одного уровня не помещается в бюджет, возвращается отказ с причиной, а не заведомо обрываемый запуск.

  Риск: p95 измерен на другом стенде (Profile B, 2 потока). Митигация: таблица перестраивается из замеров на месте (Phase 9, Optimization Engine).
- **Риск: таблица по старой версии Jafari Mix.**
  - Встроенные `neural:*` измерены B-0 smoke на Jafari Mix v0 (325 dev).
  - Во время этой волны другой агент перегенерировал Mix в v1 (2757 dev). Замер §3 сделан на v1.
  - Таблицу нужно пересобрать из B-0 v1, когда эти файлы появятся: `build_quality_table.py --b0-small … --b0-standard … --fragment …`.
- **Риск R-03 (гипотеза не подтверждается).** См. §3/§4: результат записан как есть.

## 7. Запрошенные изменения `nano-core`

1. `StepOutput.finish_reason` (сейчас выводится из `max_tokens`) и `confidence: Option<f32>` (сейчас 0 значит «неизвестно»).
2. Поле семпла/seed в `StepKind::Neural` для self-consistency. Сейчас номер семпла считается по `previous`.
3. `ExecutionPlan.class` или `RouteDecision` в `Planner::escalate` (сейчас маркер `class:` в `reasons`).
4. Реэкспорт `Escalation` из корня crate.
5. `SemanticCacheConfig.max_mb` (остался с Phase 8).
6. Связь `NeuralTier` ↔ уровень записи реестра в одном месте. Сейчас `ManagerCatalog` повторяет правило `spec.tier → tier_for(params)`.
