# Jafari Nano — roadmap

- Статус: **Accepted** (Phase 0 подтверждён владельцем 2026-12-02). Требования нового ТЗ
  владельца сопоставлены с этим roadmap в [GAP_ANALYSIS](GAP_ANALYSIS.md); второго
  roadmap нет.
- Правило: фазы идут по очереди зависимостей, критерии выхода обязательны.
  **Исключение 2026-12-02 ([TD-030](TECHNICAL_DECISIONS.md#td-030)):** владелец разрешил
  выполнить фазы 1–12 подряд, без остановки на подтверждение после каждой. Независимые
  фазы идут параллельно волнами (см. «План волн»). Статус критериев каждой фазы —
  в `docs/phases/PHASE-N.md`.
- Workflow каждой фазы — 15 шагов из ТЗ §27. Отчёт фазы — по шаблону из
  [BENCHMARK_PLAN §9](BENCHMARK_PLAN.md).

## Уточнения порядка (приняты 2026-12-02)

Порядок фаз из ТЗ сохранён. Три уточнения приняты владельцем (новое ТЗ их содержит):

1. **Каркас оценки качества — в Phase 2, а не только в Phase 10.**
   - Маршрутизатору (Phase 4) нужна таблица `quality[route, class]` уже при проектировании.
   - Baseline B-0 без измерения качества бессмыслен.
   - Phase 2 даёт формат наборов, раннер, программные проверки и стартовые наборы по
     ~50 задач на класс. Phase 10 расширяет наборы до сотен на класс и добавляет
     регрессионные гейты и LLM-судью.
2. **Baseline B-0 снимается в Phase 2 через тонкий клиент к llama-server**, до Phase 5.
   Харнесс спайка Phase 0 уже делает это.
3. **В Phase 4 нейронные маршруты проверяются как решения, а не как исполнение.**
   - Тесты маршрутизатора проверяют выбор маршрута.
   - Нейронный шаг исполняется mock-backend'ом.
   - Сквозная проверка — после Phase 5.

## Статус на 2026-12-15 (фазы 1–12, TD-030; Phase 14 — частично)

Подробно — в [REPORT](REPORT.md) и `docs/phases/PHASE-N.md`. Обновлено 2026-12-15 по
PR #9–#20.

| Фаза | Статус | Не закрыто |
|---|---|---|
| 1 Core | ✅ | — (сборка и тесты на Linux, Windows, macOS в CI) |
| 2 Benchmark | ✅ | CV < 5 % через сервер; `llama_bench.pp` 11 % в одном прогоне |
| 3 Algorithmic | ✅ | — |
| 4 Router | ✅ | strict-точность ниже effective (пропуски безопасны) |
| 5 Inference | ✅ | GPU не проверен |
| 6 Adaptive Compute | ⚠️ | гипотеза ≥ 3× не подтверждена на Mix v1 (1.26× при +10.5 п.п.); Deep на CPU непрактичен |
| 7 Knowledge | ✅ | — (118k фрагментов: +12.0 MiB при бюджете 30 MiB, R@5/MRR@10 без изменений; PHASE-7) |
| 8 Memory/Cache | ✅ | запас semantic cache минимальный |
| 9 Optimization | ✅ ⚠️ | на стенде 2C/4T записи формально `noisy`; нет VPS/ARM |
| 10 Quality | ⚠️ | гипотеза **опровергнута** на полном test (2207 задач, hosted runner, шумный): качество +6.4 п.п., CPU 1.24× [1.15, 1.34] при цели 3×; в прогоне 220 отказов 429, харнесс исправлен. Калибровка судьи выполнена: ни один класс не допущен (κ 0.32 / 0.53) |
| 11 CLI/API | ✅ | — (RSS в простое 9.3 MiB при цели < 15 МБ; регрессионный тест 11 MiB; PHASE-11 §5) |
| 12 Desktop | ✅ ⚠️ | окно Tauri на Windows/macOS вручную не открывалось (сборка и тесты sidecar на трёх ОС — в CI). UI на дизайн-системе StudentHub (`desktop/DESIGN_RULES.md`) |
| 14 Production | ⚠️ частично | сделано: пакеты CLI (tar.gz/zip, deb/rpm x86_64 и arm64, systemd user unit), Desktop (deb/rpm/AppImage, NSIS/MSI, dmg), SBOM, `SHA256SUMS`, workflow `Release` (черновик по тегу). Не сделано: подпись (нужны сертификаты владельца, `docs/release/SIGNING.md`), soak 24 ч, гейты на реальном железе A–C |

## Фазы

### Phase 0 — Research ✅ (выполнена 2026-11-30, подтверждена 2026-12-02)
- **Результат:**
  - [RESEARCH](RESEARCH.md), [ARCHITECTURE](ARCHITECTURE.md),
    [TECHNICAL_DECISIONS](TECHNICAL_DECISIONS.md),
    [PERFORMANCE_STRATEGY](PERFORMANCE_STRATEGY.md), [BENCHMARK_PLAN](BENCHMARK_PLAN.md),
    этот файл, [RISKS](RISKS.md);
  - измерительный спайк `research/phase0-spike/`: 12 GGUF-моделей × профили A1/A/B,
    пилот качества, бенчмарк эмбеддеров.
- **Выход:** подтверждение владельцем и ответы на открытые вопросы (ниже).

### Phase 1 — Core Foundation
- **Цели:**
  - cargo workspace;
  - `nano-core` — типы, трейты, ошибки, `Budget`; разделение Model / Runtime / Backend /
    Provider; `ModelState`, `CompatibilityReport`, `DevicePreference`;
  - configuration: TOML, профили A1–D и ресурсные профили Low / Balanced / Performance /
    Custom ([TD-024](TECHNICAL_DECISIONS.md#td-024)), env-переопределения, валидация
    (небезопасный bind API отклоняется);
  - `nano-resources` — обнаружение ресурсов с учётом cgroup, физические ядра, SIMD,
    **обнаружение GPU/VRAM** ([TD-022](TECHNICAL_DECISIONS.md#td-022)), мониторинг;
  - logging (`tracing`);
  - бинарник `jafari-nano` ([TD-025](TECHNICAL_DECISIONS.md#td-025)) с `info`,
    `version`, `config show|validate`, `doctor`, `hardware` (окружение, SIMD,
    cgroup-лимиты, физические ядра, GPU); `--json` и коды выхода;
  - CI: fmt, clippy `-D warnings`, test, cargo-deny.
- **Критерии выхода:**
  - unit- и интеграционные тесты зелёные;
  - `doctor` корректно определяет лимиты внутри Docker-контейнера профиля A — это
    интеграционный тест;
  - RSS простаивающего бинарника и размер бинарника измерены и записаны (цель: RSS
    < 15 MB);
  - зависимости обоснованы в TECHNICAL_DECISIONS.

### Phase 2 — Benchmark Foundation (+ каркас качества)
- **Цели:**
  - `nano-bench`: сценарии `micro`, `runtime`, `service`, `cold-start`;
  - Resource Monitor (cgroup, `/proc`), сэмплер RAM 10 Гц;
  - JSON schema v1, `benchmark compare` с полосами шума;
  - каркас quality-раннера и стартовые наборы;
  - **baseline B-0 и B-runtime** для профилей A и B.
- **Критерии выхода:**
  - сэмплер памяти сверен с известной аллокацией (±5 %);
  - повторный прогон на тихом стенде даёт CV < 5 %;
  - B-0 записан с качеством и стоимостью.

### Phase 3 — Algorithmic Engine
- **Цели:**
  - `nano-algo`: arith (точная), datetime RU/EN, units, json (parse, schema, transform),
    text-transform, extract (email, телефоны, URL, числа, даты);
  - детерминированные валидаторы;
  - контракт `NotApplicable`.
- **Критерии выхода:**
  - ≥ 99.5 % на test-наборе (≥ 500 задач) среди случаев, где движок дал ответ;
  - явная доля `NotApplicable`;
  - **0 неверных ответов на наборе ловушек**;
  - p99 < 1 ms на Profile A;
  - фаззинг парсеров ≥ 10 мин на цель без паник.

### Phase 4 — Nano Router
- **Цели:**
  - детекторы и обученный лёгкий классификатор (Python → веса → инференс в Rust);
  - таксономия классов;
  - каркас политики;
  - маршруты ALGORITHMIC, SPECIALIST, RETRIEVAL, NEURAL, HYBRID (как решения).
- **Критерии выхода:**
  - точность маршрутизации ≥ 95 % на test (≥ 1000 RU/EN);
  - **ложные ALGORITHMIC ≤ 0.5 %**;
  - p99 маршрутизации < 1 ms на Profile A;
  - размер модели классификатора ≤ 10 MB.

### Phase 5 — Inference Engine
- **Цели:**
  - `nano-infer`: `InferenceBackend`, `LlamaServerBackend` (супервизор, явные флаги,
    API key), `OpenAiCompatBackend` для Ollama, внешнего llama-server и удалённых API
    ([TD-023](TECHNICAL_DECISIONS.md#td-023)), `MockBackend` для тестов;
  - capability detection backend'ов;
  - Model Registry (sha256, лицензии, footprint, чтение метаданных GGUF);
  - Model Manager: состояния модели, общий экземпляр для всех клиентов, LRU, выгрузка
    по простою;
  - Loader с проверкой бюджета (admission до старта процесса); Compatibility Report;
  - GPU: выбор устройства и частичный offload по бюджету VRAM (проверка на железе —
    когда будет GPU);
  - стриминг, отмена, таймауты, выгрузка;
  - Tokenizer через backend.
- **Критерии выхода:**
  - накладные расходы против llama-bench ≤ 5 % по decode;
  - отмена останавливает генерацию < 100 ms (освобождается CPU, а не только поток);
  - загрузка сверх бюджета отклоняется до старта;
  - числа совпадают со спайком Phase 0 (±10 %);
  - контрактные тесты backend.

### Phase 6 — Adaptive Compute
- **Цели:**
  - политика с таблицами качества и стоимости;
  - режимы Fast / Standard / Deep;
  - эскалация по валидации;
  - downgrade под давлением ресурсов;
  - `nano-engine`: оркестратор (normalize → cache → router → plan → execute → validate →
    escalate), очередь с ограничением, единый экземпляр движка.
- **Критерии выхода:**
  - бенчмарк `modes` показывает измеримые различия: Fast — меньшие латентность и CPU,
    Deep — большее качество на сложном срезе;
  - на Jafari Mix пайплайн сравнён с B-0 по продуктовой гипотезе.

### Phase 7 — Knowledge Engine
- **Цели:**
  - ingestion: txt, md, html, pdf (подпроцесс), docx; лимиты размера; дубликаты;
  - chunking с источниками;
  - FTS5 + RU/EN-стемминг;
  - int8-векторы;
  - RRF;
  - сборка контекста.
- **Критерии выхода:**
  - Recall@5 / MRR@10 на собственном наборе и MIRACL-ru-подмножестве не ниже
    зафиксированного порога;
  - RAM в бюджете Profile A;
  - выбор эмбеддера ([TD-005](TECHNICAL_DECISIONS.md#td-005)) подтверждён измерением.

### Phase 8 — Memory and Cache
- **Цели:**
  - память: запрос → сессия → summary → факты → ссылки на знания; TTL, лимиты, очистка,
    компрессия; изоляция по `TenantId`/`SessionId`; отключаемость;
  - кэш: exact, prompt (слоты backend), retrieval, computation, semantic с guard'ами;
  - статистика.
- **Критерии выхода:**
  - ложные попадания semantic cache ≤ 1 % (верхняя граница CI) на наборе ловушек;
  - лимиты соблюдаются под нагрузкой;
  - нет роста RSS за 1000 запросов.

### Phase 9 — Optimization
- **Цели:**
  - `nano-optimize`: рекомендации по потокам, контексту, квантизации (вкл. KV q8_0),
    repack, выбору модели, cache-ram;
  - прогоны на реальном железе (VPS, ARM SBC).
- **Критерии выхода:**
  - каждая рекомендация подтверждена A/B-измерением;
  - автоприменение (если включено) — с журналом и откатом.

### Phase 10 — Quality Evaluation
- **Цели:**
  - полные наборы по всем категориям [BENCHMARK_PLAN §8](BENCHMARK_PLAN.md);
  - LLM-судья с калибровкой;
  - регрессионные гейты в CI;
  - отчёты.
- **Критерии выхода:**
  - продуктовая гипотеза подтверждена или опровергнута с числами;
  - гейты работают.

### Phase 11 — CLI and API
- **Цели:**
  - все команды CLI из ТЗ (models, runtimes, chat, run, serve, stop, status, benchmark,
    knowledge, cache, memory, logs, diagnose);
  - `serve`: API v1 ([TD-026](TECHNICAL_DECISIONS.md#td-026)) — `/health`, `/ready`,
    `/metrics`, OpenAI-совместимые `/v1/*`, нативный `/api/v1/*`, jobs, SSE, отмена;
  - auth (API keys), rate limit, лимиты размера, таймауты, graceful shutdown, OpenAPI;
  - SDK Rust / TypeScript / Python и примеры ([TD-028](TECHNICAL_DECISIONS.md#td-028));
  - примеры интеграций экосистемы ([TD-029](TECHNICAL_DECISIONS.md#td-029));
  - systemd unit для Linux-сервиса.
- **Критерии выхода:**
  - e2e-тесты API;
  - по умолчанию API недоступен снаружи (тест);
  - документация сгенерирована и проверена.

### Phase 12 — Desktop
- **Цели:** Tauri 2 + React/TS — Dashboard, Playground, Models, Runtimes, Hardware,
  Benchmark, Knowledge, Memory, Router, API, Settings (ТЗ-2 §10); клиент API (TS SDK);
  демон как sidecar. Раздел без реальных данных показывает пустое состояние, а не
  фиктивные цифры.
- **Критерии выхода:**
  - Core работает без Desktop;
  - Desktop не грузит модели сам.

### Phase 13 — Experimental Model
- **Цели:** гипотезы H1–H6 из [RESEARCH §8](RESEARCH.md):
  - собственный токенизатор;
  - гибридный блок;
  - lookup-память;
  - self-speculation;
  - in-cache loop;
  - low-bit QAT.
  Плюс узкие специалисты (маршрутизация, extraction). Лаборатория воспроизводимых
  экспериментов.
- **Критерии выхода:** по каждой гипотезе — результат против baseline с решением
  go / no-go.
- **Зависимость:** решение владельца о бюджете GPU (R-31).

### Phase 14 — Production
- **Цели:**
  - упаковка: Linux tar / deb / AppImage, Windows, macOS;
  - подпись, SBOM, security review;
  - стабильность (soak-тест 24 ч);
  - документация, релиз.
- **Критерии выхода:** чек-лист релиза; все гейты качества и производительности зелёные
  на реальном железе профилей A–C.

## План волн (фазы 1–12, TD-030)

Зависимости: всё зависит от контрактов `nano-core`; Router (Ф4) использует детекторы
Ф3 и mock-backend Ф5; Adaptive Compute и оркестратор (Ф6) — Ф4 + Ф5; API (Ф11) — движок;
Desktop (Ф12) — API.

| Волна | Содержание | Параллельно |
|---|---|---|
| 0 | Контракты `nano-core`, workspace (координатор) | — |
| 1 | Ф1 (`nano-resources`, `jafari-nano`, CI) · Ф2 (`nano-bench`, наборы, B-0) · Ф3 (`nano-algo`) · Ф5 (`nano-infer`) | 4 агента |
| 2 | Ф4 + Ф6 (`nano-router`, `nano-engine`) · Ф7 (`nano-knowledge`, эмбеддер) · Ф8 (`nano-memory`) | 3 агента |
| 3 | Ф11 (`nano-api`, CLI, SDK) · Ф9 (`nano-optimize`) · Ф10 (полные наборы, гейты) | 3 агента |
| 4 | Ф12 (Desktop) | 1–2 агента |
| Финал | Полный прогон проверок, официальные бенчмарки в тихом окне, security-проверки, отчёт | координатор |

После каждой волны координатор интегрирует изменения и прогоняет все проверки workspace
([TD-021](TECHNICAL_DECISIONS.md#td-021)).

## Открытые вопросы к владельцу

Закрыты 2026-12-02: хостинг — публичный GitHub; приоритет ОС — Linux → Windows → macOS;
уточнения порядка 1–3 приняты. Остальные вопросы не блокируют фазы 1–12.


1. **Лицензия проекта** и **хостинг репозитория.** Публичный ли он, как Jafari Nexus
   на github `startupjafari`?
2. **Языки.** RU + EN подтверждены ТЗ. Нужен ли **казахский**? Это сильно влияет на
   выбор моделей и токенизатора.
3. **Основные сценарии использования** для весов Jafari Mix: чат-ассистент, вопросы по
   документам, извлечение данных, автоматизация.
4. ~~**Приоритет ОС.**~~ Решено: Linux → Windows → macOS (ТЗ-2 §19).
5. **Лицензии моделей.** Допустимы ли опциональные модели под LFM Open License и Gemma
   ToU, или только Apache-2.0/MIT?
6. **Реальное железо Profile A/B** для проверки до релиза: VPS, Raspberry Pi, старый
   ноутбук.
7. **Бюджет на аренду GPU** для Phase 13. Ориентиры — в [RESEARCH §8](RESEARCH.md).
8. **Стенд бенчмарков.** Можно ли на время официальных замеров останавливать фоновые
   контейнеры других проектов, или нужен выделенный runner?
