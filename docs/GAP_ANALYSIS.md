# Jafari Nano — анализ расхождений (master prompt 2026-12-02 ↔ архитектура Phase 0)

- Дата: 2026-12-02. Источник требований — master prompt владельца (далее «ТЗ-2», §1–28).
- Базис сравнения — документы Phase 0: [ARCHITECTURE](ARCHITECTURE.md),
  [TECHNICAL_DECISIONS](TECHNICAL_DECISIONS.md), [ROADMAP](ROADMAP.md),
  [BENCHMARK_PLAN](BENCHMARK_PLAN.md), [RISKS](RISKS.md).
- ТЗ-2 ссылается на `docs/DECISIONS.md`. В проекте эту роль выполняет
  [TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md). Второй файл решений не создаётся,
  чтобы не было двух источников правды. Новые решения — TD-021 и далее.
- Решение владельца 2026-12-02: фазы 1–12 выполняются подряд параллельными агентами, без
  остановки на подтверждение после каждой ([TD-030](TECHNICAL_DECISIONS.md#td-030)).
  Критерии выхода фаз сохраняются, их статус фиксируется в `docs/phases/PHASE-N.md`.

Обозначения: ✅ — уже предусмотрено Phase 0; ➕ — дополнено сейчас; ⚠️ — конфликт, решён
отдельным TD.

## 1. Архитектурные принципы (ТЗ-2 §1–2)

| Требование | Текущее состояние (Phase 0) | Что меняется | Фаза |
|---|---|---|---|
| CPU-only как основа | ✅ CPU-first, TD-002/014 | — | 1–5 |
| Автоиспользование GPU, обнаружение, VRAM, частичный offload, fallback, принудительный выбор | Не описано: в Phase 0 GPU встречался только в Phase 13 (обучение) | ➕ [TD-022](TECHNICAL_DECISIONS.md#td-022): обнаружение в `nano-resources`; offload через GPU-сборки llama.cpp (`-ngl` по бюджету VRAM); `DevicePreference` (auto/cpu/gpu:N) в `nano-core`; без своих CUDA-ядер; заявлять поддержку только после тестов на железе | 1 (обнаружение), 5 (offload) |
| Расширяемые GPU-backend'ы (CUDA, AMD, Metal) | Нет | ➕ Через варианты сборок рантайма. Выбор — capability detection backend'а. Ядро не зависит от производителя | 5, 9, 14 |
| Профили Low Resource / Balanced / Performance / Custom | Были только профили железа A–D | ➕ [TD-024](TECHNICAL_DECISIONS.md#td-024): политика `ResourceProfile` поверх класса устройства; реальные лимиты в `nano_core::profile` | 1 |
| Profile A1 (1 vCPU / 2 GB) | ✅ Был в BENCHMARK_PLAN §2, в коде не было | ➕ `HardwareProfile::A1` | 1 |
| Ultra-lightweight: lazy load, unload, bounded queues, потоки, без лишних процессов | ✅ ARCHITECTURE §9, PERFORMANCE_STRATEGY | Лимиты стали полями `ProfileLimits` (очередь, параллелизм, модели, контекст, cache-ram) | 1, 5, 6 |
| Model-agnostic, разделение Model / Runtime / Backend / Provider / Router | Частично: трейт `InferenceBackend`, Registry | ➕ Явная терминология в `nano_core::model`; Provider = удалённый endpoint за backend'ом | 1, 5 |
| Ollama, внешний llama-server, OpenAI-compatible API | Нет: был только llama-server-подпроцесс и FFI позже | ➕ [TD-023](TECHNICAL_DECISIONS.md#td-023): `OpenAiCompatBackend` (Ollama `/v1`, внешний llama-server, удалённые API); remote выключен по умолчанию | 5 |
| Capability detection для backend'ов | Нет | ➕ `BackendCapabilities` + `Capability` в `nano-core` | 5 |
| Единое ядро для Desktop / CLI / API, один экземпляр модели | ✅ TD-007 (демон + клиенты) | — | 5, 11, 12 |

## 2. Router и Adaptive Compute (ТЗ-2 §3–4)

| Требование | Текущее состояние | Что меняется | Фаза |
|---|---|---|---|
| Маршруты CACHE / ALGORITHMIC / SPECIALIST / RETRIEVAL / NEURAL / HYBRID | ✅ ARCHITECTURE §5 | `RouteKind` в `nano-core` | 4 |
| Без LLM в маршрутизации, без «самой большой модели» по умолчанию | ✅ TD-016 | — | 4 |
| Учёт загрузки, памяти, сложности, бюджета, задержки, качества прошлых результатов | ✅ Таблицы качества и стоимости, `ResourceSnapshot`, `Budget` | Поле `complexity` и альтернативы в `RouteDecision` | 4, 6 |
| Объяснимость решений | Частично (provenance) | ➕ `RouteDecision.reasons/decided_by/alternatives`, история решений для Router UI/API | 4, 11, 12 |
| Fast / Standard / Deep с измеримыми лимитами | ✅ ARCHITECTURE §6.6 | Лимиты зашиты в `Budget::for_mode`, клиент может только сузить бюджет | 1, 6 |
| Автоснижение нагрузки при нехватке ресурсов | ✅ downgrade, `degraded` | — | 6 |

## 3. Model Manager, Performance, Knowledge, Memory, Cache (ТЗ-2 §5–9)

| Требование | Текущее состояние | Что меняется | Фаза |
|---|---|---|---|
| Добавление, удаление, импорт, загрузка из источника, sha256, лицензии, архитектура, квантизация, контекст | ✅ Registry (ARCHITECTURE §6.7) | ➕ Чтение GGUF-метаданных в Rust с проверкой границ | 5 |
| Состояния модели (Not Installed … Error) | Нет | ➕ `ModelState` в `nano-core` | 5 |
| Model Compatibility Report | Нет | ➕ `CompatibilityReport` в `nano-core` | 5 |
| Подключение внешнего inference server и удалённого API | Нет | ➕ TD-023 | 5 |
| Метрики TTFT, t/s, CPU time, RAM/VRAM peak, cold/warm, энергия | ✅ BENCHMARK_PLAN §3 (кроме VRAM и энергии) | ➕ VRAM peak — при наличии GPU; энергия — только при надёжном источнике (RAPL), иначе «не измерено» | 2, 9 |
| Prefix/prompt cache, exact, semantic с защитой от ложных совпадений | ✅ TD-017, ARCHITECTURE §6.9 | — | 8 |
| Knowledge: TXT/MD/HTML/PDF/DOCX, FTS, векторы, hybrid, rerank, цитаты, дубликаты, лимиты, prompt injection | ✅ ARCHITECTURE §6.9 | ➕ Проверка дубликатов (хеш контента), лимиты размера в `KnowledgeConfig` | 7 |
| Memory: request / session / summary / facts / knowledge refs, TTL, изоляция пользователей | ✅ (кроме изоляции) | ➕ `TenantId` + `SessionId` — граница изоляции; `MemoryConfig` | 8 |

## 4. Интерфейсы (ТЗ-2 §10–12)

| Требование | Текущее состояние | Что меняется | Фаза |
|---|---|---|---|
| Desktop: 11 разделов (Dashboard … Settings) | ✅ Tauri 2 + React (TD-010), разделов было 8 | ➕ Добавлены разделы Runtimes, Hardware, Router, API. Раздел без реальных данных показывает честное пустое состояние, а не фиктивные цифры | 12 |
| CLI-команды вида `nano info …` | ⚠️ Бинарник по TD-009 — `jafari-nano` | ⚠️ [TD-025](TECHNICAL_DECISIONS.md#td-025): имя остаётся `jafari-nano`, потому что `nano` конфликтует с редактором GNU nano. Набор команд из ТЗ-2 §11 реализуется 1:1 под этим именем | 1, 11 |
| HTTP API: `/health`, `/ready`, `/metrics`, `/v1/*`, `/api/v1/*`, jobs | Частично (TD-008: `/api/*`, `/v1/chat/completions`, `/v1/models`) | ⚠️ [TD-026](TECHNICAL_DECISIONS.md#td-026): версионированный `/api/v1/*`, `/v1/completions`, `/v1/embeddings`, jobs API, Prometheus `/metrics`. Endpoint без реальной функциональности не публикуется | 11 |
| Auth, API keys, rate limit, size limits, OpenAPI, graceful shutdown, 127.0.0.1 | ✅ TD-008, проверка в `ApiConfig::validate` | Небезопасный bind отклоняется при загрузке конфига (уже в коде) | 1, 11 |

## 5. Plugins, DX, экосистема (ТЗ-2 §13–15)

| Требование | Текущее состояние | Что меняется | Фаза |
|---|---|---|---|
| Plugin System (backend, provider, embedder, reranker, parser, specialist, tool, storage, monitoring) | Нет | ➕ [TD-027](TECHNICAL_DECISIONS.md#td-027): сейчас — внутренние точки расширения (трейты) и внешние backend'ы по HTTP. Динамическая загрузка недоверенного кода в ядро запрещена. Полноценный plugin API — после двух реальных сценариев (ТЗ-2 §13) | 5, 11; далее по сценариям |
| SDK Rust / TypeScript / Python, OpenAPI, примеры | Нет | ➕ [TD-028](TECHNICAL_DECISIONS.md#td-028): тонкие клиенты поверх OpenAPI; TS SDK использует Desktop | 11 |
| Интеграции: Storage, Terminal, StudentHub, Charts | Нет | ➕ [TD-029](TECHNICAL_DECISIONS.md#td-029): только через HTTP API, без зависимостей в коде; для StudentHub — очередь и несколько worker-инстансов | 11 |

## 6. Resource Manager, Security, Benchmark, ОС (ТЗ-2 §16–19)

| Требование | Текущее состояние | Что меняется | Фаза |
|---|---|---|---|
| Resource Manager: проверка до загрузки, отклонение, предупреждения, очередь, выгрузка по политике | Частично (Resource Monitor + Loader) | ➕ Обнаружение и мониторинг — `nano-resources`; admission — в Model Manager (Phase 5); политика и downgrade — в Phase 6 | 1, 5, 6 |
| Бюджет Profile A ≤ 1.4 GB | ✅ BENCHMARK_PLAN §2 | `ProfileLimits.ram_budget_mb = 1400` | 1 |
| Security: sha256, источники, лицензии, auth, path traversal, секреты, права файлов, аудит зависимостей | ✅ ARCHITECTURE §10, TD-019 | ➕ Ключи удалённых провайдеров — только через env (`api_key_env`), не в конфиге | 1, 5, 7, 11, 14 |
| Benchmark & Quality: B-0, Jafari Mix, гипотеза ≥ 3× CPU-s на правильный ответ, noisy-пометки | ✅ BENCHMARK_PLAN | Каркас качества и B-0 перенесены в Phase 2 (уточнения 1–2 приняты) | 2, 6, 10 |
| Приоритет ОС Linux → Windows → macOS | Открытый вопрос №4 | ✅ Закрыт ТЗ-2 §19 | 1, 14 |
| Пакеты tar.gz / deb / AppImage / Windows / macOS, подпись, SBOM, обновления | ✅ Phase 14 | — | 14 (вне текущего прогона) |

## 7. Процесс (ТЗ-2 §21–24)

| Требование | Текущее состояние | Что меняется | Фаза |
|---|---|---|---|
| Не создавать второй roadmap | — | Обновлён существующий [ROADMAP](ROADMAP.md) | — |
| Параллельные агенты с координатором, общие контракты меняет только координатор | Нет | ➕ [TD-021](TECHNICAL_DECISIONS.md#td-021): `nano-core` принадлежит координатору; у каждого агента свой crate и свой префикс таблиц SQLite; отчёты фаз в `docs/phases/` | все |
| Полный цикл исправлений до зелёного состояния, честные пропуски | — | Интеграция после каждой волны: fmt, clippy `-D warnings`, test, deny по всему workspace | все |
