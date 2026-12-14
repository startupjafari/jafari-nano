# Jafari Nano

**Lightweight Adaptive Intelligence Engine** — *Maximum intelligence. Minimum resources.*

Локальный CPU-first AI-движок. Каждый запрос решается самым дешёвым путём, дающим
достаточное качество:
1. детерминированные алгоритмы;
2. узкие модели-специалисты;
3. локальный поиск по знаниям;
4. компактные языковые модели — только там, где они действительно нужны.

Главная метрика — качество на единицу ресурса (CPU, RAM, латентность), а не tokens/s.

> **Статус: фазы 1–12 реализованы, релиза нет (v0.1.0-dev).**
>
> - Движок, CLI, HTTP API, Desktop и SDK работают на Linux x86_64 (CPU). Это
>   проверено тестами, в том числе на реальном llama-server.
> - Продуктовая гипотеза (≥ 3× меньше CPU-секунд на верный ответ, чем у одной модели
>   B-0, при качестве не ниже) **пока не подтверждена**: на шумном стенде получено
>   1.8–2.1× ([PHASE-6 §3.2](docs/phases/PHASE-6.md)).
> - GPU, Windows и macOS **не проверены на железе**.
> - Полный статус, замеры и ограничения — в [итоговом отчёте](docs/REPORT.md).

## Быстрый старт (Linux x86_64)

Нужен Rust 1.100 (`rust-toolchain.toml` поставит его сам).

```bash
cargo build --release -p jafari-nano
target/release/jafari-nano doctor        # железо, лимиты cgroup, профиль, рантайм
```

Рантайм — официальная CPU-сборка llama.cpp **b12859** (TD-002). Nano запускает её как
дочерний процесс `llama-server`:

```bash
mkdir -p ~/.local/share/jafari-nano/runtimes && cd ~/.local/share/jafari-nano/runtimes
curl -LO https://github.com/ggml-org/llama.cpp/releases/download/b12859/llama-b12859-bin-ubuntu-x64.tar.gz
mkdir llama-b12859 && tar -xzf llama-b12859-bin-ubuntu-x64.tar.gz -C llama-b12859
```

Модель — любой GGUF, например Qwen3.5-0.8B Q4_K_M для профилей A/B:

```bash
jafari-nano models add ~/Downloads/Qwen3.5-0.8B-Q4_K_M.gguf --tier small
jafari-nano run "Сколько будет 17% от 2450?"   # ответит Algorithmic Engine, без модели
jafari-nano chat                              # стриминг, Ctrl-C отменяет ответ
jafari-nano serve                             # HTTP API на 127.0.0.1 (один daemon на data dir)
```

Каждый ответ объясняет свой путь: маршрут, исполнитель, модель, эскалации и измеренные
CPU-мс (`--json` или поле `nano` в ответе API).

## Что внутри

| Компонент | Crate / каталог |
|---|---|
| Доменные типы, бюджеты, конфиг, трейты | `crates/nano-core` |
| Обнаружение ресурсов (cgroup v1/v2, топология, SIMD, GPU) | `crates/nano-resources` |
| Algorithmic Engine: арифметика, даты, единицы, JSON, regex, текст, валидаторы | `crates/nano-algo` |
| Router (детекторы + n-граммный классификатор) и Adaptive Compute | `crates/nano-router` |
| Inference: llama-server, OpenAI-совместимые backend'ы, Registry, Model Manager | `crates/nano-infer` |
| Статический эмбеддер (model2vec) | `crates/nano-specialist` |
| Knowledge: ингест txt/md/html/docx/pdf, FTS5 + векторы, гибридный поиск, RAG | `crates/nano-knowledge` |
| Memory и Cache (exact, prompt, retrieval, computation, semantic с guard'ами) | `crates/nano-memory` |
| Оркестратор: normalize → cache → route → plan → execute → validate → escalate | `crates/nano-engine` |
| Optimization: рекомендации по замерам, autotune, overlay с журналом и откатом | `crates/nano-optimize` |
| Benchmark и оценка качества (Jafari Mix, B-0, гейты, судья) | `crates/nano-bench`, `datasets/` |
| HTTP API v1 (OpenAI-совместимый `/v1` + `/api/v1`, SSE, jobs, ключи, метрики) | `crates/nano-api`, [docs/api](docs/api/README.md) |
| CLI и daemon | `crates/jafari-nano` |
| SDK: Rust / TypeScript / Python | `crates/nano-client`, `sdk/typescript`, `sdk/python` |
| Desktop (Tauri 2 + React) | `desktop/` |
| Примеры интеграций (Storage, Terminal, StudentHub, Charts) | `examples/` |

## Проверки

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo deny check
# тесты на реальном llama-server (иначе они пропускаются):
NANO_TEST_LLAMA_DIR=~/.local/share/jafari-nano/runtimes/llama-b12859/llama-b12859 \
NANO_TEST_MODELS_DIR=~/models cargo test --workspace --all-features -- --test-threads=1
```

Desktop: `cd desktop && pnpm install && pnpm typecheck && pnpm lint && pnpm test && pnpm e2e`.

## Документация

| Документ | О чём |
|---|---|
| [docs/REPORT.md](docs/REPORT.md) | Итоговый отчёт по фазам 1–12: что сделано, замеры, что не проверено |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Компоненты, маршруты, жизненный цикл запроса, интерфейсы, процессная модель |
| [docs/TECHNICAL_DECISIONS.md](docs/TECHNICAL_DECISIONS.md) | Решения TD-001…044 (`docs/DECISIONS.md` из ТЗ-2 — этот файл) |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Фазы 0–14 с критериями выхода |
| [docs/phases/](docs/phases) | Отчёты фаз 1–12: критерии выхода, замеры, ограничения |
| [docs/BENCHMARK_PLAN.md](docs/BENCHMARK_PLAN.md) | Метрики, профили, протокол, baseline, оценка качества |
| [docs/quality/](docs/quality/README.md) | Jafari Mix, судья, гейты, гипотеза |
| [docs/api/](docs/api/README.md) | OpenAPI, запуск как сервиса |
| [docs/RISKS.md](docs/RISKS.md) | Реестр рисков |
| [docs/GAP_ANALYSIS.md](docs/GAP_ANALYSIS.md) | Требования ТЗ-2 против состояния проекта |
| [docs/RESEARCH.md](docs/RESEARCH.md), [docs/PERFORMANCE_STRATEGY.md](docs/PERFORMANCE_STRATEGY.md) | Исследование Phase 0 и стратегии экономии ресурсов |
| [research/phase0-spike/](research/phase0-spike/README.md) | Измерительный стенд Phase 0 и [результаты](research/phase0-spike/RESULTS.md) |

## Лицензия

© 2026 Mehman Jafari. Лицензия не выбрана (см. [TD-020](docs/TECHNICAL_DECISIONS.md#td-020)).
До выбора все права защищены.
