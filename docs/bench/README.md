# Бенчмарки: как запускать

Инструмент: `crates/nano-bench` (библиотека + бинарник `nano-bench`; позже встраивается как
`jafari-nano benchmark …` через `nano_bench::cli::BenchCommand`). Методика и определения
метрик нормативны в [BENCHMARK_PLAN](../BENCHMARK_PLAN.md); формат результата:
[schema-v1.json](schema-v1.json); итоги фазы: [PHASE-2](../phases/PHASE-2.md).

## Официальные baseline (одна команда)

```bash
crates/nano-bench/scripts/official-baselines.sh            # профили A и B
PROFILES="A1 A B" crates/nano-bench/scripts/official-baselines.sh
```

Сначала скрипт проверяет стенд: при `loadavg(1m)` ≥ 0.5 он не запускается. `FORCE=1` снимает эту проверку, но результаты тогда будут помечены `noisy`.

Для каждого профиля, внутри Docker с лимитами профиля, выполняется:

| Шаг | Что измеряется |
|---|---|
| `runtime` ×2 | B-runtime: pp/tg/TTFT через llama-server и llama-bench, затем второй прогон для проверки CV |
| `service` | короткий и длинный запрос, стриминг |
| `cold-start --repeats 3` | чередование холодного и тёплого старта |
| `quality --split dev --split test` | **B-0**: одна модель на всё, без роутера и кэша |
| `compare run1 run2` | повторяемость |

Результаты складываются в `target/nano-bench/official-<UTC>/`. Там лежат JSON и сырые логи llama-server, а в `compare-runtime-<P>.txt` записан итог сравнения.

Нужно:

- Docker;
- `~/.cache/jafari-nano/runtimes/llama-b12859/llama-b12859/{llama-server,llama-bench}`;
- модели B-0 в `~/.cache/jafari-nano/models/`: A1/A — `Qwen3.5-0.8B-Q4_K_M.gguf`, B — `Qwen3.5-2B-Q4_K_M.gguf`.

Пути переопределяются переменными `JN_HOME`, `JN_RUNTIME_DIR` и `JN_MODELS_DIR`.

## Отдельные сценарии

На хосте:

```bash
nano-bench micro                                   # p50/p95/p99 горячих путей
nano-bench runtime --model Qwen3.5-0.8B-Q4_K_M.gguf
nano-bench service --endpoint http://127.0.0.1:8080 --api-key …   # внешний endpoint
nano-bench quality --split dev --limit-per-class 5
nano-bench sample --out r.json -- <команда …>      # 10 Гц сэмплер для любого процесса
```

В профиле (Docker, лимиты берутся из `nano-bench profiles`):

```bash
crates/nano-bench/scripts/profile-run.sh B quality --split dev
crates/nano-bench/scripts/profile-run.sh A runtime --label run1
```

Анализ:

```bash
nano-bench show <result.json>
nano-bench compare <baseline.json> <candidate.json> [--fail-on-regression] [--json]
nano-bench rescore <quality-result.json>           # перепроверить сохранённые ответы текущим чекером
nano-bench dataset validate datasets/quality
nano-bench env                                      # окружение + текущий шум
```

## Профили (эмуляция, TD-018)

| Профиль | cpuset | RAM (= swap) | потоки (TD-014) | ctx | модель B-0 |
|---|---|---|---|---|---|
| A1 | `0` | 2 GiB | 1 | 2048 | Qwen3.5-0.8B Q4_K_M |
| A | `0,2` (два физических ядра) | 2 GiB | 2 | 2048 | Qwen3.5-0.8B Q4_K_M |
| B | `0-3` | 4 GiB | 2 | 4096 | Qwen3.5-2B Q4_K_M |

Эмуляция ограничивает ядра и объём памяти, но **не пропускную способность памяти и не кэш L3**. Поэтому скорость в профиле — оценка сверху для слабого железа.

## Правила, которые применяет инструмент

- **llama-server** запускается со всеми флагами явно (TD-015): `-t -tb -c -np 1 --cache-ram 0 -fit off --no-webui --reasoning off --no-repack`. Порт берётся свободный, API-ключ генерируется случайно. Точный список аргументов (ключ замаскирован) пишется в `runtime.args`.
- **Повторы.** Один прогрев, затем 5 повторов. Пока CV ключевых метрик > 5 %, добавляются повторы, но не больше 10. Если CV так и не опустился ниже 5 %, метрика помечается `noisy`.
- **Шум стенда.** До и после каждого прогона записываются `loadavg` и топ процессов. Если `loadavg(1m)` ≥ 0.5, у результата ставится `noisy: true` с причиной.
- **CPU** считается как utime+stime дерева процессов сервера. Если cgroup выделенный, CPU из cgroup пишется рядом для сверки.
- **RAM** записывается в двух видах. Первый — Σ RSS по дереву процессов (10 Гц) и Σ VmHWM. Второй — cgroup `memory.peak`, только если cgroup выделенный: в `cgroup.procs` нет посторонних процессов.
  - Страницы файла модели, уже лежащие в page cache, cgroup контейнеру **не начисляются**: они начислены тому, кто их прочитал первым. Поэтому основной показатель пиковой RAM — VmHWM, а `memory.peak` даёт нижнюю оценку. В холодном старте page cache сбрасывается, и тогда страницы начисляются контейнеру.
- **Сравнение.** Метрика считается изменившейся, только если выполнены оба условия:
  - |Δ медиан| > max(3 %, 2 × max CV);
  - 95 % bootstrap-CI разности медиан (5000 итераций, фиксированный seed) не содержит 0.

  Если на любой стороне меньше 3 замеров, вердикт `InsufficientData`. Качество сравнивается интервалом Ньюкомба для разности долей. Разные профиль, сборка рантайма, sha256 модели или sha256 набора делают результаты несравнимыми: числа печатаются, но с предупреждением.

## Результаты в репозитории

`results/phase2-smoke/` — смоук-прогоны Phase 2 на **шумном** стенде (WSL2, 4 vCPU, параллельные сборки других агентов). Они демонстрируют работу инструмента, но не являются официальным baseline. Тест `crates/nano-bench/tests/schema.rs` проверяет каждый JSON в `results/` на соответствие схеме v1.
