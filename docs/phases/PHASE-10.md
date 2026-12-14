# Phase 10 — Quality Evaluation: отчёт

- Дата: 2026-12-02, ветка `feat/phases-1-12`.
- Объём (только эти пути):
  - `datasets/quality/**`, `datasets/README.md`, `datasets/gates.toml`;
  - `crates/nano-bench/**` — модули `gate`, `judge`, `hypothesis`, `sandbox`,
    расширения `dataset`/`checker`/`quality`/`cli`;
  - `.github/workflows/quality.yml`;
  - `docs/quality/**`, этот файл.

  `nano-core`, корневой `Cargo.toml` и crate других агентов не менялись. Запросы к
  ним — в §7.
- Стенд: Intel i5-12400 под WSL2, 4 vCPU, 11.7 GiB RAM, без GPU. llama.cpp b12859
  (CPU-only).
- Стенд не изолирован: параллельно работали сборки и бенчмарки других агентов,
  loadavg 6–10. **Все замеры этой фазы — smoke** с флагом `noisy`. Официальные прогоны
  нужно делать командами из [docs/quality/README.md](../quality/README.md) в тихое окно.

Методика, таблицы и команды: [docs/quality/README.md](../quality/README.md). Формат
наборов: [datasets/README.md](../../datasets/README.md).

## 1. Что сделано

### 1.1 Jafari Mix v1

4964 задачи по всем 19 `TaskClass`: 2757 dev, 2207 test, RU/EN поровну в каждом классе
и сплите. Минимум на класс — 68 (`search`), максимум — 350.

- test заморожен: `jafari-mix/test/MANIFEST.sha256`, команды
  `nano-bench dataset freeze|verify`, гейт `test-manifest` (R-06).
- 650 задач v0 сохранили id и ушли в dev: их test видели Phases 3–4.
- `doc_qa` (106) и `search` (68) ссылаются на `datasets/knowledge/corpus`. Поля
  `collection` и `sources` — контракт v1.1.
- Проверки `summarize` и `translate` усилены. Добавлены типы проверок `all_of`,
  `any_of`, `not_contains`, `length`, `lang`, `code_tests` (песочница bubblewrap).
- Сплит `traps` для `datasets/algo/traps.jsonl` (запрос Phase 3). На задаче
  `trap: true` отказ `NotApplicable` засчитывается.
- Эталоны получены независимо от Nano: генераторы на `Fraction`/`Decimal`,
  `datetime`, `json`; исполнение собственных сниппетов; ручное написание.
  Эталонные решения кода проходят свои тесты в песочнице. Все 4964 эталона проходят
  собственные проверки.

### 1.2 LLM-судья

`nano-bench judge calibrate|run`:

- модель Qwen3.5-4B, temperature 0, seed 42;
- ответ ограничен JSON-схемой: reasoning ≤ 240 символов, verdict, score;
- калибровка по ручной разметке dev, accuracy и κ Коэна по классам;
- класс допускается к судейству при κ ≥ 0.6, accuracy ≥ 0.8, n ≥ 20;
- оценки судьи отчитываются отдельно от программных.

### 1.3 Регрессионные гейты

`nano-bench gate` по версионируемому `datasets/gates.toml`:

- профили `ci` (7 гейтов без LLM) и `nightly` (+ `quality-baseline`, `nano-pipeline`);
- статусы pass / fail / error / pending / skipped, pending и skipped никогда не pass;
- timing-проверки на шумном хосте получают `skipped`;
- workflow `.github/workflows/quality.yml`.

### 1.4 Харнесс гипотезы

`nano-bench hypothesis`:

- B-0 и Nano через HTTP API (Fast / Standard / Deep) на одних задачах;
- по каждой ветке: accuracy с CI Уилсона, CPU-с на правильный ответ, пиковый RSS на
  запрос, p50/p95;
- парный бутстреп и вердикт `confirmed` / `refuted` / `inconclusive` / `pending` с
  флагом шума.

## 2. Критерии выхода

| Критерий / цель ROADMAP | Статус | Числа и причина |
|---|---|---|
| Полные наборы по категориям BENCHMARK_PLAN §8 | **выполнен** с оговорками | 19 классов, 4964 задачи, ≥ 68 на класс, test 2207 заморожен. Пробелы: многоходовые диалоги, публичные подмножества, F1/macro-F1 ([README §1.2](../quality/README.md)) |
| LLM-судья с калибровкой | **частично** | Судья реализован, 100 размеченных примеров summarize/translate. Калибровка выполнена 2026-12-14 (Qwen3.5-4B, §10.5): **ни один класс не допущен**. summarize: accuracy 0.66, κ 0.32; translate: accuracy 0.80, κ 0.53 (пороги: accuracy ≥ 0.8, κ ≥ 0.6). Судья строже разметки: 23 ложных fail против 4 ложных pass |
| Регрессионные гейты в CI | **выполнен** | 9 гейтов, профили ci/nightly. На GitHub (2026-12-14, §10.2): `ci --strict` с эмбеддером **7/7 pass** на каждом push/PR; `nightly` по расписанию и вручную — **8 pass, 1 pending** (`quality-baseline` 184/325 против 185/325, регрессий 0; `nano-pipeline` ждёт B-0 базу test) |
| Отчёты | **выполнен** | [docs/quality/README.md](../quality/README.md), этот файл, JSON гейтов |
| **Продуктовая гипотеза подтверждена или опровергнута с числами** | **выполнен: опровергнута** | Полный test, 2207 задач, hosted-раннер, `noisy` (§10.4a): accuracy Nano 63.3 % против 56.9 % у B-0 (Δ +6.4 п.п. [+4.5, +8.4]), CPU-с/правильный ниже в 1.24 раза [1.15, 1.34] при цели 3×. В прогоне 220 отказов HTTP 429, без них отношение 1.34 — вывод тот же; харнесс исправлен. Смоуки на 57/190/754 задачах (§10.4) согласуются. Оркестратор стоит за `serve` с Phase 11 (§10.1). Повтор на тихом стенде желателен для точного числа |
| Гейты работают | **выполнен** | `nano-bench gate --profile ci` отработал на стенде. Статусы pending/skipped не засчитываются как pass, `--strict` превращает их в провал |

## 3. Замеры

### 3.1 Наборы

- `nano-bench dataset validate datasets/quality datasets/algo`: 5966 задач, 0 ошибок,
  0 предупреждений.
  Эталоны всех 4964 задач Jafari Mix проходят свои проверки, включая 60 решений
  `code_tests` в песочнице bubblewrap.
- `nano-bench dataset verify`: 19/19 файлов test совпадают с `MANIFEST.sha256`.
- sha256 Jafari Mix v1: `5ffccefbc0c3f0d67e940a34700dcbb781f768f37aa56b4e6a6515e529393af9`.
- Пересчёт результатов Phase 2 на новом чекере (`rescore`): у 0.8B два вердикта
  стали неверными (57.5 % → 56.9 %), у 2B без изменений (69.8 %).

### 3.2 Гейты (`ci`, 2026-12-02 16:17–16:20 UTC, loadavg 9.0 → 8.3)

| Гейт | Статус по финальному `gates.toml` | Значения |
|---|---|---|
| dataset-integrity | pass | 0 ошибок, 19 классов, min 68 |
| test-manifest | pass | 19/19 |
| algo | pass | test 1.0 (0 неверных), ловушки 0 неверных, p99 0.141 мс |
| router | skipped (шум) | effective 0.9961, n 1296, ложный ALGORITHMIC 0.21 %, p99 4159 мкс при loadavg 10; strict 0.9336 |
| retrieval | pass | R@5 0.933, MRR@10 0.790 |
| semantic-cache-calibration | pass | UB95 0.978 % |
| semantic-cache-unit | pass | exit 0 |
| quality-baseline | не запускался | — |
| nano-pipeline | pending | нет бинаря с оркестратором и B-0 базы test |

`gate-ci.json` записан с промежуточным конфигом: router проверялся по strict accuracy и
получил fail. Таблица выше — те же числа по финальным правилам.

### 3.3 B-0

На test чисел нет (см. критерии). Есть смоук Phase 2 на 325 задачах v0-dev,
пересчитанный текущим чекером, Profile B, шумно:

| Модель | Accuracy, 95 % CI | CPU-с/правильный | p50 | Пик RSS |
|---|---|---:|---:|---:|
| Qwen3.5-0.8B | 185/325 = 56.9 % [51.5, 62.2] | 3.17 | 493 мс | 712 MiB |
| Qwen3.5-2B | 227/325 = 69.8 % [64.6, 74.6] | 5.34 | 1092 мс | 1422 MiB |

В остановленном прогоне на test вопрос по коллекции (наивные 8 КБ, 1933 токена) стоил
около 53 с: prefill 46 ток/с, loadavg ≈ 7.

### 3.4 Что не измерялось

- калибровка судьи (κ, accuracy);
- B-0 на test;
- ветка Nano;
- гейт `quality-baseline`;
- запуск workflow на GitHub;
- все timing-показатели на тихом стенде.

## 4. Тесты и статический анализ

- `cargo test -p nano-bench`: 80 тестов. Из них 72 юнит-теста; интеграционные
  `tests/datasets.rs` (3), `tests/schema.rs` (2) и
  `tests/sampler_verify.rs` (3).
- `cargo clippy -p nano-bench --all-targets --all-features -- -D warnings`: чисто.
- `cargo fmt -p nano-bench` применён (max_width 120).
- `tests/schema.rs` теперь проверяет только файлы со `schema = "jafari-nano.bench.v1"`.
  В `docs/bench/results/` Phases 3, 4 и 6 положили отчёты своих форматов (`algo-eval`,
  `router_eval`, `engine-eval`), и тест падал на них. Чужие файлы пропускаются с
  сообщением.

## 5. Зависимости

| Что | Зачем |
|---|---|
| `toml` (workspace, уже в `[workspace.dependencies]`) | Чтение `datasets/gates.toml`. В `Cargo.lock` появилось ребро `nano-bench → toml`, новых пакетов нет |
| bubblewrap (`bwrap`, системный, необязательный) | Песочница `code_tests`. Без него проверка возвращает ungraded, а не pass |
| python3 (системный) | Исполнение `code_tests` внутри песочницы и генераторы наборов |

## 6. Черновики TD (номера назначит координатор)

- **TD-P10-a. Сплиты оценки.**
  - Подбор чего угодно (промпты, пороги, рубрика, роутер) — только на dev.
  - test Jafari Mix заморожен sha256-манифестом и меняется только явным
    `freeze --force` с записью в PHASE-отчёте.
  - Задачи, которые видела любая фаза, в test не возвращаются.
- **TD-P10-b. LLM-судья.**
  - Крупнейшая локальная модель, детерминированная генерация, ответ по JSON-схеме.
  - Применяется только к классам, прошедшим калибровку (κ ≥ 0.6, acc ≥ 0.8, n ≥ 20).
  - Отчитывается отдельно и не решает гейты.
- **TD-P10-c. Гейты.**
  - Пороги живут в `datasets/gates.toml` с источником каждого числа.
  - pending и skipped — не pass.
  - Регрессия качества против базы = 95 % CI Ньюкомба для Δ ниже 0 **и** падение
    больше 3 п.п.
  - Timing-проверки оцениваются только на тихом хосте.
- **TD-P10-d. Продуктовая гипотеза.**
  - Отношение CPU-с/правильный B-0 ÷ Nano: CI low ≥ 3.
  - Неухудшение качества: CI low Δaccuracy ≥ −2 п.п.
  - Решение по test в режиме Standard.

## 7. Запросы к координатору и другим агентам (сам не правил)

1. ~~**Phase 11 (`jafari-nano`, `nano-api`).** Подключить оркестратор `nano-engine` к
   `jafari-nano serve`.~~ Сделано в Phase 11 (`attach_orchestrator`), проверено 2026-12-14
   (§10.1).
2. **Координатор, тихое окно** (команды — в [README](../quality/README.md)):
   - B-0 на всём test (Qwen3.5-2B, Profile B), копия в
     `datasets/quality/baselines/b0-test-B-Qwen3.5-2B.json`;
   - прогон кандидатов rewrite/doc_qa и их разметка;
   - `nano-bench judge calibrate` (Qwen3.5-4B);
   - `nano-bench gate --profile ci` с записью в `docs/quality/results/gates/`;
   - `--only quality-baseline`;
   - `hypothesis`.
3. **Phase 4 (`nano-router`).** `router_eval` читает только плоский каталог
   `datasets/quality/jafari-mix/`, то есть **dev (2757 задач)**. В PHASE-4.md написано
   «все 4964». Нужно либо исправить текст, либо читать и `test/`. Test Jafari Mix
   нельзя использовать для настройки роутера (R-06).
4. **Phases 3, 4, 6.** Добавить поле `schema` в свои JSON-отчёты в `docs/bench/results/`,
   чтобы инструменты различали форматы.
5. **Разметка судьи.** Человек должен выборочно перепроверить
   `datasets/quality/judge/calibration.json`.
6. **`nano-core` и корневой `Cargo.toml`.** Изменений не требуется: `toml` уже есть в
   `[workspace.dependencies]`.

## 8. Риски и открытые вопросы

- **Гипотеза в нынешней формулировке опровергнута.** Полный test, 2207 задач (§10.4a,
  шумный hosted-раннер): качество Nano выше B-0 на 6.4 п.п. (на 14.3 п.п. без 220
  отказов 429), но CPU-с/правильный ниже только в 1.24 раза [1.15, 1.34] (1.34 без
  отказов) при цели 3×. Смоуки на 57, 190 и 754 задачах дали то же. Нужна дешёвая
  neural-ветка или новая формулировка цели.
- **Пиковый RSS Nano выше B-0.** В смоуке медиана пика на запрос 3.9 ГиБ против 1.5 ГиБ
  у B-0: daemon держит загруженными несколько моделей разных уровней.
- **Судья не откалиброван.** κ 0.32 / 0.53 ниже порога 0.6 (§10.5). Нужна правка рубрики
  (на dev) и/или ручная перепроверка разметки, затем повтор калибровки.
- **Разметка судьи сделана агентом, а не человеком.** У translate мало
  fail-примеров (9 из 50), κ будет неустойчив.
- **Утечка по шаблонам.** Test шаблонных классов использует шаблоны v0, которые видел
  `nano-algo`. Test открытых классов написан заново.
- **Малый запас гейтов.** semantic cache: UB 0.978 % при пороге 1 %. Любая правка
  guard'ов требует нового holdout.
- **B-0 дорог на вопросах по коллекции**: около 50 с на запрос на шумном стенде.
  Полный test B-0 займёт часы. Раннер теперь сохраняет ответы по ходу прогона.
- **`contains_*` строг к словоформам.** Ложные fail в summarize/translate/rewrite
  возможны; судья должен это ловить после калибровки.
- **Дефект v0.** В RU-шаблоне summarize осталось «N компаний» без согласования. Текст
  не меняли, чтобы не сбивать заморозку и пересчёт.
- **CI.** `quality.yml` работает на GitHub (§10.2). Hosted-раннер не тихий стенд:
  timing-гейты там проходят с запасом, но `noisy_host` в отчётах выставлен. Загрузка
  эмбеддера и моделей зависит от Hugging Face; при сбое на push/PR гейты эмбеддера
  получают `skipped`, а не pass.

## 9. Как воспроизвести

```bash
export CARGO_BUILD_JOBS=2
cargo build --release -p nano-bench --bin nano-bench
B=target/release/nano-bench

python3 datasets/quality/tools/gen_jafari_mix.py        # детерминированно; test не должен измениться
$B dataset validate datasets/quality datasets/algo
$B dataset verify                                        # MANIFEST.sha256

$B gate --profile ci --json docs/quality/results/gates/gate-ci.json

# Официальный B-0 на всём test (Profile B, Qwen3.5-2B; тихое окно, cgroup через scripts/profile-run.sh).
# Смоук: добавить --limit-per-class 40 (754 задачи).
$B quality --profile B --model Qwen3.5-2B-Q4_K_M.gguf --split test \
    --label b0-test --out-dir docs/quality/results/b0-test
cp docs/quality/results/b0-test/quality-B-Qwen3.5-2B-b0-test-*.json \
    datasets/quality/baselines/b0-test-B-Qwen3.5-2B.json

# Кандидаты rewrite/doc_qa для разметки (B-0 0.8B, dev), затем калибровка судьи (Qwen3.5-4B)
$B quality --profile B --model Qwen3.5-0.8B-Q4_K_M.gguf --split dev \
    --class rewrite --class doc_qa --label judge-candidates --out-dir docs/quality/results/judge-candidates
$B judge calibrate --profile B --out-dir docs/quality/results/judge

# Ресурсы гейтов, B-0 и судьи (закреплённые ревизии, sha256): ~/.cache/jafari-nano
scripts/fetch-quality-assets.sh embedder runtime 0.8b 2b 4b

# Nano: отдельный data dir, модели по уровням, коллекция corpus
export JAFARI_NANO_ENGINE__DATA_DIR=$PWD/target/jn-data
export JAFARI_NANO_INFERENCE__RUNTIME_DIR=$HOME/.cache/jafari-nano/runtimes
export JAFARI_NANO_INFERENCE__MODELS_DIR=$HOME/.cache/jafari-nano/models
cargo build --release -p jafari-nano
J=target/release/jafari-nano M=$HOME/.cache/jafari-nano/models
$J models add $M/Qwen3.5-0.8B-Q4_K_M.gguf --mode in-place --id qwen3.5-0.8b --tier small
$J models add $M/Qwen3.5-2B-Q4_K_M.gguf --mode in-place --id qwen3.5-2b --tier standard
$J models add $M/Qwen3.5-4B-Q4_K_M.gguf --mode in-place --id qwen3.5-4b --tier deep
$J knowledge add datasets/knowledge/corpus --collection corpus

# Гипотеза на всём test, B-0 и Nano на одном стенде (тихое окно; на 4 ядрах — часы).
# Смоук: --limit-per-class 40 (754 задачи). Тот же прогон на hosted-раннере GitHub:
# Actions → Quality gates → Run workflow, task = hypothesis, limit_per_class (all = весь test;
# ≈ 4 ч на hosted-раннере; тихий стенд — свой раннер, runner = <метка>).
$B hypothesis --profile B --model Qwen3.5-2B-Q4_K_M.gguf --split test \
    --nano-cmd "$PWD/target/release/jafari-nano serve --bind 127.0.0.1 --port {port}" \
    --modes standard --out-dir docs/quality/results/hypothesis

# Либо B-0 из готового файла (задачи Nano = задачи этого файла):
$B hypothesis --skip-b0 --b0-result datasets/quality/baselines/b0-test-B-Qwen3.5-2B.json \
    --nano-cmd "$PWD/target/release/jafari-nano serve --bind 127.0.0.1 --port {port}" \
    --modes standard --out-dir docs/quality/results/hypothesis
```

## 10. Дополнение 2026-12-14: оркестратор за `serve`, CI на GitHub, калибровка судьи

### 10.1 Оркестратор за `jafari-nano serve`

Блокер «за `serve` только `PinnedModelEngine`» устарел. С Phase 11
`local::services_with` вызывает `nano_api::attach_orchestrator`: `nano_engine::Engine`
(роутер, адаптивный планировщик, алгоритмические, retrieval- и memory-шаги, кэш) над той
же Model Manager, ленивым хранилищем знаний и `nano.db`. `PinnedModelEngine` ставится
**только** если движок не собрался; тогда `/ready` отдаёт `router: false` с причиной, а
`/api/v1/system` — `engine: "pinned-model"`. Закреплённые модели (`model: <id>`) идут
через тот же планировщик, поэтому отдельный переключатель конфига не нужен. API не
менялся, PHASE-11 не правился.

Проверка:

- `crates/jafari-nano/tests/daemon.rs`: реальный бинарь `serve` отдаёт
  `engine: "nano-engine"` и `router: true`; `run` с `auto` идёт через роутер.
- `crates/nano-api/tests/hypothesis.rs` (новый): харнесс `nano-bench hypothesis`
  против `attach_orchestrator` и mock-бэкенда. Три синтетические модели (small, standard,
  deep), коллекция `corpus`. Арифметика уходит в Algorithmic Engine, факт — в модель
  уровня режима (fast → small), вопрос по коллекции — в retrieval + модель: пароль есть
  только в найденном чанке. Ответы проверяются чекерами, ветка Nano спаривается с
  сохранённой B-0, Δaccuracy = +0.25 на 4 задачах. Второй прогон с несуществующей
  коллекцией останавливается с понятной ошибкой.

### 10.2 `quality.yml` на GitHub

- Скрипт `scripts/fetch-quality-assets.sh` качает эмбеддер, llama.cpp b12859 и Qwen3.5
  0.8B/2B/4B: ревизии закреплены, sha256 проверяется.
- **push/PR:** эмбеддер скачивается и кэшируется, профиль `ci` идёт с `--strict`.
  Прогон [49365331770](https://github.com/startupjafari/jafari-nano/actions/runs/49365331770):
  **7/7 pass**. algo p99 0.096 мс; router effective 0.9961, ложный ALGORITHMIC 0.21 %,
  p99 202.5 мкс; retrieval R@5 0.933, MRR@10 0.790; semantic cache UB95 0.978 %.
- **nightly** (расписание 02:17 UTC и ручной запуск) на `ubuntu-24.04`. Прогон
  [49365336267](https://github.com/startupjafari/jafari-nano/actions/runs/49365336267),
  11 мин 46 с: **8 pass, 1 pending**.
  - `quality-baseline`: B-0 Qwen3.5-0.8B, Profile B без cgroup, Xeon Platinum 8573C.
    184/325 = 56.6 % против базы 185/325 = 56.9 %; Δ −0.3 п.п., CI Ньюкомба
    [−7.9, +7.3] п.п.; регрессий по классам 0; CPU-с/правильный 3.16 против 3.17.
  - `nano-pipeline`: pending, нет `datasets/quality/baselines/b0-test-B-Qwen3.5-2B.json`.

### 10.3 Ошибка в харнессе гипотезы (исправлена)

`hypothesis::pctl` передавал процентиль в процентах (2.5, 50, 97.5) в
`stats::percentile_sorted`, а та ждёт долю и обрезает аргумент до [0, 1]. Поэтому
**все** границы бутстреп-CI, p50 и p95 в отчёте гипотезы были максимумом выборки. CI low
отношения CPU и Δaccuracy завышались, и вердикт мог выйти `confirmed` без оснований.
Чисел, посчитанных старым кодом, в репозитории нет. Добавлен регрессионный тест
`percentiles_and_intervals_are_not_the_maximum`.

Ещё одно изменение: перед веткой Nano харнесс проверяет сервер. Для `model: auto` нужен
роутер: fallback на закреплённые модели ответил бы `unsupported` на каждую задачу. Для
задач по коллекции нужна непустая коллекция. Данные сервера пишутся в `nano.server`
отчёта.

### 10.4 Смоук гипотезы (не решение)

Hosted-раннеры GitHub `ubuntu-24.04` (4 vCPU), Profile B: 2 потока, ctx 4096. Job
`task = hypothesis` в `quality.yml`. B-0 — Qwen3.5-2B. Nano — `jafari-nano serve` в режиме
Standard: модели 0.8B/2B/4B по уровням small/standard/deep, коллекция `corpus`
(16 документов). Обе ветки идут в одном job на одних задачах. Стенд шумный (`noisy`),
поэтому вердикт предварительный. Отчёты:
[lpc40](../quality/results/hypothesis/hypothesis-test-lpc40-gh-20261214.json),
[lpc10](../quality/results/hypothesis/hypothesis-test-lpc10-gh-20261214.json),
[lpc3](../quality/results/hypothesis/hypothesis-test-lpc3-gh-20261214.json).

**Test, `--limit-per-class 40`: 754 задачи, 19 классов** (search — 34). Xeon Platinum
8370C. Прогон [49372155646](https://github.com/startupjafari/jafari-nano/actions/runs/49372155646),
обе ветки заняли 78 мин.

| Ветка | Верно | Accuracy, 95 % CI | CPU-с всего | CPU-с/правильный | p50 / p95 latency | Пик RSS на запрос, медиана |
|---|---:|---|---:|---:|---|---:|
| B-0 2B | 451/754 | 59.8 % [56.3, 63.3] | 4946 | 10.97 | 1231 / 19421 мс | 1486 MiB |
| Nano Standard | 527/754 | 69.9 % [66.5, 73.1] | 4445 | 8.44 | 1359 / 11402 мс | 3927 MiB |

- **Парное сравнение:** Δaccuracy **+10.1 п.п.**, бутстреп-CI [+7.7, +12.7]. Отношение
  CPU-с/правильный B-0 ÷ Nano — **1.30 [1.19, 1.43]**. Вердикт харнесса: **`refuted`**:
  качество не хуже (лучше), но цель по CPU 3× не достигнута.
- **Маршруты Nano:**

  | Маршрут | Задач | Верно | CPU-с |
  |---|---:|---:|---:|
  | algorithmic | 125 | 125 | 0.1 |
  | neural, 2B | 514 | 325 | 2651 |
  | hybrid (retrieval + 2B) | 106 | 76 | 1567 |
  | neural, 0.8B | 8 | 1 | 160 |
  | not_applicable | 1 | 0 | 68 |

- **Где выигрыш по качеству**, Newcombe CI Δ выше 0: unit_convert 0.175 → 0.625,
  date_time 0.35 → 0.75, arith 0.575 → 0.9, math_word 0.25 → 0.55, search 0.44 → 0.74.
  Значимых проигрышей по классам нет; doc_qa 0.975 → 0.925, CI [−17.5, +6.5] п.п.
- **Почему CPU всего 1.3×.** Ниже — CPU обеих веток на одних и тех же задачах,
  сгруппированных по маршруту Nano:

  | Маршрут Nano | Задач | CPU-с Nano | CPU-с B-0 | Верно Nano / B-0 |
  |---|---:|---:|---:|---|
  | algorithmic | 125 | 0.1 | 492 | 125 / 69 |
  | hybrid | 106 | 1567 | 1692 | 76 / 49 |
  | neural (0.8B и 2B) | 522 | 2810 | 2733 | 326 / 332 |

  Алгоритмический путь экономит все 492 CPU-с B-0 на своих задачах, но это 17 % задач и
  10 % CPU B-0. Hybrid стоит почти столько же, сколько B-0 (−7 %), и даёт +27 верных
  ответов. Neural-задачи (69 %) идут через ту же 2B и стоят на 3 % дороже: загрузки 0.8B
  и служебные расходы. Чтобы выйти на 3×, мало маршрутизировать — нужна дешёвая
  neural-ветка: меньшая модель на простых классах, кэш, короче промпты.

Смоук `--limit-per-class 3` (57 задач, AMD EPYC 9V74, прогон
[49370181888](https://github.com/startupjafari/jafari-nano/actions/runs/49370181888))
показал то же: 43/57 против 36/57, отношение CPU 1.41 [1.05, 1.95], `refuted`.

Смоук `--limit-per-class 10` (190 задач, Xeon 6975P-C, прогон
[49388951677](https://github.com/startupjafari/jafari-nano/actions/runs/49388951677),
[отчёт](../quality/results/hypothesis/hypothesis-test-lpc10-gh-20261214.json)): 128/190
против 111/190, Δ +8.9 п.п. [+4.2, +14.2], отношение CPU 1.30 [1.11, 1.54], `refuted`.
Этот прогон задумывался как полный test, но пустой ввод `limit_per_class` GitHub
подменил значением по умолчанию (10). Теперь весь test задаётся как `all`.

Решение по критерию — только по полному test в тихое окно (§9).

### 10.4a Полный test на hosted-раннере (2207 задач)

Прогон [49398877989](https://github.com/startupjafari/jafari-nano/actions/runs/49398877989),
`limit_per_class = all`, AMD EPYC 9V45, 4 vCPU, Profile B, флаг `noisy`. B-0 шёл
21:39–22:19 UTC, Nano — 22:20–22:56 UTC. Отчёт:
[hypothesis-test-all-gh-20261214.json](../quality/results/hypothesis/hypothesis-test-all-gh-20261214.json).

| Ветка | Верно | Accuracy, 95 % CI | CPU-с всего | CPU-с/правильный | p50 / p95 latency | Пик RSS на запрос, медиана |
|---|---:|---|---:|---:|---|---:|
| B-0 2B | 1256/2207 | 56.9 % [54.8, 59.0] | 4845 | 3.86 | 453 / 3009 мс | 1486 MiB |
| Nano Standard | 1398/2207 | 63.3 % [61.3, 65.3] | 4355 | 3.12 | 531 / 3471 мс | 4079 MiB |

- **Вердикт харнесса: `refuted`.** Δaccuracy +6.4 п.п. [+4.5, +8.4]. Отношение
  CPU-с/правильный B-0 ÷ Nano — **1.24 [1.15, 1.34]**, цель 3×.
- **Дефект прогона: 220 ответов Nano — HTTP 429.** `serve` запускался с лимитом
  по умолчанию `api.rate_limit_per_minute = 120`. Харнесс шлёт запросы подряд, а
  алгоритмические ответы занимают микросекунды, поэтому корзина опустела. Отказы
  засчитаны как неверные с 0 CPU-с: classify 137 из 150, unit_convert 69, code 10,
  chat_simple 4. Из-за этого classify Nano выглядит как 6.7 % против 90.7 % у B-0 —
  на 13 задачах classify без отказа обе ветки дали 10/13.
  **Исправлено:** харнесс теперь запускает `serve` с
  `JAFARI_NANO_API__RATE_LIMIT_PER_MINUTE=0`.
- **Без 220 отказов** (1987 парных задач): Nano 1398 верных (70.4 %), B-0 1115 (56.1 %).
  CPU-с/правильный 3.12 против 4.16, отношение **1.34**. Цель 3× не достигнута и после
  поправки, так что вердикт `refuted` от дефекта не зависит.
- **Маршруты Nano** (без отказов), CPU обеих веток на одних задачах:

  | Маршрут Nano | Задач | Верно Nano / B-0 | CPU-с Nano | CPU-с B-0 |
  |---|---:|---|---:|---:|
  | algorithmic | 416 | 416 / 211 | 0.3 | 825 |
  | hybrid | 289 | 207 / 113 | 1199 | 921 |
  | neural | 1276 | 775 / 787 | 2962 | 2874 |
  | not_applicable | 6 | 0 / 4 | 194 | 22 |

  Картина та же, что в смоуке. Алгоритмический путь убирает 17 % CPU B-0 и даёт все
  416 верных. Hybrid дороже B-0 на 30 %, но почти вдвое точнее. Neural (58 % задач) идёт
  через ту же 2B и стоит на 3 % больше. 3× недостижимо без дешёвой neural-ветки.
- **Пиковый RSS** Nano: медиана 4.0 ГиБ, максимум 6.0 ГиБ против 1.5 ГиБ у B-0.

Повтор с исправленным харнессом нужен для чистого числа, но решение он не изменит.

### 10.5 Калибровка судьи

`nano-bench judge calibrate --profile B`: Qwen3.5-4B Q4_K_M, 2 потока, 100 примеров,
2391 с на этом стенде (loadavg 7.6 → 3.5). Результат:
[judge-calibration-20261214T185706Z.json](../quality/results/judge/judge-calibration-20261214T185706Z.json).

| Класс | n | Accuracy, 95 % CI | κ Коэна | TP / FN / FP / TN | Допущен |
|---|---:|---|---:|---|---|
| summarize | 50 | 0.66 [0.52, 0.78] | 0.32 | 21 / 13 / 4 / 12 | нет |
| translate | 50 | 0.80 [0.67, 0.89] | 0.53 | 31 / 10 / 0 / 9 | нет (κ < 0.6) |
| всего | 100 | 0.73 [0.64, 0.81] | 0.43 | 52 / 23 / 4 / 21 | — |

Судья почти не пропускает плохие ответы (4 ложных pass), но режет 23 из 75 ответов,
которые разметка считает верными. Пример: в summarize он засчитывает fail за оценочную
фразу, которой нет среди ключевых фактов. Оценки судьи в отчётах не используются, пока
класс не допущен.

### 10.6 Что осталось (с командами в §9)

- B-0 на всём test (Qwen3.5-2B) и `datasets/quality/baselines/b0-test-B-Qwen3.5-2B.json`.
  После этого гейт `nano-pipeline` перестанет быть pending.
- Повтор полного test с исправленным харнессом (без лимита 429), лучше на тихом стенде.
  Полный test на hosted-раннере уже прошёл (§10.4a, ≈ 77 мин обе ветки), вердикт
  `refuted` повтор не изменит.
- Судья: правка рубрики на dev и/или перепроверка разметки человеком, затем повтор
  `judge calibrate` (≈ 40 мин на этом стенде).
