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
| LLM-судья с калибровкой | **частично** | Судья реализован; размечено 100 примеров summarize/translate (≥ 100 по §8.2). **Прогон калибровки не выполнен**: стенд занят, координатор попросил не запускать длинные прогоны. κ и accuracy нет, ни один класс не допущен |
| Регрессионные гейты в CI | **выполнен** (локально) | 9 гейтов, профили ci/nightly. Повтор координатора 2026-12-02, профиль `ci`: **7/7 pass**, включая `router` с таймингом (p99 222.7 µs < 1 ms) и `semantic-cache-calibration` (UB 0.978 % ≤ 1 %, запас минимальный); [gate-ci.json](../quality/results/gates/gate-ci.json). Nightly-гейты `nano-pipeline` и `quality-baseline` не запускались. Workflow `quality.yml` на GitHub ещё не запускался |
| Отчёты | **выполнен** | [docs/quality/README.md](../quality/README.md), этот файл, JSON гейтов |
| **Продуктовая гипотеза подтверждена или опровергнута с числами** | **не выполнен** | Харнесс готов. Не хватает (1) оркестратора за `jafari-nano serve`: подключён только `PinnedModelEngine`; (2) B-0 на test: смоук остановлен на 525/754 по просьбе координатора, ответы не сохранились |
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

1. **Phase 11 (`jafari-nano`, `nano-api`).** Подключить оркестратор `nano-engine` к
   `jafari-nano serve`: сейчас `local.rs` ставит `PinnedModelEngine`. Нужны
   `model: "auto"`, `nano.mode`, `nano.collections`, `nano.provenance` и
   `nano.stats.cpu_ms` в ответе. Без этого ветка Nano и гейт `nano-pipeline` остаются
   pending.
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

- **Гипотеза не решена.** Главный критерий фазы зависит от Phase 11 (оркестратор за
  API) и от тихого окна.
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
- **CI.** Workflow не запускался на GitHub. Время сборки `nano-bench` release на
  раннере и наличие bubblewrap проверены только локально.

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

# Гипотеза: B-0 из файла, Nano — когда `serve` подключит оркестратор
$B hypothesis --skip-b0 --b0-result datasets/quality/baselines/b0-test-B-Qwen3.5-2B.json \
    --nano-cmd "target/release/jafari-nano serve --bind 127.0.0.1 --port {port}" \
    --out-dir docs/quality/results/hypothesis
```
