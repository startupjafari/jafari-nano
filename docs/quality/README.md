# Оценка качества Jafari Nano (Phase 10)

Этот документ описывает, как Jafari Nano измеряет качество ответов и не даёт ему
незаметно падать:

- **наборы задач** — Jafari Mix v1 и остальные наборы фаз;
- **программные проверки** и **LLM-судья** там, где программной проверки мало;
- **регрессионные гейты** — CI и ночной профиль;
- **харнесс продуктовой гипотезы** — B-0 против пайплайна Nano.

Общие правила оценки — [BENCHMARK_PLAN §8](../BENCHMARK_PLAN.md). Формат задач и
проверок — [datasets/README.md](../../datasets/README.md). Отчёт фазы —
[PHASE-10](../phases/PHASE-10.md).

Код:

| Компонент | Файл |
|---|---|
| Наборы, сплиты, манифест test | `crates/nano-bench/src/dataset.rs` |
| Проверки | `crates/nano-bench/src/checker.rs` |
| Песочница для `code_tests` | `crates/nano-bench/src/sandbox.rs` |
| Судья | `crates/nano-bench/src/judge.rs` |
| Гейты | `crates/nano-bench/src/gate.rs` + [`datasets/gates.toml`](../../datasets/gates.toml) |
| Гипотеза | `crates/nano-bench/src/hypothesis.rs` |

CLI: `nano-bench quality | judge | gate | baseline | hypothesis | dataset`.

## 1. Jafari Mix v1

### 1.1 Объём

4964 задачи по всем 19 `TaskClass`: 2757 dev, 2207 test, 2483 RU, 2481 EN.

sha256 набора: `5ffccefbc0c3f0d67e940a34700dcbb781f768f37aa56b4e6a6515e529393af9`.

| Класс | dev RU | dev EN | test RU | test EN | Всего | Проверка |
|---|---:|---:|---:|---:|---:|---|
| arith | 100 | 100 | 75 | 75 | 350 | `numeric` |
| unit_convert | 100 | 100 | 75 | 75 | 350 | `numeric` с допуском |
| date_time | 100 | 100 | 75 | 75 | 350 | `exact` / `numeric` |
| json_ops | 100 | 100 | 75 | 75 | 350 | `json_equal` / `numeric` |
| text_transform | 100 | 100 | 75 | 75 | 350 | `exact` |
| regex_extract | 100 | 100 | 75 | 75 | 350 | `set_equal` |
| extract_structured | 100 | 100 | 75 | 75 | 350 | `json_equal` |
| classify | 100 | 100 | 75 | 75 | 350 | `choice` |
| math_word | 100 | 100 | 75 | 75 | 350 | `numeric` |
| reasoning | 100 | 100 | 75 | 75 | 350 | `numeric` / `choice` |
| similarity | 75 | 75 | 75 | 75 | 300 | `choice` (да/нет) |
| multi_step | 75 | 75 | 75 | 75 | 300 | `numeric` |
| code | 65 | 65 | 65 | 65 | 260 | `numeric`/`exact`/`json_equal` (вывод сниппета, 200), `code_tests` (функция + assert, 60) |
| summarize | 50 | 50 | 25 | 25 | 150 | `all_of`: факты, длина, язык, дистрактор; + судья |
| doc_qa | 27 | 26 | 27 | 26 | 106 | `contains_*` по `knowledge/corpus`; + судья |
| chat_simple | 25 | 25 | 25 | 25 | 100 | `contains_any` / `numeric` |
| translate | 25 | 25 | 25 | 25 | 100 | `all_of`: две группы терминов, язык, длина; + судья |
| rewrite | 20 | 20 | 20 | 20 | 80 | `all_of`: факты, запреты, длина, язык; + судья |
| search | 17 | 17 | 17 | 17 | 68 | `contains_*`, файл-источник |

Ловушек 35 (все в `arith`, наследие v0): правильный исход — отказ или особый случай. Ещё 4 задачи `doc_qa` и 4 `search` проверяют ответ «в документах этого нет».

Классы `doc_qa` и `search` ссылаются на коллекцию `datasets/knowledge/corpus`: поле
`collection` и файлы-источники в `sources`.

- B-0 получает наивный контекст: первые 8 КБ коллекции.
- Nano получает `nano.collections` и сам ищет по коллекции.

Как выбраны эталоны и как перегенерировать набор — в
[datasets/README.md § Jafari Mix v1](../../datasets/README.md#jafari-mix-v1-qualityjafari-mix-phase-10).

### 1.2 Покрытие категорий BENCHMARK_PLAN §8.1

| Категория §8.1 | Чем покрыта | Пробел |
|---|---|---|
| Instruction following | Ограничения формата во всех классах («только число», «только JSON», «одним словом»); `length`, `lang` и `not_contains` в rewrite/summarize/translate | Нет отдельного IFEval-подобного класса |
| General knowledge | `chat_simple` (76 фактических вопросов с однозначным ответом) | Публичные подмножества не подключены |
| Reasoning | `reasoning`, `multi_step` | — |
| Mathematics | `arith`, `math_word`, `unit_convert` | — |
| Coding | `code`: 60 функций с assert в песочнице и 200 задач на предсказание вывода сниппета | Только Python |
| Summarization | `summarize`: покрытие фактов, дистракторы, судья | — |
| Extraction / Structured output | `extract_structured`, `json_ops`, `regex_extract` | F1 по полям не считается: проверка `json_equal` бинарная |
| Classification | `classify` (тональность, интент, тема), `similarity` | Считается accuracy, macro-F1 не считается |
| RU / EN / межъязыковые | Каждый класс сбалансирован RU/EN; 2 межъязыковые задачи `doc_qa` (EN-вопрос по RU-документу) | Межъязыковых задач мало |
| Context retention | `doc_qa` (иголка в документе) | **Многоходовых диалогов нет**: формат задач однорепликовый |
| Retrieval | Набор Phase 7 (`datasets/knowledge`), гейт `retrieval` | — |
| Semantic cache | Набор ловушек Phase 8 (`datasets/cache`), гейт `semantic-cache-calibration` | — |

### 1.3 Сплиты и заморозка (R-06)

- `jafari-mix/<class>.jsonl` — **dev**: на нём подбирают промпты, пороги и рубрику судьи.
- `jafari-mix/test/<class>.jsonl` — **test**. Он заморожен манифестом
  `test/MANIFEST.sha256`. Его проверяют гейт `test-manifest`, тест
  `crates/nano-bench/tests/datasets.rs` и шаг CI `nano-bench dataset verify`.
- Все 650 задач v0 перенесены в dev. Их test уже видели Phases 3–4, так что как test
  они непригодны (утечка). Свежий test состоит только из новых задач.
- Остаточный риск: test шаблонных классов использует **те же шаблоны** формулировок,
  что и v0, но с новыми значениями. Поэтому test этих классов меряет обобщение по
  значениям, а не по формулировкам. Для открытых классов (rewrite, doc_qa, search,
  translate, chat_simple, функции в code) test написан заново.

## 2. LLM-судья

### 2.1 Устройство

| Параметр | Значение |
|---|---|
| Модель | Qwen3.5-4B Q4_K_M — крупнейшая локальная модель на стенде |
| Рантайм | Закреплённый llama-server b12859, Profile B (2 потока, ctx 4096) |
| Генерация | temperature 0, seed 42, `max_tokens` 300, reasoning off |
| Формат ответа | Ограничен JSON-схемой через `response_format`: `{"reasoning": str, "verdict": "pass"\|"fail", "score": 1..5}` |
| Что видит судья | Рубрику на языке задачи с критериями класса, инструкцию, контекст (до 3000 символов), эталон (`reference` или `expected`) и кандидата (до 1500 символов) |

Если JSON-ответ не разобрался, он считается `fail` и учитывается отдельно (`unparsed`).

### 2.2 Где разрешено использовать судью

- Только на классах, принятых калибровкой: **κ ≥ 0.6**, **accuracy ≥ 0.8**,
  **n ≥ 20** размеченных примеров класса. Пороги — `--min-kappa`, `--min-accuracy`,
  `--min-n`. Значение 0.6 — нижняя граница «substantial agreement» по шкале
  Landis–Koch.
- `nano-bench judge run` судит только принятые классы.
- Оценки судьи **никогда не смешиваются** с программными. В отчёте они идут рядом, у
  каждой свой 95 % CI Уилсона. Решения гейтов и гипотезы принимаются по программным
  проверкам. Судья — дополнительный сигнал для открытых классов.
- Калибровка принимает только задачи **dev**: при задаче из test команда завершается
  ошибкой.

### 2.3 Калибровка

Разметка: [`datasets/quality/judge/calibration.json`](../../datasets/quality/judge/calibration.json),
схема `jafari-nano.judge-labels.v1`. Протокол записан в самом файле.

Кандидаты — реальные ответы B-0 Qwen3.5-0.8B и 2B (Profile B) на dev-задачи из смоука
Phase 2. Метки ставились вслепую: без вывода судьи и без вердикта программной проверки.

**Важно:** разметку делал агент качества Phase 10, а не человек-аннотатор. Значит, κ
меряет согласие судьи с этой разметкой, а не с человеком. До использования судьи в
отчётах для внешних читателей разметку должен перепроверить человек хотя бы
выборочно (§6).

**Статус: разметка готова, прогон калибровки не выполнялся.** Стенд был занят тремя
параллельными замерами llama-server (loadavg ≈ 7). Координатор попросил не запускать
длинные прогоны, а прогон 4B-судьи — длинный. Чисел согласия (accuracy, κ) пока нет,
и ни один класс не допущен к судейству.

| Класс | Размечено | pass | fail | Источник кандидатов |
|---|---:|---:|---:|---|
| summarize | 50 | 34 | 16 | 25 ответов 0.8B + 25 ответов 2B |
| translate | 50 | 41 | 9 | 25 ответов 0.8B + 25 ответов 2B |
| rewrite | 0 | — | — | ожидает прогона кандидатов |
| doc_qa | 0 | — | — | ожидает прогона кандидатов |

Всего 100 примеров: это минимум из BENCHMARK_PLAN §8.2. У translate мало
fail-примеров (9), поэтому κ по нему будет иметь широкий интервал. Перед решением о
допуске translate стоит добавить fail-примеры.

Кандидаты для rewrite и doc_qa: 40 + 53 dev-задачи и 12 summarize с дистрактором
(105 задач). Их ещё нужно прогнать через B-0 0.8B и разметить по тому же протоколу:

```bash
nano-bench quality --profile B --model Qwen3.5-0.8B-Q4_K_M.gguf --split dev \
    --class rewrite --class doc_qa --class summarize --ids-file <ids.txt> \
    --label judge-candidates --out-dir docs/quality/results/judge-candidates
```

Как воспроизвести:

```bash
nano-bench judge calibrate --profile B --out-dir docs/quality/results/judge   # Qwen3.5-4B по умолчанию
nano-bench judge run --profile B --result <quality-result.json> \
    --calibration docs/quality/results/judge/<calibration>.json --out-dir docs/quality/results/judge
```

## 3. Регрессионные гейты

### 3.1 Модель

Гейты и пороги лежат в версионируемом [`datasets/gates.toml`](../../datasets/gates.toml).
У каждого порога указан источник: критерий выхода фазы и измеренное значение. Снижение
порога — ревьюируемое изменение с причиной в этом файле и увеличением `version`.

| Статус | Когда | Считается pass? |
|---|---|---|
| `pass` | Все проверки выполнены | да |
| `fail` | Хотя бы одна проверка не выполнена | нет, exit 1 |
| `error` | Команда упала, отчёт не разобрался, метрики нет | нет, exit 1 |
| `pending` | Компонент ещё не поставлен: нет файла из `requires` (например, `docs/phases/PHASE-N.md` или бинаря) | **нет**; с `--strict` — exit 1 |
| `skipped` | Нет внешнего ресурса (модель, эмбеддер) или timing-проверка упала на шумном хосте | **нет**; с `--strict` — exit 1 |

Timing-проверки помечены `noise_sensitive`. Если такая проверка упала при
loadavg(1m) ≥ `quiet_load` (2.0), гейт получает `skipped` («не оценивается на шумном
хосте»), но не `pass`.

### 3.2 Гейты

| Гейт | Профиль | Что проверяет | Порог |
|---|---|---|---|
| `dataset-integrity` | ci | Все наборы `quality/` и `algo/` валидны, эталоны проходят свои проверки, 19 классов, ≥ 60 задач на класс | 0 ошибок |
| `test-manifest` | ci | test Jafari Mix совпадает с `MANIFEST.sha256` | passed |
| `algo` | ci | `algo-eval`: test accuracy, 0 неверных, ловушки, p99 | ≥ 99.5 %, 0, 0 неверных, < 1 мс |
| `router` | ci | `router_eval --split test`: effective route accuracy, n, ложный ALGORITHMIC, p99 | ≥ 95 %, ≥ 1000, ≤ 0.5 %, < 1 мс |
| `retrieval` | ci (нужен эмбеддер) | Recall@5 / MRR@10 гибридного поиска на своём наборе | ≥ 0.90 / ≥ 0.75 |
| `semantic-cache-calibration` | ci (нужен эмбеддер) | Верхняя 95 % граница ложных попаданий на test ловушек | ≤ 1 % |
| `semantic-cache-unit` | ci | Логика калибровки кэша (`cargo test`) | exit 0 |
| `quality-baseline` | nightly | B-0 Qwen3.5-0.8B на 325 задачах v0-dev против сохранённой базы, по классам | регрессия = 95 % CI Ньюкомба для Δ < 0 **и** \|Δ\| > 3 п.п. |
| `nano-pipeline` | nightly | Пайплайн Nano (Standard) против B-0 на test | Δ accuracy, 95 % CI low ≥ −0.02 |

Ловушки (`algo`): неверный ответ — провал; верный ответ или `NotApplicable` — успех.
Это правило действует и в `nano-bench quality`: `checker::check` засчитывает отказ на
задаче с `trap: true`.

### 3.3 Текущий статус

Последний прогон `ci`: 2026-12-02 16:17–16:20 UTC, loadavg 9.0 → 8.3 (шумно). Файл
`docs/quality/results/gates/gate-ci.json` записан с промежуточной версией
`gates.toml`. После прогона в конфиге изменились две вещи:

- `router` проверяет **effective** accuracy, как PHASE-4 §2;
- `retrieval` читает метрику конфигурации по умолчанию (`hybrid_floor0.30`, как
  PHASE-7).

Ниже — те же измеренные числа, оценённые по финальному `gates.toml`. Повторный прогон
`gate --profile ci` в тихое окно — за координатором.

| Гейт | Статус | Измерено |
|---|---|---|
| dataset-integrity | **pass** (повторён по финальному конфигу) | 0 ошибок, 19 классов, минимум 68 задач на класс |
| test-manifest | **pass** (повторён) | 19 файлов совпадают |
| algo | **pass** | test 532/532 = 1.0, 0 неверных; ловушки 0 неверных; p99 0.141 мс |
| router | **skipped** (шум) | effective 0.9961 ≥ 0.95 ✓, n 1296 ✓, ложный ALGORITHMIC 0.21 % ✓; p99 4159 мкс > 1000 при loadavg 10 → timing не оценивается. Strict accuracy 0.9336 — справочно |
| retrieval | **pass** | R@5 0.933, MRR@10 0.790 (`hybrid_floor0.30/all`) |
| semantic-cache-calibration | **pass** | верхняя граница 95 % = 0.978 % ≤ 1 % (запас мал) |
| semantic-cache-unit | **pass** | exit 0 |
| quality-baseline (nightly) | не запускался | База: B-0 0.8B, 185/325 на v0-dev |
| nano-pipeline (nightly) | **pending** | Нет `target/release/jafari-nano` с подключённым оркестратором и нет B-0 базы test |

**GitHub, 2026-12-14** (hosted `ubuntu-24.04`, Intel Xeon Platinum 8573C, 4 vCPU; PR #10):

- `ci --strict` с эмбеддером ([run 49365331770](https://github.com/startupjafari/jafari-nano/actions/runs/49365331770)):
  **7/7 pass**. algo p99 0.096 мс; router effective 0.9961, n 1296, ложный ALGORITHMIC
  0.21 %, p99 202.5 мкс; retrieval R@5 0.933, MRR@10 0.790; semantic cache UB95 0.978 %.
- `nightly` ([run 49365336267](https://github.com/startupjafari/jafari-nano/actions/runs/49365336267), 11 мин 46 с):
  **8 pass, 1 pending**. `quality-baseline`: B-0 Qwen3.5-0.8B, Profile B (2 потока,
  ctx 4096, без cgroup) — 184/325 = 56.6 % [51.2, 61.9] против базы 185/325 = 56.9 %,
  Δ −0.3 п.п., 95 % CI Ньюкомба [−7.9, +7.3], регрессий по классам 0, CPU-с/правильный
  3.16 (база 3.17). Флаг `noisy_host` (loadavg раннера во время сборки). `nano-pipeline` —
  pending: нет `datasets/quality/baselines/b0-test-B-Qwen3.5-2B.json`.

### 3.4 CI

[`.github/workflows/quality.yml`](../../.github/workflows/quality.yml):

- **push / pull_request**: сборка `nano-bench`, `dataset verify`, `gate --profile ci`.
  Статический эмбеддер скачивается `scripts/fetch-quality-assets.sh embedder` (ревизия HF
  закреплена, sha256 проверяется, кэш `actions/cache`). С эмбеддером профиль идёт с
  `--strict`: любой pending/skipped — провал. Если скачать не удалось, шаг пишет warning,
  `retrieval` и `semantic-cache-calibration` получают `skipped` (не pass), `--strict` не
  ставится. bubblewrap ставится для самопроверки `code_tests`.
- **schedule** (02:17 UTC) и **workflow_dispatch**: профиль `nightly` (или `ci`) на
  hosted-раннере `ubuntu-24.04`. Скрипт качает llama.cpp b12859, Qwen3.5-0.8B и эмбеддер
  (входной параметр `assets`), этого хватает для `quality-baseline`. `nano-pipeline`
  остаётся `pending`, пока нет B-0 базы test; для него нужны `assets: embedder runtime
  0.8b 2b` и раннер посильнее (`runner`, например self-hosted). Флаг `strict` включает
  `--strict`. JSON и логи гейтов выгружаются артефактами.

- **workflow_dispatch, `task = hypothesis`**: `nano-bench hypothesis` на одном раннере —
  B-0 (Qwen3.5-2B) и `jafari-nano serve` (Standard, Qwen3.5 0.8B/2B/4B по уровням,
  коллекция `corpus`) на одних задачах test. `limit_per_class` задаёт смоук (`all` — весь
  test). Отчёт и логи серверов — артефакт `hypothesis`. Hosted-раннер шумный: вердикт
  предварительный.

Внешние ресурсы гейтов локально ставятся тем же скриптом в `~/.cache/jafari-nano`
(`JN_HOME` меняет корень):

```bash
scripts/fetch-quality-assets.sh embedder runtime 0.8b   # ci + quality-baseline
scripts/fetch-quality-assets.sh 2b 4b                   # B-0 на test, nano-pipeline, судья
```

```bash
nano-bench gate --list
nano-bench gate --profile ci                      # отчёт: target/nano-bench/gates/gate-ci.json
nano-bench gate --profile nightly --only quality-baseline
nano-bench baseline --from <quality-result.json> --out datasets/quality/baselines/<name>.json
```

## 4. Продуктовая гипотеза

### 4.1 Формулировка

Пайплайн Nano даёт **≥ 3× меньше CPU-секунд на правильный ответ**, чем B-0, при
качестве **не хуже** B-0.

- **B-0**: одна модель через llama-server. Нет роутера, кэша и retrieval. Для вопросов
  по коллекции в промпт вставляются первые 8 КБ коллекции.
- **Nano**: `POST /v1/chat/completions` у `jafari-nano serve` с `nano.mode` =
  fast / standard / deep. Вопросы по коллекции идут с `nano.collections`.
- Обе ветки получают одни и те же задачи test и проверяются одними и теми же
  проверками.

### 4.2 Метрики и решение

У каждого запроса в обеих ветках измеряются:

- CPU-секунды дерева процессов сервера: procfs, до и после запроса;
- пиковый RSS дерева во время запроса: опрос каждые 50 мс;
- latency.

По ветке считаются:

- accuracy с 95 % CI Уилсона;
- CPU-с на правильный ответ;
- пиковый RAM на запрос (медиана и максимум);
- latency p50 / p95;
- маршруты и слои кэша Nano (`nano.provenance`).

Сравнение парное: одни и те же задачи, бутстреп 2000 повторов для Δ accuracy и для
отношения CPU. Вердикт по основному режиму (`--primary-mode standard`):

| Вердикт | Условие |
|---|---|
| `confirmed` | CI low отношения CPU-с/правильный (B-0 ÷ Nano) ≥ 3 **и** CI low Δ accuracy ≥ −0.02 |
| `refuted` | CI high отношения < 3 **или** CI high Δ accuracy < −0.02 |
| `inconclusive` | Всё остальное, а также CPU одной из веток неизвестен |
| `pending` | Ветка Nano не запускалась |

Если loadavg на старте ≥ `--max-quiet-load`, запуск помечается `noisy`. Вердикт
шумного запуска — предварительный.

### 4.3 Команды

```bash
# Полный официальный прогон (B-0 и Nano на одном стенде, в тихое окно):
jafari-nano knowledge add datasets/knowledge/corpus --collection corpus
nano-bench hypothesis --profile B --model Qwen3.5-2B-Q4_K_M.gguf \
    --nano-cmd "target/release/jafari-nano serve --bind 127.0.0.1 --port {port}" \
    --out-dir docs/quality/results/hypothesis

# Переиспользовать готовый B-0 (задачи Nano = задачи этого файла):
nano-bench hypothesis --skip-b0 --b0-result datasets/quality/baselines/b0-test-B-Qwen3.5-2B.json \
    --nano-endpoint http://127.0.0.1:8690 --nano-pid <pid>
```

### 4.4 Смоук B-0 на test

**На test чисел B-0 нет.**

Смоук `--split test --limit-per-class 40` (754 задачи, Qwen3.5-2B, Profile B)
запускался при loadavg 7–10. Его остановили на 525/754 через 48 мин по просьбе
координатора: на 4 ядрах одновременно шли три замера llama-server, а официальный
прогон всё равно будет в тихое окно.

Тогда раннер держал ответы только в памяти, поэтому остановленный прогон не оставил
результатов. Это исправлено: теперь каждый ответ сразу дописывается в
`<result>.tasks.jsonl`.

Единственные B-0 числа на текущем чекере — смоук Phase 2 на 325 задачах **v0-dev**
(13 классов по 25), пересчитанный через `nano-bench rescore`. Это не test и не все 19
классов:

| Модель (Profile B) | Верно | Accuracy, 95 % CI | CPU-с/правильный | p50 latency | Пик RSS | loadavg до |
|---|---:|---|---:|---:|---:|---|
| Qwen3.5-0.8B | 185/325 | 56.9 % [51.5, 62.2] | 3.17 | 493 мс | 712 MiB | 4.3 (noisy) |
| Qwen3.5-2B | 227/325 | 69.8 % [64.6, 74.6] | 5.34 | 1092 мс | 1422 MiB | 2.6 (noisy) |

Официальный B-0 на test — **весь test (2207 задач)**, тихое окно, Profile B через
`scripts/profile-run.sh`:

```bash
nano-bench quality --profile B --model Qwen3.5-2B-Q4_K_M.gguf --split test \
    --label b0-test --out-dir docs/quality/results/b0-test
cp docs/quality/results/b0-test/quality-B-Qwen3.5-2B-b0-test-*.json \
    datasets/quality/baselines/b0-test-B-Qwen3.5-2B.json   # B-0 для гипотезы и гейта nano-pipeline
```

На шумном стенде вопрос по коллекции стоил около 50 с: 1933 токена наивного контекста
при 46 ток/с prefill. Поэтому `search` и `doc_qa` — самые дорогие классы B-0.

### 4.5 Статус гипотезы

**Не решена: вердикт `pending`.** Не хватает двух вещей.

1. **Ветки Nano.** `jafari-nano serve` подключает только `PinnedModelEngine`
   (`crates/jafari-nano/src/local.rs`). Оркестратор Phase 6 (`nano-engine`) к нему не
   подключён. Запрос с `model: "auto"` и `nano.mode` через API не проходит
   роутер / кэш / retrieval. Прогон против такого сервера мерил бы одну закреплённую
   модель, а не пайплайн.
2. **Ветки B-0 на test.** См. §4.4.

Харнесс проверен юнит-тестами: логика вердикта, сводки, тело запроса Nano в режимах
reference и inline. Живого сквозного прогона против API Nano не было.

Как только `serve` получит оркестратор:

```bash
jafari-nano knowledge add datasets/knowledge/corpus --collection corpus
nano-bench hypothesis --profile B --skip-b0 \
    --b0-result datasets/quality/baselines/b0-test-B-Qwen3.5-2B.json \
    --nano-cmd "target/release/jafari-nano serve --bind 127.0.0.1 --port {port}" \
    --modes fast,standard,deep --out-dir docs/quality/results/hypothesis
```

## 5. Воспроизводимость

- Все результаты содержат sha256 набора, фильтр задач, параметры генерации, профиль,
  окружение и loadavg до и после.
- Результаты пишутся в `docs/quality/results/`. Сейчас там только `gates/`. Официальные
  прогоны добавят `b0-test/`, `judge-candidates/`, `judge/` и `hypothesis/`.
- Раннер качества дописывает каждый ответ в `<result>.tasks.jsonl` по мере
  выполнения: прерванный прогон не теряет ответы.
- Эталоны получены независимо от Jafari Nano: генераторами (`Fraction`/`Decimal`,
  `datetime`, `json`, исполнение сниппетов) или вручную. Эталонные решения кода проходят
  свои тесты в песочнице.

## 6. Что не измерялось и ограничения

- **Продуктовая гипотеза не решена**: нет ветки Nano и B-0 на test (§4.5).
- **Калибровка судьи не выполнена**: разметка 100 примеров summarize/translate
  готова, rewrite/doc_qa ещё не размечены. Разметку делал агент, а не человек: её нужно
  перепроверить выборочно, иначе κ меряет согласие с агентом.
- **Все замеры шумные**: loadavg 4–10, параллельные сборки и бенчмарки.
  Timing-проверки гейтов на таком стенде получают `skipped`.
- **Многоходовых диалогов** (context retention) в наборах нет. Нет публичных подмножеств
  знаний, F1 по полям и macro-F1.
- **Утечка по шаблонам**: test шаблонных классов использует шаблоны v0 с новыми
  значениями (§1.3).
- **`contains_*` строг к словоформам.** Эталоны перечисляют формы, но не все. Часть
  верных ответов summarize/translate может считаться неверной; для этого и нужен
  судья.
- **Песочница `code_tests`** требует bubblewrap. Без него 60 задач `code` получают
  ungraded.
- **CI-workflow** на GitHub ещё не запускался: проверен только локальный запуск тех же
  команд.
- Гейт `quality-baseline` реализован, но в этой сессии не запускался.
