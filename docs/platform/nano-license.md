# nano-license — Jafari License Engine (ТЗ-3 §5)

> **Это инженерный помощник, а не юридическая консультация.** Движок кодирует опубликованные
> условия популярных лицензий моделей, чтобы Jafari Nano задавал правильный вопрос в нужный
> момент и прикладывал нужные уведомления. Он не заменяет чтение лицензии и юриста.

- Крейт: `crates/nano-license` (зависимости: `nano-core`, `serde`, `serde_json`, `sha2` — все уже в воркспейсе).
- Версия матрицы: `MATRIX_VERSION = "2026-12-17.1"` (`src/matrix.rs`). Любое изменение правила — новая версия.
- Пересобрать таблицу ниже: `cargo run -p nano-license --example print_matrix`.

## Что делает

| Часть | Модуль | Назначение |
|---|---|---|
| Определение лицензии | `identify` | SPDX, теги Hugging Face (`license`, `license_name`, `license_link`), метаданные GGUF, текст LICENSE → `Identified` с уверенностью (`High/Medium/Low`) и списком сигналов |
| Матрица разрешений | `matrix` | константная таблица «лицензия × операция → правило», у каждой строки — URL текста |
| Решение для одной модели | `policy` | `evaluate` / `check`: правило + контекст (`UseContext`) + соглашение + уверенность + сохранённые решения пользователя (`Acceptance`) |
| Комбинации | `combination` | `check_combination` для слияния, дистилляции, производных от нескольких моделей |
| NOTICE | `notice` | `notice_text` — текст NOTICE для производной модели; проверка префикса имени |
| Происхождение | `provenance` | `Provenance` (источник, repo, ревизия, файлы с sha256, лицензия с исходным текстом, родители, операции) с ограниченным разбором JSON |
| Мост к реестру | `identify::to_core_license` | грубый `nano_core::License` для Model Registry (TD-004) |

### Операции

`LocalUse`, `CommercialUse`, `ModifyWeights`, `Quantize`, `Merge`, `CreateDerivative`,
`Distill` (обучение другой модели на выходах), `Redistribute`, `RedistributeDerivative`.

### Вердикты

`Allowed` · `AllowedWithConditions { conditions }` · `RequiresConfirmation { reasons, conditions }` ·
`Forbidden { reasons }`. Отличие от ТЗ: `RequiresConfirmation` несёт и условия — после
подтверждения обязательства не теряются. Причины (`Reason`) — стабильный `code` (для
переводов kk/ru/en в UI) + английское сообщение.

### Условия (явные типы)

`IncludeLicenseText`, `KeepCopyrightNotices` (копирайты, патентные/товарные/атрибуционные
уведомления, файл NOTICE), `NoticeText { text }` (точная строка, напр. «Llama 3.1 is licensed
under…»), `MarkModifications`, `Attribution { phrase, or_phrase }` («Built with Llama»,
«Built with Qwen» / «Improved using Qwen»), `DerivativeNamePrefix { prefix }` («Llama»,
«Llama 3»), `AcceptableUsePolicy { url }`, `PassThroughUseRestrictions`,
`UserCountThreshold { monthly_active_users }` (Llama — 700 млн MAU, Qwen/Tongyi — 100 млн),
`RevenueThreshold { annual_usd }` (LFM — $10 млн), `NonCommercialOnly`, `ShareAlike { license }`,
`NoEndorsement` (BSD-3), `NoAdditionalRestrictions` (CC), `Other { text }`.

## Решения

1. **Матрица — константа Rust, а не TOML.** Таблица проверяется компилятором, разбирать при
   запуске нечего (нет пути к панике/ошибке), условия — те же типы, что в API
   (`Cow<'static, str>`). Версия и URL источника — в самой таблице; тест проверяет, что у
   каждой лицензии ровно одна строка с `https://`-источником.
2. **Консервативность.** `Allow`/`Cond` — только там, где пункт сверен с текстом (см.
   «Источники»). Если вариант не назван (`bsd`, `openrail`, `llama` без версии, `falcon`) или
   пункт не перепроверен — `RequiresConfirmation`, никогда не `Allowed`. `Forbidden` — только
   там, где текст явно запрещает (некоммерческие лицензии + коммерция; несовместимые
   share-alike/NC при распространении производной).
3. **Неизвестная / отсутствующая / `other`** — `RequiresConfirmation` для **всех** операций,
   включая локальный запуск (спрашиваем один раз на операцию).
4. **Сигналы собираются отдельно и потом сводятся.** Тег MIT + файл с соглашением Llama →
   `Ambiguous { MIT, Llama 3.1 }`; вердикт — самый строгий из кандидатов + вопрос.
   Обобщённый тег уточняется конкретным текстом (`bsd` + текст BSD-3 → BSD-3-Clause), это не
   конфликт. Слабое упоминание ограничительной лицензии рядом с разрешительной (Apache-текст с
   припиской «Gemma is provided under… Gemma Terms of Use») → `Ambiguous`.
5. **Имя модели — не сигнал.** Как и в старом классификаторе. Ссылка учитывается как
   доказательство только на официальные адреса лицензий (apache.org, opensource.org,
   creativecommons.org, llama.com/llama.meta.com/github.com/meta-llama, ai.google.dev/gemma,
   mistral.ai/licenses/MRL, falconllm.tii.ae, LICENSE-MODEL DeepSeek). Ссылка на LICENSE
   репозитория (`huggingface.co/org/model/blob/main/LICENSE`) — максимум слабая подсказка:
   сама ничего не разрешает, а рядом с разрешительной лицензией даёт вопрос.
6. **Отпечаток текста.** Нормализация (нижний регистр, всё кроме букв/цифр → пробел).
   Apache-2.0 — заголовок «Apache License Version 2.0, January 2004» + ≥3 из 4 характерных
   пунктов (иначе Medium; заголовок-шапка файла «Licensed under the Apache License…» — Medium).
   MIT — три фразы Expat; вариант X11 (пункт про рекламу) — не MIT. BSD — три общих пункта;
   пункт «endorse or promote» → BSD-3; патентная оговорка → BSD-3-Clear; рекламный пункт →
   «BSD без варианта». Соглашения (Llama 2/3/3.1/3.2/3.3/4, Gemma, Qwen/Qwen Research, Tongyi
   Qianwen (+Research), DeepSeek, MRL, CreativeML RAIL-M/RAIL++-M, TII Falcon, LFM, CC 4.0) —
   по заголовку в первых 600 нормализованных символах (High), ниже — упоминание (Low).
   Разбирается не больше 256 КиБ текста; хэш считается по всему тексту.
7. **Контекст `UseContext { commercial, will_distribute }`.** `commercial` добавляет к любой
   операции правило `CommercialUse`; `will_distribute` добавляет `Redistribute` (для
   использования) или `RedistributeDerivative` (для операций, порождающих модель). Дистилляция
   с распространением ученика считается производной: у Llama 3.1+, Gemma, RAIL и DeepSeek это
   прямо так, у остальных — перестраховка ценой строки в NOTICE.
8. **Решения пользователя.** `Acceptance { license_hash, operation, context, accepted_at, by }`
   хранит вызывающий (реестр/библиотека); `check` — чистая функция. Правила:
   - `Forbidden` окончателен, подтверждение его не снимает;
   - решение по `(license_hash, operation)` с контекстом не уже текущего снимает все вопросы
     этой операции (условия остаются);
   - соглашение (Llama, Gemma, Qwen, …) спрашивается один раз на лицензию: любое сохранённое
     решение по этому `license_hash` значит, что соглашение принято;
   - `license_hash` = sha256 текста лицензии; без текста — sha256 от id известной лицензии;
     для неизвестной/неоднозначной без текста — `None`, ключ задаёт вызывающий (sha256 весов),
     иначе одно «да» покрыло бы все неизвестные лицензии. Изменился текст → новый вопрос.
   - Поле `context` — дополнение к ТЗ: «да» для личного использования не означает «да» для
     коммерции.
9. **Комбинации.** Вердикт каждого входа через `check`, затем самый строгий + конфликты:
   - некоммерческий вход в коммерческом контексте → `Forbidden` с именем входа;
   - при распространении производной: два разных share-alike → `Forbidden`; share-alike +
     вход, чьи условия нельзя снять (всё, кроме Apache/MIT/BSD/CC0/CC-BY и той же лицензии) →
     `Forbidden`; share-alike + неизвестная лицензия → вопрос;
   - префиксы имени, которые не могут оба стоять в начале имени → `Forbidden` («Llama» и
     «Llama 3» совместимы);
   - Llama 2 / Llama 3 / Tongyi Qianwen («не улучшать другие LLM») в слиянии/дистилляции с
     моделью другой лицензии → вопрос «это та же семья?».
10. **NOTICE** генерируется только для разрешённого результата (`Forbidden` и неподтверждённое
    → `PermissionDenied`); имя, нарушающее префикс, → `InvalidInput`. В тексте: входы с
    лицензиями и URL, обязательные строки уведомлений, фразы атрибуции, условия
    (тексты лицензий, NOTICE, пометка об изменениях, AUP, пороги, NC, SA, префикс) и оговорка
    «not legal advice».
11. **Provenance** — JSON (serde), ограниченный разбор: ≤ 32 МиБ, глубина ≤ 24, ≤ 4096 узлов,
    ≤ 100 000 файлов на узел, текст лицензии ≤ 1 МиБ, sha256 — 64 hex; хэш текста лицензии
    обязан совпадать с текстом. Любое нарушение — `NanoError::Integrity`, не паника.
    `lineage_licenses()` — лицензии модели и всех предков (по одному разу).
12. **`to_core_license`**: `requires_acceptance = false` только для явно разрешительной
    лицензии (Apache-2.0, MIT, BSD-2/3/3-Clear, CC0-1.0) с уверенностью ≥ Medium. Для волны B:
    `nano_infer::license::classify(id, name, link)` = `to_core_license(&identify_metadata(id, name, link))`.
    Отличия от старого классификатора: CC0-1.0 теперь не требует принятия; имена точнее
    («Llama 3.2 Community License» вместо «Llama Community License»); при конфликте имя —
    `ambiguous: A | B`; ссылка с «llama»/«gemma» вне официальных адресов даёт вопрос, а не
    решение. Все существующие тесты `license.rs` эквивалентно проходят в
    `identify::tests::core_license_matches_old_classifier_contract`.

## Матрица (версия 2026-12-17.1)

Личный контекст без распространения, **после** принятия соглашения (если оно есть):
`A` — разрешено, `C` — разрешено с условиями, `?` — нужно подтверждение, `X` — запрещено.
До принятия соглашения каждая операция у лицензий с «соглашение: да» — `?`.
Коммерческий контекст добавляет колонку `CommercialUse`, распространение — колонку
`Redistribute`/`RedistributeDerivative`.

|---|---|---|---|---|---|---|---|---|---|---|
| Apache-2.0 | — | A | A | A | A | A | A | A | C | C |
| MIT | — | A | A | A | A | A | A | A | C | C |
| BSD-2-Clause | — | A | A | A | A | A | A | A | C | C |
| BSD-3-Clause | — | A | A | A | A | A | A | A | C | C |
| BSD-3-Clause-Clear | — | A | A | A | A | A | A | A | C | C |
| BSD (variant not specified) | — | A | A | A | A | A | A | A | ? | ? |
| CC0-1.0 | — | A | A | A | A | A | A | A | A | A |
| CC-BY-4.0 | — | A | A | A | A | A | A | A | C | C |
| CC-BY-SA-4.0 | — | A | A | A | A | A | A | ? | C | C |
| CC-BY-NC-4.0 | — | C | X | C | C | C | C | C | C | C |
| CC-BY-NC-SA-4.0 | — | C | X | C | C | C | C | ? | C | C |
| OpenRAIL (variant not specified) | да | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| CreativeML Open RAIL-M | да | C | C | C | C | C | C | C | C | C |
| CreativeML Open RAIL++-M | да | C | C | C | C | C | C | C | C | C |
| Llama 2 Community License | да | C | C | C | C | C | C | ? | C | C |
| Meta Llama 3 Community License | да | C | C | C | C | C | C | ? | C | C |
| Llama 3.1 Community License | да | C | C | C | C | C | C | C | C | C |
| Llama 3.2 Community License | да | C | C | C | C | C | C | C | C | C |
| Llama 3.3 Community License | да | C | C | C | C | C | C | C | C | C |
| Llama 4 Community License | да | C | C | C | C | C | C | C | C | C |
| Llama Community License (version not specified) | да | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Gemma Terms of Use | да | C | C | C | C | C | C | C | ? | ? |
| Qwen LICENSE AGREEMENT | да | A | C | A | A | A | A | A | C | C |
| Qwen RESEARCH LICENSE AGREEMENT | да | C | X | C | C | C | C | C | C | C |
| Tongyi Qianwen LICENSE AGREEMENT | да | A | C | A | A | A | A | ? | C | C |
| Tongyi Qianwen RESEARCH LICENSE AGREEMENT | да | ? | X | ? | ? | ? | ? | ? | ? | ? |
| DEEPSEEK LICENSE AGREEMENT | да | C | C | C | C | C | C | C | ? | ? |
| Mistral AI Research License | да | C | X | C | C | C | C | C | C | ? |
| TII Falcon License | да | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| LFM Open License | да | A | ? | ? | ? | ? | ? | ? | ? | ? |

Главные условия по семействам:

| Семейство | Ключевые условия |
|---|---|
| Apache-2.0 | распространение: текст лицензии, копирайты + NOTICE; производная — пометка изменений |
| MIT, BSD-2 | текст лицензии и копирайт; BSD-3/3-Clear — ещё запрет endorsement |
| CC-BY-4.0 | указание авторства, ссылка/текст лицензии, пометка изменений, без доп. ограничений |
| CC-BY-SA-4.0 | + производная только под CC-BY-SA-4.0; дистилляция — вопрос (статус «адаптации» не ясен) |
| CC-BY-NC(-SA)-4.0 | только некоммерческое использование; коммерция — `X` |
| CreativeML RAIL-M / RAIL++-M | ограничения использования (Attachment A), их передача получателям, копия лицензии, уведомления, пометка изменений; дистилляция = производная |
| Llama 2 | AUP, копия соглашения, строка Notice, 700 млн MAU; дистилляция в другую LLM запрещена (§1.b.v) → вопрос |
| Llama 3 | + «Built with Meta Llama 3», префикс «Llama 3»; §1.b.v как у Llama 2 |
| Llama 3.1 / 3.2 / 3.3 / 4 | «Built with Llama», префикс «Llama», строка Notice, AUP, 700 млн MAU; дистилляция разрешена; 3.2 и 4 — предупреждение про ограничение AUP для мультимодальных моделей в ЕС |
| Gemma | Prohibited Use Policy; распространение (передача ограничений, копия, Notice, пометка изменений) — `?`, так как §3.1 не перепроверен в этой версии |
| Qwen LICENSE | 100 млн MAU, строка Notice, «Built with Qwen»/«Improved using Qwen» для производных |
| Qwen RESEARCH | только некоммерческое (исследования/оценка) |
| Tongyi Qianwen | 100 млн MAU, Notice; «не улучшать другие LLM» → дистилляция `?` |
| DeepSeek | ограничения использования; распространение (включая хостинг для третьих лиц) — `?` (частично сверено) |
| Mistral Research (MRL) | только исследования/некоммерческое; Notice «Licensed by Mistral AI…»; распространение производных — `?` |
| TII Falcon, LFM, OpenRAIL/BSD/Llama без варианта | условия зависят от версии/не сверены → `?` (LFM: коммерция только ниже $10 млн выручки) |

## Источники и статус проверки (17.12.2026)

Сверено по опубликованным текстам: Llama 2 (github meta-llama/llama), Meta Llama 3
(meta-llama/llama3), Llama 3.1/3.2/3.3/4 (meta-llama/llama-models), Qwen LICENSE (Qwen2.5-72B),
Qwen RESEARCH (Qwen2.5-3B), Tongyi Qianwen (Qwen-7B), DeepSeek LICENSE-MODEL, MRL-0.1,
CreativeML RAIL-M (CompVis) и RAIL++-M (SDXL), TII Falcon (страница условий), LFM Open License
(LFM2-1.2B). Apache-2.0, MIT, BSD, CC — общеизвестные тексты.

**Не перепроверено** (и поэтому `?` или помечено): Gemma Terms of Use §3.1 (адрес
перенаправляет на gemma.ai), ограничение ЕС в AUP Llama 3.2/4 (страницы AUP перенаправляют) —
добавлено как условие-предупреждение; пункты DeepSeek §4(c–e); распространение производных
MRL; Tongyi Qianwen RESEARCH; отдельные версии Falcon. Перед повышением версии матрицы эти
пункты надо сверить.

## Ограничения

- Не юридическая консультация; таблица — снимок условий на дату версии.
- Тексты лицензий не встраиваются в бинарник (кроме тестовых фикстур Apache-2.0 и MIT);
  исходный текст хранит вызывающий в `LicenseRecord.text`.
- Отпечатки — по ключевым фразам, не полное сравнение текста; изменённый текст с теми же
  ключевыми фразами будет опознан как исходная лицензия (хэш текста при этом другой, и
  решение пользователя по старому тексту на него не распространяется).
- Версии CC кроме 4.0, ND-варианты, GPL/AGPL, BigScience RAIL и прочие — не закодированы и
  идут как «неизвестная» (вопрос на каждую операцию).
- Строки UI (kk/ru/en) — в волне B; здесь только стабильные коды причин и типы условий.

## Проверка

```
export CARGO_TARGET_DIR=$HOME/.cache/jafari-nano/target
cargo test -p nano-license          # 55 unit + 2 интеграционных
cargo clippy -p nano-license --all-targets -- -D warnings
cargo run -p nano-license --example print_matrix
```
