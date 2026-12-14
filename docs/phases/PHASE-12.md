# Phase 12 — Desktop Application: отчёт

- Дата: 2026-12-02, ветка `feat/phases-1-12`.
- Объём: каталог `desktop/` (Tauri 2 + React + TypeScript) и этот файл. `crates/*`,
  `sdk/`, `docs/api/`, корневой `Cargo.toml` не менялись. Запросы к ним — в §9.
- Стенд: WSL2 (Ubuntu 24.04), 4 vCPU, 11.7 GiB RAM, без GPU. Node 24.21 (nvm),
  pnpm 12.23, Rust 1.100. Параллельно работали другие агенты.
- Desktop — **клиент HTTP API** `jafari-nano serve` (TD-007, TD-010). Модели загружает
  только демон, Desktop лишь просит его об этом.

## 1. Что сделано

### 1.1 Структура

| Путь | Что там |
|---|---|
| `desktop/src/api/` | Типизированный клиент API v1: `client.ts` (единственный модуль с сетью), `types.ts` (wire-типы по исходникам `nano-api` и `docs/api/openapi.json`), `sse.ts` (инкрементальный SSE-парсер), `errors.ts` (`NanoApiError` по конверту `{error:{code,…}}`), `metrics.ts` (парсер Prometheus `/metrics`), `router.ts` (нормализация `router/stats`), `jobs.ts` (ожидание задач с backoff) |
| `desktop/src/daemon/` | `bridge.ts` — единственный вызов IPC (4 команды); `store.ts` — подключение (Tauri или браузер), опрос `/health` и `/ready`, переподключение; `ConnectionPanel.tsx` — экран «нет связи» |
| `desktop/src/features/*` | 11 разделов ТЗ §10 |
| `desktop/src/shared/ui`, `src/styles` | Кит и токены **StudentHub** (`apps/web/src/shared/ui`, `globals.css`), перенесены почти дословно: кнопки, поля, Select, Modal/Dialog/AlertDialog/useConfirm, Table, MetricTile, SectionPanel, SettingRow, PageHeader, SegmentedTabs, состояния, набор `chart` (палитра, Meter, BarList), Inter. Правила — `desktop/DESIGN_RULES.md`, перевод экранов — `desktop/DESIGN_MIGRATION.md` (§1.4) |
| `desktop/src/components/` | Доменные сборки над китом: `Page` (каркас страницы StudentHub), `QueryView`/`ErrorState`/`Unavailable`/`OfflineHint` (асинхронная область с ошибками демона), `JobCard`, `useApiErrorToast`; `data.tsx` (`Stat`, `Table`, …) — переходные обёртки, удаляются после перевода экранов |
| `desktop/src-tauri/` | Оболочка: `daemon.rs` (поиск/запуск/остановка демона), `probe.rs` (`GET /health` по loopback на std::net), `paths.rs` (data dir, config, порт, CORS, поиск бинарника), `lib.rs` (команды, выход), capabilities, CSP |
| `desktop/e2e/` | Playwright: mock-демон, запуск настоящего `serve`, спеки, скриншоты |

### 1.2 Разделы и их состояние

Во всех разделах есть загрузка (скелетон), ошибка (текст по коду + «Повторить») и
честное пустое состояние. Чего API не отдаёт — блок `Unavailable` с нужным эндпоинтом и
CLI-командой, которая показывает это сейчас. Выдуманных чисел нет: неизвестное
показывается как «—» с причиной.

| Раздел | Источник | Работает | Недоступно (нужно в API) |
|---|---|---|---|
| Обзор | `system`, `hardware`, `/metrics`, `/ready`, `jobs`, `router/stats` | Движок, модель, рантайм, API; CPU (по двум замерам), RAM, GPU; запросы и задержка инференса из `/metrics`; очередь; готовность; задачи | Токены/с и средняя задержка движка без `EngineStats` → «—» (`GET /api/v1/stats` или `EngineStats` в `router/stats`) |
| Playground | `POST /v1/chat/completions` (SSE), `models`, `requests/{id}/cancel` | Сессии (localStorage), модель, Fast/Standard/Deep, память сессии, стрим, отмена, маршрут и «почему», время/токены/tok/s, время на клиенте. Без роутера `auto` скрыт, отвечает выбранная модель | — |
| Модели | `models`, `models/{id}`, load/unload/delete, `POST models` | Реестр, импорт GGUF (задача с прогрессом), загрузка (задача), выгрузка, удаление (+файл), отчёт совместимости и лимиты | — |
| Рантаймы | `runtimes`, `runtimes/status` | Сборки, активная, супервизор (spawn/crash/restart), загруженные инстансы, очередь | — |
| Оборудование | `hardware`, `system` | CPU/SIMD, память/cgroup, GPU, топология, профиль и лимиты, заметки | Рекомендации оптимизации (`GET /api/v1/optimize/recommendations`; сейчас `jafari-nano optimize recommend`) |
| Бенчмарк | `benchmark?full=true`, `benchmark/run` | Запуск micro (задача), история, сравнение двух (медианы, дельта по `better`, noisy), экспорт JSON (файл/буфер) | Остальные наборы — CLI-only по дизайну API |
| Знания | `knowledge`, `knowledge/search`, `knowledge/documents` | Статистика, документы с фильтром коллекции, добавление файла/текста/пути (задача), поиск hybrid/BM25/векторы | Удаление (`DELETE /api/v1/knowledge/documents/{id}`, `DELETE /api/v1/knowledge/collections/{name}`) |
| Память | `memory/stats`, `cache/stats` | Агрегаты памяти и счётчики, слои кэша (hit rate, записи, байты) | Списки сессий/фактов (`GET /api/v1/memory/sessions`, `/facts`), очистка/TTL (`POST /api/v1/memory/clear`, `DELETE …/sessions/{id}`) |
| Маршрутизатор | `router/stats` | Решения, эскалации, время решения, маршруты/классы/стадии/детекторы, движок и валидация, история решений | С движком `pinned-model` весь раздел — `Unavailable` (API отвечает 501); история — если API отдаёт `recent` |
| API | `system`, `/metrics`, `/openapi.json`, IPC | Сервер, адрес, авторизация, владелец; запуск/остановка sidecar; ключ API (только в памяти); лимиты; трафик по маршрутам; вывод sidecar; таблица OpenAPI | Ключи (`GET/POST/DELETE /api/v1/keys`; сейчас `jafari-nano api-keys`), логи (`GET /api/v1/logs`; сейчас `jafari-nano logs`) |
| Настройки | `system`, localStorage | Тема, автозапуск демона, адрес в браузерном режиме, очистка истории Playground; действующие значения демона (только чтение) | Полный конфиг и правка (`GET/PATCH /api/v1/config`); обновления — Phase 14 |

### 1.3 Оболочка Tauri и sidecar

- **Поиск демона** (`daemon_status`): свой sidecar → `<data_dir>/daemon.json` (как его
  пишет `serve`) → `http://127.0.0.1:<api.port>`. Каждый кандидат подтверждается
  `GET /health`. Адрес не из loopback в `daemon.json` игнорируется. Data dir, config и
  порт вычисляются как в `nano_core::config` (env → config.toml → платформа), без
  линковки `nano-core`.
- **Запуск** (`daemon_start`): если демон уже работает — только подключение (второй не
  стартует). Иначе `jafari-nano serve` через `std::process::Command`:
  - бинарник: `JAFARI_NANO_BIN` → рядом с Desktop (`jafari-nano` или
    `jafari-nano-<triple>`) → debug: `target/{release,debug}` репозитория → `PATH`;
  - ребёнку передаются `JAFARI_NANO_ENGINE__DATA_DIR` и `JAFARI_NANO_API__PORT` (те,
    что смотрит оболочка), `JAFARI_NANO_API__CORS_ORIGINS` (origins пользователя +
    `tauri://localhost`, `http://tauri.localhost`, в debug ещё Vite) и те же
    `HOME`/`XDG_*`/`APPDATA`;
  - stdout/stderr — в кольцевой буфер 200 строк (видно в разделе API и на экране
    подключения); ожидание `/health` до 45 с; если процесс умер — ошибка с его выводом.
- **Остановка** (`daemon_stop`, выход из приложения): **только свой** sidecar. Unix —
  SIGTERM (как `jafari-nano stop`: `serve` дожидается запросов и выгружает модели),
  15 с, затем kill. Windows — `taskkill /T /F` (дерево, вместе с llama-server).
  Внешний демон не трогается: состояние говорит «запущен не из Desktop».
- **Безопасность.** Плагинов нет (shell/fs/opener не подключены). Capability `default`
  разрешает окну `main` ровно 4 команды. CSP: `default-src 'self'`,
  `script-src 'self'`, `connect-src` — только IPC и loopback, `object-src`/`frame-src`
  `'none'`, `freezePrototype`. Шрифты в бандле, внешних запросов нет.
- **CORS.** Webview — кросс-доменный клиент демона. Для sidecar origins задаются через
  env. Если внешний демон отвечает оболочке, но не webview, UI показывает
  `corsBlocked` и готовый фрагмент `config.toml`.

### 1.4 Дизайн-система StudentHub

Desktop переведён на визуальный язык и правила компонентов StudentHub
(`studenthub/docs/DESIGN_SYSTEM.md`): токены цвета, радиус `0.625rem` и его шкала, шкала
контролов 32/36/40/44, ореол фокуса, поверхности кольцом, токены движения — из
`globals.css` StudentHub; кит `shared/ui` перенесён из StudentHub почти дословно
(`next-intl`/`next/link` заменены шимами), недостающее (`Table`, `MetricTile`, `Modal`,
`useConfirm`, `Alert`, `Progress`, `ErrorState`, `SettingRow`, `KeyValueList`, `chart`)
добавлено. Сетка Jafari Terminal (24/28/32/40, `tokens.css`, `desktop.css`) удалена.
Оболочка окна (`AppShell`) переведена; экраны переводятся по `desktop/DESIGN_MIGRATION.md`,
до перевода работают через временные псевдонимы (`styles/legacy.css`, `PageGrid`,
`components/data.tsx`).

Отклонения от StudentHub (окно вместо адаптивного веба, курсор-стрелка, выделение текста,
один язык, нет маршрутов, моноширинный для технических значений и др.) перечислены с
причинами в `desktop/DESIGN_RULES.md` §10. Проверки: блок «design system» в
`src/architecture.test.ts` (импорты слоёв, `radix-ui` только в ките, только токены цвета,
лестница зазоров, шкала z-index, храповые списки `LEGACY_FILES`/`RAW_CONTROL_FILES`,
которые только сокращаются), ESLint `no-restricted-imports`, тесты кита StudentHub
(контраст токенов, таблица, вкладки). Попутно исправлена проверка «только loopback» для
стилей: Vitest подменял CSS пустой строкой, и стили проверялись вхолостую.

## 2. Критерии выхода

| Критерий | Статус | Доказательство |
|---|---|---|
| Core работает без Desktop | Выполнен | Desktop — отдельный каталог со своим `[workspace]`; ни один crate от него не зависит. E2E запускает обычный `jafari-nano serve` без Desktop. Desktop нужен только для UI |
| Desktop никогда не загружает модели сам | Выполнен | (1) `the_shell_links_no_engine_crate` (src-tauri): в `Cargo.toml` и во всём разрешённом `Cargo.lock` нет `nano-*`, `jafari-nano`, `llama*` и path-зависимостей в `crates/`. (2) `cargo tree` оболочки: 0 таких пакетов. (3) `src/architecture.test.ts`: сетевой ввод-вывод только в `src/api/client.ts`, IPC только в `src/daemon/bridge.ts` (4 команды управления процессом), удалённых origins нет в коде, CSS и `index.html`. (4) Capability и CSP не дают webview ничего, кроме IPC и loopback HTTP |
| 11 разделов ТЗ §10 | Выполнен | §1.2; E2E проходит все 11 против настоящего демона и mock без ошибок |
| Loading/error/empty, без выдуманных чисел | Выполнен | `screens.test.tsx` (скелетон, ошибка с кодом и повтором, пустое состояние, «—» с причиной); E2E `offline` и `dashboard reports the real daemon` |
| Sidecar: подключиться или запустить, останавливать только свой | Выполнен | `daemon.rs`: тесты внешнего демона (найден, `start` не плодит второй, `stop` отказывает), fake-sidecar на python (запущен, свой, остановлен SIGTERM), и `real_serve_as_a_sidecar` с настоящим бинарником (`daemon.json` с pid ребёнка, повторный `start` = тот же pid, `stop` — демон сам удаляет `daemon.json`) |

## 3. Тесты и проверки

| Проверка | Команда (из `desktop/`) | Результат |
|---|---|---|
| Типы | `pnpm typecheck` | OK |
| Линтер | `pnpm lint` | OK |
| Формат | `pnpm format:check`, `cargo fmt --check` (src-tauri) | OK |
| Unit/компоненты | `pnpm test` | 14 файлов, 76 тестов OK: SSE (разрывы чанков, CRLF/CR, многострочные data, multibyte), Prometheus, клиент (URL/ключ, конверт ошибок, 503 `/ready`, timeout/network/aborted, стрим с `nano`, `final_output`, ошибка в стриме, upload), router/stats, задачи, сравнение бенчмарков, CPU, хранилище Playground, подключение (браузер и Tauri через `mockIPC`), экраны, архитектура, форматирование, кит |
| Сборка | `pnpm build` | OK: JS 554 kB (171 kB gzip), CSS 66 kB, Inter в бандле |
| Rust | `CARGO_BUILD_JOBS=2 cargo check --all-targets`, `cargo clippy --all-targets -- -D warnings`, `cargo test` (в `desktop/src-tauri`) | OK; 20 тестов + 1 `#[ignore]` с настоящим бинарником (`JAFARI_NANO_TEST_BIN=… cargo test -- --include-ignored` — 21/21) |
| Бинарник оболочки | `CARGO_BUILD_JOBS=2 cargo build` | OK (окно не запускалось: правило «без GUI») |
| E2E | `JAFARI_NANO_BIN=… NANO_E2E_RUNTIME_DIR=… NANO_E2E_MODELS_DIR=… pnpm e2e` | 12/12 OK, headless Chromium, `vite preview` |

E2E подробнее:

- **Настоящий `jafari-nano serve`** (бинарник из `target/debug`, изолированные HOME,
  XDG и data dir, порт 18691, origin preview в CORS): все 11 разделов; Обзор
  (`pinned-model`, токены/с «—»); Маршрутизатор — `Unavailable` (501); Знания —
  индексация текста задачей и поиск BM25; **Playground с реальной моделью**: импорт
  `SmolLM2-135M-Instruct-Q4_K_M.gguf` на месте через UI (задача демона) → стрим ответа
  через llama.cpp b12859, метрики демона (≈50 tok/s на стенде).
- **Mock-демон** (`e2e/mock-daemon.ts`, данные из `src/test/fixtures.ts`): то, что
  требует подключённого Nano Router, — объяснение маршрута в Playground, статистика и
  история решений, счётчики движка на Обзоре, сравнение бенчмарков, отчёт совместимости.
- Без бинарника real-спеки пропускаются с причиной; без runtime/models — только тест с
  реальной моделью.

## 4. Скриншоты

`desktop/e2e/screenshots/`, 1280 px, светлая тема, headless Chromium; окно растягивается
на высоту контента.

| Файл | Что видно |
|---|---|
| `real-dashboard.png` … `real-settings.png` (11) | Каждый раздел против настоящего демона без модели: реальные значения, честные «—» и блоки `Unavailable` |
| `real-knowledge-indexed.png` | Документ проиндексирован задачей, найден BM25 |
| `real-models-registered.png` | Модель импортирована через UI |
| `real-playground.png` | Ответ реальной модели, метрики демона, плашка «Nano Router не подключён» |
| `mock-playground.png` | Маршрут «Алгоритм», «почему этот маршрут», альтернативы, request_id |
| `mock-router.png` | Статистика роутера и история решений |
| `mock-dashboard.png` | Обзор со счётчиками движка (токены/с) |
| `mock-benchmark-compare.png` | Сравнение двух результатов |
| `mock-model-detail.png` | Отчёт совместимости модели |
| `offline.png` | Нет демона: панель подключения, ни одного числа |

Числа на `mock-*` — фикстуры теста, не замеры.

## 5. Зависимости

Версии закреплены точно (`.npmrc save-exact`), те же, что в Jafari Terminal. Лицензии
разрешительные; шрифт — OFL-1.1 (исключение, как в Terminal).

| Пакет | Версия | Лицензия | Зачем |
|---|---|---|---|
| react, react-dom | 19.3.1 | MIT | UI (TD-010) |
| radix-ui | 1.8.1 | MIT | Dialog/AlertDialog/Select/Tooltip/Checkbox кита |
| zustand | 5.1.0 | MIT | Состояние подключения, UI, Playground |
| @tauri-apps/api | 2.13.0 | Apache-2.0/MIT | `invoke` в `bridge.ts` |
| class-variance-authority, clsx, tailwind-merge | 0.7.1, 2.1.1, 3.7.0 | Apache-2.0, MIT, MIT | Варианты и классы кита |
| lucide-react | 1.84.0 | ISC | Иконки |
| sonner | 2.0.8 | MIT | Тосты |
| tw-animate-css | 1.4.0 | MIT | Анимации кита |
| @fontsource-variable/inter | 5.3.0 | OFL-1.1 | Шрифт в бандле (без сети) |
| dev: vite 8.4.0, @vitejs/plugin-react 6.3.0, tailwindcss + @tailwindcss/vite 4.3.5, typescript 6.0.3, eslint 10.16.0 (+ typescript-eslint, react-hooks, globals), prettier 3.10.1, vitest 5.1.2, jsdom 31.0.1, @testing-library/react + jest-dom, @playwright/test 1.65.1, @tauri-apps/cli 2.13.0, @types/* | — | MIT/Apache-2.0 | Сборка, проверки, тесты |
| Rust: tauri 2.13 (без features и плагинов), tauri-build 2.8, serde, serde_json, toml 0.9; dev: tempfile 3 | — | MIT/Apache-2.0 | Оболочка; `toml` — прочитать 3 ключа config.toml. HTTP-клиент не нужен: `/health` — std::net |

Убрано из набора Terminal: xterm, плагины Tauri, user-event.

## 6. Черновики TD

- **TD-010 (уточнение).** Desktop переиспользует кит Jafari Terminal копией в
  `desktop/src/shared/ui` (те же версии; модалки на Radix Dialog). Оболочка — отдельный
  пакет без зависимостей от engine-крейтов; это проверяется тестом.
- **TD-031 (предложение). Sidecar без shell-плагина.** Оболочка запускает и
  останавливает `jafari-nano serve` через `std::process` (SIGTERM / `taskkill /T`), а не
  через `tauri-plugin-shell`: webview не получает права запускать процессы, у него
  только 4 команды. Останавливается только процесс, запущенный этим Desktop.
- **TD-032 (предложение). Origins Desktop в CORS.** Sidecar получает
  `JAFARI_NANO_API__CORS_ORIGINS` = origins пользователя + `tauri://localhost`,
  `http://tauri.localhost`. Внешний демон без них распознаётся (`/health` из оболочки
  проходит, из webview нет), UI даёт готовую строку конфига. Альтернатива — проксировать
  HTTP через IPC — отклонена: стрим SSE и единый клиент для браузера и Tauri.
- **TD-033 (предложение). Клиент до SDK.** Пока `sdk/typescript` нет, Desktop держит
  тонкий типизированный клиент в `desktop/src/api` (форма как в TD-028). Замена на SDK
  трогает только этот каталог.

## 7. Риски и ограничения

- **Windows и macOS: сборка и тесты оболочки — в CI, окно — нет** (§10).
  `taskkill /T /F` — жёсткая остановка без drain (так же делает `jafari-nano stop`):
  `daemon.json` остаётся и распознаётся как устаревший; проверено тестом
  `real_serve_as_a_sidecar` на Windows.
- **Внешний демон без origins Desktop** не виден из webview, пока пользователь не
  добавит `cors_origins` и не перезапустит его (UI это объясняет).
- **Ключ API** хранится только в памяти: после перезапуска Desktop его надо ввести
  снова. Keyring не подключался (лишняя зависимость при выключенной по умолчанию
  авторизации).
- **Бандл** 554 kB JS без разделения на чанки — для локального приложения допустимо.
- **Упаковка** в `tauri.conf.json` выключена (`bundle.active = false`, dev-сборкам
  sidecar не нужен); пакеты собираются с наложением `tauri.bundle.conf.json` (§10).
- **Окно Tauri не открывалось** на стенде (правило «без GUI»): проверены сборка,
  команды (unit) и тот же фронтенд в Chromium. Ручной прогон окна — до релиза.
- `src-tauri/permissions/autogenerated/` генерирует `tauri-build`; перегенерируется при
  сборке.

## 8. Как запустить

```bash
cd desktop
source ~/.nvm/nvm.sh && nvm use 24
pnpm install --frozen-lockfile
pnpm dev                       # браузерный режим: VITE_NANO_URL или http://127.0.0.1:8690
pnpm tauri dev                 # окно Desktop (найдёт или запустит jafari-nano serve)
pnpm test && pnpm e2e          # e2e: JAFARI_NANO_BIN, опционально NANO_E2E_RUNTIME_DIR / NANO_E2E_MODELS_DIR
```

## 9. Запросы к другим владельцам

1. **Корневой `Cargo.toml`:** добавить `desktop/src-tauri` в `members` (и удалить
   пустой `[workspace]` из `desktop/src-tauri/Cargo.toml`), либо явно оставить его
   отдельным workspace (тогда Tauri не попадёт в корневой `Cargo.lock` и сборку CLI).
2. **API (`nano-api`):**
   - `GET /api/v1/stats` (`EngineStats`: токены/с, задержка, ошибки) и/или `recent`
     (`DecisionRecord[]`) в `GET /api/v1/router/stats`;
   - `GET/POST/DELETE /api/v1/keys`;
   - `GET /api/v1/logs`;
   - `GET /api/v1/config`, `PATCH /api/v1/config`;
   - `GET /api/v1/memory/sessions`, `GET /api/v1/memory/facts`,
     `DELETE /api/v1/memory/sessions/{id}`, `POST /api/v1/memory/clear`;
   - `DELETE /api/v1/knowledge/documents/{id}`,
     `DELETE /api/v1/knowledge/collections/{name}`;
   - `GET /api/v1/optimize/recommendations`;
   - схема `RouterStats` в OpenAPI сейчас без полей — описать.
3. **SDK:** когда появится `sdk/typescript`, Desktop переходит на него (TD-033).

## 10. Сборка на Linux, Windows и macOS (дополнение, 2026-12-15)

Workflow `Desktop` (`.github/workflows/desktop.yml`) и общий `Packages`
(`.github/workflows/packages.yml`); запуск — PR и push в main/develop, меняющие
`desktop/`, `packaging/`, `scripts/release/` или эти workflow, еженедельно и вручную.

- **Фронтенд** (ubuntu): `pnpm typecheck`, `lint`, `format:check`, `test`, `build`.
- **Daemon** собирается для `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`,
  `x86_64-pc-windows-msvc`, `aarch64-apple-darwin` (release, `--locked`).
- **Оболочка на каждой ОС** (ubuntu-22.04, windows-latest, macos-latest):
  `cargo test -- --include-ignored` с `JAFARI_NANO_TEST_BIN` = только что собранный
  daemon этой ОС, то есть и `real_serve_as_a_sidecar` (старт настоящего `serve` как
  sidecar, повторный `start` без второго процесса, остановка своего). Тест раньше
  предполагал XDG-каталог данных и удаление `daemon.json` после остановки; теперь data dir
  задаётся явно, а на Windows (`taskkill /F`) проверяется только, что демон остановлен.
- **Установщики с sidecar** (`scripts/release/build-desktop.sh`, наложение
  `src-tauri/tauri.bundle.conf.json`): daemon копируется в
  `src-tauri/binaries/jafari-nano-<triple>[.exe]` (`externalBin`) и ставится рядом с
  `jafari-nano-desktop` как `jafari-nano[.exe]` — первый кандидат `paths::find_binary`.
  Linux: deb, rpm, AppImage; Windows: NSIS (для текущего пользователя), MSI; macOS: dmg.
  В пакетах productName — «Jafari Nano Desktop» (пакет `jafari-nano-desktop`), чтобы не
  совпасть с пакетом CLI `jafari-nano`; deb/rpm Desktop содержат тот же systemd user unit
  и замещают `jafari-nano` (`Provides/Conflicts/Replaces`).
- **Подпись** — только в `Release` и только при наличии секретов
  ([SIGNING](../release/SIGNING.md)); в CI пакеты не подписаны, macOS — ad hoc.

Результаты (PR #11, `ci/packaging`): пробный прогон `Release` целиком зелёный на трёх ОС —
[run 49373802893](https://github.com/startupjafari/jafari-nano/actions/runs/49373802893):
daemon для 4 целей, тесты оболочки с настоящим sidecar на Linux, Windows и macOS, 17 файлов
релиза (CLI tar.gz/zip, deb/rpm x86_64 и arm64, Desktop deb/rpm/AppImage, NSIS/MSI, dmg,
три SBOM) и `SHA256SUMS`. Установка CLI deb и `systemd-analyze verify` юнита —
[job 151925063231](https://github.com/startupjafari/jafari-nano/actions/runs/49365779288/job/151925063231). Окно Desktop на Windows/macOS вручную всё ещё не
открывалось — пункт [чек-листа релиза](../release/RELEASE_CHECKLIST.md) §2.

