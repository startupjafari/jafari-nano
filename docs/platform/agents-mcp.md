# Агенты, Tool Calling и MCP (ТЗ-3 §23, §21 «Агенты»)

Что сделано: вызов функций в OpenAI-совместимом `/v1/chat/completions`, встроенные
инструменты, агенты (хранение, запуски со стримом шагов, транскрипты), MCP-сервер
(stdio через `jafari-nano mcp` и Streamable HTTP на daemon'е), раздел «Агенты» в Desktop/Web.

## 1. Tool calling в `/v1/chat/completions`

**Почему не Jinja.** llama-server у нас запускается без `--jinja`, а Jafari runtime шаблонов
не исполняет. Поэтому разговор с инструментами рендерится **в коде**
(`crates/nano-infer/src/toolcall.rs`) под семейство модели, и генерация идёт сырым промптом
(`/completion` у llama-server, токенизация со special-токенами у Jafari runtime).

| Формат | Когда | Как модель видит инструменты | Как разбирается вызов |
|---|---|---|---|
| `hermes` | шаблон ChatML (`<|im_start|>`/`<|im_end|>`): Qwen2.5/Qwen3, SmolLM2, Hermes | `# Tools … <tools>{json}</tools>` в system, результаты — `<tool_response>` в user-ходе | `<tool_call>{"name", "arguments"}</tool_call>` |
| `llama3` | шаблон Llama 3.x (`<|start_header_id|>`) | JSON-описания в user-ходе, результаты — роль `ipython` | JSON `{"name", "parameters"}` (также `<|python_tag|>`) |
| `generic` | остальное (нет шаблона, base-модели) | текстовая инструкция с JSON-схемами | те же JSON-формы |

Рендер Hermes сверен байт в байт с настоящими шаблонами Qwen2.5-0.5B и Qwen3-0.6B
(jinja2 3.1.2, как в HF): тесты `hermes_matches_the_qwen25_template`, `hermes_qwen3…`.

**Парсер** терпим к тому, что пишут маленькие модели: незакрытый `<tool_call>`, аргументы
строкой JSON, обёртка `function`, JSON в ```` ``` ````, массив вызовов, несколько объектов
через `;`. Неизвестное имя функции или не-объект в аргументах — это текст, а не вызов.
Ограничения: разбор ≤ 256 КиБ, ≤ 8 вызовов, аргументы ≤ 32 КиБ, имя ≤ 64. Паники нет на
любом входе (тест на мусорном вводе).

**`tool_choice`.** `auto` — модель решает. `none` — инструменты не показываются и не
разбираются. `required` / `{"function": {"name"}}` — ответ **начинается** с префикса вызова
(`<tool_call>\n{"name": "` или с уже вписанным именем), т.е. вызов форсируется
префиллом, а не просьбой в промпте.

**Стрим.** `StreamFilter` удерживает текст, пока он может оказаться началом разметки
вызова; разметка не попадает в `delta.content`. Вызовы приходят чанком
`delta.tool_calls` целиком (index, id, type, function{name, arguments}), затем
`finish_reason: "tool_calls"`.

**Ограничения.** Только закреплённая локальная модель (llama-server, Jafari runtime);
`model: auto` → `unsupported` (роутер tool-запросы не маршрутизирует); удалённые
OpenAI-совместимые бэкенды — `unsupported`. `strict` не навязывается при генерации
(нет грамматики), аргументы только проверяются на JSON-объект. Устаревшие
`functions`/`function_call` — `unsupported`.

## 2. Встроенные инструменты

Реестр — `crates/nano-api/src/agents/tools.rs`. Инструменты **только оборачивают
существующие возможности daemon'а**: вызывают те же обработчики API в процессе
(`internal_router` + `tower::oneshot`) от имени вызывающего (его tenant и права). Нет
shell, нет произвольного HTTP, нет записи файлов, нет путей от модели.

| Инструмент | Что | Права |
|---|---|---|
| `list_models`, `model_info` | библиотека моделей | все |
| `hub_search`, `hub_model` | каталог (HF/ModelScope/…) — open-world | все |
| `license_check` | вердикт лицензии | все |
| `downloads_status`, `job_status` | очереди | все |
| `download_model` | поставить загрузку; **никогда** не подтверждает лицензию сам (409 → «подтвердите в Model Hub») | **admin** |
| `optimize_model` | Jafari Nano Optimization (задача) | **admin** |
| `hardware_report`, `hardware_recommend` | железо и «потянет ли» | все |
| `knowledge_search` | поиск по базе знаний tenant'а | все |
| `calculate` | точный ответ Algorithmic Engine (nano-algo) | все |
| `current_time` | время/дата в зоне (jiff, IANA) | все |
| `chat` | генерация локальной моделью — **только для MCP** (агентам не дается) | все |

Admin-инструменты отказываются **в момент вызова** для не-admin ключа (и в агентах, и в
MCP), даже если агент их содержит. Аргументы проверяются по JSON-схеме инструмента
(подмножество: type/required/enum/min/max/длины), ответ инструмента обрезается
(агенту — 6000 байт, MCP — 256 КиБ).

## 3. Агенты

Агент = `{id, name, description, model (null = выбрать), system_prompt, tools[],
max_steps ≤ 16, temperature}`; хранится в SQLite daemon'а (`nano.db`, таблицы
`agent_agents`, `agent_runs`). При первом старте создаются пресеты: `model-scout`,
`optimizer-assistant`, `calculator`. Изменения — только admin.

**Запуск** `POST /api/v1/agents/{id}/runs {input, conversation?, stream}`: цикл
«генерация → вызовы → результаты → …» до ответа без вызовов, не больше `max_steps`
генераций; последняя разрешённая — с `tool_choice: none` (`finish_reason: max_steps`).
SSE-события: `run`, `step`, `delta`, `tool_call`, `tool_result` (ok, result|error, ms),
`final`, `error`, `cancelled`, затем `[DONE]`. Заголовок `X-Nano-Run-Id`. Закрытие стрима
или `POST …/runs/{run}/cancel` отменяет (через общий реестр in-flight). Дедлайны: 10 мин на
запуск, 2 мин на инструмент. Запуск без потока (`stream: false`) — обычный HTTP-запрос и ограничен ещё
`api.request_timeout_secs` (по умолчанию 300 с): по его истечении запуск отменяется. Для
долгих запусков (большая модель, медленный CPU) — `stream: true` (CLI `agents run` по
умолчанию так и делает). Транскрипт (все события) сохраняется, последние 100 на
агента; не-admin видит только запуски своего tenant'а. Незавершённые при рестарте запуски
помечаются `failed` («interrupted»).

### CLI: `jafari-nano agents`

Только через daemon (агенты и запуски живут в его `nano.db`, как загрузки); без daemon'а —
«агенты выполняются в демоне: запустите `jafari-nano serve`…», код 7. `JAFARI_NANO_URL` и
`JAFARI_NANO_API_KEY` — как у всех клиентских команд. Человеческий вывод на kk/ru/en
(`--lang`), `--json` — английский JSON ответа API.

```bash
jafari-nano agents list                       # ID, название, модель (auto), пресет, инструменты
jafari-nano agents show calculator            # всё определение, включая системный промпт
jafari-nano agents run calculator "Сколько будет 17% от 2350?"
jafari-nano agents run calculator "…" --no-stream   # дождаться конца и вывести разом
jafari-nano agents run calculator "…" --json        # готовый объект запуска (stream: false)
jafari-nano agents runs calculator [--limit N]      # недавние запуски: id, статус, шаги, начало, задача
jafari-nano agents runs calculator run-…            # транскрипт сохранённого запуска
jafari-nano agents create "Имя" [--id] [--model M|auto] [--system-prompt T | --system-prompt-file F] \
    [--tools a,b] [--max-steps N] [--temperature T] [--description D]
jafari-nano agents update ID [--name …] [те же параметры; --tools "" — без инструментов]
jafari-nano agents delete ID
```

`agents run` идёт потоком (SSE `stream: true`): заголовок, вызовы инструментов
(`→ calculate {"expression":"17% of 2350"}`) и результаты (`← calculate: ok · 3 ms · …`,
аргументы и результаты обрезаются до 160 символов в одну строку) и итог
(`-- steps: 2 · model finished the answer · run run-…`) — в **stderr**; текст ответа — в
**stdout** по мере генерации, так что `ANSWER=$(jafari-nano agents run …)` получает только
ответ. Ctrl-C: `POST …/runs/{run}/cancel`, затем поток закрывается (daemon и сам отменяет
запуск, когда клиент ушёл), код выхода 130. Ошибка запуска (событие `error`) отображается как
обычная ошибка daemon'а с тем же кодом выхода (например, нет модели → 7). С `--json` код
выхода тоже по статусу запуска (`failed` → код ошибки, `cancelled` → 130).

Модель на один запуск API не принимает (`RunRequest` — только `input`, `conversation`,
`stream`), поэтому у `agents run` нет `--model`: модель агента меняется через
`agents update ID --model M` (admin). `create`/`update`/`delete` требуют admin-ключ; отказ
daemon'а передаётся как есть (код 9).

## 4. MCP

Протокол 2025-06-18 (договаривается и 2025-03-26, 2024-11-05), JSON-RPC 2.0 без батчей,
крейт `crates/nano-mcp` (типы, диспетчер, stdio-транспорт).

- **Инструменты** — реестр выше + `chat`; не-admin ключ admin-инструменты не видит в
  `tools/list` и получает `isError` при вызове. Аннотации `readOnlyHint`,
  `openWorldHint`, `destructiveHint` заполнены.
- **Ресурсы** — `nano://models/{id}`: карточка модели + происхождение и лицензия.
- **Промпты** — агенты (системный промпт + ввод пользователя).

**Streamable HTTP** `POST /mcp` на daemon'е: те же ключи и rate limit, что у API;
`browser_guard` и **проверка Origin** (чужой Origin → 403); `initialize` выдаёт
`Mcp-Session-Id`, сессия привязана к ключу (tenant + key id), ≤ 256 сессий, простой — 1 ч;
нет сессии → 400, неизвестная → 404 (клиент переинициализирует); `MCP-Protocol-Version`
проверяется; уведомления → 202; `GET /mcp` → 405 (сервер ничего не шлёт сам);
`DELETE /mcp` завершает сессию.

**stdio** `jafari-nano mcp`: мост stdin/stdout ↔ `/mcp` daemon'а через nano-client
(`JAFARI_NANO_URL`, `JAFARI_NANO_API_KEY` как у всех клиентских команд). stdout — только
протокол; диагностика — stderr на kk/ru/en. Нет daemon'а → понятная ошибка в stderr, код 7.
Daemon перезапустился → мост сам открывает новую сессию исходным `initialize` и повторяет
запрос один раз.

### Подключение клиентов

Claude Desktop (`claude_desktop_config.json`):

```json
{ "mcpServers": { "jafari-nano": { "command": "jafari-nano", "args": ["mcp"],
  "env": { "JAFARI_NANO_API_KEY": "<API_KEY>" } } } }
```

Claude Code: `claude mcp add jafari-nano -- jafari-nano mcp` или по HTTP:
`claude mcp add --transport http jafari-nano http://127.0.0.1:8690/mcp`
(с ключом: `--header "Authorization: Bearer <API_KEY>"`).

Cursor (`~/.cursor/mcp.json`): `{"mcpServers": {"jafari-nano": {"url": "http://127.0.0.1:8690/mcp"}}}`
или `command`/`args` как у Claude Desktop.

Jafari Terminal: запись stdio-сервера `jafari-nano mcp` (готовый фрагмент — во вкладке MCP
раздела «Агенты»). `env` с ключом нужен только при `api.require_auth = true`.

Готовые фрагменты с адресом daemon'а показывает Desktop → «Агенты» → MCP.

## 5. Desktop / Web: раздел «Агенты»

`desktop/src/features/agents/`: список агентов (пресеты помечены), создание/редактирование
(модель, системный промпт, инструменты с локализованными названиями, шаги, температура),
экран запуска с живым стримом шагов (вызовы инструментов сворачиваются), «Стоп», история
запусков и открытие сохранённого транскрипта; вкладка MCP — статус, URL, список
инструментов и фрагменты конфигурации для Claude Desktop/Code, Cursor, Jafari Terminal.
Все строки на kk/ru/en.

## 6. Безопасность

- Мутации агентов — только admin; admin-инструменты проверяются при вызове.
- Инструменты не принимают путей и URL от модели (кроме идентификаторов каталога, которые
  проверяют сами обработчики хаба); загрузка никогда не подтверждает лицензию.
- `/mcp` закрыт так же, как API (ключи, rate limit), плюс проверка Origin (защита от
  DNS-rebinding), сессии привязаны к ключу.
- Все чтения ограничены (ответ внутреннего вызова ≤ 8 МиБ, строка stdio ≤ 4 МиБ, разбор
  ответа модели ≤ 256 КиБ); испорченный ввод — ошибка, не паника.

## 7. Измерения (живой прогон, 18.12.2026)

Стенд: WSL2, x86_64, CPU; release-сборка `jafari-nano`, отдельный каталог данных
(`~/.cache/jafari-nano/wave-d/agents/`, удалён после прогона). Модели — safetensors на
Jafari runtime, зарегистрированы in-place: **SmolLM2-135M-Instruct** (instruct, ChatML) и
**Qwen2.5-0.5B — базовая (не instruct) модель**; у неё в `tokenizer_config.json` есть
chat-шаблон Qwen с инструментами, поэтому формат — `hermes`. Скрипты прогона — вне
репозитория.

**Tool calling, `/v1/chat/completions`**: 10 запросов (5 «погода в городе» →
`get_weather{city}`, 5 арифметика → `calculate{expression}`), оба инструмента предложены,
`temperature: 0`, `max_tokens: 96`, `tool_choice: auto`. «Верно» = вызван нужный
инструмент и в аргументах есть нужное поле.

| Модель | Верных вызовов | Нужное имя | Время на 10 запросов |
|---|---|---|---|
| SmolLM2-135M-Instruct | **0/10** | 1/10 | 22 с |
| Qwen2.5-0.5B (base) | **9/10** | 9/10 | 77 с |

- SmolLM2-135M слишком мала: отвечает текстом, повторяет `<tools>` или пишет
  `<tool_call>` с выдуманным именем функции («Almaty Weather Forecast», «Compute») — такие
  блоки остаются текстом (неизвестное имя). Один вызов `calculate` был с мусорными
  аргументами (схему на OpenAI-пути проверяет клиент, не сервер).
- Qwen2.5-0.5B (base) пишет вызов **голым JSON без `<tool_call>`** и затем продолжает
  генерировать «следующий ход» (у базовой модели нет надёжного конца хода). Первый прогон
  дал 0/10 именно из-за этого; парсер теперь принимает ведущие JSON-вызовы и отбрасывает
  хвост (`leading_calls`, тест на реальном выводе) — второй прогон 9/10. Ошибка: «Compute
  1234 + 5678» → `get_weather{"city": "New York"}`. Аргументы `calculate` иногда не
  вычислимы («2 to the power of 10»).

**Агент** (Qwen2.5-0.5B base, инструменты `calculate` + `current_time`, `max_steps 4`,
6 запусков): **6/6** запусков сделали вызов, инструмент выполнился (`17 * 23` → 391,
`1234 + 5678` → 6912), результат ушёл модели; аргументы верны в 5/6 (на «время в UTC» модель
передала `Asia/Almaty`). **Финальный ответ после результата инструмента — мусор во всех 6**
(базовая модель не умеет продолжать после `<tool_response>`). Пресет `calculator` с его
системным промптом и вводом «… Use the calculate tool.» — 0 вызовов (модель повторила
вопрос и ушла в мусор). Вывод: механика агента работает на реальной модели, качество
ответа ограничено моделью; для осмысленных ответов нужна instruct-модель ≥ 0.5B (Qwen2.5-
Instruct/Qwen3 — в этот прогон не входили: Qwen3-0.6B 1.5 ГБ, выше лимита стенда).

**MCP stdio** (`jafari-nano mcp` → daemon): `initialize` (2025-06-18), `tools/list`
(15 инструментов), `tools/call hardware_report` — успех, `tools/call chat` (SmolLM2,
`max_tokens 32`) → «Hello!» за 0,2 с, `resources/list` → 2 модели, мост вышел с кодом 0 по
EOF. Пиковый RSS daemon'а за прогон с двумя моделями — 1,42 ГиБ.

Не измерялось: скорость и качество на llama-server (GGUF) и на instruct-моделях ≥ 0.5B.
