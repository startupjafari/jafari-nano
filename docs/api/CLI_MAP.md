# CLI: соответствие командам ТЗ-3 §22

Бинарник — `jafari-nano` (TD-025). Имена команд — по TD-049: `optimize` остаётся автотюном
рантайма (TD-039), работа с весами — в `genome`. Все команды принимают глобальные `--json`,
`--config`, `-v`, `--lang`. Ошибки в `--json` — `{"error": {...}}`, коды выхода общие
(`NanoError::exit_code`): 2 — неверный ввод, 4 — не найдено, 6 — не поддерживается,
7 — daemon/бэкенд недоступен, 9 — отказ в доступе / лицензия / целостность.

**Язык (TD-052).** Глобальный `--lang kk|ru|en` переводит человеческий вывод и `--help`;
без флага — `JAFARI_NANO_LANG`, затем локаль (`LC_ALL` > `LC_MESSAGES` > `LANG`), затем en.
`--json`, коды ошибок и коды выхода от языка не зависят. Устройство — `docs/platform/i18n.md`.

**Где выполняется.** Если daemon запущен (`daemon.json` в data dir или `JAFARI_NANO_URL`),
команда идёт к нему через `nano-client`; иначе выполняется в этом процессе теми же функциями
(`nano_api::platform::ops`), так что результат и ошибки совпадают. Исключения:
`pull`, `downloads` и `agents` требуют daemon (загрузка переживает команду, агенты и их
запуски хранятся в daemon'е); `import`/`models add`
всегда в процессе (файл принадлежит вызывающему пользователю, реестр общий).

| ТЗ-3 | Команда | API | Daemon |
|---|---|---|---|
| поиск в каталоге | `search [QUERY] [--source huggingface\|modelscope\|github\|url\|local] [--author] [--task] [--format gguf\|safetensors] [--sort downloads\|likes\|updated] [--limit N] [--cursor C]` | `GET /api/v1/hub/search` | любой |
| загрузка модели | `pull [SOURCE:]ID [--variant gguf:Q4_K_M] [--revision R] [--path DIR] [--name ID] [--display-name N] [--accept-license] [--commercial] [--no-wait]` | `POST /api/v1/downloads`, затем `GET /api/v1/downloads/events` (SSE; опрос `GET /downloads/{id}` — запасной путь) | **нужен** |
| импорт локальной модели | `import PATH [--id] [--mode copy\|hardlink\|move\|in-place] [--sha256] [--name] [--tier]` (= `models add`) | `POST /api/v1/models` | в процессе |
| очередь загрузок | `downloads list\|pause ID\|resume ID\|cancel ID` | `/api/v1/downloads/*` | **нужен** |
| настройки загрузок | `downloads settings [--rate-limit B/s] [--max-files N] [--max-files-per-download N]` | `GET/POST /api/v1/downloads/settings` | **нужен** |
| библиотека | `models list\|inspect\|remove\|load\|unload\|accept-license` (были) | `/api/v1/models*` | любой (`load`/`unload` — нужен) |
| файлы модели | `models files ID` | `GET /api/v1/models/{id}/files` | любой |
| происхождение | `models provenance ID` | `GET /api/v1/models/{id}/provenance` | любой |
| переименовать | `models rename ID "Имя"` | `POST /api/v1/models/{id}/rename` | любой |
| клонировать | `models clone ID NEW_ID [--name]` | `POST /api/v1/models/{id}/clone` | любой |
| перенести | `models move ID DIR` (внутри models dir / `inference.allowed_dirs`) | `POST /api/v1/models/{id}/move` | любой |
| экспорт | `models export ID DIR [--safetensors]` | `POST /api/v1/models/{id}/export` | любой |
| проверка лицензии | `license check MODEL… [--op local_use\|commercial_use\|modify_weights\|quantize\|merge\|create_derivative\|distill\|redistribute\|redistribute_derivative] [--commercial] [--distribute]` (код 9 — запрещено) | `POST /api/v1/license/evaluate` | любой |
| подтверждение лицензии | `license accept MODEL… --op OP`, `license list` | `POST /license/accept`, `GET /license/acceptances` | любой |
| анализ железа | `hardware analyze [--bandwidth] [--disk DIR]` | `GET /api/v1/hardware/report` | в процессе |
| рекомендация | `hardware recommend MODEL [--context N]` | `GET /api/v1/hardware/recommend` | в процессе |
| мониторинг | `hardware [--watch S [--count N]]` (как было) | — | в процессе |
| состав `.jng` | `genome inspect MODEL` | `GET /api/v1/genome/inspect/{model}` | любой |
| целостность | `genome verify MODEL` (код 9 — повреждена) | `POST /api/v1/genome/verify/{model}` | любой |
| конвертация в `.jng` | `genome convert MODEL --name ID [--codec raw-bf16\|lossless\|rtn\|hadamard-rtn] [--bits 2..8] [--group N] [--symmetric] [--search N] [--path DIR] [--accept-license]` | `POST /api/v1/genome/convert` | любой |
| совместимость слияния | `genome compat MODEL MODEL… [--base]` | `POST /api/v1/fusion/analyze` | любой |
| слияние | `genome merge MODEL… --name ID [--method linear\|slerp\|task-arithmetic\|ties\|dare] [--weights a,b] [--t] [--lambdas] [--density] [--drop] [--recipe FILE] [--base] [--seed] [--accept-license]` | `POST /api/v1/fusion/merge` | любой |
| оптимизация весов (Jafari Nano Optimization) | `genome optimize MODEL [--profile lossless\|maximum-quality\|balanced\|maximum-performance\|maximum-compression\|auto\|custom] [--target-bits B --max-kl K --max-ppl-ratio R [--min-top1 T] [--native-only] [--embeddings lossless\|int8\|int4]] [--calib FILE] [--eval FILE] [--calib-tokens N] [--eval-tokens N] [--name ID] [--display-name] [--out DIR] [--accept-license] [--commercial]` (код 10 — Quality Guard не пройден, ничего не зарегистрировано) | `POST /api/v1/genome/optimize` (задача `genome_optimize`) | любой |
| автотюн рантайма | `optimize recommend\|autotune\|apply` (TD-039, без изменений) | `GET /api/v1/optimize/recommendations` | — |
| MCP-сервер для AI-клиентов (§23) | `mcp` — MCP по stdin/stdout (мост к `/mcp` daemon'а; `JAFARI_NANO_URL`, `JAFARI_NANO_API_KEY`); без daemon'а — сообщение в stderr (kk/ru/en по `JAFARI_NANO_LANG`/`LANG`), код 7 | `POST/DELETE /mcp` | **нужен** |
| агенты (§23, §30 шаг 14) | `agents list`, `agents show ID` | `GET /api/v1/agents`, `GET /api/v1/agents/{id}` | **нужен** |
| запуск агента | `agents run ID "ЗАДАЧА" [--no-stream]` — вызовы инструментов/результаты/итог в stderr, ответ в stdout потоком; Ctrl-C отменяет (код 130); `--json` — готовый объект запуска. `--model` нет: API не принимает модель на запуск | `POST /api/v1/agents/{id}/runs` (SSE; `stream: false` для `--json`/`--no-stream`), `POST …/runs/{run}/cancel` | **нужен** |
| история запусков | `agents runs ID [RUN] [--limit N]` | `GET /api/v1/agents/{id}/runs`, `GET …/runs/{run}` | **нужен** |
| изменение агентов (admin) | `agents create NAME [--id] [--model M\|auto] [--system-prompt T\|--system-prompt-file F] [--tools a,b] [--max-steps N] [--temperature T] [--description D]`, `agents update ID [--name] […]`, `agents delete ID` | `POST /api/v1/agents`, `PUT/DELETE /api/v1/agents/{id}` | **нужен** |
| вложения к вопросу | `chat --attach FILE` / `run --attach FILE` (повторяемый, до 8): файл загружается в начале, удаляется в конце; печатается `kind` (целиком / фрагменты) и оценка токенов | `POST /api/v1/chat/attachments`, `nano.attachments` в `/v1/chat/completions`, `DELETE /api/v1/chat/attachments/{id}` | любой (без daemon'а — в процессе, `nano_api::attachments`) |

**Слежение за задачами.** Команды, которые создают задачу в daemon'е (`genome
verify/convert/optimize/merge`, `models load/clone/move/export`, `benchmark run`), следят за
ней через `GET /api/v1/jobs/{id}/events` (`NanoClient::follow_job`); если поток недоступен
(старый daemon, лимит потоков `503`, обрыв) — опрос `GET /api/v1/jobs/{id}` с ожиданием
`Retry-After` на `429`. Источник `bucket:` (`pull bucket:<bucket>/<prefix>`) — S3 с SigV4,
см. [infra-wave-d.md](../platform/infra-wave-d.md).

**Не сделано.**

- `genome convert` — конвертация формата с одной политикой кодека; оптимизация с поиском
  точности по тензорам и Quality Guard — `genome optimize` (см.
  [optimize-wiring.md](../platform/optimize-wiring.md)). Тексты `--calib`/`--eval` — пути на
  хосте daemon'а внутри разрешённых каталогов; без них берутся
  `<data_dir>/optimize/texts/{calibration,evaluation}.txt` (в репозитории текстов нет).
- Строки CLI пока только на английском; переводы kk/ru/en для CLI не заведены (нет
  механизма локализации CLI — нужен отдельный TD).
- Модели safetensors и `.jng` исполняет бэкенд `jafari-runtime` (см.
  [runtime-backend.md](../platform/runtime-backend.md)).
