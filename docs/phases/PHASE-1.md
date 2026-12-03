# Phase 1 — Core Foundation: отчёт

- Дата: 2026-12-02, ветка `feat/phases-1-12`.
- Объём этого отчёта: `nano-resources`, бинарник `jafari-nano`, CI, `deny.toml`,
  Docker-тест `doctor`, замеры. Контракты `nano-core` (типы, ошибки, конфиг, профили)
  сделаны координатором ([TD-021](../TECHNICAL_DECISIONS.md#td-021)) и здесь только
  используются.
- Стенд: Intel i5-12400 под WSL2, 4 vCPU (2 ядра × 2 потока), 11.7 GiB RAM, без GPU.
  Стенд не изолирован: параллельно компилировали ещё три агента, работал ffmpeg
  (~0.6 ядра). Load average записан рядом с каждым числом.

## 1. Что сделано

### 1.1 `crates/nano-resources` — обнаружение и мониторинг ресурсов

Слой обнаружения Resource Manager (ТЗ §16, ARCHITECTURE §6.2). Отвечает на вопрос
«что реально доступно этому процессу», а не «что есть у хоста».

- `detect() -> ResourceSnapshot` — контракт `nano-core`.
- `detect_report() -> ResourceReport` — снимок плюс происхождение: версия и счётчики
  cgroup, способ подсчёта физических ядер, ОС/WSL/контейнер, список полей, которые не
  удалось определить (`unknown`), заметки о fallback'ах (`notes`).
- `ResourceReport::effective_ram_bytes()` = min(RAM хоста, лимит cgroup);
  `hardware_profile()` = `HardwareProfile::classify(effective_ram, usable_cores)`.
  Если RAM неизвестна — самый консервативный класс A1.
- `ProcessMonitor::new()` / `for_pid(pid)` → `sample()`: RSS, пик RSS, CPU-время,
  потоки, cgroup `memory.current` / `memory.peak` / CPU usage. Каталог cgroup
  разрешается один раз, сэмпл читает несколько маленьких файлов — годится для 10 Гц
  сэмплера Phase 2.

Источники на Linux (без unsafe, только файлы и `std`):

| Что | Откуда |
|---|---|
| Лимит RAM | cgroup v2 `memory.max` (v1 `memory.limit_in_bytes`), **минимум по иерархии** от листа до точки монтирования: родитель (systemd slice, pod) может быть строже |
| Текущая/пиковая RAM cgroup | `memory.current`, `memory.peak` (v1 `usage_in_bytes`, `max_usage_in_bytes`) |
| Квота CPU | `cpu.max` (v1 `cpu.cfs_quota_us / cfs_period_us`), минимум по иерархии |
| Affinity | `Cpus_allowed_list` из `/proc/self/status` |
| Физические ядра | `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` по CPU из affinity; fallback — `(physical_package_id, cluster_id, die_id, core_id)`; без топологии — каждый CPU считается ядром (с заметкой) |
| Логические CPU | `/sys/devices/system/cpu/online` → `/proc/cpuinfo` → `available_parallelism` |
| RAM хоста | `/proc/meminfo` (`MemTotal`, `MemAvailable`) |
| Модель CPU и SIMD | `/proc/cpuinfo` (`flags` на x86, `Features` на ARM; ARM-имена приводятся к `neon`/`dotprod`/`fp16`/`i8mm`/...) |
| Нагрузка | `/proc/loadavg` |
| GPU | см. ниже |

Решения внутри:
- Разрешение cgroup: путь из `/proc/<pid>/cgroup` + корень и точка монтирования из
  `/proc/self/mountinfo`. Если путь не виден (контейнер без cgroupns) — лимиты читаются
  в корне монтирования, и это пишется в `notes`. Пути с `..` не принимаются.
- Если смонтирован v1-контроллер `memory` или `cpu` (v1 или hybrid) — читается v1:
  в hybrid-раскладке контроллеры висят на v1.
- `ram_available_bytes` = min(`MemAvailable`, лимит − `memory.current`), как в контракте.
- Почему `thread_siblings_list`, а не только `core_id`: на ARM big.LITTLE `core_id`
  начинается заново в каждом кластере, и пара `(package, core_id)` склеивает ядра.
- CPU-время процесса — `utime + stime` из `/proc/<pid>/stat` в тиках `USER_HZ = 100`.
  Это часть ABI ядра на всех целевых архитектурах; чтение `sysconf(_SC_CLK_TCK)`
  потребовало бы unsafe FFI. Точность 10 мс.

GPU — только **обнаружение**, не заявление поддержки (ТЗ §2.1,
[TD-022](../TECHNICAL_DECISIONS.md#td-022)):
- NVIDIA: `nvidia-smi --query-gpu=index,name,memory.total,memory.free` с таймаутом 3 с
  (ищется в `PATH` и `/usr/lib/wsl/lib`; процесс убивается по таймауту), иначе
  `/proc/driver/nvidia/gpus/*/information`.
- AMD/Intel (и NVIDIA без утилит): `/sys/class/drm/cardN/device/vendor`, VRAM из
  `mem_info_vram_total/used`. Коннекторы (`card0-DP-1`), `renderD*`, vgem/virtio/VMware
  не считаются GPU.
- `apis` заполняется только найденным на диске: CUDA — `libcuda.so*`; ROCm — `/dev/kfd`
  и `libamdhip64.so*`; SYCL — `libsycl.so*`; Vulkan — загрузчик `libvulkan.so*` и ICD
  вендора. Apple Silicon — встроенный GPU + Metal (есть в любой macOS на arm64).
- WSL2 с `/dev/dxg`, но без `nvidia-smi` — пустой список и заметка. Так на нашем стенде.

Другие платформы:
- macOS: `sysctl` (`hw.memsize`, `hw.physicalcpu`, `hw.logicalcpu`,
  `machdep.cpu.brand_string`, `vm.loadavg`) и `vm_stat`, SIMD — из `std`. cgroups и
  affinity в macOS нет. Парсеры покрыты тестами на всех ОС; сам код собирается и
  проверяется clippy под `aarch64-apple-darwin`, но **на macOS не запускался**.
- Windows и прочие: только `std`. **RAM и физические ядра не определяются**: в снимке
  стоят заглушки (`0` и `physical_cores = logical_cores`), и они перечислены в
  `unknown`. `doctor` предупреждает, класс падает в A1. NVIDIA через `nvidia-smi.exe`,
  CUDA — по `System32\nvcuda.dll`. Код проверен clippy под `x86_64-pc-windows-gnu`,
  **на Windows не запускался**. Выбор реального источника — Phase 14 (см. черновик D-3).

### 1.2 `crates/jafari-nano` — бинарник CLI

Имя бинарника — `jafari-nano`, не `nano` (конфликт с GNU nano,
[TD-025](../TECHNICAL_DECISIONS.md#td-025)). Короткое имя — через alias пользователя,
например `alias jn=jafari-nano` (не `nano`, чтобы не перекрыть редактор).

Структура — чтобы следующие фазы добавляли команды, не правя большой файл:
`main.rs` (тонкий), `cli.rs` (дерево clap), `commands/<группа>.rs` (по файлу на группу),
`context.rs` (конфиг, ресурсы, профиль), `output.rs` (human/JSON), `logging.rs`.
Новая команда = новый файл + вариант в `cli::Command` + одна ветка в `commands::run`.

Команды Phase 1:

| Команда | Что делает |
|---|---|
| `info` | Сводка: версия, платформа, конфиг, data dir, ядра (физ./разрешённые/логические/доступные), потоки инференса, SIMD, RAM, класс устройства и эффективные лимиты, GPU |
| `version` | Версия, ОС, архитектура, тип сборки. Работает даже при сломанном конфиге |
| `config show [--sources]` | Итоговый конфиг (TOML) и производные пути; `--sources` — каждое значение с источником (default / file / env) из `LoadedConfig.sources` |
| `config validate [path] [--no-env]` | Проверка файла (по умолчанию — используемого) с env или без; ошибки называют поле; дополнительно проверяется синтаксис фильтра `logging.level` |
| `doctor` | Проверки: платформа, конфиг, SIMD, ядра, потоки по TD-014, память, cgroup, класс устройства и лимиты, нагрузка, GPU и `resources.device`, data dir (запись пробным файлом), наличие `llama-server` в `runtime_dir` |
| `hardware [--watch N [--count M]]` | Полный `ResourceReport`; `--watch` — живые сэмплы `ProcessMonitor` (NDJSON в `--json`) |

Общие флаги: `--config <path>`, `--json`, `-v/-vv`, `--log-level <filter>`.

Контракт вывода:
- `--json`: на stdout ровно один JSON-документ (у `--watch` — по объекту в строке).
  Ошибки тоже на stdout: `{"error": {"code", "message", "retryable"}}`.
- Без `--json`: текст на stdout, ошибки на stderr.
- Логи (`tracing`) всегда на stderr; при `logging.to_file` ещё и в
  `<data_dir>/logs/jafari-nano.log`. Приоритет уровня: `--log-level` > `-v` >
  `logging.level` (включая `JAFARI_NANO_LOGGING__LEVEL`). `RUST_LOG` не читается.
- Коды выхода — из `NanoError::exit_code()`: конфиг 3, ошибка использования (clap,
  плохой `--log-level`) 2, unsupported 6 и т. д. `doctor` возвращает 1 («generic
  failure»), если хотя бы одна проверка `fail`; предупреждения код не меняют.
- Неверный `logging.level` в конфиге не ломает `version` и прочие команды: печатается
  предупреждение, уровень `info`. `config validate` и `doctor` сообщают это как ошибку.

Безопасность путей: `--config` и файл по умолчанию должны быть обычными файлами
не больше 1 MiB (защита от `/dev/zero` и каталогов) — проверка до чтения. Поиск
`llama-server` ограничен глубиной 3 и не идёт по символическим ссылкам на каталоги.
Проба записи data dir создаёт файл с уникальным именем через `create_new` и сразу
удаляет его; data dir не создаётся молча. Относительный `engine.data_dir` —
предупреждение.

### 1.3 CI и supply chain

- `.github/workflows/ci.yml`, SHA действий закреплены (как в Jafari Terminal):
  - `lint`: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets
    --all-features --locked -- -D warnings`;
  - `test`: build + test на `ubuntu-24.04`, `windows-latest`, `macos-latest`;
  - `doctor-in-docker`: release-сборка и `scripts/docker-doctor-test.sh`;
  - `supply-chain`: `cargo-deny-action` (advisories, bans, licenses, sources);
  - запуск на push в `main`, PR, вручную и еженедельно (новые RustSec-advisories).
- `deny.toml`: только разрешительные лицензии (MIT, Apache-2.0, BSD-2/3, ISC, Zlib,
  Unicode-3.0, ...), copyleft запрещён, MPL-2.0 — только явным исключением на crate,
  неизвестные реестры и git-источники запрещены, `yanked` — ошибка,
  `all-features = true`. Единственное исключение — `webpki-root-certs`
  (`CDLA-Permissive-2.0`): это данные корневых сертификатов Mozilla, их тянет TLS-стек
  `reqwest` (`rustls-platform-verifier`), который включили `nano-bench`/`nano-infer`.
  Лицензия разрешительная, но для данных, поэтому разрешена только этому crate'у.
- `cargo deny check` на всём текущем workspace (все 9 crate'ов на момент проверки):
  `advisories ok, bans ok, licenses ok, sources ok`. Предупреждения — только дубликаты
  версий (`winnow`, `syn`, `sha2`/`digest`, `getrandom`, `windows-sys`, ...), политика
  для них `warn`.

### 1.4 Docker-тест `doctor` (критерий выхода)

`scripts/docker-doctor-test.sh [бинарник]` и `#[ignore]`-тест
`crates/jafari-nano/tests/docker_doctor.rs`, который вызывает скрипт.

- Release-бинарник монтируется только на чтение в `ubuntu:24.04` (тот же glibc, что у
  хоста сборки). Debian bookworm не подходит: бинарник ссылается на символ
  `GLIBC_2.39`, а в bookworm glibc 2.36.
- Контейнер: `--network none --read-only --tmpfs /tmp`, пользователь хоста,
  `--memory=2g --memory-swap=2g`.
- Ожидаемое число физических ядер скрипт считает по топологии хоста
  (`thread_siblings_list`), поэтому проверка осмысленна на любой раскладке SMT.

## 2. Критерии выхода Phase 1

| Критерий | Статус | Доказательство |
|---|---|---|
| Unit- и интеграционные тесты зелёные | ✅ (в объёме этого отчёта) | `nano-resources`: 36 unit-тестов. `jafari-nano`: 11 unit + 11 интеграционных (реальный бинарник) + 1 `#[ignore]` Docker. clippy `-D warnings` чистый для Linux, а также для `x86_64-pc-windows-gnu` и `aarch64-apple-darwin` (check, без запуска) |
| `doctor` определяет лимиты в Docker профиля A — интеграционный тест | ✅ | 3 случая, все проверки зелёные, таблица ниже |
| RSS простаивающего бинарника и размер измерены (цель RSS < 15 MB) | ✅ RSS 4.0 MiB (пик разовых команд ≤ 4.3 MiB), бинарник 3.11 MiB | раздел 3 |
| Зависимости обоснованы в TECHNICAL_DECISIONS | ⚠️ обоснования — в разделе 4 этого отчёта; перенос в `TECHNICAL_DECISIONS.md` — за координатором (файл не в моей зоне) | раздел 4 |

Docker-тест (`scripts/docker-doctor-test.sh`, release-бинарник; прогнан дважды — на
предфинальной сборке при load average 2.68 и на финальной при 4.39, результаты
совпали):

| Случай | cpuset | memory.max | affinity / usable | физ. ядра (ожид. по хосту) | потоки по умолч. | класс |
|---|---|---|---|---|---|---|
| A, SMT-соседи | `0,1` | 2 147 483 648 (2.00 GiB) | 2 / 2.0 | 1 (1) | 1 | **A** |
| A, два ядра (как в спайке Phase 0) | `0,2` | 2 147 483 648 | 2 / 2.0 | 2 (2) | 2 | **A** |
| A1 | `0` | 2 147 483 648 | 1 / 1.0 | 1 (1) | 1 | **A1** |

Во всех трёх: cgroup v2 найдена, `ram_limit_bytes` = `memory.max`,
`ram_available_bytes` ≤ лимита (≈ 2 145 700 000), `os.container = docker`, `doctor`
вернул 0 (0 fail, 2 warn: нагрузка хоста и отсутствие llama.cpp в контейнере).

Случай `0,1` показывает, зачем нужен подсчёт физических ядер: 2 разрешённых CPU — это
одно ядро с двумя потоками, и по TD-014 инференс по умолчанию получает 1 поток, а не 2.

## 3. Замеры (MEMORY / SPEED)

Бинарник: release-профиль workspace (`lto = "thin"`, `codegen-units = 4`,
`strip = true`), x86_64-unknown-linux-gnu, динамическая линковка с glibc.

Финальный бинарник (после всех правок), прогон при load average 5.05–5.13 (стенд был
загружен сборками других агентов):

| Метрика | Значение | Как мерили |
|---|---|---|
| Размер бинарника | **3 262 832 байт (3.11 MiB)** | `ls -l target/release/jafari-nano` |
| RSS работающего процесса | **4072 kB** (RssAnon 296 kB, RssFile 3776 kB), 1 поток; одинаково на 2-й, 5-й и 10-й секунде | `VmRSS` из `/proc/<pid>/status` у `jafari-nano hardware --watch 1` (процесс в основном спит между сэмплами) |
| Пиковый RSS разовых команд | `version` 3820–3964 KiB; `info` 4000–4220; `hardware` 4068–4164; `doctor` 4112–4284; `--json doctor` 4112–4292; `config show --sources` 4044–4388 | GNU `time -f %M`, 7 прогонов на команду. Нижняя граница метода — 1260 KiB (`time /bin/true`) |
| Время разовых команд | `version` медиана 0.71 мс (p90 0.83); `hardware` 1.07 мс (1.24); `doctor` 1.16 мс (1.26) | 30 прогонов, `perf_counter` вокруг `subprocess.run`; load average 2.49–2.60, сборка на одну правку раньше финальной |

Контрольный прогон на сборке за одну правку до финальной (load average 2.49–2.60):
3 263 120 байт, RSS процесса `--watch` 4024 kB, пиковый RSS разовых команд
3912–4376 KiB. Расхождение с финальным — в пределах ±2 %.

Оговорки:
- **Демона в Phase 1 нет.** «RSS в простое» измерен на долгоживущем процессе
  `hardware --watch`, который большую часть времени спит. Настоящий простаивающий
  демон (`serve`, Phase 11) будет больше: tokio, axum, SQLite. Перемерить там.
- Первая попытка мерить пиковый RSS через `ru_maxrss` дочернего процесса из Python
  дала 9504 KiB у всех команд. Это артефакт: ядро переносит high-water mark
  форкнутого Python через `exec`. Число отброшено, использован GNU `time`.
- RSS в основном file-backed (страницы самого бинарника): anon — около 0.3 MiB.

Не измерялось: размер и RSS на Windows/macOS, на ARM, на musl-сборке; время
`detect_report()` при установленном `nvidia-smi` (на стенде его нет; таймаут 3 с).

## 4. Зависимости (TD-019)

Новых сторонних crate'ов вне `[workspace.dependencies]` нет: всё, что используют мои
crate'ы, координатор уже объявил в корневом `Cargo.toml`. Для `clap` и
`tracing-subscriber` эти crate'ы — первые потребители, поэтому их обоснование здесь.
`cargo deny check` проходит.

| Crate | Где | Зачем | Альтернатива и почему нет |
|---|---|---|---|
| `nano-core` | оба | контракты (TD-021) | — |
| `serde` | оба | `Serialize/Deserialize` отчётов и `--json` | — (уже в графе через `nano-core`) |
| `tracing` | оба | debug-события (таймаут `nvidia-smi`, ошибки загрузки конфига), TD-013 | `log` — хуже со структурированными полями; в графе уже есть |
| `clap` (derive, env) | `jafari-nano` | дерево команд, global-флаги, справка, коды ошибок использования; TD-009 | ручной разбор — хуже справка и совместимость; `argh`/`lexopt` — нет derive-подкоманд нужного уровня. Добавляет ~13 crate'ов (anstream, clap_builder, clap_derive, strsim, ...) |
| `tracing-subscriber` (fmt, json, env-filter) | `jafari-nano` | human/JSON-логи на stderr, фильтр как в `logging.level`, второй слой в файл | свой форматтер — лишний код; `env-filter` тянет `regex-automata` и `matchers`, но синтаксис `info,nano_infer=debug` уже зафиксирован в конфиге |
| `serde_json` | `jafari-nano` | `--json` | — (в графе) |
| `toml` | `jafari-nano` | `config show` печатает итоговый конфиг в TOML | — (в графе через `nano-core`) |
| `tempfile` (dev) | оба | фикстурные деревья `/proc`/`/sys`, изолированные XDG-каталоги в тестах | — |

Итог по графу: `nano-resources` добавляет к `nano-core` только `tracing`
(+`tracing-core`, `tracing-attributes`, `once_cell`); `jafari-nano` — 75 crate'ов
в normal-графе против 43 у `nano-core`. Размер бинарника — 3.11 MiB.

Сознательно **не** добавлены:
- `sysinfo` (кроссплатформенные RAM/ядра/процессы). На Linux он дублирует то, что
  читается из файлов. На Windows с feature `system` тянет большой граф `windows` +
  `ntapi`, а проверить его здесь нечем. Отложено до Phase 14 (черновик D-3).
- `libc`/`rustix` для `sched_getaffinity`/`sysconf`: affinity берётся из
  `Cpus_allowed_list`, `USER_HZ` — константа ABI; unsafe в workspace запрещён.
- `assert_cmd`: интеграционные тесты запускают `CARGO_BIN_EXE_jafari-nano` через
  `std::process::Command`.

## 5. Черновики новых TD (номера присвоит координатор; TD-021…030 уже заняты)

**D-1. Обнаружение ресурсов: только файлы, без unsafe, минимум по иерархии cgroup.**
- Решение: Linux — `/proc`, `/sys`, cgroup v2/v1; лимит = минимум по иерархии;
  hybrid → v1; физические ядра — по `thread_siblings_list` внутри affinity; `USER_HZ = 100`.
- Последствия: точность CPU-времени 10 мс; нет зависимости от `libc`.
- Проверка: фикстурные тесты (v2/v1/hybrid, родительский лимит, невидимый путь,
  big.LITTLE) и Docker-тест профилей A/A1.

**D-2. Класс устройства — по ёмкости, а не по свободной памяти.**
- Решение: `classify(min(RAM хоста, лимит cgroup), usable_cores)`. Свободная сейчас
  RAM (`ram_available_bytes`) — для admission, не для класса: иначе загруженная машина
  на 16 GB «превращалась» бы в B.
- Если RAM неизвестна — A1 и предупреждение.

**D-3. Не-Linux: честные «неизвестно» вместо догадок.**
- Решение: поля, которые платформа не дала, перечисляются в `ResourceReport::unknown`;
  CLI предупреждает; класс — A1. На Windows сейчас неизвестны RAM и физические ядра.
- Открыто до Phase 14: `sysinfo` только для `cfg(windows)` или небольшой проверенный
  FFI-модуль с локальным `allow(unsafe_code)`. Пока физические ядра на Windows
  неизвестны, `default_threads()` вернёт число логических CPU — это противоречит TD-014;
  до решения пользователю Windows нужно задавать `resources.threads`.

**D-4. Контракт вывода CLI.**
- Решение: `--json` → один документ на stdout, ошибки тоже (`{"error": ErrorBody}`);
  логи только на stderr; usage-ошибки clap → `invalid_input` (2); `doctor` → 1 при
  любой `fail`-проверке; `RUST_LOG` не читается.

## 6. Запросы к `nano-core` (контракт; не правил — зона координатора)

1. **Ошибки типов теряют путь поля.** `port = "abc"` в файле или
   `JAFARI_NANO_API__PORT=abc` дают `invalid configuration at \`<config>\`: invalid
   type: string "abc", expected u16`. Неверный вариант enum
   (`hardware_profile = "Z"`) даёт поле `` `Z` `` — значение вместо пути. Причина:
   `toml::Value::try_into` не знает ключа. Предложение: десериализовать через
   `serde_path_to_error` или из строки TOML, чтобы сообщение содержало `api.port`.
   Проверки `validate()` и неизвестные поля поле называют — это покрыто тестами.
2. **Любая `JAFARI_NANO_*`-переменная считается ключом конфига.** Например,
   `JAFARI_NANO_CONFIG=/x` ломает загрузку конфига для всех команд (`unknown field
   config`). Поэтому путь к конфигу задаётся только `--config` или путём по умолчанию.
   Предложение: зарезервировать имя (например, `JAFARI_NANO_CONFIG_FILE`) и пропускать
   его в `load_with_env`, либо явно задокументировать, что префикс — только для ключей.
3. **Поля RAM в `ResourceSnapshot` — `u64` без «неизвестно».** На Windows пришлось
   ставить `0` и перечислять поле в `ResourceReport::unknown`. Предложение:
   `Option<u64>` (или флаг) для `host_ram_total_bytes`, `ram_available_bytes` и
   `physical_cores`.
4. Удобные методы в контракт: `ResourceSnapshot::effective_ram_bytes()` и
   `HardwareProfile::detect(&ResourceSnapshot)` (сейчас в `nano-resources`), чтобы
   планировщик классифицировал так же, как `doctor`.
5. `nano-resources` подключён к CLI path-зависимостью; стоит добавить его в
   `[workspace.dependencies]`.

## 7. Риски и что не проверено

- **Windows и macOS не запускались** (только clippy/check под их target'ы). Первый
  прогон — в CI-матрице. Риск: поведение `sysctl`/`vm_stat` на конкретных версиях macOS.
- **Windows: физические ядра неизвестны** → по умолчанию потоков = логических CPU
  (худший вариант по TD-014). Смягчение — предупреждение `doctor`, решение — D-3.
- **GPU-обнаружение не проверено на реальном GPU**: на стенде GPU нет (WSL2,
  `/dev/dxg` без `nvidia-smi`). NVIDIA/AMD/Intel-пути проверены только фикстурами.
- **cgroup v1 и hybrid** проверены только фикстурами: стенд и CI на v2.
- **Load average в контейнере — хостовый** (`/proc/loadavg` не изолирован).
  `doctor` помечает его «(host-wide)».
- `USER_HZ = 100` — константа; на экзотических архитектурах (alpha, ia64) неверна.
  Эти платформы не цель.
- Docker-тест требует glibc образа не старше хоста сборки. В CI собирается на
  `ubuntu-24.04` и запускается в `ubuntu:24.04` — совпадает.
- SHA действий в CI взяты из CI Jafari Terminal и здесь не перепроверялись по сети.
- На момент проверки рабочее дерево делили четыре агента. Поэтому `--workspace`-прогоны
  локально не делались: только `-p nano-resources -p jafari-nano`.
