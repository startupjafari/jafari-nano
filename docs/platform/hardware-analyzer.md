# Jafari Hardware Analyzer (`nano-resources`, ТЗ-3 §16)

- Дата: 2026-12-17. Ветка `platform/hardware`, агент A-hardware (волна A).
- Крейт: существующий `crates/nano-resources`, расширен. Публичный API прежних версий не
  менялся (`detect`, `detect_report`, `ResourceReport`, `ProcessMonitor`, …); всё новое —
  добавлено рядом. `nano-core` не трогали.

## 1. Что делает

| Часть | API | Источник |
|---|---|---|
| Сводный отчёт | `detect_hardware(&HardwareOptions) -> HardwareReport` (serde, `schema_version = 1`) | всё ниже |
| CPU | `HardwareReport.cpu: CpuDetails` — производитель, модель, архитектура, физ. ядра / потоки (из прежнего снимка, TD-014), сокеты, частоты (base / max / current с источником каждой), кэши L1d/L1i/L2/L3 (размер экземпляра, число экземпляров, сколько CPU делят), ISA | Linux: `/proc/cpuinfo`, `/sys/devices/system/cpu/cpu*/cache/index*`, `cpufreq`; macOS: `sysctl hw`, `sysctl machdep.cpu`; Windows: CIM `Win32_Processor` через PowerShell |
| ISA | `ISA_FLAGS`: SSE4.2, AVX, AVX2, FMA, F16C, BMI2, AVX-VNNI, AVX-512 F/BW/VL/VNNI/BF16/FP16, AMX tile/int8/bf16, NEON, FP16, dotprod, i8mm, BF16, SVE, SVE2, SME, RVV; сводка `IsaSummary` (класс векторов, int8-dot, bf16, f16-конверсия, AMX) | объединение `/proc/cpuinfo` и `is_x86_feature_detected!` / `is_aarch64_feature_detected!`; RVV — по строке `isa` |
| NUMA | `HardwareReport.numa: NumaInfo` — узлы, их CPU, память total/free, SLIT-расстояния | Linux `/sys/devices/system/node`; на macOS/Windows `source = "unavailable"` |
| Память | `MemoryReport` — total / available / effective (= min(хост, cgroup)) | прежний снимок; на Windows — CIM `Win32_OperatingSystem` |
| Полоса памяти | `measure_memory_bandwidth(&BandwidthOptions)` → `BandwidthMeasurement` (`kind = "measured"`, read/copy/triad: best и median, потоки, рабочий набор, повторы, длительность, loadavg до прогона, `noisy`, `optimized_build`) | свой STREAM-подобный бенч |
| Диски | `HardwareReport.storage: Vec<Volume>` — точка монтирования, источник, ФС, тип (`nvme/ssd/hdd/network/virtual/memory/unknown`), устройство, модель, rotational, removable, ro, total/free | Linux: `/proc/self/mountinfo` + `/sys/dev/block/MAJ:MIN` + `statvfs`; macOS: `mount` + `diskutil info`; Windows: CIM `Win32_LogicalDisk` |
| Скорость чтения | `measure_sequential_read(&ReadTestOptions)` → `ReadSpeedMeasurement` (запись+fsync, чтение, метка `cold` / `probably cold` / `cached/approximate`) | временный файл в каталоге пользователя |
| Ускорители | `Accelerators { gpus, npus, npu_detection }` — GPU из прежнего модуля, NPU: `intel_vpu`, `amdxdna`, `habanalabs`, `qaic`, … | Linux `/sys/class/accel/*`; Apple Silicon — ANE (через Core ML, Nano его не использует); Windows — `not_implemented` |
| Рекомендации | модуль `recommend`: `recommend(&HardwareFacts, &ModelRequirements, &RecommendOptions) -> Recommendation`; `HardwareReport::facts(model_path)` | чистые функции |

## 2. Решения

1. **Без `unsafe`** (TD-046 его здесь не разрешает). `statvfs`, `posix_fadvise` и macOS
   `F_NOCACHE` — через безопасный API `rustix` (уже был в `Cargo.lock` через `tempfile`,
   в lock-файле добавилась одна строка зависимости, новых крейтов нет). Windows — через
   PowerShell CIM, а не WinAPI. Чего без `unsafe` не узнать — честно «неизвестно»:
   L1 на Windows, AMX вне Linux (детекция AMX в `std` ещё нестабильна), закрепление
   потоков бенчмарка за ядрами.
2. **Полоса памяти — по правилам STREAM.** Массивы каждого потока выделяются и
   «трогаются» в самом потоке (first touch → страницы на своём NUMA-узле); каждый массив
   ≥ 4× LLC, если позволяет RAM (рабочий набор = 3 × 4 × LLC, минимум 96 MiB, не больше
   1 GiB и ¼ доступной RAM); байты считаются как в STREAM (read 8, copy 16, triad 24 байта
   на элемент, без write-allocate); результат — лучший повтор, медиана рядом.
   Время повтора — от самого раннего старта до самого позднего финиша **по меткам самих
   потоков**. Первая версия засекала время в координаторе между барьерами и на хосте под
   нагрузкой 12 выдала copy = 79 GB/s — больше теоретического предела памяти: координатор
   просыпался позже рабочих потоков. Исправлено до коммита.
   По умолчанию потоков столько же, сколько рекомендуется для инференса (физические ядра,
   TD-014), — это полоса, которую реально увидит декодирование с такими потоками.
3. **Тип диска.** `nvme*` → NVMe; `queue/rotational` 0/1 → SSD/HDD; device-mapper и md —
   по первому нижележащему устройству (LVM поверх HDD = HDD). Виртуальные диски (WSL2 /
   Hyper-V «Msft Virtual Disk», QEMU, VirtualBox, VMware, virtio `vd*`, Xen `xvd*`) —
   отдельный тип `virtual`: их флаг rotational описывает эмуляцию (у WSL2 он равен 1), а не
   реальный носитель. Сетевые и «хостовые» ФС (NFS, SMB/CIFS, 9p, sshfs, …) — `network`;
   WSL `drvfs` (диски Windows `/mnt/c`) отмечается подсказкой держать модели на ext4.
   `statvfs` идёт во вспомогательном потоке с таймаутом 2 с: мёртвый NFS-сервер не
   подвесит отчёт.
4. **Тест чтения без root.** Файл пишется (данные несжимаемые), `fsync`, затем
   `posix_fadvise(DONTNEED)` выбрасывает его из page cache гостя; сброс подтверждается по
   падению `Cached` в `/proc/meminfo` минимум на половину файла → метка `cold`; без
   подтверждения — `probably cold`; если сбросить нельзя (Windows) или скорость
   > 20 GB/s — `cached/approximate`. На виртуальном диске добавляется заметка: кэш хоста
   (VHDX у WSL2) может завысить число. Файл удаляется и при ошибке.
5. **Потоки: согласование с TD-014/TD-039.** База — физические ядра внутри affinity и
   квоты CPU. Ядро системе оставляется, только если физических ядер ≥ 3 **и** чужая
   нагрузка (loadavg) ≥ 1 ядра: вытесненный поток ggml тормозит весь барьер (причина,
   найденная в TD-014). На 1–2 ядрах ядро не резервируется: TD-014 измерил, что меньше
   потоков там хуже. Autotune TD-039 может переопределить; `RecommendOptions.reserve_core_for_system`
   — явная настройка.
6. **Рекомендации — значения, а не решения.** `Recommendation` — плоская структура
   (fit, причина, предупреждение, threads, context, max_context_that_fits,
   parallel_requests, precision, варианты точности, профиль, память, оценки скорости,
   заметки). Ничего не применяется автоматически; UI/CLI показывают и дают переопределить.

## 3. Модель рекомендаций

- **Бюджет** = min(effective RAM − резерв ОС, доступная RAM); резерв по умолчанию 10 % RAM
  в пределах 512 MiB … 4 GiB; **полезный бюджет** = бюджет × (1 − 10 % запаса).
- **Размер** = веса + KV (`kv_bytes_per_token × context × parallel`) + буферы
  (256 MiB + 2 % весов — эвристика, не замер; настраивается).
- **Fit:** всё помещается → `in_ram`. Иначе веса mmap'ятся с диска (`offload`), если KV на
  минимальный контекст (512) и буферы помещаются и оценка скорости ≥ 0,1 ток/с; иначе
  `cannot_run` с объяснением («~N с на токен с такого-то диска»). Для **плотной** модели
  больше page cache каждый токен проходит все веса по кругу — LRU при этом почти не даёт
  попаданий, оценка считает их нулём. Для **MoE** читаются только активные эксперты, доля
  попаданий ≈ размер кэша / размер весов. Скорость диска — измеренная (если тест чтения
  шёл на этом томе) или типовая для класса с пометкой `assumed`: NVMe 2 GB/s, SSD /
  virtual / unknown 450 MB/s, HDD 120 MB/s, сеть 100 MB/s.
- **Скорость декодирования — оценка сверху** (`kind = "estimate"`, с текстом основания):
  байты на токен (активные веса; во втором числе ещё KV полного контекста) ÷ измеренная
  полоса чтения памяти (при offload — ÷ скорость диска). Без замера полосы оценки нет
  (число не выдумывается); замер из debug-сборки не используется.
- **Контекст:** максимум, который помещается, округлённый вниз до 256, ограниченный
  `context_cap` (по умолчанию 8192 — длинный промпт на CPU делает prefill медленным) и
  максимумом модели. При offload KV отдаётся четверть бюджета, остальное — кэш весов.
- **Параллельные запросы:** min(сколько слотов KV влезает, физ. ядра / 2, 4); при offload 1.
- **Точность и профиль:** кандидаты bf16 (16 бит), int8 (8,5 бита: q8_0 с масштабами), int4
  (4,5 бита: q4_0). Поддержка ядер: `native` (AVX-512 BF16 / AMX / ARM BF16 для bf16;
  VNNI / dotprod / i8mm / AMX-INT8 для int8), `simd` (AVX2 / AVX-512 / NEON / SVE), `scalar`.
  Выбирается самая точная из помещающихся в RAM, у которой оценка ≥ цели
  (по умолчанию 5 ток/с) и ядра не скалярные:
  bf16 → **Maximum Quality**; int8 → **Balanced**; int4, когда помещается только он, →
  **Maximum Compression**; int4, когда более точные помещаются, но медленнее цели, или
  ничего не достигает цели → **Maximum Performance**; ничего не помещается → int4 +
  **Maximum Compression**. Варианты точности предполагают, что исходные веса bf16
  доступны для конвертации.

Проверено тестами (`recommend::tests`): 7B int4 на 8 GiB → `in_ram`, контекст 3072,
только int4 → Maximum Compression; 70B bf16 на 16 GiB → `cannot_run` с «~N с на токен»,
int4 тоже `cannot_run` с неизвестным диском и `offload` с массивом 12 GB/s; 13B int4 на
6 GiB с NVMe 3 GB/s → `offload` с предупреждением, ≈ 0,41 ток/с; MoE 30B-A3B: оценка
скорости ровно в 30,5 / 3,3 раза выше плотной 30B, на 16 GiB — `offload` > 1 ток/с, плотная
30B — < 0,5; профили по запасу RAM и скорости; потоки по TD-014; неизвестная RAM → `unknown`.

## 4. Смоук-прогон на машине разработки

Хост: WSL2 (ядро 6.18.58.1-microsoft-standard-WSL2), i5-12400, гостю видны 2 ядра / 4
потока, 11,7 GiB. **Хост был сильно загружен** (loadavg 10–15: параллельно собирали
другие агенты), поэтому все числа полосы — нижняя граница и помечены `noisy`; разброс
между прогонами почти двукратный. Бинарник собран в отдельном `CARGO_TARGET_DIR`
(`target-hardware`), release.

```
CPU      Intel / 12th Gen Intel(R) Core(TM) i5-12400 (x86_64)
cores    2 physical usable, 4 logical, sockets 1
clock    base/max unknown (нет cpufreq в WSL), current 2496 MHz (/proc/cpuinfo, номинал под гипервизором)
cache    L1d 48 KiB × 2, L1i 32 KiB × 2, L2 1280 KiB × 2, L3 18432 KiB × 1 (общий на 4 CPU)
ISA      sse4_2 avx avx2 fma f16c bmi2   (AVX-VNNI у CPU есть, но Hyper-V его скрывает)
NUMA     1 node, sysfs
RAM      total 11.68 GiB, available 6.57 GiB, effective 11.68 GiB
membw    read 15.12 GB/s (median 10.92), copy 29.97, triad 20.69; 2 threads, 216 MiB, 36 reps, 1619 ms, load 14.75, noisy
volume   /        ext4  virtual (sdd, "Virtual Disk")  free 823.5/1006.9 GiB
volume   /mnt/c   9p    network (drvfs)                free 164.2/237.9 GiB   (+ /mnt/d, /mnt/w)
disk     write 111 MB/s (с fsync), read 443 MB/s, 512 MiB, метка "cold" (posix_fadvise DONTNEED, подтверждено по Cached)
GPU      нет; NPU not_detected
```

Полоса памяти, все прогоны этой сессии (лучший повтор / медиана, GB/s; loadavg 10–15):

| Потоки | read | copy | triad |
|---|---|---|---|
| 1 | 12,6–17,2 / 8,4–16,6 | 27,5–32,7 | 21,2–24,9 |
| 2 (по умолчанию) | 15,1–30,7 / 10,9–26,4 | 29,9–39,0 | 20,7–30,3 |
| 4 | 21,8–38,8 / 12,3–25,5 | 34,5–39,6 | 26,3–37,1 |

Тест чтения (три попытки, 512 MiB, все «cold»): 231, 355, 443 MB/s. Это VHDX WSL2 на
диске хоста; физический носитель скрыт.

Рекомендации на данных прогона выше (`RecommendOptions::default()`, том `/`, полоса
чтения 15,12 GB/s, диск 443 MB/s измерен):

| Модель | fit | ctx | точность / профиль | память | декод ≤ (оценка) |
|---|---|---|---|---|---|
| SmolLM2-135M bf16 | in_ram | 8192 | bf16 / Maximum Quality | 0,68 GiB | 56,2 ток/с |
| Qwen2.5-0.5B bf16 | in_ram | 8192 | bf16 / Maximum Quality | 1,28 GiB | 15,3 ток/с |
| Qwen3-0.6B bf16 | in_ram | 8192 | bf16 / Maximum Quality | 2,26 GiB | 12,7 ток/с |
| Llama-2-7B int4 | in_ram | 4096 | int4 / Maximum Performance (цель 5 ток/с не достигнута) | 5,85 GiB | 4,0 ток/с |
| 70B bf16 | cannot_run (~319 с/токен с диска 443 MB/s) | — | int4 / Maximum Compression | — | — |
| 30B-A3B MoE int4 | offload (предупреждение) | 4096 | int4 / Maximum Compression | 6,24 GiB | 0,35 ток/с |

В более тихом прогоне (полоса 30,65 GB/s, доступно 6,22 GiB) те же модели получили
113,9 / 31,0 / 25,7 / 8,1 ток/с и 7B — Maximum Compression: рекомендация честно следует
за замером, поэтому на шумном хосте её нужно перепроверять (TD-040).
Оценки — верхние границы по полосе памяти, с реальным инференсом в этой волне не
сверялись (это задача волны B: сравнить с `nano-runtime` / llama.cpp на тех же моделях).

## 5. Ограничения

- Потоки бенчмарка не закрепляются за ядрами (нужен `sched_setaffinity`: `unsafe` или
  новая зависимость). На NUMA-машинах first touch помогает, но без пиннинга поток может
  мигрировать на другой узел.
- Полоса на загруженном хосте — нижняя граница; официальные числа — только на тихом
  хосте (TD-040). Debug-сборка меряет компилятор: флаг `optimized_build = false`, такие
  числа не попадают в `HardwareFacts`.
- Тест чтения: на виртуальных дисках кэш хоста может завысить скорость; на Windows сброс
  кэша не реализован (метка `cached/approximate`).
- Частоты: в VM/WSL нет `cpufreq` → max неизвестен; base известна, только если есть
  `base_frequency` (intel_pstate) или «@ x.xxGHz» в названии модели. Apple Silicon частоты
  через sysctl не публикует.
- Windows: L1 не виден через CIM; SSD/HDD по букве диска не определяется (нужно
  сопоставление `Win32_LogicalDisk` → `MSFT_PhysicalDisk`); NPU не ищется; код Windows и
  macOS проверен `cargo clippy --target x86_64-pc-windows-gnu / aarch64-apple-darwin` и
  unit-тестами парсеров на фикстурах, но не запускался на реальных машинах.
- Фикстуры: `sysfs_wsl_i5_12400.txt` и `cpuinfo_wsl_i5_12400.txt` сняты с этой машины;
  `sysfs_server_2s.txt`, `sysfs_arm_graviton.txt`, `sysctl_hw_apple_m2.txt`,
  `cim_windows_ryzen.json` — синтетические, по формату ABI ядра / вывода утилит
  (помечено в заголовках файлов, JSON — здесь).
- Модель offload консервативна для плотных моделей (ноль попаданий в кэш) и грубая для MoE
  (равномерный выбор экспертов). Буферы рантайма — эвристика.

## 6. Как воспроизвести

```bash
export CARGO_TARGET_DIR=$HOME/.cache/jafari-nano/target-hardware   # свой каталог: общий небезопасен
cargo test -j 2 -p nano-resources
cargo clippy -p nano-resources --all-targets -- -D warnings
cargo clippy -p nano-resources --all-targets --target x86_64-pc-windows-gnu -- -D warnings
cargo clippy -p nano-resources --all-targets --target aarch64-apple-darwin -- -D warnings
# смоук: полоса памяти (~1–1,5 с) + тест чтения 512 MiB в каталоге + рекомендации
cargo run --release -p nano-resources --example hardware_report -- --read-dir /path/on/volume --read-mib 512
cargo run --release -p nano-resources --example hardware_report -- --threads 4      # другое число потоков
cargo run --release -p nano-resources --example hardware_report -- --json           # весь HardwareReport
```
