# Phase 0 measurement spike

Одноразовый измерительный стенд Phase 0. Это **не** код продукта: Benchmark Engine
будет написан на Rust в Phase 2. Задача спайка — получить реальные числа для решений
Phase 0, а не опираться только на заявления поставщиков. Числа такие:
- сколько RAM и CPU стоят малые модели;
- что помещается в профили A и B;
- как зависит скорость от числа потоков;
- сколько токенов стоит русский текст;
- насколько малые модели надёжны на задачах, которые решаются алгоритмом;
- сколько стоят эмбеддеры.

Результаты: [RESULTS.md](RESULTS.md) (генерируется из `results/*.json`).

## Что меряется

| Скрипт | Что делает |
|---|---|
| `bench_llama.py` | llama-server в Docker-контейнере с лимитами cgroup v2 (cpuset, memory = memory-swap). Измеряет cold/warm start (page cache вытесняется через `posix_fadvise`, проверка через `mincore`), TTFT, prefill/decode t/s, CPU-секунды (`cpu.stat`), `memory.peak` (anon/file раздельно), RSS, OOM, prompt cache, токенов на слово RU/EN. Плюс `llama-bench` pp512/tg128 в тех же лимитах; на профиле B — перебор потоков 1–4 |
| `quality_pilot.py` | 28 задач RU/EN с автоматической проверкой (арифметика, даты, extraction в JSON, классификация, факты, инструкции, преобразования). **Пилот**: n мал, один прогон, temperature 0 |
| `embed_bench.py` | Статический эмбеддер (своя реализация model2vec-формата на numpy) против e5-small и granite-97m-r2 (ONNX Runtime): загрузка, RSS, латентность запроса, пропускная способность, retrieval-пилот (24 пассажа, 32 перефразированных запроса, 8 межъязыковых) |
| `pagecache.py` | Измерение и вытеснение page cache без root |
| `report.py` | Генерация RESULTS.md из JSON |

## Профили (эмуляция)

| id | cpuset | RAM | потоки | ctx |
|---|---|---|---|---|
| A1 | `0` (1 vCPU) | 2 GB | 1 | 2048 |
| A | `0,2` (2 физических ядра) | 2 GB | 2 | 2048 |
| B | `0-3` (2C/4T) | 4 GB | 2 | 4096 |

На B 2 потока, а не 4: перебор потоков показал, что 4 потока с Hyperthreading медленнее
(см. RESULTS). Profile C на этом стенде отличался бы от B только объёмом RAM, а самая
большая модель спайка помещается в 4 GB. Поэтому C отдельно не прогонялся.

## Воспроизведение

```bash
# 1. Рантайм: официальная CPU-сборка llama.cpp b12859 (v1.1.0-dev) в ~/.cache/jafari-nano/runtimes
mkdir -p ~/.cache/jafari-nano/runtimes && cd ~/.cache/jafari-nano/runtimes
curl -LO https://github.com/ggml-org/llama.cpp/releases/download/b12859/llama-b12859-bin-ubuntu-x64.tar.gz
mkdir llama-b12859 && tar -xzf llama-b12859-bin-ubuntu-x64.tar.gz -C llama-b12859

# 2. Образ (у сети контейнера нет доступа к зеркалам Ubuntu, поэтому libgomp копируется с хоста Ubuntu 24.04)
cp -L "$(ldconfig -p | grep -m1 'libgomp.so.1 ' | awk '{print $NF}')" docker-ctx/libgomp.so.1
docker build -t jafari-nano-bench:phase0 -f Dockerfile docker-ctx

# 3. Модели (~10 GB в ~/.cache/jafari-nano/models) и прогон: B → A → A1 → пилот качества
./run_all.sh
taskset -c 0,2 python3 embed_bench.py     # эмбеддеры: модели в ~/.cache/jafari-nano/embedders
python3 report.py
```

Списки моделей: `models.txt` (базовый набор) и `models_2026.txt` (поколение 2026 года,
найдено в ходе исследования). Веса и рантаймы в git не попадают.

## Стенд и оговорки

- **Железо:** Intel Core i5-12400 под **WSL2** — 4 vCPU (2 ядра × 2 потока), 11 GiB RAM,
  AVX2/FMA/F16C. AVX-512 и VNNI недоступны. GPU нет.
- **Стенд не изолирован.** На хосте постоянно работают контейнеры других проектов,
  включая ffmpeg (~0.6 ядра), и сам Claude Code. Load average перед каждой моделью
  записан в JSON (`host_noise_*`). Абсолютные числа ориентировочные; надёжный сигнал —
  сравнение внутри одного профиля.
- **Эмуляция ограничивает** ядра и объём RAM, но **не** пропускную способность памяти и
  не частоту. Реальный дешёвый VPS или ARM SBC будет медленнее.
- **Учёт памяти.** `memory.peak` cgroup включает page cache mmap-весов (file) — это
  честная нагрузка на 2 GB машину. RSS процесса показан отдельно.
- **Сервер без RAM-кэша промптов.** У llama-server в этой сборке по умолчанию
  `--cache-ram 8192` (MiB): RAM-кэш промптов на 8 GiB. В замерах стоит `--cache-ram 0`,
  иначе повторные промпты не тратят prefill и раздувают память.
- **Энергия** не измерялась: RAPL (`/sys/class/powercap`) в WSL2 недоступен. Прокси —
  CPU-секунды.
- **Пилот качества — сигнал, а не рейтинг.** 28 задач, один прогон. Различие в
  1–2 задачи статистически незначимо.
