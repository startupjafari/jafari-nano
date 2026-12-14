# Оценка Knowledge Engine (Phase 7)

Наборы и скрипты для замеров `nano-knowledge`. Отчёт с цифрами:
[docs/phases/PHASE-7.md](../../docs/phases/PHASE-7.md).

| Путь | Что это |
|---|---|
| `corpus/` | Собственный RU+EN корпус: 16 документов (8 RU, 8 EN) в форматах md, html, txt. Написан для проекта, лицензия проекта |
| `queries.jsonl` | 116 запросов к корпусу: 104 с ответом и 12 без ответа |
| `miracl-ru/fetch.py` | Скачивает подмножество MIRACL-ru dev в `~/.cache/jafari-nano/datasets/miracl-ru-dev/`. В git данные не кладутся |
| `miracl-ru/compare_embedders.py` | Проверка TD-005: статический эмбеддер против трансформерных на MIRACL-ru (только dense, Python) |
| `results/` | JSON-результаты прогонов, на которые ссылается PHASE-7 |

## Формат `queries.jsonl`

Один запрос на строку, UTF-8:

```json
{"id": "q001", "lang": "ru", "type": "keyword", "query": "Сколько дней ежегодного оплачиваемого отпуска положено сотруднику?", "doc": "ru_otpusk.md", "evidence": "28 календарных дней"}
```

| Поле | Смысл |
|---|---|
| `id` | Уникальный идентификатор |
| `lang` | Язык **запроса**: `ru` или `en` |
| `type` | Тип запроса (см. ниже) |
| `query` | Текст запроса |
| `doc` | Имя файла в `corpus/`, где лежит ответ. `null` у запросов без ответа |
| `evidence` | Дословная подстрока извлечённого текста документа, содержащая ответ |

Типы запросов:

- `keyword` (44): запрос разделяет с ответом ключевые слова;
- `paraphrase` (36): тот же язык, другие слова;
- `cross` (24): запрос на одном языке, документ на другом;
- `none` (12): ответа в корпусе нет. Нужны для калибровки порога dense-сходства и
  проверки ответа «в базе знаний этого нет».

**Релевантность.** Фрагмент считается релевантным, если он из нужного документа и
покрывает хотя бы половину байтов `evidence`. Поэтому метрики фрагментные, а не
документные. Документная полнота считается отдельно (`doc_recall@5`).

## Метрики

Метрики считает `crates/nano-knowledge/examples/eval.rs`:

- `recall@5`: доля запросов, у которых релевантный фрагмент есть в топ-5 (success@5);
- `mrr@10`: средний обратный ранг первого релевантного фрагмента в топ-10;
- `ndcg@10`;
- `passage_recall@5`, только для MIRACL: найденные релевантные пассажи в топ-5,
  делённые на min(5, число релевантных);
- задержка поиска (p50/p95), скорость индексации, RSS процесса.

Для MIRACL фрагменты одного пассажа схлопываются в пассаж: учитывается первое
вхождение.

## Как запустить

```bash
# собственный набор (~1 с)
cargo run --release -p nano-knowledge --example eval -- \
    --own datasets/knowledge --out own.json

# MIRACL-ru: сначала данные (~1.6 GB трафика потоком, на диск ~18 MB)
python3 datasets/knowledge/miracl-ru/fetch.py
cargo run --release -p nano-knowledge --example eval -- \
    --miracl ~/.cache/jafari-nano/datasets/miracl-ru-dev --out miracl.json

# масштаб ~100k пассажей (TD-006): +90k неразмеченных пассажей-«дистракторов»
python3 datasets/knowledge/miracl-ru/fetch.py --distractors 90000
cargo run --release -p nano-knowledge --example eval -- \
    --miracl ~/.cache/jafari-nano/datasets/miracl-ru-dev --miracl-distractors --out miracl100k.json

# TD-005: статический против e5-small / granite (нужны numpy, tokenizers, onnxruntime
# и эмбеддеры в ~/.cache/jafari-nano/embedders, см. research/phase0-spike/embed_bench.py)
python3 -P datasets/knowledge/miracl-ru/compare_embedders.py --only multilingual-e5-small-qint8
```

Эмбеддер ищется в `<data_dir>/models/embedders/blink-multilingual-64M-int8`, затем в
`~/.cache/jafari-nano/embedders/blink-multilingual-64M-int8`. Каталог можно задать
явно через `--embedder <dir>`.

## MIRACL-ru: что именно меряется

- **Источник.** Темы и qrels `miracl/miracl` (Apache-2.0), пассажи
  `miracl/miracl-corpus` (Wikipedia, CC BY-SA 4.0). Из-за размера и CC BY-SA в git ничего
  не кладётся.
- **Подмножество.** Все 1252 dev-запроса и все размеченные для них пассажи: 12 607
  пассажей, после дедупликации одинакового текста 12 606. Отрицательные пассажи в разметке —
  топ сильных retriever'ов (в основном BM25-семейства). Поэтому пул «трудный» и смещён
  против BM25.
- **Сравнимость.** Цифры **несравнимы** с официальным лидербордом MIRACL, который
  считается по полному корпусу из 9.5 млн пассажей.
- **Дистракторы.** Первые N неразмеченных пассажей корпуса. Считается, что они
  нерелевантны. Если какой-то из них на деле релевантен, измеренная полнота только
  занижается.
