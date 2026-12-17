# Jafari Nano terminology glossary (kk / ru / en)

One term per concept, the same on every screen of Desktop/Web and in the `jafari-nano` CLI.
New strings follow this table; a term that is missing here is added here first.

> **Status.** The Kazakh column was compiled during an AI review (wave D, 17.12.2026), not by a
> native speaker. It follows standard Cyrillic Kazakh orthography and the terminology already
> used in Kazakh software localisations, but it still needs a review by a native speaker with
> IT background before a public release.

## Rules

- **Names stay untranslated:** Jafari Nano, Jafari Nano Core, Desktop, Quality Guard, Jafari
  Neural Genome, `.jng`, GGUF, safetensors, llama.cpp, Hugging Face, ModelScope, GitHub, API,
  HTTP, SSE, CPU, GPU, RAM, SIMD, CORS. Product screens named after a feature (Playground) keep
  the English name in all languages.
- **Machine values stay as they are:** ids, codes (`license_required`), CLI flags, config keys,
  paths, JSON. Only the human text around them is translated.
- **Kazakh:** Cyrillic orthography (the Latin alphabet is not used yet); suffixes follow
  vowel harmony and attach to Latin names through a hyphen (`Desktop-тан`, `GGUF-ке`,
  `{id}-ге` is avoided — put the placeholder where no suffix is needed: `{id} моделі`,
  `«{id}» моделін`). Read abbreviations the way they are spoken: `CLI-де`/`CLI-ден`, `API-ге`,
  `CPU-да`, `RAM-да`. A numeric range with placeholders is written `{min} – {max} аралығындағы`
  (not `{min}-ден {max}-ге дейін`); a literal number may take a suffix (`1-ден 256-ға дейін`).
  Plural forms: Kazakh has one plural category (`other`); a number is followed
  by the singular noun (`3 модель`, not `3 модельдер`). CLDR gives Kazakh `one` and `other`; both forms are usually the same text.
- **Russian:** «ё» is written where the dictionaries already use it; quotes «»; non-breaking
  space is not required in UI strings.
- **English:** sentence case for buttons and headings; US spelling (`canceled` is avoided:
  the codebase uses `cancelled`, keep it).
- Placeholders (`{name}`, `#`) are identical in all three languages (checked by the parity
  tests of Desktop and the CLI).

## Terms

| Concept | kk | ru | en |
|---|---|---|---|
| model | модель (көпше: модельдер) | модель | model |
| weights | салмақтар | веса | weights |
| parameters (count) | параметрлер | параметры | parameters |
| quantization / quantize / quantized | кванттау / кванттау / квантталған | квантование / квантовать / квантованный | quantization / quantize / quantized |
| compression / compressed | сығу / сығылған | сжатие / сжатый | compression / compressed |
| bits per weight | бит/салмақ | бит/вес | bits per weight |
| license | лицензия | лицензия | license |
| accept the license | лицензияны қабылдау | принять лицензию | accept the license |
| license terms / conditions | лицензия шарттары / шарттар | условия лицензии / условия | license terms / conditions |
| verdict (allowed / with conditions / confirmation required / forbidden) | рұқсат етілген / шарттармен рұқсат етілген / растау қажет / тыйым салынған | разрешено / разрешено с условиями / нужно подтверждение / запрещено | allowed / allowed with conditions / confirmation required / forbidden |
| commercial use | коммерциялық пайдалану | коммерческое использование | commercial use |
| derivative model | туынды модель | производная модель | derivative model |
| redistribution | тарату | распространение | redistribution |
| download (noun / verb) | жүктеп алу (көпше: жүктеп алулар); күйі: жүктеп алынуда / жүктеп алынған | загрузка / скачать | download |
| load into memory | жадқа жүктеу; күйі: жадқа жүктелуде / жадқа жүктелген (plain «жүктеу» is not used for models) | загрузить в память | load |
| unload from memory | жадтан шығару | выгрузить | unload |
| import / export | импорттау / экспорттау | импорт / экспорт | import / export |
| register / registry | тіркеу / тізілім | зарегистрировать / реестр | register / registry |
| library (My models) | кітапхана («Менің модельдерім») | библиотека («Мои модели») | library (My models) |
| catalog / Model Hub | каталог / модельдер каталогы | каталог / каталог моделей | catalog / Model Hub |
| source (catalog) | дереккөз | источник | source |
| variant | нұсқа | вариант | variant |
| provenance | шығу тегі | происхождение | provenance |
| integrity / verify | тұтастық / тексеру | целостность / проверить | integrity / verify |
| runtime | орындау ортасы (көпше: орындау орталары) | рантайм | runtime |
| Jafari runtime | Jafari орындау ортасы | рантайм Jafari | Jafari runtime |
| engine | қозғалтқыш | движок | engine |
| daemon | демон | демон | daemon |
| inference | инференс | инференс | inference |
| token / tokenizer | токен / токенизатор | токен / токенизатор | token / tokenizer |
| context / context window | контекст / контекст терезесі | контекст / контекстное окно | context / context window |
| prompt | промпт | промпт | prompt |
| generation | генерация | генерация | generation |
| job | тапсырма | задача | job |
| task (model pipeline tag) | тапсырма түрі | тип задачи | task |
| queue / queued | кезек / кезекте | очередь / в очереди | queue / queued |
| progress | барыс | прогресс | progress |
| cancel (an operation) / cancelled | болдырмау / болдырылмады | отменить / отменено | cancel / cancelled |
| cancel (dialog button) | бас тарту | отмена | cancel |
| stop | тоқтату | остановить | stop |
| pause / resume | кідірту / жалғастыру | пауза / продолжить | pause / resume |
| start (a process) | іске қосу | запустить | start |
| profile (hardware / resource / optimization) | профиль (жабдық / ресурс / оңтайландыру профилі) | профиль | profile |
| hardware | жабдық | оборудование | hardware |
| memory (RAM) / session memory | жад / сессия жады | память / память сессии | memory / session memory |
| cache | кэш | кэш | cache |
| disk / volume / free space | диск / том / бос орын | диск / том / свободное место | disk / volume / free space |
| optimization / optimize | оңтайландыру | оптимизация / оптимизировать | optimization / optimize |
| Quality Guard | Quality Guard (сапа бақылауы) | Quality Guard (контроль качества) | Quality Guard |
| perplexity | перплексия | перплексия | perplexity |
| fusion / merge (models) | біріктіру | слияние | fusion / merge |
| merge method | біріктіру әдісі | метод слияния | merge method |
| base model | негізгі модель | базовая модель | base model |
| compatibility | үйлесімділік | совместимость | compatibility |
| layer / tensor | қабат / тензор | слой / тензор | layer / tensor |
| embeddings | эмбеддингтер | эмбеддинги | embeddings |
| genome (.jng) | геном | геном | genome |
| benchmark | бенчмарк | бенчмарк | benchmark |
| benchmark suite | жиынтық | набор | suite |
| held-out (evaluation) text | бөлек қалдырылған мәтін | отложенный текст | held-out text |
| body bits (of a .jng tensor) | дене биттері | биты тела | body bits |
| estimate (a value that is not measured) | бағаланған (vs өлшенген) | оценка | estimate |
| latency / throughput | кідіріс / өткізу қабілеті | задержка / пропускная способность | latency / throughput |
| knowledge base | білім қоры | база знаний | knowledge base |
| router / route | маршрутизатор / маршрут | маршрутизатор / маршрут | router / route |
| specialist | маман | специалист | specialist |
| settings | баптаулар | настройки | settings |
| configuration | конфигурация | конфигурация | configuration |
| data directory | деректер каталогы | каталог данных | data directory |
| API key | API кілті | API-ключ | API key |
| error / warning | қате / ескерту | ошибка / предупреждение | error / warning |
| request / response | сұрау / жауап | запрос / ответ | request / response |
| limit | шек / шектеу | лимит / ограничение | limit |
| recommendation | ұсыныс | рекомендация | recommendation |
| diagnostics / support bundle | диагностика / қолдау жинағы | диагностика / пакет для поддержки | diagnostics / support bundle |
| build (llama.cpp) | жинақ | сборка | build |
| collection (knowledge base) | жинақ (the same word as build; the screens do not overlap) | коллекция | collection |
| model family | (модельдер) тобы | семейство | family |
| size (files, memory) | өлшем | размер | size |
| button (in instructions: press «X») | түйме | кнопка | button |
| ambiguous | бірмәнді емес | неоднозначно | ambiguous |

## Coverage

The same AI review applies to every Kazakh string of wave D: the Desktop dictionaries
(`desktop/src/**/messages.ts`, including `api/reasons/messages.ts`), the CLI catalog
(`crates/jafari-nano/src/i18n/catalog/`, including `--help` in `help.rs`) and the CLI reason
catalog (`reasons.rs`, built from the Desktop reason dictionary).

## Open questions for a native reviewer

- «болдырылмады» (cancelled) can also read as "did not happen"; «бас тартылды» or «тоқтатылды»
  is an alternative. Used consistently in Desktop and the CLI until decided.
- Terms introduced during the review and worth confirming: «жиынтық» (benchmark suite),
  «бөлек қалдырылған мәтін» (held-out text), «дене биттері» (body bits), «бағаланған»
  (estimated), «бірмәнді емес» (ambiguous), «қабаттама» (config overlay, CLI), «саусақ ізі»
  (machine fingerprint, CLI).
- Kept terms that may sound unnatural: «Сәйкестіктер / Сәйкессіздіктер», «қатаң сілтеме»,
  «нұсқаулар», «Демон CPU/RAM», «құлаулар», «Тіркеу нүктесі».
- «жинақ» is used both for a llama.cpp build and for a knowledge collection; «топтама» is a
  candidate for collection. Both meanings already meet in the CLI help (`runtimes list`,
  `chat --collections`), so this choice should be settled first.
