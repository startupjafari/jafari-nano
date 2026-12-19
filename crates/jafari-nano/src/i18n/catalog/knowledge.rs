//! `knowledge ...`, `cache stats`, `memory stats`.

crate::messages! {
    TOO_MANY_FILES { en: "more than {max} files under {dir}", ru: "в {dir} больше {max} файлов", kk: "{dir} ішінде {max} файлдан көп" }
    INGEST_ENDED { en: "ingestion job ended as {state}", ru: "задача индексации завершилась в состоянии {state}", kk: "индекстеу тапсырмасы {state} күйімен аяқталды" }
    ADDED {
        en: "added {n} document(s) to `{collection}`",
        ru: "в `{collection}` добавлено документов: {n}",
        kk: "`{collection}` жинағына қосылған құжаттар: {n}",
    }
    CHUNKS { en: "{n} chunks", ru: "фрагментов: {n}", kk: "{n} фрагмент" }
    FAILED { en: "failed", ru: "ошибка", kk: "қате" }
    SECTION_KB { en: "knowledge base", ru: "база знаний", kk: "білім қоры" }
    DOCUMENTS { en: "documents", ru: "документы", kk: "құжаттар" }
    CHUNKS_KEY { en: "chunks", ru: "фрагменты", kk: "фрагменттер" }
    TEXT { en: "text", ru: "текст", kk: "мәтін" }
    EMBEDDER { en: "embedder", ru: "эмбеддер", kk: "эмбеддер" }
    EMBEDDER_NONE { en: "none (BM25 only)", ru: "нет (только BM25)", kk: "жоқ (тек BM25)" }
    NO_RESULTS { en: "no results", ru: "ничего не найдено", kk: "нәтиже жоқ" }
    SCORE { en: "score {score}", ru: "оценка {score}", kk: "ұпай {score}" }
    CACHE_ENGINE { en: "cache (engine)", ru: "кэш (движок)", kk: "кэш (қозғалтқыш)" }
    CACHE_NO_ENGINE {
        en: "cache (not wired to an engine yet: persisted entries; counters cover this process only)",
        ru: "кэш (ещё не подключён к движку: сохранённые записи; счётчики только за этот процесс)",
        kk: "кэш (әлі қозғалтқышқа қосылмаған: сақталған жазбалар; есептегіштер тек осы процесс бойынша)",
    }
    CACHE_LINE {
        en: "{entries} entries, {hits} hits, {misses} misses",
        ru: "записей: {entries}, попаданий: {hits}, промахов: {misses}",
        kk: "жазба: {entries}, сәйкестік: {hits}, сәйкессіздік: {misses}",
    }
    SECTION_MEMORY { en: "session memory", ru: "память сессий", kk: "сессия жады" }
    DIGEST_LOADING { en: "loading the model {model}", ru: "загрузка модели {model}", kk: "{model} моделі жүктелуде" }
    DIGEST_PLANNING { en: "planning the parts", ru: "разбиение на части", kk: "бөліктерге бөлу" }
    DIGEST_MAP { en: "reading part {n} of {parts}", ru: "чтение части {n} из {parts}", kk: "{parts} бөліктің {n}-бөлігі оқылуда" }
    DIGEST_REDUCE {
        en: "merging notes (level {level}), call {n} of {total}",
        ru: "сведение заметок (уровень {level}), вызов {n} из {total}",
        kk: "жазбаларды біріктіру ({level}-деңгей), {total} шақырудың {n}-і",
    }
    DIGEST_FINAL { en: "writing the answer", ru: "формирование ответа", kk: "жауап жазылуда" }
    DIGEST_ETA { en: "about {eta} left", ru: "осталось ≈ {eta}", kk: "≈ {eta} қалды" }
    DIGEST_SUMMARY {
        en: "{parts} part(s), {calls} model call(s), {tokens_in} tokens read, {tokens_out} written, {elapsed}, model {model}",
        ru: "частей: {parts}, вызовов модели: {calls}, прочитано токенов: {tokens_in}, написано: {tokens_out}, {elapsed}, модель {model}",
        kk: "бөлік: {parts}, модель шақыруы: {calls}, оқылған токен: {tokens_in}, жазылғаны: {tokens_out}, {elapsed}, модель {model}",
    }
    DIGEST_TRUNCATED {
        en: "note: {n} call(s) hit their output limit; some notes may be incomplete",
        ru: "примечание: вызовов, упёршихся в лимит вывода: {n}; часть заметок может быть неполной",
        kk: "ескерту: шығыс шегіне жеткен шақырулар: {n}; кейбір жазбалар толық болмауы мүмкін",
    }
    DIGEST_CANCELLED { en: "reading cancelled", ru: "чтение отменено", kk: "оқу тоқтатылды" }
}
