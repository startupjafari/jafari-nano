//! `search`, `pull`, `downloads`, `license`, `genome`, `hardware analyze|recommend`.

crate::messages! {
    // search
    SEARCH_EMPTY { en: "no models found", ru: "модели не найдены", kk: "модельдер табылмады" }
    COL_ID { en: "ID", ru: "ID", kk: "ID" }
    COL_DOWNLOADS { en: "DOWNLOADS", ru: "ЗАГРУЗКИ", kk: "ЖҮКТЕП АЛУЛАР" }
    COL_LICENSE { en: "LICENSE", ru: "ЛИЦЕНЗИЯ", kk: "ЛИЦЕНЗИЯ" }
    COL_FORMATS { en: "FORMATS", ru: "ФОРМАТЫ", kk: "ФОРМАТТАР" }
    MORE { en: "more: --cursor {cursor}", ru: "ещё: --cursor {cursor}", kk: "тағы: --cursor {cursor}" }

    // downloads
    ETA { en: " ETA {secs}s", ru: " осталось ~{secs} с", kk: " ~{secs} с қалды" }
    PER_SECOND { en: "{value}/s", ru: "{value}/с", kk: "{value}/с" }
    DL_STATE_QUEUED { en: "queued", ru: "в очереди", kk: "кезекте" }
    DL_STATE_DOWNLOADING { en: "downloading", ru: "загружается", kk: "жүктеп алынуда" }
    DL_STATE_PAUSED { en: "paused", ru: "на паузе", kk: "кідіртілген" }
    DL_STATE_VERIFYING { en: "verifying", ru: "проверяется", kk: "тексерілуде" }
    DL_STATE_COMPLETED { en: "completed", ru: "завершена", kk: "аяқталды" }
    DL_STATE_FAILED { en: "failed", ru: "ошибка", kk: "сәтсіз" }
    DL_STATE_CANCELLED { en: "cancelled", ru: "отменена", kk: "болдырылмады" }
    QUEUED { en: "queued download {id} ({model})", ru: "загрузка {id} поставлена в очередь ({model})", kk: "{id} жүктеп алуы кезекке қойылды ({model})" }
    DOWNLOADED {
        en: "downloaded and registered `{id}` (jafari-nano models inspect {id})",
        ru: "`{id}` загружена и зарегистрирована (jafari-nano models inspect {id})",
        kk: "`{id}` жүктеп алынды және тіркелді (jafari-nano models inspect {id})",
    }
    NOT_REGISTERED { en: "downloaded, but not registered: {error}", ru: "загружено, но не зарегистрировано: {error}", kk: "жүктеп алынды, бірақ тіркелмеді: {error}" }
    DOWNLOAD_FAILED { en: "download failed", ru: "загрузка не удалась", kk: "жүктеп алу сәтсіз аяқталды" }
    NO_DOWNLOADS { en: "no downloads", ru: "загрузок нет", kk: "жүктеп алулар жоқ" }
    DL_ERROR_LINE { en: "    error: {error}", ru: "    ошибка: {error}", kk: "    қате: {error}" }
    PAUSED { en: "paused: {line}", ru: "на паузе: {line}", kk: "кідіртілді: {line}" }
    RESUMED { en: "resumed: {line}", ru: "продолжена: {line}", kk: "жалғастырылды: {line}" }
    CANCELLED_REMOVED { en: "cancelled and removed download {id}", ru: "загрузка {id} отменена и удалена", kk: "{id} жүктеп алуы болдырылмады және жойылды" }
    SETTINGS {
        en: "max files {files} (per download {per}), rate limit {rate}",
        ru: "макс. файлов {files} (на загрузку {per}), лимит скорости {rate}",
        kk: "ең көп файл {files} (бір жүктеп алуға {per}), жылдамдық шегі {rate}",
    }
    UNLIMITED { en: "unlimited", ru: "без ограничения", kk: "шектеусіз" }

    // license
    VERDICT_ALLOWED { en: "allowed", ru: "разрешено", kk: "рұқсат етілген" }
    VERDICT_CONDITIONS { en: "allowed with conditions", ru: "разрешено с условиями", kk: "шарттармен рұқсат етілген" }
    VERDICT_CONFIRM { en: "confirmation required", ru: "нужно подтверждение", kk: "растау қажет" }
    VERDICT_FORBIDDEN { en: "forbidden", ru: "запрещено", kk: "тыйым салынған" }
    REASON { en: "reason: {text}", ru: "причина: {text}", kk: "себеп: {text}" }
    CONDITION { en: "condition: {text}", ru: "условие: {text}", kk: "шарт: {text}" }
    CONFIRM_WITH {
        en: "confirm with: jafari-nano license accept <models> --op <operation>",
        ru: "подтвердите командой: jafari-nano license accept <models> --op <operation>",
        kk: "растау командасы: jafari-nano license accept <models> --op <operation>",
    }
    ACCEPTED_OP { en: "accepted `{op}` for {models}", ru: "`{op}` принято для {models}", kk: "{models} үшін `{op}` қабылданды" }
    DECISIONS { en: "{n} stored decision(s)", ru: "сохранённых решений: {n}", kk: "сақталған шешімдер: {n}" }
    DECISION_LINE { en: "  {op} {hash} by {by}", ru: "  {op} {hash}, принял: {by}", kk: "  {op} {hash}, қабылдаған: {by}" }

    // hardware analyze / recommend: see `info`
    NOTE { en: "note: {text}", ru: "примечание: {text}", kk: "ескертпе: {text}" }

    // genome
    FORMAT { en: "format", ru: "формат", kk: "формат" }
    VOLUMES { en: "volumes", ru: "тома", kk: "томдар" }
    SIZE { en: "size", ru: "размер", kk: "өлшемі" }
    TENSORS { en: "tensors", ru: "тензоры", kk: "тензорлар" }
    PARAMETERS { en: "parameters", ru: "параметры", kk: "параметрлер" }
    BITS_PARAM { en: "bits/param", ru: "бит/параметр", kk: "бит/параметр" }
    SET_DIGEST { en: "set digest", ru: "дайджест набора", kk: "жинақ дайджесі" }
    SECTION_CODECS { en: "codecs", ru: "кодеки", kk: "кодектер" }
    CODEC_LINE { en: "{n} tensors, {bits} bits/param", ru: "тензоров: {n}, {bits} бит/параметр", kk: "{n} тензор, {bits} бит/параметр" }
    SECTION_SECTIONS { en: "sections", ru: "секции", kk: "бөлімдер" }
    VERIFY_OK { en: "`{model}`: OK", ru: "`{model}`: в порядке", kk: "`{model}`: қалыпты" }
    VERIFY_DAMAGED { en: "`{model}`: DAMAGED", ru: "`{model}`: ПОВРЕЖДЕНА", kk: "`{model}`: ЗАҚЫМДАЛҒАН" }
    MISMATCH { en: "mismatch", ru: "несовпадение", kk: "сәйкессіздік" }
    CONVERTED { en: "converted `{model}` → `{id}` ({quant}, {size})", ru: "`{model}` сконвертирована → `{id}` ({quant}, {size})", kk: "`{model}` түрлендірілді → `{id}` ({quant}, {size})" }
    SECTION_MERGE_COMPAT { en: "merge compatibility", ru: "совместимость для слияния", kk: "біріктіруге үйлесімділік" }
    SAME_ARCH { en: "same architecture", ru: "одна архитектура", kk: "архитектура бірдей" }
    METHODS { en: "methods", ru: "методы", kk: "әдістер" }
    BLOCKER { en: "blocker: {text}", ru: "препятствие: {text}", kk: "кедергі: {text}" }
    WARNING { en: "warning: {text}", ru: "предупреждение: {text}", kk: "ескерту: {text}" }
    SUGGESTION { en: "suggestion: {text}", ru: "предложение: {text}", kk: "ұсыныс: {text}" }
    MERGING { en: "merging {n} models", ru: "слияние моделей: {n}", kk: "модельдерді біріктіру: {n}" }
    MERGED { en: "merged {models} → `{id}` ({size})", ru: "слиты {models} → `{id}` ({size})", kk: "біріктірілді: {models} → `{id}` ({size})" }
    RECIPE_TOO_BIG { en: "{path}: recipe larger than 1 MiB", ru: "{path}: рецепт больше 1 МиБ", kk: "{path}: рецепт 1 МиБ-тан үлкен" }
    CUSTOM_NEEDS {
        en: "--profile custom needs --target-bits, --max-kl and --max-ppl-ratio",
        ru: "для --profile custom нужны --target-bits, --max-kl и --max-ppl-ratio",
        kk: "--profile custom үшін --target-bits, --max-kl және --max-ppl-ratio қажет",
    }
    CUSTOM_ONLY {
        en: "--target-bits/--max-kl/--max-ppl-ratio/--min-top1/--native-only/--embeddings set targets of --profile custom; profile `{profile}` has its own",
        ru: "--target-bits/--max-kl/--max-ppl-ratio/--min-top1/--native-only/--embeddings задают цели --profile custom; у профиля `{profile}` они свои",
        kk: "--target-bits/--max-kl/--max-ppl-ratio/--min-top1/--native-only/--embeddings тек --profile custom мақсаттарын береді; `{profile}` профилінің өз мақсаттары бар",
    }
    CANCELLING {
        en: "cancelling (the work directory is kept; run again to resume)",
        ru: "отмена (рабочий каталог сохранён; запустите снова, чтобы продолжить)",
        kk: "болдырмау (жұмыс каталогы сақталады; жалғастыру үшін қайта іске қосыңыз)",
    }
    JOB_CANCELLED { en: "job was cancelled", ru: "задача отменена", kk: "тапсырма болдырылмады" }

    // genome optimize report
    GUARD_PASSED { en: "Quality Guard: PASSED", ru: "Quality Guard: ПРОЙДЕН", kk: "Quality Guard: ӨТТІ" }
    GUARD_FAILED {
        en: "Quality Guard: FAILED — nothing was registered",
        ru: "Quality Guard: НЕ ПРОЙДЕН — ничего не зарегистрировано",
        kk: "Quality Guard: ӨТПЕДІ — ештеңе тіркелмеді",
    }
    PROFILE { en: "profile", ru: "профиль", kk: "профиль" }
    MODEL { en: "model", ru: "модель", kk: "модель" }
    MEAN_KL { en: "mean KL", ru: "средняя KL", kk: "орташа KL" }
    PPL_RATIO { en: "ppl ratio", ru: "отношение ppl", kk: "ppl қатынасы" }
    TOP1 { en: "top-1 agreement", ru: "совпадение top-1", kk: "top-1 сәйкестігі" }
    MAX_OF { en: "{value} (max {limit})", ru: "{value} (макс. {limit})", kk: "{value} (ең көбі {limit})" }
    MIN_OF { en: "{value} (min {limit})", ru: "{value} (мин. {limit})", kk: "{value} (ең азы {limit})" }
    FAILED_CHECK { en: "failed: {text}", ru: "не пройдено: {text}", kk: "өтпеді: {text}" }
    ATTEMPTS { en: "attempts", ru: "попытки", kk: "әрекеттер" }
    EFFECTIVE_BITS { en: "effective bits (file)", ru: "эффективные биты (файл)", kk: "тиімді биттер (файл)" }
    BODY_BITS { en: "body bits", ru: "биты тела", kk: "дене биттері" }
    SIZE_SOURCE { en: "{size} (source {source})", ru: "{size} (исходная {source})", kk: "{size} (бастапқы {source})" }
    RUNTIME { en: "runtime", ru: "рантайм", kk: "орындау ортасы" }
    RUNTIME_LINE {
        en: "{native} native / {decoded} decoded tensors, weights {weights}",
        ru: "тензоров: {native} нативных / {decoded} декодированных, веса {weights}",
        kk: "тензорлар: {native} нативті / {decoded} декодталған, салмақтар {weights}",
    }
    DECODE_SPEED { en: "decode tok/s", ru: "декодирование, ток/с", kk: "декодтау, токен/с" }
    TIME { en: "time", ru: "время", kk: "уақыт" }
    REPORT { en: "report", ru: "отчёт", kk: "есеп" }
}
