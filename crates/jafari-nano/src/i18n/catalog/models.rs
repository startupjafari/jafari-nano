//! `models ...`, `import`, `runtimes ...`.

crate::messages! {
    LIST_EMPTY {
        en: "no models registered (jafari-nano import <file.gguf | dir> or jafari-nano pull <model>)",
        ru: "зарегистрированных моделей нет (jafari-nano import <file.gguf | dir> или jafari-nano pull <model>)",
        kk: "тіркелген модельдер жоқ (jafari-nano import <file.gguf | dir> немесе jafari-nano pull <model>)",
    }
    COL_ID { en: "ID", ru: "ID", kk: "ID" }
    COL_STATE { en: "STATE", ru: "СОСТОЯНИЕ", kk: "КҮЙІ" }
    COL_SIZE { en: "SIZE", ru: "РАЗМЕР", kk: "ӨЛШЕМІ" }
    COL_TIER { en: "TIER", ru: "УРОВЕНЬ", kk: "ДЕҢГЕЙІ" }
    COL_QUANT { en: "QUANT", ru: "КВАНТ.", kk: "КВАНТ." }
    STATE_ERROR { en: "error: {detail}", ru: "ошибка: {detail}", kk: "қате: {detail}" }
    NAME { en: "name", ru: "имя", kk: "атауы" }
    STATE { en: "state", ru: "состояние", kk: "күйі" }
    PATH { en: "path", ru: "путь", kk: "жолы" }
    SIZE { en: "size", ru: "размер", kk: "өлшемі" }
    ARCHITECTURE { en: "architecture", ru: "архитектура", kk: "архитектурасы" }
    QUANTIZATION { en: "quantization", ru: "квантование", kk: "кванттау" }
    CONTEXT_LENGTH { en: "context length", ru: "длина контекста", kk: "контекст ұзындығы" }
    TIER { en: "tier", ru: "уровень", kk: "деңгейі" }
    LICENSE { en: "license", ru: "лицензия", kk: "лицензия" }
    LICENSE_ACCEPTED { en: "license accepted", ru: "лицензия принята", kk: "лицензия қабылданды" }
    SECTION_COMPAT {
        en: "compatibility (estimate until measured)",
        ru: "совместимость (оценка до замера)",
        kk: "үйлесімділік (өлшенгенге дейін бағаланған)",
    }
    COMPATIBILITY { en: "compatibility", ru: "совместимость", kk: "үйлесімділік" }
    BLOCKER { en: "blocker: {text}", ru: "препятствие: {text}", kk: "кедергі: {text}" }
    WARNING { en: "warning: {text}", ru: "предупреждение: {text}", kk: "ескерту: {text}" }
    ADDED { en: "added `{id}` ({quant}, {size})", ru: "добавлена `{id}` ({quant}, {size})", kk: "`{id}` қосылды ({quant}, {size})" }
    LICENSE_NEEDS_ACCEPTANCE {
        en: "license needs acceptance: jafari-nano models accept-license {id}",
        ru: "лицензию нужно принять: jafari-nano models accept-license {id}",
        kk: "лицензияны қабылдау қажет: jafari-nano models accept-license {id}",
    }
    LICENSE_ACCEPTED_ID { en: "license of `{id}` accepted", ru: "лицензия `{id}` принята", kk: "`{id}` лицензиясы қабылданды" }
    REMOVED { en: "removed `{id}`", ru: "удалена `{id}`", kk: "`{id}` жойылды" }
    VISION_NONE {
        en: "`{id}` has no vision projector (link one: jafari-nano models vision {id} --mmproj <mmproj-*.gguf>)",
        ru: "у `{id}` нет визуального проектора (связать: jafari-nano models vision {id} --mmproj <mmproj-*.gguf>)",
        kk: "`{id}` моделінде көру проекторы жоқ (байланыстыру: jafari-nano models vision {id} --mmproj <mmproj-*.gguf>)",
    }
    VISION_STATE {
        en: "vision of `{id}`: {state} (projector {file}, {size})",
        ru: "зрение `{id}`: {state} (проектор {file}, {size})",
        kk: "`{id}` көру мүмкіндігі: {state} (проектор {file}, {size})",
    }
    VISION_ON { en: "on", ru: "включено", kk: "қосулы" }
    VISION_OFF { en: "off", ru: "выключено", kk: "өшірулі" }
    VISION_OFF_GLOBALLY {
        en: "off for this machine (`[vision] enabled`; auto: on from a 2 GiB engine RAM budget)",
        ru: "выключено на этой машине (`[vision] enabled`; авто: включено при бюджете памяти движка от 2 ГиБ)",
        kk: "осы машинада өшірулі (`[vision] enabled`; авто: қозғалтқыш жады бюджеті 2 ГиБ-тан бастап қосылады)",
    }
    VISION_RELOAD {
        en: "the loaded instance still runs with the old setting; it changes at the next load",
        ru: "загруженный экземпляр работает со старой настройкой; она применится при следующей загрузке",
        kk: "жүктелген данасы ескі баптаумен жұмыс істеп тұр; ол келесі жүктеуде қолданылады",
    }
    VISION_UNLINKED { en: "projector of `{id}` unlinked", ru: "проектор `{id}` отвязан", kk: "`{id}` проекторы ажыратылды" }
    VISION_UNLOADED {
        en: "the daemon unloaded `{id}`: the next request loads it with the new setting",
        ru: "демон выгрузил `{id}`: следующий запрос загрузит её с новой настройкой",
        kk: "демон `{id}` моделін жадтан шығарды: келесі сұрау оны жаңа баптаумен жүктейді",
    }
    VISION_PROJECTOR_LINKED {
        en: "vision projector {file} linked",
        ru: "визуальный проектор {file} связан",
        kk: "{file} көру проекторы байланыстырылды",
    }
    REMOVED_UNLOADED { en: "removed `{id}` (unloaded first)", ru: "удалена `{id}` (сначала выгружена)", kk: "`{id}` жойылды (алдымен жадтан шығарылды)" }
    LOADED { en: "loaded `{id}` in {ms} ms (pid {pid})", ru: "`{id}` загружена в память за {ms} мс (pid {pid})", kk: "`{id}` {ms} мс ішінде жадқа жүктелді (pid {pid})" }
    UNLOADED { en: "unloaded `{id}`", ru: "`{id}` выгружена", kk: "`{id}` жадтан шығарылды" }

    RUNTIME_DIR { en: "runtime dir: {dir}", ru: "каталог рантаймов: {dir}", kk: "орындау орталарының каталогы: {dir}" }
    NO_RUNTIME {
        en: "no llama.cpp runtime found (see docs: install a pinned llama.cpp build)",
        ru: "рантайм llama.cpp не найден (см. документацию: установите зафиксированную сборку llama.cpp)",
        kk: "llama.cpp орындау ортасы табылмады (құжаттаманы қараңыз: бекітілген llama.cpp жинағын орнатыңыз)",
    }
    ACTIVE { en: " (active)", ru: " (активен)", kk: " (белсенді)" }
    NO_USABLE_RUNTIME { en: "no usable llama.cpp runtime: {error}", ru: "нет пригодного рантайма llama.cpp: {error}", kk: "жарамды llama.cpp орындау ортасы жоқ: {error}" }
    SECTION_RUNTIME { en: "runtime", ru: "рантайм", kk: "орындау ортасы" }
    BACKEND { en: "backend", ru: "бэкенд", kk: "бэкенд" }
    RUNTIME { en: "runtime", ru: "рантайм", kk: "орындау ортасы" }
    NOTE { en: "note", ru: "примечание", kk: "ескертпе" }
    DAEMON { en: "daemon", ru: "демон", kk: "демон" }
    DAEMON_NOT_RUNNING { en: "not running (nothing loaded)", ru: "не запущен (ничего не загружено)", kk: "іске қосылмаған (ештеңе жүктелмеген)" }
    LOADED_KEY { en: "loaded", ru: "загружены", kk: "жадқа жүктелген" }

    // library operations
    SOURCE { en: "source", ru: "источник", kk: "дереккөз" }
    REPO { en: "repo", ru: "репозиторий", kk: "репозиторий" }
    REVISION { en: "revision", ru: "ревизия", kk: "ревизия" }
    PARENTS { en: "parents", ru: "родительские модели", kk: "ата-аналық модельдер" }
    OPERATIONS { en: "operations", ru: "операции", kk: "операциялар" }
    LICENSE_TEXT_KEPT { en: "license text kept", ru: "текст лицензии сохранён", kk: "лицензия мәтіні сақталған" }
    RENAMED { en: "`{id}` is now shown as “{name}”", ru: "`{id}` теперь отображается как «{name}»", kk: "`{id}` енді «{name}» деп көрсетіледі" }
    CLONED { en: "cloned `{id}` → `{new_id}`", ru: "скопирована `{id}` → `{new_id}`", kk: "`{id}` көшірілді → `{new_id}`" }
    MOVED { en: "moved `{id}` to {path}", ru: "`{id}` перенесена в {path}", kk: "`{id}` мына жерге жылжытылды: {path}" }
    EXPORTED {
        en: "exported `{id}` ({n} files) to {path}",
        ru: "`{id}` экспортирована в {path} (файлов: {n})",
        kk: "`{id}` мына жерге экспортталды: {path} (файл саны: {n})",
    }
}
