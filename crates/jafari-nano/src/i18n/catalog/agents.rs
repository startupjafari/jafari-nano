//! `agents`: list, show, run, runs, create/update/delete (terms as in Desktop → «Агенты»).

crate::messages! {
    // ---- list ----
    NO_AGENTS {
        en: "no agents (create one with `jafari-nano agents create`)",
        ru: "агентов нет (создайте командой `jafari-nano agents create`)",
        kk: "агенттер жоқ (`jafari-nano agents create` командасымен жасаңыз)",
    }
    COL_ID { en: "ID", ru: "ID", kk: "ID" }
    COL_NAME { en: "NAME", ru: "НАЗВАНИЕ", kk: "АТАУЫ" }
    COL_MODEL { en: "MODEL", ru: "МОДЕЛЬ", kk: "МОДЕЛЬ" }
    COL_TOOLS { en: "TOOLS", ru: "ИНСТРУМЕНТЫ", kk: "ҚҰРАЛДАР" }
    COL_PRESET { en: "PRESET", ru: "ПРЕСЕТ", kk: "ДАЙЫН ҮЛГІ" }
    COL_RUN { en: "RUN", ru: "ЗАПУСК", kk: "ІСКЕ ҚОСУ" }
    COL_STATUS { en: "STATUS", ru: "СТАТУС", kk: "КҮЙІ" }
    COL_STEPS { en: "STEPS", ru: "ШАГИ", kk: "ҚАДАМДАР" }
    COL_STARTED { en: "STARTED", ru: "НАЧАТ", kk: "БАСТАЛДЫ" }
    COL_INPUT { en: "TASK", ru: "ЗАДАЧА", kk: "ТАПСЫРМА" }
    NO_TOOLS { en: "no tools", ru: "без инструментов", kk: "құралдарсыз" }

    // ---- show ----
    PRESET_MARK { en: "preset", ru: "пресет", kk: "дайын үлгі" }
    DESCRIPTION { en: "Description", ru: "Описание", kk: "Сипаттамасы" }
    MODEL { en: "Model", ru: "Модель", kk: "Модель" }
    TOOLS { en: "Tools", ru: "Инструменты", kk: "Құралдар" }
    MAX_STEPS { en: "Max steps", ru: "Максимум шагов", kk: "Ең көп қадам" }
    TEMPERATURE { en: "Temperature", ru: "Температура", kk: "Температура" }
    CREATED_AT { en: "Created", ru: "Создан", kk: "Жасалды" }
    UPDATED_AT { en: "Updated", ru: "Изменён", kk: "Өзгертілді" }
    SYSTEM_PROMPT { en: "System prompt:", ru: "Системный промпт:", kk: "Жүйелік промпт:" }
    NO_SYSTEM_PROMPT { en: "  (empty)", ru: "  (пусто)", kk: "  (бос)" }

    // ---- runs ----
    NO_RUNS {
        en: "no runs of `{id}` yet",
        ru: "у `{id}` ещё не было запусков",
        kk: "`{id}` әлі іске қосылған жоқ",
    }
    STATUS_RUNNING { en: "running", ru: "выполняется", kk: "орындалуда" }
    STATUS_COMPLETED { en: "completed", ru: "завершён", kk: "аяқталды" }
    STATUS_FAILED { en: "failed", ru: "ошибка", kk: "қате" }
    STATUS_CANCELLED { en: "cancelled", ru: "остановлен", kk: "тоқтатылды" }
    RUN { en: "Run", ru: "Запуск", kk: "Іске қосу" }
    AGENT { en: "Agent", ru: "Агент", kk: "Агент" }
    STATUS { en: "Status", ru: "Статус", kk: "Күйі" }
    STEPS { en: "Steps", ru: "Шаги", kk: "Қадамдар" }
    STARTED { en: "Started", ru: "Начат", kk: "Басталды" }
    FINISHED { en: "Finished", ru: "Завершён", kk: "Аяқталды" }
    TASK { en: "Task:", ru: "Задача:", kk: "Тапсырма:" }
    TRANSCRIPT { en: "Transcript:", ru: "Ход запуска:", kk: "Іске қосу барысы:" }
    RUN_ERROR {
        en: "-- error ({code}): {message}",
        ru: "-- ошибка ({code}): {message}",
        kk: "-- қате ({code}): {message}",
    }

    // ---- run ----
    RUN_STARTED {
        en: "agent {agent} · model {model} · run {run}",
        ru: "агент {agent} · модель {model} · запуск {run}",
        kk: "агент {agent} · модель {model} · іске қосу {run}",
    }
    TOOL_OK {
        en: "  ← {name}: ok · {ms} · {result}",
        ru: "  ← {name}: успешно · {ms} · {result}",
        kk: "  ← {name}: сәтті · {ms} · {result}",
    }
    TOOL_FAILED {
        en: "  ← {name}: error · {ms} · {error}",
        ru: "  ← {name}: ошибка · {ms} · {error}",
        kk: "  ← {name}: қате · {ms} · {error}",
    }
    FOOTER {
        en: "-- steps: {steps} · {reason} · run {run}",
        ru: "-- шагов: {steps} · {reason} · запуск {run}",
        kk: "-- қадам: {steps} · {reason} · іске қосу {run}",
    }
    RUN_ENDED { en: "-- run {run}", ru: "-- запуск {run}", kk: "-- іске қосу {run}" }
    FINISH_STOP { en: "model finished the answer", ru: "модель завершила ответ", kk: "модель жауабын аяқтады" }
    FINISH_MAX_STEPS { en: "step limit reached", ru: "достигнут предел шагов", kk: "қадам шегіне жетті" }
    FINISH_LENGTH {
        en: "answer cut at the length limit",
        ru: "ответ обрезан по длине",
        kk: "жауап ұзындығы бойынша қиылды",
    }
    NO_OUTCOME {
        en: "the run stream ended without a result",
        ru: "поток запуска закончился без результата",
        kk: "іске қосу ағыны нәтижесіз аяқталды",
    }

    // ---- create / update / delete ----
    CREATED { en: "agent `{id}` created", ru: "агент `{id}` создан", kk: "`{id}` агенті жасалды" }
    UPDATED { en: "agent `{id}` updated", ru: "агент `{id}` изменён", kk: "`{id}` агенті өзгертілді" }
    DELETED { en: "agent `{id}` deleted", ru: "агент `{id}` удалён", kk: "`{id}` агенті жойылды" }
    NOTHING_TO_CHANGE {
        en: "nothing to change: give at least one option (`--name`, `--model`, `--tools`, ...)",
        ru: "нечего менять: укажите хотя бы один параметр (`--name`, `--model`, `--tools`, ...)",
        kk: "өзгертетін ештеңе жоқ: кемінде бір параметр көрсетіңіз (`--name`, `--model`, `--tools`, ...)",
    }
    PROMPT_FILE_TOO_BIG {
        en: "{path}: the system prompt file is larger than {max} bytes",
        ru: "{path}: файл системного промпта больше {max} байт",
        kk: "{path}: жүйелік промпт файлы {max} байттан үлкен",
    }
    PROMPT_FILE_UNREADABLE {
        en: "{path}: cannot read the system prompt: {error}",
        ru: "{path}: не удаётся прочитать системный промпт: {error}",
        kk: "{path}: жүйелік промптты оқу мүмкін емес: {error}",
    }
}
