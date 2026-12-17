//! Shared words: help headings, error frames, common values.

crate::messages! {
    HELP_USAGE { en: "Usage", ru: "Использование", kk: "Қолданылуы" }
    HELP_COMMANDS { en: "Commands", ru: "Команды", kk: "Командалар" }
    HELP_ARGUMENTS { en: "Arguments", ru: "Аргументы", kk: "Аргументтер" }
    HELP_OPTIONS { en: "Options", ru: "Параметры", kk: "Параметрлер" }

    // ---- error frames (by `NanoError` code; the detail stays as produced) ----
    ERROR_PREFIX { en: "error: {message}", ru: "ошибка: {message}", kk: "қате: {message}" }
    ERR_CONFIG {
        en: "invalid configuration at `{field}`: {message}",
        ru: "неверная конфигурация в `{field}`: {message}",
        kk: "`{field}` өрісіндегі конфигурация қате: {message}",
    }
    ERR_INVALID_INPUT { en: "invalid input: {detail}", ru: "неверные входные данные: {detail}", kk: "енгізілген дерек қате: {detail}" }
    ERR_NOT_APPLICABLE { en: "not applicable: {detail}", ru: "неприменимо: {detail}", kk: "қолдануға болмайды: {detail}" }
    ERR_NOT_FOUND { en: "{kind} `{id}` not found", ru: "не найдено: {kind} `{id}`", kk: "табылмады: {kind} `{id}`" }
    ERR_RESOURCE { en: "resource limit: {detail}", ru: "предел ресурсов: {detail}", kk: "ресурс шегі: {detail}" }
    ERR_UNSUPPORTED { en: "unsupported: {detail}", ru: "не поддерживается: {detail}", kk: "қолдау көрсетілмейді: {detail}" }
    ERR_BACKEND {
        en: "backend `{backend}` failed: {detail}",
        ru: "сбой бэкенда `{backend}`: {detail}",
        kk: "`{backend}` бэкендінің қатесі: {detail}",
    }
    ERR_TIMEOUT { en: "timed out after {ms} ms", ru: "время ожидания истекло ({ms} мс)", kk: "күту уақыты бітті ({ms} мс)" }
    ERR_TIMEOUT_UNKNOWN { en: "timed out", ru: "время ожидания истекло", kk: "күту уақыты бітті" }
    ERR_CANCELLED { en: "cancelled", ru: "отменено", kk: "болдырылмады" }
    ERR_INTEGRITY { en: "integrity check failed: {detail}", ru: "проверка целостности не пройдена: {detail}", kk: "тұтастықты тексеру сәтсіз: {detail}" }
    ERR_PERMISSION { en: "permission denied: {detail}", ru: "доступ запрещён: {detail}", kk: "рұқсат жоқ: {detail}" }
    ERR_RATE_LIMITED {
        en: "rate limited: retry after {ms} ms",
        ru: "превышен лимит запросов: повторите через {ms} мс",
        kk: "сұраулар шегінен асты: {ms} мс кейін қайталаңыз",
    }
    ERR_NOT_READY { en: "not ready: {detail}", ru: "не готово: {detail}", kk: "дайын емес: {detail}" }
    ERR_IO { en: "i/o error: {detail}", ru: "ошибка ввода-вывода: {detail}", kk: "енгізу-шығару қатесі: {detail}" }
    ERR_INTERNAL { en: "internal error: {detail}", ru: "внутренняя ошибка: {detail}", kk: "ішкі қате: {detail}" }

    // ---- `NotFound` kinds ----
    KIND_MODEL { en: "model", ru: "модель", kk: "модель" }
    KIND_JOB { en: "job", ru: "задача", kk: "тапсырма" }
    KIND_REQUEST { en: "request", ru: "запрос", kk: "сұрау" }
    KIND_ROUTE { en: "route", ru: "маршрут", kk: "маршрут" }
    KIND_DOCUMENT { en: "document", ru: "документ", kk: "құжат" }
    KIND_COLLECTION { en: "collection", ru: "коллекция", kk: "жинақ" }
    KIND_EMBEDDER { en: "embedder", ru: "эмбеддер", kk: "эмбеддер" }
    KIND_RUNTIME { en: "runtime", ru: "рантайм", kk: "орындау ортасы" }
    KIND_FILE { en: "file", ru: "файл", kk: "файл" }
    KIND_RESOURCE { en: "resource", ru: "ресурс", kk: "ресурс" }
    KIND_DOWNLOAD { en: "download", ru: "загрузка", kk: "жүктеп алу" }
    KIND_SESSION { en: "session", ru: "сессия", kk: "сессия" }
    KIND_KEY { en: "API key", ru: "API-ключ", kk: "API кілті" }
    KIND_AGENT { en: "agent", ru: "агент", kk: "агент" }
    KIND_RUN { en: "run", ru: "запуск", kk: "іске қосу" }

    // ---- common values ----
    UNKNOWN { en: "unknown", ru: "неизвестно", kk: "белгісіз" }
    NONE { en: "none", ru: "нет", kk: "жоқ" }
    YES { en: "yes", ru: "да", kk: "иә" }
    NO { en: "no", ru: "нет", kk: "жоқ" }
    NOT_AVAILABLE { en: "n/a", ru: "н/д", kk: "қолжетімсіз" }
    BUILTIN_DEFAULTS { en: "built-in defaults", ru: "встроенные значения по умолчанию", kk: "кірістірілген әдепкі мәндер" }
    NOTE { en: "note: {text}", ru: "примечание: {text}", kk: "ескертпе: {text}" }
    CORES { en: "{n} cores", ru: "ядер: {n}", kk: "{n} ядро" }
    SECONDS { en: "{n} s", ru: "{n} с", kk: "{n} с" }
    MS { en: "{n} ms", ru: "{n} мс", kk: "{n} мс" }
    MB { en: "{n} MB", ru: "{n} МБ", kk: "{n} МБ" }
    TOKENS { en: "{n} tokens", ru: "{n} ток.", kk: "{n} токен" }
    TRUE { en: "true", ru: "да", kk: "иә" }
    FALSE { en: "false", ru: "нет", kk: "жоқ" }
    BAD_LOG_LEVEL {
        en: "warning: invalid logging.level `{level}` ({error}); using `info`",
        ru: "предупреждение: неверный logging.level `{level}` ({error}); используется `info`",
        kk: "ескерту: logging.level `{level}` мәні жарамсыз ({error}); `info` қолданылады",
    }
    LOG_FILE_FAILED {
        en: "warning: logging.to_file: cannot open {path}: {error}",
        ru: "предупреждение: logging.to_file: не удаётся открыть {path}: {error}",
        kk: "ескерту: logging.to_file: {path} ашу мүмкін емес: {error}",
    }
    UNIT_B { en: "B", ru: "Б", kk: "Б" }
    UNIT_KIB { en: "KiB", ru: "КиБ", kk: "КиБ" }
    UNIT_MIB { en: "MiB", ru: "МиБ", kk: "МиБ" }
    UNIT_GIB { en: "GiB", ru: "ГиБ", kk: "ГиБ" }
    UNIT_TIB { en: "TiB", ru: "ТиБ", kk: "ТиБ" }
}

/// `yes`/`no` in the current language.
pub fn yes_no(v: bool) -> String {
    if v { YES.s().to_string() } else { NO.s().to_string() }
}
