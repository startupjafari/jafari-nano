//! `config show`, `config validate`, config-file errors.

crate::messages! {
    SHOW_FILE { en: "# file: {file}", ru: "# файл: {file}", kk: "# файл: {file}" }
    SHOW_NO_FILE {
        en: "none (built-in defaults + env)",
        ru: "нет (встроенные значения по умолчанию + переменные окружения)",
        kk: "жоқ (кірістірілген әдепкі мәндер + орта айнымалылары)",
    }
    UNSET { en: "(unset)", ru: "(не задано)", kk: "(орнатылмаған)" }
    SOURCE_DEFAULT { en: "default", ru: "по умолчанию", kk: "әдепкі" }
    SOURCE_FILE { en: "file {path}", ru: "файл {path}", kk: "файл {path}" }
    SOURCE_ENV { en: "env {name}", ru: "окружение {name}", kk: "орта айнымалысы {name}" }
    VALID { en: "config is valid ({file})", ru: "конфигурация корректна ({file})", kk: "конфигурация дұрыс ({file})" }
    CANNOT_READ { en: "cannot read {path}: {error}", ru: "не удаётся прочитать {path}: {error}", kk: "{path} оқу мүмкін емес: {error}" }
    NOT_REGULAR { en: "{path} is not a regular file", ru: "{path} — не обычный файл", kk: "{path} — кәдімгі файл емес" }
    TOO_BIG {
        en: "{path} is {size} bytes; config files are limited to {max} bytes",
        ru: "{path} занимает {size} байт; размер файла конфигурации ограничен {max} байт",
        kk: "{path} көлемі {size} байт; конфигурация файлының шегі — {max} байт",
    }
}
