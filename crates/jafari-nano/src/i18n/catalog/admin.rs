//! `logs`, `diagnose`, `api-keys ...`.

crate::messages! {
    LOG_OFF {
        en: "{path} (file logging is off: set logging.to_file = true, or read the daemon's stderr / journal)",
        ru: "{path} (запись журнала в файл выключена: задайте logging.to_file = true или читайте stderr / журнал демона)",
        kk: "{path} (журналды файлға жазу өшірулі: logging.to_file = true орнатыңыз немесе демонның stderr / журналын оқыңыз)",
    }
    SECTION_BUNDLE { en: "support bundle", ru: "пакет для поддержки", kk: "қолдау жинағы" }
    FILE { en: "file", ru: "файл", kk: "файл" }
    SIZE { en: "size", ru: "размер", kk: "өлшемі" }
    DAEMON_RUNNING { en: "daemon running", ru: "демон запущен", kk: "демон іске қосылған" }
    RECENT_ERRORS { en: "recent errors", ru: "недавние ошибки", kk: "соңғы қателер" }
    REVIEW {
        en: "Review it before sharing; secrets are redacted, paths keep their structure.",
        ru: "Просмотрите его перед отправкой: секреты скрыты, структура путей сохранена.",
        kk: "Жібермес бұрын қарап шығыңыз: құпиялар жасырылған, жолдардың құрылымы сақталған.",
    }
    KEY_CREATED {
        en: "API key created (shown once; only its salted hash is stored)",
        ru: "API-ключ создан (показывается один раз; хранится только его хеш с солью)",
        kk: "API кілті жасалды (бір рет көрсетіледі; тек тұздалған хеші сақталады)",
    }
    TENANT { en: "tenant", ru: "арендатор", kk: "тенант" }
    ADMIN { en: "admin", ru: "администратор", kk: "әкімші" }
    KEY { en: "key", ru: "ключ", kk: "кілт" }
    USE_IT {
        en: "Use it as: Authorization: Bearer <key>   (CLI: export {env}=<key>)",
        ru: "Использование: Authorization: Bearer <key>   (CLI: export {env}=<key>)",
        kk: "Қолдану: Authorization: Bearer <key>   (CLI: export {env}=<key>)",
    }
    AUTH_OFF {
        en: "note: api.require_auth is false; keys are checked only when a client sends one",
        ru: "примечание: api.require_auth = false; ключи проверяются, только если клиент их передаёт",
        kk: "ескертпе: api.require_auth = false; кілттер клиент жібергенде ғана тексеріледі",
    }
    NO_KEYS { en: "no API keys (jafari-nano api-keys create <name>)", ru: "API-ключей нет (jafari-nano api-keys create <name>)", kk: "API кілттері жоқ (jafari-nano api-keys create <name>)" }
    REVOKED_STATE { en: "revoked", ru: "отозван", kk: "қайтарылған" }
    ACTIVE_STATE { en: "active", ru: "активен", kk: "белсенді" }
    REVOKED { en: "revoked {id} ({name})", ru: "ключ {id} ({name}) отозван", kk: "{id} ({name}) кілті қайтарылды" }
}
