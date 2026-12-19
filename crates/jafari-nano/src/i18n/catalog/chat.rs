//! `run`, `chat`.

crate::messages! {
    VIA_DAEMON { en: "daemon {address}", ru: "демон {address}", kk: "демон {address}" }
    VIA_LOCAL { en: "in-process", ru: "в этом процессе", kk: "осы процесте" }
    ROUTE { en: "route", ru: "маршрут", kk: "маршрут" }
    ROUTE_VALUE { en: "{route} (executor {executor}{model})", ru: "{route} (исполнитель {executor}{model})", kk: "{route} (орындаушы {executor}{model})" }
    ROUTE_MODEL { en: ", model {model}", ru: ", модель {model}", kk: ", модель {model}" }
    DECISION { en: "decision", ru: "решение", kk: "шешім" }
    DECISION_VALUE {
        en: "{route} (class {class}, confidence {confidence}, by {by})",
        ru: "{route} (класс {class}, уверенность {confidence}, решил {by})",
        kk: "{route} (класс {class}, сенімділік {confidence}, шешкен {by})",
    }
    REASON { en: "reason", ru: "причина", kk: "себеп" }
    DECISION_CACHE {
        en: "none (answered from the cache before routing)",
        ru: "нет (ответ из кэша до маршрутизации)",
        kk: "жоқ (маршруттауға дейін кэштен жауап берілді)",
    }
    DECISION_PINNED {
        en: "none (no router attached; model pinned)",
        ru: "нет (маршрутизатор не подключён; модель задана явно)",
        kk: "жоқ (маршрутизатор қосылмаған; модель нақты берілген)",
    }
    CACHE { en: "cache", ru: "кэш", kk: "кэш" }
    CACHE_HIT { en: "{layer} hit", ru: "попадание: {layer}", kk: "сәйкестік: {layer}" }
    ESCALATION { en: "escalation", ru: "эскалация", kk: "эскалация" }
    DEGRADED { en: "degraded", ru: "деградация", kk: "деградация" }
    DEGRADED_YES { en: "yes (resource pressure)", ru: "да (нехватка ресурсов)", kk: "иә (ресурс тапшылығы)" }
    STATS { en: "stats", ru: "статистика", kk: "статистика" }
    STATS_VALUE {
        en: "total {total}, ttft {ttft}, {prompt} prompt + {completion} completion tokens{speed}",
        ru: "всего {total}, ttft {ttft}, токенов: {prompt} промпт + {completion} ответ{speed}",
        kk: "барлығы {total}, ttft {ttft}, токендер: {prompt} промпт + {completion} жауап{speed}",
    }
    SPEED { en: ", {value} tok/s", ru: ", {value} ток/с", kk: ", {value} токен/с" }
    VIA { en: "via", ru: "через", kk: "арқылы" }
    EMPTY_REQUEST { en: "the request text is empty", ru: "текст запроса пуст", kk: "сұрау мәтіні бос" }
    NO_ENGINE { en: "no engine", ru: "нет движка", kk: "қозғалтқыш жоқ" }
    IMAGE_UNREADABLE {
        en: "cannot read the image {path}: {error}",
        ru: "не удалось прочитать изображение {path}: {error}",
        kk: "{path} суретін оқу мүмкін болмады: {error}",
    }
    IMAGE_FORMAT {
        en: "{path} is not a PNG, JPEG or WebP image",
        ru: "{path} — не изображение PNG, JPEG или WebP",
        kk: "{path} — PNG, JPEG немесе WebP суреті емес",
    }
    BANNER {
        en: "jafari-nano chat ({via}, model {model}). /reset clears the history, /exit or Ctrl-D quits, Ctrl-C cancels an answer.",
        ru: "jafari-nano chat ({via}, модель {model}). /reset очищает историю, /exit или Ctrl-D — выход, Ctrl-C отменяет ответ.",
        kk: "jafari-nano chat ({via}, модель {model}). /reset тарихты тазалайды, /exit немесе Ctrl-D — шығу, Ctrl-C жауапты болдырмайды.",
    }
    HISTORY_CLEARED { en: "(history cleared)", ru: "(история очищена)", kk: "(тарих тазаланды)" }
    CANCELLED { en: "(cancelled)", ru: "(отменено)", kk: "(болдырылмады)" }
    NO_FINAL_CHUNK { en: "stream ended without a final chunk", ru: "поток завершился без финального фрагмента", kk: "ағын соңғы фрагментсіз аяқталды" }
}
