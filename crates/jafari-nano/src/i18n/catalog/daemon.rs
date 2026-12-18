//! `serve`, `stop`, `status`, daemon discovery and client errors.

crate::messages! {
    LISTENING {
        en: "jafari-nano {version} listening on {address} (pid {pid}, data dir {dir}, engine {engine}). Ctrl-C to stop.",
        ru: "jafari-nano {version} слушает {address} (pid {pid}, каталог данных {dir}, движок {engine}). Ctrl-C — остановить.",
        kk: "jafari-nano {version} {address} мекенжайын тыңдап тұр (pid {pid}, деректер каталогы {dir}, қозғалтқыш {engine}). Тоқтату үшін Ctrl-C.",
    }
    STOPPED {
        en: "stopped (drained in {drain} ms, models unloaded in {unload} ms{cancelled})",
        ru: "остановлен (запросы завершены за {drain} мс, модели выгружены за {unload} мс{cancelled})",
        kk: "тоқтатылды (сұраулар {drain} мс ішінде аяқталды, модельдер {unload} мс ішінде жадтан шығарылды{cancelled})",
    }
    STOPPED_CANCELLED { en: ", {n} request(s) cancelled", ru: ", отменено запросов: {n}", kk: ", болдырылмаған сұрау: {n}" }
    NOT_RUNNING { en: "not running", ru: "не запущен", kk: "іске қосылмаған" }
    NOT_RUNNING_DIR { en: "not running (data dir {dir})", ru: "не запущен (каталог данных {dir})", kk: "іске қосылмаған (деректер каталогы {dir})" }
    STARTING {
        en: "a daemon is starting (lock held, no pid yet); retry in a moment",
        ru: "демон запускается (блокировка занята, pid ещё нет); повторите чуть позже",
        kk: "демон іске қосылып жатыр (құлып алынған, pid әлі жоқ); сәлден кейін қайталаңыз",
    }
    NO_SIGTERM_WINDOWS {
        en: "graceful stop needs SIGTERM, which Windows does not have: press Ctrl-C in the daemon console, stop the service, or use `stop --force`",
        ru: "мягкой остановке нужен SIGTERM, которого нет в Windows: нажмите Ctrl-C в консоли демона, остановите службу или используйте `stop --force`",
        kk: "жұмсақ тоқтатуға SIGTERM керек, ал Windows жүйесінде ол жоқ: демон консолінде Ctrl-C басыңыз, қызметті тоқтатыңыз немесе `stop --force` қолданыңыз",
    }
    SIGNAL_FAILED { en: "sending {sig} to pid {pid} failed ({status})", ru: "не удалось отправить {sig} процессу {pid} ({status})", kk: "{pid} процесіне {sig} жіберу сәтсіз ({status})" }
    KILL_UNAVAILABLE { en: "cannot run the kill command: {error}", ru: "не удаётся выполнить команду kill: {error}", kk: "kill командасын орындау мүмкін емес: {error}" }
    STILL_HOLDS_LOCK {
        en: "pid {pid} still holds the daemon lock after SIGKILL",
        ru: "процесс {pid} всё ещё держит блокировку демона после SIGKILL",
        kk: "SIGKILL-ден кейін де {pid} процесі демон құлпын ұстап тұр",
    }
    STOPPED_PID { en: "stopped daemon pid {pid} ({sig}, {ms} ms)", ru: "демон pid {pid} остановлен ({sig}, {ms} мс)", kk: "pid {pid} демоны тоқтатылды ({sig}, {ms} мс)" }
    SECTION_DAEMON { en: "daemon", ru: "демон", kk: "демон" }
    ADDRESS { en: "address", ru: "адрес", kk: "мекенжай" }
    VERSION { en: "version", ru: "версия", kk: "нұсқа" }
    UPTIME { en: "uptime", ru: "время работы", kk: "жұмыс уақыты" }
    RESPONDING { en: "responding", ru: "отвечает", kk: "жауап береді" }
    NOT_RESPONDING { en: "no ({error})", ru: "нет ({error})", kk: "жоқ ({error})" }
    READY { en: "ready", ru: "готов", kk: "дайын" }
    CHAT { en: "chat", ru: "чат", kk: "чат" }
    ROUTER { en: "router", ru: "маршрутизатор", kk: "маршрутизатор" }
    NOTE_LINE { en: "  note: {note}", ru: "  примечание: {note}", kk: "  ескертпе: {note}" }
    MODELS_LOADED { en: "models loaded", ru: "загруженные модели", kk: "жадқа жүктелген модельдер" }
    DAEMON_RSS { en: "daemon RSS", ru: "RSS демона", kk: "демон RSS" }
    IN_FLIGHT { en: "requests in flight", ru: "запросов в работе", kk: "орындалып жатқан сұраулар" }
    SYSTEM { en: "system", ru: "система", kk: "жүйе" }
    UNAVAILABLE { en: "unavailable ({error})", ru: "недоступно ({error})", kk: "қолжетімсіз ({error})" }
    ALREADY_RUNNING {
        en: "a daemon is already running for {dir}{who}; one daemon per data directory",
        ru: "для {dir} уже запущен демон{who}; один демон на каталог данных",
        kk: "{dir} үшін демон әлдеқашан іске қосылған{who}; бір деректер каталогына бір демон",
    }
    NO_ANSWER_HOLDS_DIR {
        en: "the daemon (pid {pid}, {address}) holds the data directory but does not answer: {error}",
        ru: "демон (pid {pid}, {address}) занимает каталог данных, но не отвечает: {error}",
        kk: "демон (pid {pid}, {address}) деректер каталогын ұстап тұр, бірақ жауап бермейді: {error}",
    }
    NO_HEALTH { en: "{url} did not answer /health within 2 s", ru: "{url} не ответил на /health за 2 с", kk: "{url} /health сұрауына 2 с ішінде жауап бермеді" }
    SET_KEY_HINT {
        en: "{detail} (set {env} to an API key from `jafari-nano api-keys create`)",
        ru: "{detail} (задайте в {env} API-ключ из `jafari-nano api-keys create`)",
        kk: "{detail} ({env} айнымалысына `jafari-nano api-keys create` берген API кілтін орнатыңыз)",
    }
    CANNOT_REACH { en: "cannot reach the daemon at {url}: {error}", ru: "не удаётся связаться с демоном по адресу {url}: {error}", kk: "{url} мекенжайындағы демонға қосылу мүмкін емес: {error}" }
    BAD_RESPONSE { en: "unexpected daemon response: {error}", ru: "неожиданный ответ демона: {error}", kk: "демоннан күтпеген жауап: {error}" }
    NO_KEY_WARNING {
        en: "api.require_auth = true but no API key exists: create one with `jafari-nano api-keys create <name>`",
        ru: "api.require_auth = true, но API-ключей нет: создайте ключ командой `jafari-nano api-keys create <name>`",
        kk: "api.require_auth = true, бірақ API кілті жоқ: оны `jafari-nano api-keys create <name>` командасымен жасаңыз",
    }
    NEED_DAEMON {
        en: "{what} run in the daemon: start it with `jafari-nano serve` (or set the daemon URL)",
        ru: "{what} выполняются в демоне: запустите его командой `jafari-nano serve` (или задайте URL демона)",
        kk: "{what} демонда орындалады: оны `jafari-nano serve` командасымен іске қосыңыз (немесе демон URL мекенжайын орнатыңыз)",
    }
    WHAT_DOWNLOADS { en: "downloads", ru: "загрузки", kk: "жүктеп алулар" }
    WHAT_AGENTS { en: "agents", ru: "агенты", kk: "агенттер" }
    NO_DAEMON_LOAD {
        en: "no daemon is running: start it with `jafari-nano serve` (a model loaded by a one-shot command would be unloaded when the command exits; `run`/`chat` load models on demand)",
        ru: "демон не запущен: запустите его командой `jafari-nano serve` (модель, загруженная разовой командой, выгрузилась бы при её завершении; `run`/`chat` загружают модели по требованию)",
        kk: "демон іске қосылмаған: оны `jafari-nano serve` командасымен іске қосыңыз (бір реттік команда жадқа жүктеген модель команда аяқталғанда жадтан шығарылар еді; `run`/`chat` модельдерді қажет кезде жүктейді)",
    }
}
