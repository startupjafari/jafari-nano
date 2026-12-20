//! Translations of the clap help texts (see `i18n::help`). `en` is the doc comment as clap
//! renders it; a test keeps it in sync with the tree.

use crate::i18n::Lang;

#[derive(Debug)]
pub struct HelpEntry {
    pub key: &'static str,
    pub en: &'static str,
    pub ru: &'static str,
    pub kk: &'static str,
}

impl HelpEntry {
    pub fn text_in(&self, l: Lang) -> &'static str {
        match l {
            Lang::En => self.en,
            Lang::Ru => self.ru,
            Lang::Kk => self.kk,
        }
    }
}

macro_rules! help {
    ($( $key:literal { en: $en:expr, ru: $ru:expr, kk: $kk:expr $(,)? } )*) => {
        pub static HELP: &[HelpEntry] = &[$(HelpEntry { key: $key, en: $en, ru: $ru, kk: $kk }),*];
    };
}

help! {
    "" {
        en: "Jafari Nano: a CPU-first local AI engine",
        ru: "Jafari Nano: локальный ИИ-движок, ориентированный на CPU",
        kk: "Jafari Nano: CPU-ға бағытталған жергілікті ЖИ қозғалтқышы",
    }
    "::config" {
        en: "Config file. Default: `$XDG_CONFIG_HOME/jafari-nano/config.toml` (platform equivalent elsewhere) if it exists, otherwise built-in defaults",
        ru: "Файл конфигурации. По умолчанию: `$XDG_CONFIG_HOME/jafari-nano/config.toml` (на других платформах — аналог), если он есть, иначе встроенные значения",
        kk: "Конфигурация файлы. Әдепкісі: `$XDG_CONFIG_HOME/jafari-nano/config.toml` (басқа платформаларда — баламасы), егер бар болса, әйтпесе кірістірілген мәндер",
    }
    "::json" {
        en: "Machine-readable JSON on stdout. Errors become `{\"error\": {...}}`",
        ru: "Машиночитаемый JSON в stdout. Ошибки выводятся как `{\"error\": {...}}`",
        kk: "stdout-қа машина оқитын JSON. Қателер `{\"error\": {...}}` түрінде шығады",
    }
    "::verbose" {
        en: "More logging on stderr: -v = debug, -vv = trace. Overrides `logging.level`",
        ru: "Больше журнала в stderr: -v = debug, -vv = trace. Переопределяет `logging.level`",
        kk: "stderr-ге көбірек журнал: -v = debug, -vv = trace. `logging.level` мәнін қайта анықтайды",
    }
    "::log_level" {
        en: "Log filter (tracing env-filter syntax, e.g. `debug` or `info,nano_resources=trace`). Overrides `logging.level`",
        ru: "Фильтр журнала (синтаксис tracing env-filter, напр. `debug` или `info,nano_resources=trace`). Переопределяет `logging.level`",
        kk: "Журнал сүзгісі (tracing env-filter синтаксисі, мысалы `debug` немесе `info,nano_resources=trace`). `logging.level` мәнін қайта анықтайды",
    }
    "::lang" {
        en: "Language of the human output and help: kk, ru or en. Default: `JAFARI_NANO_LANG`, then the locale (`LC_ALL`, `LC_MESSAGES`, `LANG`), then en. `--json` is never translated",
        ru: "Язык вывода и справки: kk, ru или en. По умолчанию: `JAFARI_NANO_LANG`, затем локаль (`LC_ALL`, `LC_MESSAGES`, `LANG`), затем en. `--json` не переводится",
        kk: "Шығыс пен анықтама тілі: kk, ru немесе en. Әдепкісі: `JAFARI_NANO_LANG`, одан кейін локаль (`LC_ALL`, `LC_MESSAGES`, `LANG`), одан кейін en. `--json` аударылмайды",
    }
    "::help" {
        en: "Print help (see more with '--help')",
        ru: "Показать справку",
        kk: "Анықтаманы көрсету",
    }
    "::version" {
        en: "Print version",
        ru: "Показать версию",
        kk: "Нұсқаны көрсету",
    }
    "info" {
        en: "Short summary: version, platform, detected hardware profile, effective limits",
        ru: "Краткая сводка: версия, платформа, определённый профиль оборудования, действующие ограничения",
        kk: "Қысқаша мәлімет: нұсқа, платформа, анықталған жабдық профилі, қолданыстағы шектеулер",
    }
    "version" {
        en: "Version and build information",
        ru: "Версия и сведения о сборке",
        kk: "Нұсқа және жинақ туралы мәлімет",
    }
    "config" {
        en: "Show or validate the configuration",
        ru: "Показать или проверить конфигурацию",
        kk: "Конфигурацияны көрсету немесе тексеру",
    }
    "config show" {
        en: "Print the effective configuration (defaults → file → `JAFARI_NANO_*` env)",
        ru: "Показать действующую конфигурацию (значения по умолчанию → файл → окружение `JAFARI_NANO_*`)",
        kk: "Қолданыстағы конфигурацияны көрсету (әдепкі мәндер → файл → `JAFARI_NANO_*` ортасы)",
    }
    "config show::sources" {
        en: "Also print where every value came from (default, file, env)",
        ru: "Также показать, откуда взято каждое значение (по умолчанию, файл, окружение)",
        kk: "Әр мәннің қайдан алынғанын да көрсету (әдепкі, файл, орта)",
    }
    "config validate" {
        en: "Validate a config file (default: the one in use). Errors name the offending field",
        ru: "Проверить файл конфигурации (по умолчанию — используемый). Ошибки называют поле",
        kk: "Конфигурация файлын тексеру (әдепкісі — қолданыстағысы). Қателер өрісті атайды",
    }
    "config validate::path" {
        en: "File to validate instead of the config in use",
        ru: "Файл для проверки вместо используемой конфигурации",
        kk: "Қолданыстағы конфигурацияның орнына тексерілетін файл",
    }
    "config validate::no_env" {
        en: "Ignore `JAFARI_NANO_*` environment overrides",
        ru: "Не учитывать переопределения из окружения `JAFARI_NANO_*`",
        kk: "`JAFARI_NANO_*` ортасынан қайта анықтауларды елемеу",
    }
    "doctor" {
        en: "Check the environment: SIMD, cgroup limits, cores, profile, data dir, llama.cpp runtime",
        ru: "Проверить окружение: SIMD, лимиты cgroup, ядра, профиль, каталог данных, рантайм llama.cpp",
        kk: "Ортаны тексеру: SIMD, cgroup шектеулері, ядролар, профиль, деректер каталогы, llama.cpp орындау ортасы",
    }
    "hardware" {
        en: "Detected hardware and the limits this process really has (cgroup-aware); `analyze` for the full report, `recommend <model>` for run settings",
        ru: "Обнаруженное оборудование и реальные лимиты этого процесса (с учётом cgroup); `analyze` — полный отчёт, `recommend <model>` — параметры запуска",
        kk: "Анықталған жабдық және осы процестің нақты шектеулері (cgroup ескеріледі); `analyze` — толық есеп, `recommend <model>` — іске қосу баптаулары",
    }
    "hardware::watch" {
        en: "Keep sampling this process and its cgroup every SECONDS (Ctrl-C to stop)",
        ru: "Снимать показатели этого процесса и его cgroup каждые SECONDS секунд (Ctrl-C — стоп)",
        kk: "Осы процестің және оның cgroup көрсеткіштерін әр SECONDS секунд сайын алу (тоқтату — Ctrl-C)",
    }
    "hardware::count" {
        en: "Stop after N samples (with --watch)",
        ru: "Остановиться после N замеров (с --watch)",
        kk: "N өлшемнен кейін тоқтау (--watch бірге)",
    }
    "hardware analyze" {
        en: "Full hardware report: CPU, ISA, caches, NUMA, memory, GPUs/NPUs, storage",
        ru: "Полный отчёт об оборудовании: CPU, ISA, кэши, NUMA, память, GPU/NPU, накопители",
        kk: "Жабдық туралы толық есеп: CPU, ISA, кэштер, NUMA, жад, GPU/NPU, жинақтағыштар",
    }
    "hardware analyze::bandwidth" {
        en: "Measure memory bandwidth (~1 s)",
        ru: "Измерить пропускную способность памяти (~1 с)",
        kk: "Жадтың өткізу қабілетін өлшеу (~1 с)",
    }
    "hardware analyze::disk" {
        en: "Measure sequential read speed in DIR (writes a 256 MiB temp file)",
        ru: "Измерить скорость последовательного чтения в DIR (пишет временный файл 256 МиБ)",
        kk: "DIR ішінде тізбекті оқу жылдамдығын өлшеу (256 МиБ уақытша файл жазады)",
    }
    "hardware recommend" {
        en: "Can this machine run a registered model, and with which settings?",
        ru: "Потянет ли эта машина зарегистрированную модель и с какими параметрами?",
        kk: "Бұл машина тіркелген модельді іске қоса ала ма және қандай баптаулармен?",
    }
    "serve" {
        en: "Run the HTTP API daemon in the foreground (one per data directory)",
        ru: "Запустить демон HTTP API на переднем плане (один на каталог данных)",
        kk: "HTTP API демонын алдыңғы жоспарда іске қосу (бір деректер каталогына біреу)",
    }
    "serve::bind" {
        en: "Listen address (default `api.bind`, 127.0.0.1). Non-loopback needs `api.allow_external = true` and `api.require_auth = true` in the config",
        ru: "Адрес прослушивания (по умолчанию `api.bind`, 127.0.0.1). Для адреса не loopback в конфигурации нужны `api.allow_external = true` и `api.require_auth = true`",
        kk: "Тыңдау мекенжайы (әдепкісі `api.bind`, 127.0.0.1). Loopback емес мекенжай үшін конфигурацияда `api.allow_external = true` және `api.require_auth = true` қажет",
    }
    "serve::port" {
        en: "Port (default `api.port`, 8690; 0 = any free port, see daemon.json)",
        ru: "Порт (по умолчанию `api.port`, 8690; 0 = любой свободный порт, см. daemon.json)",
        kk: "Порт (әдепкісі `api.port`, 8690; 0 = кез келген бос порт, daemon.json қараңыз)",
    }
    "stop" {
        en: "Stop the running daemon (SIGTERM, graceful: in-flight requests drain, models unload)",
        ru: "Остановить работающий демон (SIGTERM, мягко: текущие запросы завершаются, модели выгружаются)",
        kk: "Жұмыс істеп тұрған демонды тоқтату (SIGTERM, жұмсақ: ағымдағы сұраулар аяқталады, модельдер жадтан шығарылады)",
    }
    "stop::timeout" {
        en: "Seconds to wait for a graceful exit",
        ru: "Сколько секунд ждать мягкого завершения",
        kk: "Жұмсақ аяқталуды неше секунд күту",
    }
    "stop::force" {
        en: "Kill the daemon (SIGKILL) if it has not exited after --timeout",
        ru: "Убить демон (SIGKILL), если он не завершился за --timeout",
        kk: "Демон --timeout ішінде аяқталмаса, оны жою (SIGKILL)",
    }
    "status" {
        en: "Is a daemon running for this data directory? Address, uptime, loaded models",
        ru: "Работает ли демон для этого каталога данных? Адрес, время работы, загруженные модели",
        kk: "Осы деректер каталогы үшін демон жұмыс істеп тұр ма? Мекенжай, жұмыс уақыты, жадқа жүктелген модельдер",
    }
    "mcp" {
        en: "MCP server on stdin/stdout for AI clients (Claude Desktop, Claude Code, Cursor): a bridge to the running daemon's tools, model cards and agents",
        ru: "MCP-сервер на stdin/stdout для ИИ-клиентов (Claude Desktop, Claude Code, Cursor): мост к инструментам, карточкам моделей и агентам запущенного демона",
        kk: "ЖИ клиенттеріне арналған stdin/stdout арқылы MCP сервері (Claude Desktop, Claude Code, Cursor): іске қосылған демонның құралдарына, модель карточкаларына және агенттеріне көпір",
    }
    "agents" {
        en: "Agents of the running daemon: list, show, run (streamed tool calls and answer), runs; create, update, delete with an admin key",
        ru: "Агенты запущенного демона: список, просмотр, запуск (вызовы инструментов и ответ потоком), запуски; создание, изменение, удаление — с ключом администратора",
        kk: "Іске қосылған демонның агенттері: тізім, қарау, іске қосу (құрал шақырулары мен жауап ағынмен), іске қосулар; жасау, өзгерту, жою — әкімші кілтімен",
    }
    "agents list" {
        en: "Agents with their model (or auto), tools and preset flag",
        ru: "Агенты: модель (или auto), инструменты, пресет ли",
        kk: "Агенттер: модель (немесе auto), құралдар, дайын үлгі ме",
    }
    "agents show" {
        en: "Full definition of an agent, including its system prompt",
        ru: "Полное определение агента, включая системный промпт",
        kk: "Агенттің толық анықтамасы, жүйелік промптты қоса",
    }
    "agents run" {
        en: "Run an agent: tool calls and results on stderr, the answer on stdout as it is generated, then steps, finish reason and run id. Ctrl-C cancels the run",
        ru: "Запустить агента: вызовы инструментов и результаты — в stderr, ответ — в stdout по мере генерации, затем шаги, причина завершения и id запуска. Ctrl-C останавливает запуск",
        kk: "Агентті іске қосу: құрал шақырулары мен нәтижелер — stderr-ге, жауап — генерацияланған сайын stdout-қа, содан кейін қадамдар, аяқталу себебі және іске қосу id-і. Ctrl-C іске қосуды тоқтатады",
    }
    "agents run::id" {
        en: "Agent id (`agents list`)",
        ru: "ID агента (`agents list`)",
        kk: "Агент ID-і (`agents list`)",
    }
    "agents run::input" {
        en: "The task for the agent",
        ru: "Задача для агента",
        kk: "Агентке тапсырма",
    }
    "agents run::no_stream" {
        en: "Wait for the finished run and print it at once (`--json` always does)",
        ru: "Дождаться завершения запуска и вывести его целиком (`--json` всегда так делает)",
        kk: "Іске қосудың аяқталуын күтіп, оны бірден толық шығару (`--json` әрқашан солай істейді)",
    }
    "agents runs" {
        en: "Recent runs of an agent (newest first); with a run id, that run's transcript",
        ru: "Недавние запуски агента (сначала новые); с id запуска — его транскрипт",
        kk: "Агенттің соңғы іске қосулары (алдымен жаңалары); іске қосу id-імен — оның транскрипті",
    }
    "agents runs::run" {
        en: "Show this run: task, tool calls and results, answer or error",
        ru: "Показать этот запуск: задачу, вызовы инструментов и результаты, ответ или ошибку",
        kk: "Осы іске қосуды көрсету: тапсырма, құрал шақырулары мен нәтижелер, жауап немесе қате",
    }
    "agents runs::limit" {
        en: "Show at most N runs",
        ru: "Показать не больше N запусков",
        kk: "Ең көбі N іске қосуды көрсету",
    }
    "agents create" {
        en: "Create an agent (admin key)",
        ru: "Создать агента (ключ администратора)",
        kk: "Агент жасау (әкімші кілті)",
    }
    "agents create::name" {
        en: "Display name",
        ru: "Отображаемое название",
        kk: "Көрсетілетін атауы",
    }
    "agents create::id" {
        en: "Agent id (`[a-z0-9][a-z0-9_-]*`); default: made from the name",
        ru: "ID агента (`[a-z0-9][a-z0-9_-]*`); по умолчанию — из названия",
        kk: "Агент ID-і (`[a-z0-9][a-z0-9_-]*`); әдепкісі — атауынан жасалады",
    }
    "agents create::model" {
        en: "A registered chat model, or `auto` (the daemon picks one at run time)",
        ru: "Зарегистрированная чат-модель или `auto` (демон выберет при запуске)",
        kk: "Тіркелген чат моделі немесе `auto` (демон іске қосқанда өзі таңдайды)",
    }
    "agents create::system_prompt" {
        en: "System prompt text",
        ru: "Текст системного промпта",
        kk: "Жүйелік промпт мәтіні",
    }
    "agents create::system_prompt_file" {
        en: "Read the system prompt from a UTF-8 file",
        ru: "Прочитать системный промпт из файла в UTF-8",
        kk: "Жүйелік промптты UTF-8 файлынан оқу",
    }
    "agents create::tools" {
        en: "Tools the agent may call, comma-separated (`\"\"` = none). See `GET /api/v1/tools`",
        ru: "Инструменты, которые агент может вызывать, через запятую (`\"\"` — без инструментов). См. `GET /api/v1/tools`",
        kk: "Агент шақыра алатын құралдар, үтір арқылы (`\"\"` — құралдарсыз). `GET /api/v1/tools` қараңыз",
    }
    "agents create::max_steps" {
        en: "Model turns per run, 1-16",
        ru: "Ответов модели за запуск, 1-16",
        kk: "Бір іске қосудағы модель жауаптары, 1-16",
    }
    "agents create::temperature" {
        en: "Sampling temperature, 0-2",
        ru: "Температура сэмплирования, 0-2",
        kk: "Сэмплинг температурасы, 0-2",
    }
    "agents update" {
        en: "Change an agent; options not given stay as they are (admin key)",
        ru: "Изменить агента; не указанные параметры остаются прежними (ключ администратора)",
        kk: "Агентті өзгерту; көрсетілмеген параметрлер өзгеріссіз қалады (әкімші кілті)",
    }
    "agents update::name" {
        en: "New display name",
        ru: "Новое отображаемое название",
        kk: "Жаңа көрсетілетін атауы",
    }
    "agents update::model" {
        en: "A registered chat model, or `auto` (the daemon picks one at run time)",
        ru: "Зарегистрированная чат-модель или `auto` (демон выберет при запуске)",
        kk: "Тіркелген чат моделі немесе `auto` (демон іске қосқанда өзі таңдайды)",
    }
    "agents update::system_prompt" {
        en: "System prompt text",
        ru: "Текст системного промпта",
        kk: "Жүйелік промпт мәтіні",
    }
    "agents update::system_prompt_file" {
        en: "Read the system prompt from a UTF-8 file",
        ru: "Прочитать системный промпт из файла в UTF-8",
        kk: "Жүйелік промптты UTF-8 файлынан оқу",
    }
    "agents update::tools" {
        en: "Tools the agent may call, comma-separated (`\"\"` = none). See `GET /api/v1/tools`",
        ru: "Инструменты, которые агент может вызывать, через запятую (`\"\"` — без инструментов). См. `GET /api/v1/tools`",
        kk: "Агент шақыра алатын құралдар, үтір арқылы (`\"\"` — құралдарсыз). `GET /api/v1/tools` қараңыз",
    }
    "agents update::max_steps" {
        en: "Model turns per run, 1-16",
        ru: "Ответов модели за запуск, 1-16",
        kk: "Бір іске қосудағы модель жауаптары, 1-16",
    }
    "agents update::temperature" {
        en: "Sampling temperature, 0-2",
        ru: "Температура сэмплирования, 0-2",
        kk: "Сэмплинг температурасы, 0-2",
    }
    "agents delete" {
        en: "Delete an agent and its runs (admin key)",
        ru: "Удалить агента и его запуски (ключ администратора)",
        kk: "Агентті және оның іске қосуларын жою (әкімші кілті)",
    }
    "models" {
        en: "Model library: list, add, remove, inspect, load, unload, move, rename, clone, export",
        ru: "Библиотека моделей: список, добавление, удаление, просмотр, загрузка, выгрузка, перенос, переименование, копирование, экспорт",
        kk: "Модельдер кітапханасы: тізім, қосу, жою, қарау, жадқа жүктеу, жадтан шығару, жылжыту, атын өзгерту, көшіру, экспорттау",
    }
    "models list" {
        en: "Registered models and their state",
        ru: "Зарегистрированные модели и их состояние",
        kk: "Тіркелген модельдер және олардың күйі",
    }
    "models add" {
        en: "Register a local GGUF file (hashes it; copies into the models dir by default)",
        ru: "Зарегистрировать локальный файл GGUF (вычисляет хеш; по умолчанию копирует в каталог моделей)",
        kk: "Жергілікті GGUF файлын тіркеу (хешін есептейді; әдепкіде модельдер каталогына көшіреді)",
    }
    "models add::id" {
        en: "Registry id (default: from the file name)",
        ru: "ID в реестре (по умолчанию — из имени файла)",
        kk: "Тізілімдегі ID (әдепкісі — файл атауынан)",
    }
    "models add::sha256" {
        en: "Expected SHA-256; the import fails on mismatch",
        ru: "Ожидаемый SHA-256; при несовпадении импорт не выполняется",
        kk: "Күтілетін SHA-256; сәйкес келмесе, импорттау орындалмайды",
    }
    "models add::tier" {
        en: "Neural tier the router may use it for",
        ru: "Уровень нейросети, для которого маршрутизатор может её использовать",
        kk: "Маршрутизатор оны қолдана алатын нейрожелі деңгейі",
    }
    "models add::mmproj" {
        en: "Vision projector (`mmproj-*.gguf`) to link to the model (image input). A directory import links the one it contains",
        ru: "Визуальный проектор (`mmproj-*.gguf`), который нужно связать с моделью (ввод изображений). При импорте каталога связывается тот, что в нём лежит",
        kk: "Модельге байланыстырылатын көру проекторы (`mmproj-*.gguf`) (сурет енгізу). Каталогты импорттағанда ішіндегі проектор байланыстырылады",
    }
    "models add::accept_projector_license" {
        en: "Accept a projector license that differs from the model's",
        ru: "Принять лицензию проектора, если она отличается от лицензии модели",
        kk: "Модель лицензиясынан өзгеше болса да, проектор лицензиясын қабылдау",
    }
    "models remove" {
        en: "Unregister a model (unloads it first when the daemon has it loaded)",
        ru: "Снять модель с регистрации (сначала выгружает, если она загружена в демоне)",
        kk: "Модельді тізілімнен алып тастау (демонда жадқа жүктелген болса, алдымен жадтан шығарады)",
    }
    "models remove::delete_file" {
        en: "Also delete the weights if the registry owns them",
        ru: "Также удалить веса, если ими владеет реестр",
        kk: "Салмақтар тізілімге тиесілі болса, оларды да жою",
    }
    "models inspect" {
        en: "Details, license and whether it fits this machine",
        ru: "Подробности, лицензия и подходит ли модель этой машине",
        kk: "Толық мәлімет, лицензия және модель осы машинаға сай ма",
    }
    "models load" {
        en: "Load a model in the daemon (needs a running daemon)",
        ru: "Загрузить модель в память демона (нужен работающий демон)",
        kk: "Модельді демон жадына жүктеу (жұмыс істеп тұрған демон қажет)",
    }
    "models unload" {
        en: "Unload a model from the daemon",
        ru: "Выгрузить модель из демона",
        kk: "Модельді демон жадынан шығару",
    }
    "models accept-license" {
        en: "Accept the license of a model that requires it",
        ru: "Принять лицензию модели, которая этого требует",
        kk: "Қабылдауды талап ететін модель лицензиясын қабылдау",
    }
    "models files" {
        en: "Files of a model with sizes and recorded SHA-256",
        ru: "Файлы модели с размерами и записанными SHA-256",
        kk: "Модель файлдары: өлшемдері және жазылған SHA-256",
    }
    "models provenance" {
        en: "Origin, license (with the original text) and operations of a model",
        ru: "Происхождение, лицензия (с исходным текстом) и операции модели",
        kk: "Модельдің шығу тегі, лицензиясы (түпнұсқа мәтінімен) және операциялары",
    }
    "models rename" {
        en: "Change the display name (the id stays)",
        ru: "Изменить отображаемое имя (ID не меняется)",
        kk: "Көрсетілетін атауды өзгерту (ID өзгермейді)",
    }
    "models clone" {
        en: "Copy the weights to a new model id",
        ru: "Скопировать веса под новым ID модели",
        kk: "Салмақтарды жаңа модель ID-іне көшіру",
    }
    "models move" {
        en: "Move the files to another directory or drive (inside the models dir or `inference.allowed_dirs`)",
        ru: "Перенести файлы в другой каталог или на другой диск (внутри каталога моделей или `inference.allowed_dirs`)",
        kk: "Файлдарды басқа каталогқа немесе дискіге жылжыту (модельдер каталогы немесе `inference.allowed_dirs` ішінде)",
    }
    "models vision" {
        en: "Image input of a GGUF model: show, switch on/off, link or unlink its projector",
        ru: "Ввод изображений для модели GGUF: показать, включить/выключить, связать или отвязать её проектор",
        kk: "GGUF моделіне сурет енгізу: көрсету, қосу/өшіру, проекторын байланыстыру немесе ажырату",
    }
    "models vision::state" {
        en: "`on` or `off` (the projector stays linked; off saves its memory)",
        ru: "`on` или `off` (проектор остаётся связанным; off экономит его память)",
        kk: "`on` немесе `off` (проектор байланыста қалады; off оның жадын үнемдейді)",
    }
    "models vision::mmproj" {
        en: "Link this vision projector (`mmproj-*.gguf`) in place",
        ru: "Связать этот визуальный проектор (`mmproj-*.gguf`) на месте",
        kk: "Осы көру проекторын (`mmproj-*.gguf`) орнында байланыстыру",
    }
    "models vision::accept_license" {
        en: "Accept a projector license that differs from the model's",
        ru: "Принять лицензию проектора, если она отличается от лицензии модели",
        kk: "Модель лицензиясынан өзгеше болса да, проектор лицензиясын қабылдау",
    }
    "models vision::unlink" {
        en: "Forget the projector",
        ru: "Отвязать проектор",
        kk: "Проекторды ажырату",
    }
    "models vision::delete_file" {
        en: "With `--unlink`: also delete the projector file if the registry owns it",
        ru: "С `--unlink`: также удалить файл проектора, если им владеет реестр",
        kk: "`--unlink` бірге: проектор файлы тізілімге тиесілі болса, оны да жою",
    }
    "models export" {
        en: "Copy a model out to `<destination>/<id>/`",
        ru: "Скопировать модель наружу в `<destination>/<id>/`",
        kk: "Модельді сыртқа `<destination>/<id>/` ішіне көшіру",
    }
    "models export::safetensors" {
        en: "Decode a `.jng` model to safetensors",
        ru: "Декодировать модель `.jng` в safetensors",
        kk: "`.jng` моделін safetensors пішіміне декодтау",
    }
    "search" {
        en: "Search a model catalog (Hugging Face, ModelScope, GitHub, local folders)",
        ru: "Поиск в каталоге моделей (Hugging Face, ModelScope, GitHub, локальные папки)",
        kk: "Модельдер каталогынан іздеу (Hugging Face, ModelScope, GitHub, жергілікті қалталар)",
    }
    "search::query" {
        en: "Free text (model name)",
        ru: "Произвольный текст (имя модели)",
        kk: "Еркін мәтін (модель атауы)",
    }
    "search::source" {
        en: "huggingface, modelscope, github, url, local",
        ru: "huggingface, modelscope, github, url, local",
        kk: "huggingface, modelscope, github, url, local",
    }
    "search::task" {
        en: "Task, e.g. text-generation",
        ru: "Тип задачи, напр. text-generation",
        kk: "Тапсырма түрі, мысалы text-generation",
    }
    "search::format" {
        en: "gguf, safetensors or other",
        ru: "gguf, safetensors или other",
        kk: "gguf, safetensors немесе other",
    }
    "search::sort" {
        en: "downloads, likes or updated",
        ru: "downloads, likes или updated",
        kk: "downloads, likes немесе updated",
    }
    "search::cursor" {
        en: "Next page (from the previous `next_cursor`)",
        ru: "Следующая страница (из предыдущего `next_cursor`)",
        kk: "Келесі бет (алдыңғы `next_cursor` мәнінен)",
    }
    "pull" {
        en: "Download a model through the daemon and register it (license and free space are checked first; progress until the model is in the library)",
        ru: "Скачать модель через демон и зарегистрировать её (сначала проверяются лицензия и свободное место; прогресс — до появления модели в библиотеке)",
        kk: "Модельді демон арқылы жүктеп алып, тіркеу (алдымен лицензия мен бос орын тексеріледі; модель кітапханаға түскенше барысы көрсетіледі)",
    }
    "pull::model" {
        en: "`[source:]id`: `owner/name` (Hugging Face), `modelscope:owner/name`, `github:owner/repo`, `url:https://...`",
        ru: "`[source:]id`: `owner/name` (Hugging Face), `modelscope:owner/name`, `github:owner/repo`, `url:https://...`",
        kk: "`[source:]id`: `owner/name` (Hugging Face), `modelscope:owner/name`, `github:owner/repo`, `url:https://...`",
    }
    "pull::variant" {
        en: "Variant from the model card (`gguf:Q4_K_M`, `safetensors:BF16`)",
        ru: "Вариант из карточки модели (`gguf:Q4_K_M`, `safetensors:BF16`)",
        kk: "Модель карточкасындағы нұсқа (`gguf:Q4_K_M`, `safetensors:BF16`)",
    }
    "pull::path" {
        en: "Destination directory on the daemon host (inside the allowed dirs); the files go to `<path>/<name>/`",
        ru: "Каталог назначения на хосте демона (внутри разрешённых каталогов); файлы попадут в `<path>/<name>/`",
        kk: "Демон хостындағы мақсатты каталог (рұқсат етілген каталогтар ішінде); файлдар `<path>/<name>/` ішіне түседі",
    }
    "pull::name" {
        en: "Registry id (default: the repository name, lower-cased)",
        ru: "ID в реестре (по умолчанию — имя репозитория в нижнем регистре)",
        kk: "Тізілімдегі ID (әдепкісі — кіші әріптермен жазылған репозиторий атауы)",
    }
    "pull::accept_license" {
        en: "Confirm the license terms the previous attempt showed",
        ru: "Подтвердить условия лицензии, показанные при прошлой попытке",
        kk: "Алдыңғы әрекетте көрсетілген лицензия шарттарын растау",
    }
    "pull::commercial" {
        en: "The model will be used commercially (stricter license check)",
        ru: "Модель будет использоваться в коммерческих целях (более строгая проверка лицензии)",
        kk: "Модель коммерциялық мақсатта пайдаланылады (лицензия қатаңырақ тексеріледі)",
    }
    "pull::no_wait" {
        en: "Return after enqueueing instead of following the progress",
        ru: "Вернуться сразу после постановки в очередь, не следя за прогрессом",
        kk: "Кезекке қойылған соң барысын бақыламай, бірден қайту",
    }
    "import" {
        en: "Register a local model: a GGUF file, a `.jng` set or a safetensors directory (same as `models add`)",
        ru: "Зарегистрировать локальную модель: файл GGUF, набор `.jng` или каталог safetensors (то же, что `models add`)",
        kk: "Жергілікті модельді тіркеу: GGUF файлы, `.jng` жинағы немесе safetensors каталогы (`models add` сияқты)",
    }
    "import::id" {
        en: "Registry id (default: from the file name)",
        ru: "ID в реестре (по умолчанию — из имени файла)",
        kk: "Тізілімдегі ID (әдепкісі — файл атауынан)",
    }
    "import::sha256" {
        en: "Expected SHA-256; the import fails on mismatch",
        ru: "Ожидаемый SHA-256; при несовпадении импорт не выполняется",
        kk: "Күтілетін SHA-256; сәйкес келмесе, импорттау орындалмайды",
    }
    "import::tier" {
        en: "Neural tier the router may use it for",
        ru: "Уровень нейросети, для которого маршрутизатор может её использовать",
        kk: "Маршрутизатор оны қолдана алатын нейрожелі деңгейі",
    }
    "import::mmproj" {
        en: "Vision projector (`mmproj-*.gguf`) to link to the model (image input). A directory import links the one it contains",
        ru: "Визуальный проектор (`mmproj-*.gguf`), который нужно связать с моделью (ввод изображений). При импорте каталога связывается тот, что в нём лежит",
        kk: "Модельге байланыстырылатын көру проекторы (`mmproj-*.gguf`) (сурет енгізу). Каталогты импорттағанда ішіндегі проектор байланыстырылады",
    }
    "import::accept_projector_license" {
        en: "Accept a projector license that differs from the model's",
        ru: "Принять лицензию проектора, если она отличается от лицензии модели",
        kk: "Модель лицензиясынан өзгеше болса да, проектор лицензиясын қабылдау",
    }
    "downloads" {
        en: "Downloads of the running daemon: list, pause, resume, cancel, settings",
        ru: "Загрузки работающего демона: список, пауза, продолжение, отмена, настройки",
        kk: "Жұмыс істеп тұрған демонның жүктеп алулары: тізім, кідірту, жалғастыру, болдырмау, баптаулар",
    }
    "downloads list" {
        en: "Downloads with state and progress",
        ru: "Загрузки с состоянием и прогрессом",
        kk: "Жүктеп алулар: күйі және барысы",
    }
    "downloads cancel" {
        en: "Cancel a download (temporary files deleted) and forget it",
        ru: "Отменить загрузку (временные файлы удаляются) и забыть её",
        kk: "Жүктеп алуды болдырмау (уақытша файлдар жойылады) және оны ұмыту",
    }
    "downloads settings" {
        en: "Throughput and concurrency for this daemon run",
        ru: "Скорость и параллельность на время работы этого демона",
        kk: "Осы демон жұмыс істеп тұрғандағы жылдамдық пен параллельдік",
    }
    "downloads settings::rate_limit" {
        en: "Bytes per second; 0 = unlimited",
        ru: "Байт в секунду; 0 = без ограничения",
        kk: "Секундына байт; 0 = шектеусіз",
    }
    "license" {
        en: "License checks and decisions for registered models",
        ru: "Проверки лицензий и решения для зарегистрированных моделей",
        kk: "Тіркелген модельдер үшін лицензия тексерулері мен шешімдері",
    }
    "license check" {
        en: "Verdict for an operation (allowed / conditions / needs confirmation / forbidden)",
        ru: "Вердикт для операции (разрешено / условия / нужно подтверждение / запрещено)",
        kk: "Операция үшін шешім (рұқсат етілген / шарттар / растау қажет / тыйым салынған)",
    }
    "license check::models" {
        en: "Registered model ids (several = combination check)",
        ru: "ID зарегистрированных моделей (несколько = проверка сочетания)",
        kk: "Тіркелген модельдердің ID-лері (бірнешеуі = үйлесімін тексеру)",
    }
    "license check::op" {
        en: "local_use, commercial_use, modify_weights, quantize, merge, create_derivative, distill, redistribute, redistribute_derivative",
        ru: "local_use, commercial_use, modify_weights, quantize, merge, create_derivative, distill, redistribute, redistribute_derivative",
        kk: "local_use, commercial_use, modify_weights, quantize, merge, create_derivative, distill, redistribute, redistribute_derivative",
    }
    "license check::distribute" {
        en: "The result will be distributed",
        ru: "Результат будет распространяться",
        kk: "Нәтиже таратылады",
    }
    "license accept" {
        en: "Record your confirmation of the license terms for an operation",
        ru: "Записать ваше подтверждение условий лицензии для операции",
        kk: "Операция үшін лицензия шарттарын растағаныңызды жазу",
    }
    "license accept::models" {
        en: "Registered model ids (several = combination check)",
        ru: "ID зарегистрированных моделей (несколько = проверка сочетания)",
        kk: "Тіркелген модельдердің ID-лері (бірнешеуі = үйлесімін тексеру)",
    }
    "license accept::op" {
        en: "local_use, commercial_use, modify_weights, quantize, merge, create_derivative, distill, redistribute, redistribute_derivative",
        ru: "local_use, commercial_use, modify_weights, quantize, merge, create_derivative, distill, redistribute, redistribute_derivative",
        kk: "local_use, commercial_use, modify_weights, quantize, merge, create_derivative, distill, redistribute, redistribute_derivative",
    }
    "license accept::distribute" {
        en: "The result will be distributed",
        ru: "Результат будет распространяться",
        kk: "Нәтиже таратылады",
    }
    "license list" {
        en: "Stored license decisions",
        ru: "Сохранённые решения по лицензиям",
        kk: "Лицензиялар бойынша сақталған шешімдер",
    }
    "genome" {
        en: "Jafari Neural Genome (.jng) and fusion: inspect, verify, convert, compat, merge",
        ru: "Jafari Neural Genome (.jng) и слияние: просмотр, проверка, конвертация, совместимость, слияние",
        kk: "Jafari Neural Genome (.jng) және біріктіру: қарау, тексеру, түрлендіру, үйлесімділік, біріктіру",
    }
    "genome inspect" {
        en: "Container facts of a `.jng` model: volumes, codecs, sections, tensors",
        ru: "Сведения о контейнере модели `.jng`: тома, кодеки, секции, тензоры",
        kk: "`.jng` моделі контейнері туралы мәлімет: томдар, кодектер, бөлімдер, тензорлар",
    }
    "genome verify" {
        en: "Full integrity check (`.jng`: blob checksums + set digest; others: SHA-256)",
        ru: "Полная проверка целостности (`.jng`: контрольные суммы блобов + дайджест набора; остальные: SHA-256)",
        kk: "Тұтастықты толық тексеру (`.jng`: блоб бақылау сомалары + жинақ дайджесі; басқалары: SHA-256)",
    }
    "genome convert" {
        en: "Convert a safetensors model to `.jng` with one codec policy (a format conversion, not the optimization pipeline)",
        ru: "Сконвертировать модель safetensors в `.jng` с одной политикой кодека (смена формата, не конвейер оптимизации)",
        kk: "safetensors моделін бір кодек саясатымен `.jng` пішіміне түрлендіру (пішімді ауыстыру, оңтайландыру конвейері емес)",
    }
    "genome convert::bits" {
        en: "Bits per weight for rtn / hadamard-rtn (2..=8)",
        ru: "Бит на вес для rtn / hadamard-rtn (2..=8)",
        kk: "rtn / hadamard-rtn үшін бит/салмақ (2..=8)",
    }
    "genome convert::group" {
        en: "Columns per scale group (0 = per row)",
        ru: "Столбцов на группу масштаба (0 = на строку)",
        kk: "Масштаб тобындағы бағандар саны (0 = әр жолға)",
    }
    "genome convert::search" {
        en: "Scale search steps (0 = plain RTN)",
        ru: "Шагов подбора масштаба (0 = обычный RTN)",
        kk: "Масштабты іздеу қадамдары (0 = қарапайым RTN)",
    }
    "genome convert::name" {
        en: "Id (and directory name) of the new model",
        ru: "ID (и имя каталога) новой модели",
        kk: "Жаңа модельдің ID-і (және каталог атауы)",
    }
    "genome convert::path" {
        en: "Directory to create `<name>/` in (default: the models directory)",
        ru: "Каталог, в котором создать `<name>/` (по умолчанию — каталог моделей)",
        kk: "`<name>/` жасалатын каталог (әдепкісі — модельдер каталогы)",
    }
    "genome optimize" {
        en: "Optimize a safetensors model with the Jafari Nano Optimization pipeline: profile → per-tensor bit allocation over measured encodings → `.jng` → Quality Guard → report. Registered only if the Quality Guard passes (exit code 10 otherwise)",
        ru: "Оптимизировать модель safetensors конвейером Jafari Nano Optimization: профиль → распределение бит по тензорам по измеренным кодировкам → `.jng` → Quality Guard → отчёт. Регистрируется, только если Quality Guard пройден (иначе код выхода 10)",
        kk: "safetensors моделін Jafari Nano Optimization конвейерімен оңтайландыру: профиль → өлшенген кодтаулар бойынша тензорларға бит бөлу → `.jng` → Quality Guard → есеп. Quality Guard өтсе ғана тіркеледі (әйтпесе шығу коды 10)",
    }
    "genome optimize::profile" {
        en: "lossless, maximum-quality, balanced, maximum-performance, maximum-compression, auto, custom",
        ru: "lossless, maximum-quality, balanced, maximum-performance, maximum-compression, auto, custom",
        kk: "lossless, maximum-quality, balanced, maximum-performance, maximum-compression, auto, custom",
    }
    "genome optimize::target_bits" {
        en: "custom: bits per weight of the decoder's linear weights (true stored size)",
        ru: "custom: бит на вес линейных весов декодера (реальный размер хранения)",
        kk: "custom: декодердің сызықтық салмақтарына бит/салмақ (нақты сақталатын өлшем)",
    }
    "genome optimize::max_kl" {
        en: "custom: max mean KL(source ‖ optimized) per token on the evaluation text",
        ru: "custom: макс. средняя KL(исходная ‖ оптимизированная) на токен на оценочном тексте",
        kk: "custom: бағалау мәтініндегі бір токенге шаққандағы ең үлкен орташа KL(бастапқы ‖ оңтайландырылған)",
    }
    "genome optimize::max_ppl_ratio" {
        en: "custom: max perplexity ratio optimized / source",
        ru: "custom: макс. отношение перплексий оптимизированная / исходная",
        kk: "custom: перплексиялардың ең үлкен қатынасы оңтайландырылған / бастапқы",
    }
    "genome optimize::min_top1" {
        en: "custom: min share of positions whose top-1 token agrees with the source",
        ru: "custom: мин. доля позиций, где top-1 токен совпадает с исходной моделью",
        kk: "custom: top-1 токені бастапқы модельмен сәйкес келетін позициялардың ең аз үлесі",
    }
    "genome optimize::native_only" {
        en: "custom: only encodings the runtime executes natively (int4/int8 kernels)",
        ru: "custom: только кодировки, которые рантайм исполняет нативно (ядра int4/int8)",
        kk: "custom: тек орындау ортасы нативті орындайтын кодтаулар (int4/int8 ядролары)",
    }
    "genome optimize::embeddings" {
        en: "custom: embeddings / lm_head storage (lossless, int8, int4)",
        ru: "custom: хранение эмбеддингов / lm_head (lossless, int8, int4)",
        kk: "custom: эмбеддингтер / lm_head сақтау тәсілі (lossless, int8, int4)",
    }
    "genome optimize::calib" {
        en: "Calibration text (default `<data_dir>/optimize/texts/calibration.txt`). With a daemon: a path on the daemon's host inside the allowed dirs",
        ru: "Калибровочный текст (по умолчанию `<data_dir>/optimize/texts/calibration.txt`). С демоном: путь на хосте демона внутри разрешённых каталогов",
        kk: "Калибрлеу мәтіні (әдепкісі `<data_dir>/optimize/texts/calibration.txt`). Демонмен: демон хостындағы рұқсат етілген каталогтар ішіндегі жол",
    }
    "genome optimize::eval" {
        en: "Held-out evaluation text, a different file (default `<data_dir>/optimize/texts/evaluation.txt`)",
        ru: "Отложенный оценочный текст, другой файл (по умолчанию `<data_dir>/optimize/texts/evaluation.txt`)",
        kk: "Бөлек қалдырылған бағалау мәтіні, басқа файл (әдепкісі `<data_dir>/optimize/texts/evaluation.txt`)",
    }
    "genome optimize::calib_tokens" {
        en: "Calibration tokens (default 8192)",
        ru: "Токенов калибровки (по умолчанию 8192)",
        kk: "Калибрлеу токендері (әдепкісі 8192)",
    }
    "genome optimize::eval_tokens" {
        en: "Evaluation tokens (default 8192)",
        ru: "Токенов оценки (по умолчанию 8192)",
        kk: "Бағалау токендері (әдепкісі 8192)",
    }
    "genome optimize::name" {
        en: "Id (and directory name) of the new model; default `<model>-<profile>`",
        ru: "ID (и имя каталога) новой модели; по умолчанию `<model>-<profile>`",
        kk: "Жаңа модельдің ID-і (және каталог атауы); әдепкісі `<model>-<profile>`",
    }
    "genome optimize::out" {
        en: "Directory to create `<name>/` in (default: the models directory)",
        ru: "Каталог, в котором создать `<name>/` (по умолчанию — каталог моделей)",
        kk: "`<name>/` жасалатын каталог (әдепкісі — модельдер каталогы)",
    }
    "genome compat" {
        en: "Merge compatibility of two or more safetensors models",
        ru: "Совместимость для слияния двух и более моделей safetensors",
        kk: "Екі немесе одан көп safetensors моделінің біріктіруге үйлесімділігі",
    }
    "genome merge" {
        en: "Merge safetensors models into a new model (license combination check first)",
        ru: "Слить модели safetensors в новую модель (сначала проверяется сочетание лицензий)",
        kk: "safetensors модельдерін жаңа модельге біріктіру (алдымен лицензиялар үйлесімі тексеріледі)",
    }
    "genome merge::weights" {
        en: "Per-input weights (linear, ties, dare), comma-separated",
        ru: "Веса входов (linear, ties, dare) через запятую",
        kk: "Кірістердің салмақтары (linear, ties, dare), үтір арқылы",
    }
    "genome merge::t" {
        en: "Interpolation factor (slerp)",
        ru: "Коэффициент интерполяции (slerp)",
        kk: "Интерполяция коэффициенті (slerp)",
    }
    "genome merge::lambdas" {
        en: "Per-input task-vector scales (task-arithmetic), comma-separated",
        ru: "Масштабы векторов задач для входов (task-arithmetic) через запятую",
        kk: "Кірістердің тапсырма векторларының масштабтары (task-arithmetic), үтір арқылы",
    }
    "genome merge::density" {
        en: "Kept fraction (ties)",
        ru: "Сохраняемая доля (ties)",
        kk: "Сақталатын үлес (ties)",
    }
    "genome merge::drop" {
        en: "Dropped fraction (dare)",
        ru: "Отбрасываемая доля (dare)",
        kk: "Алынып тасталатын үлес (dare)",
    }
    "genome merge::recipe" {
        en: "nano-fusion `MergeMethod` JSON file (any method, schedules); overrides --method",
        ru: "JSON-файл nano-fusion `MergeMethod` (любой метод, расписания); заменяет --method",
        kk: "nano-fusion `MergeMethod` JSON файлы (кез келген әдіс, кестелер); --method орнына қолданылады",
    }
    "genome merge::name" {
        en: "Id (and directory name) of the new model",
        ru: "ID (и имя каталога) новой модели",
        kk: "Жаңа модельдің ID-і (және каталог атауы)",
    }
    "genome merge::path" {
        en: "Directory to create `<name>/` in (default: the models directory)",
        ru: "Каталог, в котором создать `<name>/` (по умолчанию — каталог моделей)",
        kk: "`<name>/` жасалатын каталог (әдепкісі — модельдер каталогы)",
    }
    "runtimes" {
        en: "Installed llama.cpp runtimes and the supervisor status",
        ru: "Установленные рантаймы llama.cpp и состояние супервизора",
        kk: "Орнатылған llama.cpp орындау орталары және супервизор күйі",
    }
    "runtimes list" {
        en: "llama.cpp builds under `inference.runtime_dir`",
        ru: "Сборки llama.cpp в `inference.runtime_dir`",
        kk: "`inference.runtime_dir` ішіндегі llama.cpp жинақтары",
    }
    "runtimes status" {
        en: "Active runtime, supervisor counters, loaded models",
        ru: "Активный рантайм, счётчики супервизора, загруженные модели",
        kk: "Белсенді орындау ортасы, супервизор есептегіштері, жадқа жүктелген модельдер",
    }
    "chat" {
        en: "Interactive chat (streaming; Ctrl-C cancels the answer, Ctrl-D or /exit quits)",
        ru: "Интерактивный чат (потоковый; Ctrl-C отменяет ответ, Ctrl-D или /exit — выход)",
        kk: "Интерактивті чат (ағынды; Ctrl-C жауапты болдырмайды, Ctrl-D немесе /exit — шығу)",
    }
    "chat::mode" {
        en: "Quality/cost mode (default `engine.default_mode`)",
        ru: "Режим качество/стоимость (по умолчанию `engine.default_mode`)",
        kk: "Сапа/құн режимі (әдепкісі `engine.default_mode`)",
    }
    "chat::model" {
        en: "Pin a registered model instead of letting the router choose (`auto`)",
        ru: "Закрепить зарегистрированную модель вместо выбора маршрутизатором (`auto`)",
        kk: "Маршрутизатор таңдауының (`auto`) орнына тіркелген модельді бекіту",
    }
    "chat::max_tokens" {
        en: "Cap on generated tokens",
        ru: "Предел генерируемых токенов",
        kk: "Генерацияланатын токендер шегі",
    }
    "chat::collections" {
        en: "Knowledge collections to answer from (retrieval routes)",
        ru: "Коллекции знаний для ответа (маршруты поиска)",
        kk: "Жауап беруге арналған білім жинақтары (іздеу маршруттары)",
    }
    "chat::attach" {
        en: "Attach a file (txt, md, html, docx, pdf) to every message; repeatable",
        ru: "Прикрепить файл (txt, md, html, docx, pdf) к каждому сообщению; можно повторять",
        kk: "Әр хабарламаға файл (txt, md, html, docx, pdf) тіркеу; қайталауға болады",
    }
    "chat::local" {
        en: "Never use the daemon; run in this process",
        ru: "Не использовать демон; выполнять в этом процессе",
        kk: "Демонды қолданбау; осы процесте орындау",
    }
    "chat::images" {
        en: "Attach an image (PNG, JPEG or WebP) to the first message; repeatable. Needs a model with vision (`models vision`)",
        ru: "Приложить изображение (PNG, JPEG или WebP) к первому сообщению; можно несколько раз. Нужна модель со зрением (`models vision`)",
        kk: "Бірінші хабарламаға сурет (PNG, JPEG немесе WebP) тіркеу; бірнеше рет беруге болады. Көру мүмкіндігі бар модель қажет (`models vision`)",
    }
    "chat::system" {
        en: "System prompt",
        ru: "Системный промпт",
        kk: "Жүйелік промпт",
    }
    "run" {
        en: "Answer one request and exit",
        ru: "Ответить на один запрос и выйти",
        kk: "Бір сұрауға жауап беріп, шығу",
    }
    "run::text" {
        en: "The request text",
        ru: "Текст запроса",
        kk: "Сұрау мәтіні",
    }
    "run::mode" {
        en: "Quality/cost mode (default `engine.default_mode`)",
        ru: "Режим качество/стоимость (по умолчанию `engine.default_mode`)",
        kk: "Сапа/құн режимі (әдепкісі `engine.default_mode`)",
    }
    "run::model" {
        en: "Pin a registered model instead of letting the router choose (`auto`)",
        ru: "Закрепить зарегистрированную модель вместо выбора маршрутизатором (`auto`)",
        kk: "Маршрутизатор таңдауының (`auto`) орнына тіркелген модельді бекіту",
    }
    "run::max_tokens" {
        en: "Cap on generated tokens",
        ru: "Предел генерируемых токенов",
        kk: "Генерацияланатын токендер шегі",
    }
    "run::collections" {
        en: "Knowledge collections to answer from (retrieval routes)",
        ru: "Коллекции знаний для ответа (маршруты поиска)",
        kk: "Жауап беруге арналған білім жинақтары (іздеу маршруттары)",
    }
    "run::attach" {
        en: "Attach a file (txt, md, html, docx, pdf) to every message; repeatable",
        ru: "Прикрепить файл (txt, md, html, docx, pdf) к каждому сообщению; можно повторять",
        kk: "Әр хабарламаға файл (txt, md, html, docx, pdf) тіркеу; қайталауға болады",
    }
    "run::local" {
        en: "Never use the daemon; run in this process",
        ru: "Не использовать демон; выполнять в этом процессе",
        kk: "Демонды қолданбау; осы процесте орындау",
    }
    "run::images" {
        en: "Attach an image (PNG, JPEG or WebP) to the first message; repeatable. Needs a model with vision (`models vision`)",
        ru: "Приложить изображение (PNG, JPEG или WebP) к первому сообщению; можно несколько раз. Нужна модель со зрением (`models vision`)",
        kk: "Бірінші хабарламаға сурет (PNG, JPEG немесе WebP) тіркеу; бірнеше рет беруге болады. Көру мүмкіндігі бар модель қажет (`models vision`)",
    }
    "run::stream" {
        en: "Print tokens as they are generated",
        ru: "Печатать токены по мере генерации",
        kk: "Токендерді генерацияланған сайын шығару",
    }
    "run::explain" {
        en: "Also show how the answer was produced: route, executor, model, decision, stats",
        ru: "Также показать, как получен ответ: маршрут, исполнитель, модель, решение, статистика",
        kk: "Жауаптың қалай алынғанын да көрсету: маршрут, орындаушы, модель, шешім, статистика",
    }
    "benchmark" {
        en: "Benchmarks: `list`, `run`, `compare`, and every `nano-bench` suite/tool",
        ru: "Бенчмарки: `list`, `run`, `compare` и все наборы/инструменты `nano-bench`",
        kk: "Бенчмарктар: `list`, `run`, `compare` және `nano-bench` барлық жиынтықтары/құралдары",
    }
    "benchmark::args" {
        en: "`list [--limit N] [--full]`, `run <suite> [...]`, `compare <a> <b> [...]`, or any nano-bench command (`micro`, `runtime`, `service`, `cold-start`, `quality`, `show`, `env`, `profiles`, `dataset`, `sample`, `rescore`). `benchmark --help` lists them",
        ru: "`list [--limit N] [--full]`, `run <suite> [...]`, `compare <a> <b> [...]` или любая команда nano-bench (`micro`, `runtime`, `service`, `cold-start`, `quality`, `show`, `env`, `profiles`, `dataset`, `sample`, `rescore`). Список — `benchmark --help`",
        kk: "`list [--limit N] [--full]`, `run <suite> [...]`, `compare <a> <b> [...]` немесе кез келген nano-bench командасы (`micro`, `runtime`, `service`, `cold-start`, `quality`, `show`, `env`, `profiles`, `dataset`, `sample`, `rescore`). Тізімі — `benchmark --help`",
    }
    "knowledge" {
        en: "Local knowledge base: add documents, list, search, read a whole document",
        ru: "Локальная база знаний: добавить документы, список, поиск, прочитать документ целиком",
        kk: "Жергілікті білім қоры: құжаттар қосу, тізім, іздеу, құжатты толық оқу",
    }
    "knowledge add" {
        en: "Add files or directories (txt, md, html, docx, pdf, ...)",
        ru: "Добавить файлы или каталоги (txt, md, html, docx, pdf, ...)",
        kk: "Файлдарды немесе каталогтарды қосу (txt, md, html, docx, pdf, ...)",
    }
    "knowledge add::no_replace" {
        en: "Keep an existing document with the same source name instead of replacing it",
        ru: "Оставить существующий документ с тем же именем источника, а не заменять его",
        kk: "Дереккөз атауы бірдей бар құжатты ауыстырмай қалдыру",
    }
    "knowledge list" {
        en: "Documents and index statistics",
        ru: "Документы и статистика индекса",
        kk: "Құжаттар және индекс статистикасы",
    }
    "knowledge search" {
        en: "Search (hybrid BM25 + dense when an embedder is installed)",
        ru: "Поиск (гибридный BM25 + плотный, если установлен эмбеддер)",
        kk: "Іздеу (эмбеддер орнатылса, гибридті BM25 + тығыз)",
    }
    "knowledge digest" {
        en: "Read a whole document with a local model (in parts, then merged) and print a summary or the answer to `--instruction`, written in the `--lang` language. Ctrl-C cancels",
        ru: "Прочитать документ целиком локальной моделью (по частям, затем свести) и вывести краткое содержание или ответ на `--instruction` на языке `--lang`. Ctrl-C отменяет",
        kk: "Құжатты жергілікті модельмен толық оқу (бөліктермен, кейін біріктіру) және `--lang` тілінде қысқаша мазмұнын немесе `--instruction` жауабын шығару. Ctrl-C болдырмайды",
    }
    "knowledge digest::document_id" {
        en: "Document id (`knowledge list --json` shows them)",
        ru: "Идентификатор документа (их показывает `knowledge list --json`)",
        kk: "Құжат идентификаторы (оларды `knowledge list --json` көрсетеді)",
    }
    "knowledge digest::instruction" {
        en: "Task for the whole document (a question, \"list all dates\", ...); default: a summary",
        ru: "Задача для всего документа (вопрос, «перечисли все даты», ...); по умолчанию — краткое содержание",
        kk: "Бүкіл құжатқа арналған тапсырма (сұрақ, «барлық күндерді атап шық», ...); әдепкісі — қысқаша мазмұн",
    }
    "knowledge digest::mode" {
        en: "Part sizes and model tier (default `engine.default_mode`)",
        ru: "Размер частей и уровень модели (по умолчанию `engine.default_mode`)",
        kk: "Бөлік өлшемі және модель деңгейі (әдепкісі `engine.default_mode`)",
    }
    "knowledge digest::model" {
        en: "A registered model id (default: the model for the mode's tier)",
        ru: "Идентификатор зарегистрированной модели (по умолчанию — модель уровня режима)",
        kk: "Тіркелген модель идентификаторы (әдепкісі — режим деңгейінің моделі)",
    }
    "cache" {
        en: "Cache statistics",
        ru: "Статистика кэша",
        kk: "Кэш статистикасы",
    }
    "cache stats" {
        en: "Counters (from the daemon when it runs, else this process' view of the store)",
        ru: "Счётчики (из демона, если он работает, иначе — как хранилище видит этот процесс)",
        kk: "Есептегіштер (демон жұмыс істесе — одан, әйтпесе осы процесс көретін қойма бойынша)",
    }
    "memory" {
        en: "Session memory statistics",
        ru: "Статистика памяти сессий",
        kk: "Сессия жадының статистикасы",
    }
    "memory stats" {
        en: "Counters (from the daemon when it runs, else this process' view of the store)",
        ru: "Счётчики (из демона, если он работает, иначе — как хранилище видит этот процесс)",
        kk: "Есептегіштер (демон жұмыс істесе — одан, әйтпесе осы процесс көретін қойма бойынша)",
    }
    "logs" {
        en: "Show the log file (`<data_dir>/logs/jafari-nano.log`, needs `logging.to_file`)",
        ru: "Показать файл журнала (`<data_dir>/logs/jafari-nano.log`, нужен `logging.to_file`)",
        kk: "Журнал файлын көрсету (`<data_dir>/logs/jafari-nano.log`, `logging.to_file` қажет)",
    }
    "logs::lines" {
        en: "Number of lines from the end",
        ru: "Число строк с конца",
        kk: "Соңынан алынатын жолдар саны",
    }
    "logs::follow" {
        en: "Keep printing new lines (Ctrl-C to stop)",
        ru: "Продолжать выводить новые строки (Ctrl-C — стоп)",
        kk: "Жаңа жолдарды шығаруды жалғастыру (тоқтату — Ctrl-C)",
    }
    "diagnose" {
        en: "Write a support bundle: doctor, redacted config, daemon status, recent errors",
        ru: "Записать пакет для поддержки: doctor, конфигурация со скрытыми секретами, состояние демона, недавние ошибки",
        kk: "Қолдау жинағын жазу: doctor, құпиялары жасырылған конфигурация, демон күйі, соңғы қателер",
    }
    "diagnose::out" {
        en: "Output file (default `<data_dir>/diagnose-<unix time>.json`)",
        ru: "Выходной файл (по умолчанию `<data_dir>/diagnose-<unix time>.json`)",
        kk: "Шығыс файлы (әдепкісі `<data_dir>/diagnose-<unix time>.json`)",
    }
    "optimize" {
        en: "Performance optimization: recommend, autotune (measured A/B), apply to the overlay",
        ru: "Оптимизация производительности: рекомендации, автонастройка (измеренный A/B), применение в оверлей",
        kk: "Өнімділікті оңтайландыру: ұсыныстар, автобаптау (өлшенген A/B), қабаттамаға қолдану",
    }
    "optimize recommend" {
        en: "Recommendations with expected effect, evidence, confidence and risk",
        ru: "Рекомендации с ожидаемым эффектом, доказательствами, уверенностью и риском",
        kk: "Күтілетін әсері, дәлелдері, сенімділігі және тәуекелі бар ұсыныстар",
    }
    "optimize recommend::model" {
        en: "GGUF model (path, or file name in --models-dir). Default: `inference.default_model`",
        ru: "Модель GGUF (путь или имя файла в --models-dir). По умолчанию: `inference.default_model`",
        kk: "GGUF моделі (жол немесе --models-dir ішіндегі файл атауы). Әдепкісі: `inference.default_model`",
    }
    "optimize recommend::models_dir" {
        en: "Models directory (default: `inference.models_dir`, else ~/.cache/jafari-nano/models)",
        ru: "Каталог моделей (по умолчанию: `inference.models_dir`, иначе ~/.cache/jafari-nano/models)",
        kk: "Модельдер каталогы (әдепкісі: `inference.models_dir`, әйтпесе ~/.cache/jafari-nano/models)",
    }
    "optimize recommend::runtime_dir" {
        en: "llama.cpp build directory (its name is part of the machine fingerprint)",
        ru: "Каталог сборки llama.cpp (его имя входит в отпечаток машины)",
        kk: "llama.cpp жинағының каталогы (оның атауы машина саусақ ізіне кіреді)",
    }
    "optimize recommend::bench" {
        en: "nano-bench schema v1 results (quality results feed the model-per-tier table). Repeatable",
        ru: "Результаты nano-bench по схеме v1 (результаты качества пополняют таблицу «модель на уровень»). Можно повторять",
        kk: "nano-bench v1 схемасы бойынша нәтижелер (сапа нәтижелері «деңгейге модель» кестесін толықтырады). Қайталауға болады",
    }
    "optimize recommend::workload" {
        en: "Prompt-length profile of the workload",
        ru: "Профиль длины промптов нагрузки",
        kk: "Жүктеменің промпт ұзындығы профилі",
    }
    "optimize recommend::data_dir" {
        en: "Data directory override (default: `engine.data_dir`). The overlay is only read by nano-core from the configured data dir",
        ru: "Переопределение каталога данных (по умолчанию: `engine.data_dir`). Оверлей nano-core читает только из настроенного каталога данных",
        kk: "Деректер каталогын қайта анықтау (әдепкісі: `engine.data_dir`). nano-core қабаттаманы тек бапталған деректер каталогынан оқиды",
    }
    "optimize recommend::tolerance" {
        en: "Allowed accuracy drop for quality gates (absolute, 0.02 = 2 pp)",
        ru: "Допустимое падение точности для проверок качества (абсолютное, 0.02 = 2 п.п.)",
        kk: "Сапа тексерулері үшін рұқсат етілген дәлдік төмендеуі (абсолют, 0.02 = 2 п.т.)",
    }
    "optimize autotune" {
        en: "Short measured A/B on this machine for one model (threads, KV, repack, start/unload)",
        ru: "Короткий измеренный A/B на этой машине для одной модели (потоки, KV, repack, запуск/выгрузка)",
        kk: "Бір модель үшін осы машинадағы қысқа өлшенген A/B (ағындар, KV, repack, іске қосу/жадтан шығару)",
    }
    "optimize autotune::model" {
        en: "GGUF model (path or file name in --models-dir)",
        ru: "Модель GGUF (путь или имя файла в --models-dir)",
        kk: "GGUF моделі (жол немесе --models-dir ішіндегі файл атауы)",
    }
    "optimize autotune::threads" {
        en: "Thread candidates (default TD-014: physical, physical+1, all logical, current)",
        ru: "Кандидаты числа потоков (по умолчанию TD-014: физические, физические+1, все логические, текущее)",
        kk: "Ағындар санының үміткерлері (әдепкісі TD-014: физикалық, физикалық+1, барлық логикалық, ағымдағы)",
    }
    "optimize autotune::rounds" {
        en: "llama-bench rounds (candidate order rotates every round)",
        ru: "Раунды llama-bench (порядок кандидатов меняется каждый раунд)",
        kk: "llama-bench раундтары (үміткерлер реті әр раунд сайын ауысады)",
    }
    "optimize autotune::reps" {
        en: "llama-bench repetitions per round",
        ru: "Повторы llama-bench за раунд",
        kk: "Бір раундтағы llama-bench қайталаулары",
    }
    "optimize autotune::ubatch" {
        en: "ubatch candidates for a prefill A/B, e.g. `256,512` (off by default)",
        ru: "Кандидаты ubatch для A/B префилла, напр. `256,512` (по умолчанию выключено)",
        kk: "Prefill A/B үшін ubatch үміткерлері, мысалы `256,512` (әдепкіде өшірулі)",
    }
    "optimize autotune::kv_ctx" {
        en: "Context of the KV, repack and lifecycle runs",
        ru: "Контекст прогонов KV, repack и жизненного цикла",
        kk: "KV, repack және өмірлік цикл іске қосуларының контексті",
    }
    "optimize autotune::server_repeats" {
        en: "Measured requests per llama-server run (extra repeats up to +2 while CV > 5 %)",
        ru: "Измеряемых запросов на запуск llama-server (до +2 повторов, пока CV > 5 %)",
        kk: "llama-server әр іске қосылуындағы өлшенетін сұраулар (CV > 5 % болғанда +2 қайталауға дейін)",
    }
    "optimize autotune::quality" {
        en: "Also run the quality A/B of the KV type on a dev slice (needed to auto-apply it)",
        ru: "Также выполнить A/B качества типа KV на dev-срезе (нужно для автоприменения)",
        kk: "KV түрінің сапа A/B-ын dev үзіндісінде де орындау (автоматты қолдану үшін қажет)",
    }
    "optimize autotune::max_quiet_load" {
        en: "loadavg(1m) at or above this before the run marks the record noisy",
        ru: "Если loadavg(1m) перед прогоном не ниже этого значения, запись помечается как зашумлённая",
        kk: "Іске қосу алдында loadavg(1m) осы мәннен кем болмаса, жазба шулы деп белгіленеді",
    }
    "optimize autotune::require_quiet" {
        en: "Refuse to run on a loaded host (official runs)",
        ru: "Отказаться запускаться на нагруженном хосте (официальные прогоны)",
        kk: "Жүктемесі бар хостта іске қосудан бас тарту (ресми іске қосулар)",
    }
    "optimize apply" {
        en: "Write verified recommendations to the config overlay (dry run unless --yes)",
        ru: "Записать проверенные рекомендации в оверлей конфигурации (без --yes — пробный прогон)",
        kk: "Тексерілген ұсыныстарды конфигурация қабаттамасына жазу (--yes болмаса — сынақ іске қосу)",
    }
    "optimize apply::model" {
        en: "GGUF model (path, or file name in --models-dir). Default: `inference.default_model`",
        ru: "Модель GGUF (путь или имя файла в --models-dir). По умолчанию: `inference.default_model`",
        kk: "GGUF моделі (жол немесе --models-dir ішіндегі файл атауы). Әдепкісі: `inference.default_model`",
    }
    "optimize apply::models_dir" {
        en: "Models directory (default: `inference.models_dir`, else ~/.cache/jafari-nano/models)",
        ru: "Каталог моделей (по умолчанию: `inference.models_dir`, иначе ~/.cache/jafari-nano/models)",
        kk: "Модельдер каталогы (әдепкісі: `inference.models_dir`, әйтпесе ~/.cache/jafari-nano/models)",
    }
    "optimize apply::runtime_dir" {
        en: "llama.cpp build directory (its name is part of the machine fingerprint)",
        ru: "Каталог сборки llama.cpp (его имя входит в отпечаток машины)",
        kk: "llama.cpp жинағының каталогы (оның атауы машина саусақ ізіне кіреді)",
    }
    "optimize apply::bench" {
        en: "nano-bench schema v1 results (quality results feed the model-per-tier table). Repeatable",
        ru: "Результаты nano-bench по схеме v1 (результаты качества пополняют таблицу «модель на уровень»). Можно повторять",
        kk: "nano-bench v1 схемасы бойынша нәтижелер (сапа нәтижелері «деңгейге модель» кестесін толықтырады). Қайталауға болады",
    }
    "optimize apply::workload" {
        en: "Prompt-length profile of the workload",
        ru: "Профиль длины промптов нагрузки",
        kk: "Жүктеменің промпт ұзындығы профилі",
    }
    "optimize apply::data_dir" {
        en: "Data directory override (default: `engine.data_dir`). The overlay is only read by nano-core from the configured data dir",
        ru: "Переопределение каталога данных (по умолчанию: `engine.data_dir`). Оверлей nano-core читает только из настроенного каталога данных",
        kk: "Деректер каталогын қайта анықтау (әдепкісі: `engine.data_dir`). nano-core қабаттаманы тек бапталған деректер каталогынан оқиды",
    }
    "optimize apply::tolerance" {
        en: "Allowed accuracy drop for quality gates (absolute, 0.02 = 2 pp)",
        ru: "Допустимое падение точности для проверок качества (абсолютное, 0.02 = 2 п.п.)",
        kk: "Сапа тексерулері үшін рұқсат етілген дәлдік төмендеуі (абсолют, 0.02 = 2 п.т.)",
    }
    "optimize apply::ids" {
        en: "Only these recommendation ids (repeatable). Default: every eligible one",
        ru: "Только эти ID рекомендаций (можно повторять). По умолчанию: все подходящие",
        kk: "Тек осы ұсыныс ID-лері (қайталауға болады). Әдепкісі: барлық жарамдылары",
    }
    "optimize apply::yes" {
        en: "Actually write the overlay. Without it, `apply` only prints the plan",
        ru: "Действительно записать оверлей. Без этого флага `apply` только печатает план",
        kk: "Қабаттаманы шынымен жазу. Бұл жалаушасыз `apply` тек жоспарды шығарады",
    }
    "optimize apply::allow_noisy" {
        en: "Accept verified evidence from a noisy host (smoke)",
        ru: "Принять проверенные данные с зашумлённого хоста (smoke)",
        kk: "Шулы хосттан алынған тексерілген деректерді қабылдау (smoke)",
    }
    "optimize apply::note" {
        en: "Free-form note stored in the journal entry",
        ru: "Произвольная заметка в записи журнала",
        kk: "Журнал жазбасындағы еркін ескертпе",
    }
    "optimize rollback" {
        en: "Restore the overlay as it was before the last apply (one command)",
        ru: "Вернуть оверлей к состоянию до последнего применения (одной командой)",
        kk: "Қабаттаманы соңғы қолданғанға дейінгі күйіне қайтару (бір командамен)",
    }
    "optimize rollback::force" {
        en: "Replace an overlay that was edited by hand after the last apply (it is backed up)",
        ru: "Заменить оверлей, отредактированный вручную после последнего применения (резервная копия сохраняется)",
        kk: "Соңғы қолданудан кейін қолмен өзгертілген қабаттаманы ауыстыру (сақтық көшірмесі жасалады)",
    }
    "optimize journal" {
        en: "Show the change journal and verify its hash chain",
        ru: "Показать журнал изменений и проверить его цепочку хешей",
        kk: "Өзгерістер журналын көрсету және оның хеш тізбегін тексеру",
    }
    "optimize journal::limit" {
        en: "Show at most the last N entries",
        ru: "Показать не больше N последних записей",
        kk: "Соңғы N жазбадан артық көрсетпеу",
    }
    "api-keys" {
        en: "API keys for `api.require_auth` (stored hashed; a key is shown once)",
        ru: "API-ключи для `api.require_auth` (хранятся в виде хеша; ключ показывается один раз)",
        kk: "`api.require_auth` үшін API кілттері (хеш түрінде сақталады; кілт бір рет көрсетіледі)",
    }
    "api-keys create" {
        en: "Create a key; the secret is printed once",
        ru: "Создать ключ; секрет выводится один раз",
        kk: "Кілт жасау; құпия бір рет шығарылады",
    }
    "api-keys create::tenant" {
        en: "Tenant the key's requests belong to (knowledge, jobs are scoped per tenant)",
        ru: "Арендатор, к которому относятся запросы ключа (знания и задачи разделены по арендаторам)",
        kk: "Кілт сұраулары тиесілі тенант (білім мен тапсырмалар тенанттар бойынша бөлінген)",
    }
    "api-keys create::admin" {
        en: "May manage keys and read logs/config/optimization advice over the API",
        ru: "Может управлять ключами и читать журналы/конфигурацию/советы по оптимизации через API",
        kk: "API арқылы кілттерді басқара алады және журналдарды/конфигурацияны/оңтайландыру кеңестерін оқи алады",
    }
    "api-keys revoke" {
        en: "Revoke a key by id (takes effect in a running daemon immediately)",
        ru: "Отозвать ключ по ID (в работающем демоне действует сразу)",
        kk: "Кілтті ID бойынша қайтарып алу (жұмыс істеп тұрған демонда бірден күшіне енеді)",
    }
    "__pdf-worker" {
        en: "Internal: sandboxed PDF extraction worker (spawned by the knowledge store)",
        ru: "Внутреннее: изолированный обработчик извлечения PDF (запускается хранилищем знаний)",
        kk: "Ішкі: PDF-тен мәтін алатын оқшауланған өңдеуші (білім қоймасы іске қосады)",
    }
}
