//! `benchmark ...` (our `list`/`run`/`compare`; the nano-bench tools print English).

crate::messages! {
    HELP {
        en: "Usage: jafari-nano benchmark <COMMAND> [ARGS]

Commands:
  list [--limit N] [--full]   Result files in bench.results_dir (via the daemon when it runs)
  run <SUITE> [ARGS]          Run a suite: micro | runtime | service | cold-start | quality
                              (`run micro` goes through the daemon's job API when it runs)
  compare <A> <B> [ARGS]      Compare two result files with noise bands (--json for JSON)
  micro | runtime | service | cold-start | quality | show | env | profiles | dataset |
  sample | rescore            Same as `nano-bench <command>`; `jafari-nano benchmark <command> --help`

Options:
  --ignore-daemon             Run llama-server suites even while the daemon is up
",
        ru: "Использование: jafari-nano benchmark <COMMAND> [ARGS]

Команды:
  list [--limit N] [--full]   Файлы результатов в bench.results_dir (через демон, если он запущен)
  run <SUITE> [ARGS]          Запустить набор: micro | runtime | service | cold-start | quality
                              (`run micro` идёт через API задач демона, если он запущен)
  compare <A> <B> [ARGS]      Сравнить два файла результатов с полосами шума (--json — JSON)
  micro | runtime | service | cold-start | quality | show | env | profiles | dataset |
  sample | rescore            То же, что `nano-bench <command>`; `jafari-nano benchmark <command> --help`
                              (справка инструментов nano-bench — на английском)

Параметры:
  --ignore-daemon             Запускать наборы с llama-server, даже когда работает демон
",
        kk: "Қолданылуы: jafari-nano benchmark <COMMAND> [ARGS]

Командалар:
  list [--limit N] [--full]   bench.results_dir ішіндегі нәтиже файлдары (демон жұмыс істесе, сол арқылы)
  run <SUITE> [ARGS]          Жиынтықты іске қосу: micro | runtime | service | cold-start | quality
                              (демон жұмыс істесе, `run micro` оның тапсырмалар API-і арқылы өтеді)
  compare <A> <B> [ARGS]      Екі нәтиже файлын шу жолақтарымен салыстыру (--json — JSON)
  micro | runtime | service | cold-start | quality | show | env | profiles | dataset |
  sample | rescore            `nano-bench <command>` сияқты; `jafari-nano benchmark <command> --help`
                              (nano-bench құралдарының анықтамасы ағылшынша)

Параметрлер:
  --ignore-daemon             Демон жұмыс істеп тұрса да llama-server жиынтықтарын іске қосу
",
    }
    NEEDS_SUITE {
        en: "benchmark run needs a suite: micro | runtime | service | cold-start | quality",
        ru: "benchmark run требует набор: micro | runtime | service | cold-start | quality",
        kk: "benchmark run үшін жиынтық керек: micro | runtime | service | cold-start | quality",
    }
    UNKNOWN_SUITE { en: "unknown suite `{suite}`", ru: "неизвестный набор `{suite}`", kk: "белгісіз жиынтық `{suite}`" }
    JOB_FAILED { en: "benchmark job failed: {error}", ru: "задача бенчмарка завершилась ошибкой: {error}", kk: "бенчмарк тапсырмасы сәтсіз аяқталды: {error}" }
    MICRO_RESULT { en: "micro benchmarks ({status}): {file}", ru: "микробенчмарки ({status}): {file}", kk: "микробенчмарктар ({status}): {file}" }
    RESULTS_DIR { en: "results dir: {dir}", ru: "каталог результатов: {dir}", kk: "нәтижелер каталогы: {dir}" }
    NO_RESULTS {
        en: "no results yet (jafari-nano benchmark run micro)",
        ru: "результатов пока нет (jafari-nano benchmark run micro)",
        kk: "нәтижелер әлі жоқ (jafari-nano benchmark run micro)",
    }
    DAEMON_RUNNING {
        en: "the daemon (pid {pid}) is running: `benchmark {cmd}` would start a second llama-server next to it and measure both. Stop it (`jafari-nano stop`) or pass --ignore-daemon",
        ru: "демон (pid {pid}) запущен: `benchmark {cmd}` запустил бы рядом второй llama-server и измерил бы оба. Остановите демон (`jafari-nano stop`) или передайте --ignore-daemon",
        kk: "демон (pid {pid}) жұмыс істеп тұр: `benchmark {cmd}` қасында екінші llama-server іске қосып, екеуін бірге өлшер еді. Демонды тоқтатыңыз (`jafari-nano stop`) немесе --ignore-daemon беріңіз",
    }
}
