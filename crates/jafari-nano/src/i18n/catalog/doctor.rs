//! `doctor`: check summaries and hints. JSON keeps the English text.

crate::messages! {
    TAG_OK { en: "[ ok ]", ru: "[ ок ]", kk: "[ ок ]" }
    TAG_INFO { en: "[info]", ru: "[инфо]", kk: "[ақпр]" }
    TAG_WARN { en: "[warn]", ru: "[пред]", kk: "[ескр]" }
    TAG_FAIL { en: "[FAIL]", ru: "[ОШИБ]", kk: "[ҚАТЕ]" }
    HINT { en: "hint: {hint}", ru: "совет: {hint}", kk: "кеңес: {hint}" }
    SUMMARY {
        en: "{ok} ok, {info} info, {warn} warnings, {fail} failed",
        ru: "в порядке: {ok}, инфо: {info}, предупреждений: {warn}, ошибок: {fail}",
        kk: "қалыпты: {ok}, ақпарат: {info}, ескерту: {warn}, қате: {fail}",
    }
    PLATFORM_PARTIAL {
        en: "{platform}: resource detection is complete on Linux only",
        ru: "{platform}: полное определение ресурсов есть только в Linux",
        kk: "{platform}: ресурстарды толық анықтау тек Linux жүйесінде бар",
    }
    CONFIG_VALID {
        en: "valid ({file}, {n} env override(s))",
        ru: "корректна ({file}, переопределений из окружения: {n})",
        kk: "дұрыс ({file}, орта айнымалыларынан қайта анықталғаны: {n})",
    }
    CONFIG_BAD_FILTER {
        en: "logging.level `{level}` is not a valid filter: {error}",
        ru: "logging.level `{level}` — неверный фильтр: {error}",
        kk: "logging.level `{level}` — жарамсыз сүзгі: {error}",
    }
    NOT_DETECTED_PLATFORM { en: "not detected on this platform: {list}", ru: "не определено на этой платформе: {list}", kk: "бұл платформада анықталмады: {list}" }
    HINT_SET_PROFILE_THREADS {
        en: "set engine.hardware_profile and resources.threads explicitly",
        ru: "задайте engine.hardware_profile и resources.threads явно",
        kk: "engine.hardware_profile және resources.threads мәндерін нақты орнатыңыз",
    }
    SIMD_AVX2 { en: "AVX2+FMA available ({list})", ru: "AVX2+FMA доступны ({list})", kk: "AVX2+FMA қолжетімді ({list})" }
    SIMD_NO_AVX2 {
        en: "no AVX2/FMA ({list}): llama.cpp falls back to slower kernels",
        ru: "нет AVX2/FMA ({list}): llama.cpp перейдёт на более медленные ядра",
        kk: "AVX2/FMA жоқ ({list}): llama.cpp баяуырақ ядроларға ауысады",
    }
    SIMD_DOTPROD { en: "NEON + dotprod available ({list})", ru: "NEON + dotprod доступны ({list})", kk: "NEON + dotprod қолжетімді ({list})" }
    SIMD_NO_DOTPROD {
        en: "no dotprod ({list}): slower int8 matmul",
        ru: "нет dotprod ({list}): умножение матриц int8 медленнее",
        kk: "dotprod жоқ ({list}): int8 матрицаларын көбейту баяуырақ",
    }
    CORES_SUMMARY {
        en: "{physical} physical core(s) in {allowed} allowed CPU(s) ({host} on host), quota {summary}, usable {usable}",
        ru: "физических ядер: {physical}, разрешённых CPU: {allowed} (на хосте {host}), квота: {summary}, доступно {usable}",
        kk: "физикалық ядро: {physical}, рұқсат етілген CPU: {allowed} (хостта {host}), квота: {summary}, қолжетімді {usable}",
    }
    CORES_UNKNOWN {
        en: "{summary}; physical cores could not be determined",
        ru: "{summary}; число физических ядер определить не удалось",
        kk: "{summary}; физикалық ядролар санын анықтау мүмкін болмады",
    }
    HINT_THREADS_PHYSICAL {
        en: "set resources.threads to the number of physical cores",
        ru: "задайте resources.threads равным числу физических ядер",
        kk: "resources.threads мәнін физикалық ядролар санына теңестіріңіз",
    }
    ORIGIN_DEFAULT { en: "default", ru: "по умолчанию", kk: "әдепкі" }
    THREADS_EXCEED {
        en: "{threads} threads ({origin}) exceed {usable} usable cores: threads will be descheduled",
        ru: "потоков {threads} ({origin}) больше, чем доступных ядер ({usable}): потоки будут вытесняться",
        kk: "{threads} ағын ({origin}) қолжетімді ядролардан ({usable}) көп: ағындар кезекпен ығыстырылады",
    }
    HINT_USE_THREADS { en: "use resources.threads = {n}", ru: "используйте resources.threads = {n}", kk: "resources.threads = {n} мәнін қолданыңыз" }
    THREADS_SMT_WORST {
        en: "{threads} threads ({origin}) on {shape} is the worst configuration: in Phase 0 all-logical-CPU runs were the slowest on every model (decode about 2x lower than the best), TD-014",
        ru: "потоки ({threads}, {origin}) на {shape} — худшая конфигурация: в Фазе 0 запуски на всех логических CPU были самыми медленными на каждой модели (декодирование примерно в 2 раза медленнее лучшего), TD-014",
        kk: "{shape} үстінде {threads} ағын ({origin}) — ең нашар конфигурация: 0-кезеңде барлық логикалық CPU-дағы іске қосулар әр модельде ең баяу болды (декодтау ең жақсысынан шамамен 2 есе баяу), TD-014",
    }
    THREADS_SMT {
        en: "{threads} threads ({origin}) on {shape} uses SMT siblings: in Phase 0 all-logical-CPU runs were the slowest on every model (decode about 2x lower than the best), TD-014",
        ru: "потоки ({threads}, {origin}) на {shape} занимают SMT-соседей: в Фазе 0 запуски на всех логических CPU были самыми медленными на каждой модели (декодирование примерно в 2 раза медленнее лучшего), TD-014",
        kk: "{shape} үстінде {threads} ағын ({origin}) SMT көршілерін пайдаланады: 0-кезеңде барлық логикалық CPU-дағы іске қосулар әр модельде ең баяу болды (декодтау ең жақсысынан шамамен 2 есе баяу), TD-014",
    }
    HINT_USE_PHYSICAL {
        en: "use resources.threads = {n} (physical cores)",
        ru: "используйте resources.threads = {n} (физические ядра)",
        kk: "resources.threads = {n} мәнін қолданыңыз (физикалық ядролар)",
    }
    THREADS_OK {
        en: "{threads} inference thread(s) ({origin}) on {shape} (TD-014)",
        ru: "потоков инференса: {threads} ({origin}) на {shape} (TD-014)",
        kk: "инференс ағындары: {threads} ({origin}), {shape} (TD-014)",
    }
    RAM_UNKNOWN { en: "RAM could not be detected", ru: "объём RAM определить не удалось", kk: "RAM көлемін анықтау мүмкін болмады" }
    MEMORY_SUMMARY {
        en: "available {available} (host {host}, cgroup limit {limit})",
        ru: "доступно {available} (хост {host}, лимит cgroup {limit})",
        kk: "қолжетімді {available} (хост {host}, cgroup шегі {limit})",
    }
    MEMORY_LOW {
        en: "{summary}: below resources.min_free_ram_mb = {min} MB",
        ru: "{summary}: меньше resources.min_free_ram_mb = {min} МБ",
        kk: "{summary}: resources.min_free_ram_mb = {min} МБ мәнінен аз",
    }
    CGROUP_NONE {
        en: "no cgroup hierarchy detected: container limits may be invisible",
        ru: "иерархия cgroup не обнаружена: ограничения контейнера могут быть не видны",
        kk: "cgroup иерархиясы анықталмады: контейнер шектеулері көрінбеуі мүмкін",
    }
    NOT_APPLICABLE_ON { en: "not applicable on {os}", ru: "неприменимо в {os}", kk: "{os} жүйесінде қолданылмайды" }
    UNKNOWN_RAM { en: "unknown RAM", ru: "неизвестного объёма RAM", kk: "белгісіз RAM" }
    PROFILE_SUMMARY {
        en: "detected {detected} from {basis} and {usable} usable cores; effective {effective}, policy {policy}, RAM budget {budget} MB, context {context} tokens",
        ru: "определён {detected} по {basis} и числу доступных ядер ({usable}); действует {effective}, политика {policy}, бюджет RAM {budget} МБ, контекст {context} ток.",
        kk: "{basis} және {usable} қолжетімді ядро бойынша {detected} анықталды; қолданыстағысы {effective}, саясат {policy}, RAM бюджеті {budget} МБ, контекст {context} токен",
    }
    PROFILE_FALLBACK { en: "{summary} (conservative fallback)", ru: "{summary} (консервативный запасной вариант)", kk: "{summary} (сақтық үшін әдепкі нұсқа)" }
    HINT_SET_PROFILE { en: "set engine.hardware_profile explicitly", ru: "задайте engine.hardware_profile явно", kk: "engine.hardware_profile мәнін нақты орнатыңыз" }
    PROFILE_TOO_LARGE {
        en: "{summary}: engine.hardware_profile is larger than this machine ({detected})",
        ru: "{summary}: engine.hardware_profile больше, чем эта машина ({detected})",
        kk: "{summary}: engine.hardware_profile осы машинадан ({detected}) үлкен",
    }
    PROFILE_BUDGET_EXCEEDS {
        en: "{summary}: the RAM budget exceeds the memory of this process",
        ru: "{summary}: бюджет RAM превышает память этого процесса",
        kk: "{summary}: RAM бюджеті осы процестің жадынан асады",
    }
    HOST_WIDE { en: " (host-wide)", ru: " (по всему хосту)", kk: " (бүкіл хост бойынша)" }
    VISION_ON {
        en: "image input on: images up to {side} px on the long side, {images} per request, {mb} MB each",
        ru: "ввод изображений включён: длинная сторона до {side} пикс., до {images} в запросе, до {mb} МБ каждое",
        kk: "сурет енгізу қосулы: ұзын жағы {side} пиксельге дейін, сұрауда {images} суретке дейін, әрқайсысы {mb} МБ-қа дейін",
    }
    VISION_OFF_CONFIG {
        en: "image input off ([vision] enabled = false)",
        ru: "ввод изображений выключен ([vision] enabled = false)",
        kk: "сурет енгізу өшірулі ([vision] enabled = false)",
    }
    VISION_AUTO_OFF {
        en: "image input off: the engine RAM budget {budget} MB is below {min} MB (a vision projector needs about 0.3–1 GB more)",
        ru: "ввод изображений выключен: бюджет RAM движка {budget} МБ меньше {min} МБ (визуальному проектору нужно ещё около 0,3–1 ГБ)",
        kk: "сурет енгізу өшірулі: қозғалтқыштың RAM бюджеті {budget} МБ, бұл {min} МБ-тан аз (көру проекторына шамамен тағы 0,3–1 ГБ қажет)",
    }
    VISION_FORCED_LOW {
        en: "image input forced on with an engine RAM budget of {budget} MB (below {min} MB): a vision projector needs about 0.3–1 GB more and loads may fail",
        ru: "ввод изображений принудительно включён при бюджете RAM движка {budget} МБ (меньше {min} МБ): визуальному проектору нужно ещё около 0,3–1 ГБ, загрузка может не пройти",
        kk: "сурет енгізу қозғалтқыштың RAM бюджеті {budget} МБ болғанда ({min} МБ-тан аз) мәжбүрлі қосылған: көру проекторына шамамен тағы 0,3–1 ГБ қажет, жүктеу сәтсіз болуы мүмкін",
    }
    HINT_VISION_OFF {
        en: "set [vision] enabled = false (or remove it: auto) on this machine; models still answer text",
        ru: "задайте [vision] enabled = false (или удалите параметр: авто) на этой машине; текстовые ответы останутся",
        kk: "осы машинада [vision] enabled = false орнатыңыз (немесе параметрді алып тастаңыз: авто); мәтіндік жауаптар қалады",
    }
    LOAD_NOISY {
        en: "1-minute load {load}{scope} vs {usable} usable cores: latency and benchmark numbers will be noisy",
        ru: "нагрузка за 1 минуту {load}{scope} (доступно ядер: {usable}): задержки и результаты бенчмарков будут зашумлены",
        kk: "1 минуттық жүктеме {load}{scope}, қолжетімді ядро {usable}: кідірістер мен бенчмарк нәтижелері шулы болады",
    }
    LOAD_OK { en: "1-minute load {load}{scope}", ru: "нагрузка за 1 минуту {load}{scope}", kk: "1 минуттық жүктеме {load}{scope}" }
    LOAD_NA { en: "load average not available", ru: "средняя нагрузка недоступна", kk: "орташа жүктеме қолжетімсіз" }
    GPU_NO_API { en: "no compute API found", ru: "вычислительный API не найден", kk: "есептеу API табылмады" }
    GPU_MISSING {
        en: "resources.device = gpu {index}, but no such GPU is detected",
        ru: "resources.device = gpu {index}, но такой GPU не обнаружен",
        kk: "resources.device = gpu {index}, бірақ мұндай GPU анықталмады",
    }
    HINT_DEVICE_AUTO {
        en: "use resources.device = { kind = \"auto\" } or \"cpu\"",
        ru: "используйте resources.device = { kind = \"auto\" } или \"cpu\"",
        kk: "resources.device = { kind = \"auto\" } немесе \"cpu\" мәнін қолданыңыз",
    }
    GPU_DEVICE_NO_API {
        en: "resources.device = gpu {index} ({name}): no compute API found",
        ru: "resources.device = gpu {index} ({name}): вычислительный API не найден",
        kk: "resources.device = gpu {index} ({name}): есептеу API табылмады",
    }
    GPU_DEVICE {
        en: "resources.device = gpu {index}: {list} (detection, not a support claim)",
        ru: "resources.device = gpu {index}: {list} (обнаружение, не заявление о поддержке)",
        kk: "resources.device = gpu {index}: {list} (тек анықтау, қолдау туралы мәлімдеме емес)",
    }
    GPU_NONE { en: "no GPU detected: CPU inference", ru: "GPU не обнаружен: инференс на CPU", kk: "GPU анықталмады: инференс CPU-да" }
    GPU_LIST {
        en: "{list} (detection, not a support claim)",
        ru: "{list} (обнаружение, не заявление о поддержке)",
        kk: "{list} (тек анықтау, қолдау туралы мәлімдеме емес)",
    }
    DIR_RELATIVE {
        en: "{dir} is relative to the working directory",
        ru: "{dir} задан относительно рабочего каталога",
        kk: "{dir} жұмыс каталогына қатысты берілген",
    }
    HINT_ABSOLUTE_DATA_DIR {
        en: "set engine.data_dir to an absolute path",
        ru: "задайте engine.data_dir абсолютным путём",
        kk: "engine.data_dir мәнін абсолют жол етіп орнатыңыз",
    }
    DIR_WRITABLE { en: "{dir} is writable", ru: "{dir} доступен для записи", kk: "{dir} каталогына жазуға болады" }
    DIR_NOT_WRITABLE { en: "{dir} is not writable: {error}", ru: "{dir} недоступен для записи: {error}", kk: "{dir} каталогына жазу мүмкін емес: {error}" }
    DIR_NOT_DIR { en: "{dir} exists but is not a directory", ru: "{dir} существует, но это не каталог", kk: "{dir} бар, бірақ ол каталог емес" }
    DIR_WILL_CREATE {
        en: "{dir} does not exist yet; it will be created ({parent} is writable)",
        ru: "{dir} ещё не существует; он будет создан ({parent} доступен для записи)",
        kk: "{dir} әлі жоқ; ол жасалады ({parent} каталогына жазуға болады)",
    }
    DIR_CANNOT_CREATE {
        en: "{dir} cannot be created: {parent} is not writable ({error})",
        ru: "{dir} нельзя создать: {parent} недоступен для записи ({error})",
        kk: "{dir} жасау мүмкін емес: {parent} каталогына жазу мүмкін емес ({error})",
    }
    DIR_NO_PARENT {
        en: "{dir} has no existing parent directory",
        ru: "у {dir} нет существующего родительского каталога",
        kk: "{dir} үшін бар ата-аналық каталог жоқ",
    }
    RUNTIME_NO_SERVER { en: "{dir} contains no llama-server", ru: "в {dir} нет llama-server", kk: "{dir} ішінде llama-server жоқ" }
    RUNTIME_NO_DIR { en: "{dir} does not exist", ru: "{dir} не существует", kk: "{dir} жоқ" }
    HINT_RUNTIME {
        en: "run `./deploy.sh runtime`, unpack llama.cpp b12859 here or set inference.runtime_dir",
        ru: "выполните `./deploy.sh runtime`, распакуйте сюда llama.cpp b12859 или задайте inference.runtime_dir",
        kk: "`./deploy.sh runtime` іске қосыңыз, llama.cpp b12859 нұсқасын осында шешіңіз немесе inference.runtime_dir орнатыңыз",
    }
    RUNTIME_NOT_EXEC {
        en: "llama-server found but not executable: {list}",
        ru: "llama-server найден, но не исполняемый: {list}",
        kk: "llama-server табылды, бірақ орындалмайды: {list}",
    }
    RUNTIME_FOUND { en: "llama-server found: {list}", ru: "llama-server найден: {list}", kk: "llama-server табылды: {list}" }
}
