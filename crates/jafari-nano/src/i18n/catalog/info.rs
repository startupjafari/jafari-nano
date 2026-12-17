//! `info`, `version`, `hardware`.

crate::messages! {
    PLATFORM { en: "platform", ru: "платформа", kk: "платформа" }
    CONFIG { en: "config", ru: "конфигурация", kk: "конфигурация" }
    DATA_DIR { en: "data dir", ru: "каталог данных", kk: "деректер каталогы" }
    MODEL { en: "model", ru: "модель", kk: "модель" }
    CORES { en: "cores", ru: "ядра", kk: "ядролар" }
    CORES_LINE {
        en: "{physical} physical / {allowed} allowed / {logical} logical, usable {usable}",
        ru: "{physical} физ. / {allowed} разрешено / {logical} логич., доступно {usable}",
        kk: "{physical} физ. / {allowed} рұқсат етілген / {logical} логик., қолжетімді {usable}",
    }
    INFERENCE_THREADS { en: "inference threads", ru: "потоки инференса", kk: "инференс ағындары" }
    THREADS_PHYSICAL { en: "{n} (physical cores, TD-014)", ru: "{n} (физические ядра, TD-014)", kk: "{n} (физикалық ядролар, TD-014)" }
    NONE_DETECTED { en: "none detected", ru: "не обнаружено", kk: "анықталмады" }
    SECTION_MEMORY { en: "Memory", ru: "Память", kk: "Жад" }
    HOST { en: "host", ru: "хост", kk: "хост" }
    CGROUP_LIMIT { en: "cgroup limit", ru: "лимит cgroup", kk: "cgroup шегі" }
    AVAILABLE_NOW { en: "available now", ru: "доступно сейчас", kk: "қазір қолжетімді" }
    SECTION_PROFILE { en: "Profile", ru: "Профиль", kk: "Профиль" }
    HW_DETECTED { en: "hardware (detected)", ru: "оборудование (обнаружено)", kk: "жабдық (анықталған)" }
    HW_EFFECTIVE { en: "hardware (effective)", ru: "оборудование (действует)", kk: "жабдық (қолданыстағы)" }
    RESOURCE_POLICY { en: "resource policy", ru: "политика ресурсов", kk: "ресурс саясаты" }
    RAM_BUDGET { en: "RAM budget", ru: "бюджет RAM", kk: "RAM бюджеті" }
    MAX_CONTEXT { en: "max context", ru: "макс. контекст", kk: "ең үлкен контекст" }
    PARALLEL_INFERENCE { en: "parallel inference", ru: "параллельный инференс", kk: "параллель инференс" }
    DETECTED { en: "detected", ru: "обнаружено", kk: "анықталды" }
    GPU_NONE { en: "none (CPU only)", ru: "нет (только CPU)", kk: "жоқ (тек CPU)" }
    SECTION_NOT_DETECTED_PLATFORM { en: "Not detected on this platform", ru: "Не определено на этой платформе", kk: "Бұл платформада анықталмады" }
    PLATFORM_KERNEL { en: ", kernel {kernel}", ru: ", ядро {kernel}", kk: ", ядро {kernel}" }
    PLATFORM_CONTAINER { en: ", container: {name}", ru: ", контейнер: {name}", kk: ", контейнер: {name}" }

    // hardware
    SECTION_PLATFORM { en: "Platform", ru: "Платформа", kk: "Платформа" }
    SYSTEM { en: "system", ru: "система", kk: "жүйе" }
    ARCH { en: "arch", ru: "архитектура", kk: "архитектура" }
    LOGICAL_HOST { en: "logical CPUs (host)", ru: "логические CPU (хост)", kk: "логикалық CPU (хост)" }
    ALLOWED_CPUS { en: "allowed CPUs", ru: "разрешённые CPU", kk: "рұқсат етілген CPU" }
    PHYSICAL_CORES { en: "physical cores", ru: "физические ядра", kk: "физикалық ядролар" }
    PHYSICAL_VIA { en: "{n} (via {method})", ru: "{n} (метод: {method})", kk: "{n} (әдіс: {method})" }
    PHYSICAL_VIA_SMT {
        en: "{n} (via {method}, SMT siblings in the set)",
        ru: "{n} (метод: {method}, в наборе есть SMT-соседи)",
        kk: "{n} (әдіс: {method}, жиында SMT көршілері бар)",
    }
    CPU_QUOTA { en: "CPU quota", ru: "квота CPU", kk: "CPU квотасы" }
    USABLE_CORES { en: "usable cores", ru: "доступные ядра", kk: "қолжетімді ядролар" }
    DEFAULT_THREADS { en: "default threads", ru: "потоки по умолчанию", kk: "әдепкі ағындар" }
    LOAD_1M { en: "load (1 min)", ru: "нагрузка (1 мин)", kk: "жүктеме (1 мин)" }
    HOST_TOTAL { en: "host total", ru: "всего на хосте", kk: "хосттағы барлығы" }
    LIMIT_CGROUP { en: "limit (cgroup)", ru: "лимит (cgroup)", kk: "шек (cgroup)" }
    HARDWARE_PROFILE { en: "hardware profile", ru: "профиль оборудования", kk: "жабдық профилі" }
    PATH { en: "path", ru: "путь", kk: "жол" }
    CPUSET_EFFECTIVE { en: "cpuset (effective)", ru: "cpuset (действует)", kk: "cpuset (қолданыстағы)" }
    NOT_DETECTED { en: "  not detected", ru: "  не обнаружено", kk: "  анықталмады" }
    GPU_NONE_DETECTED { en: "  none detected (CPU only)", ru: "  не обнаружено (только CPU)", kk: "  анықталмады (тек CPU)" }
    GPU_LINE {
        en: "{name} [{vendor}] VRAM {total} free {free} apis: {apis}",
        ru: "{name} [{vendor}] VRAM {total}, свободно {free}, API: {apis}",
        kk: "{name} [{vendor}] VRAM {total}, бос {free}, API: {apis}",
    }
    GPU_NO_API { en: "none found", ru: "не найдены", kk: "табылмады" }
    GPU_DISCLAIMER {
        en: "  (detection only: a GPU listed here is not a support claim)",
        ru: "  (только обнаружение: GPU в этом списке не означает его поддержку)",
        kk: "  (тек анықтау: мұндағы GPU оған қолдау бар дегенді білдірмейді)",
    }
    SECTION_NOT_DETECTED { en: "Not detected", ru: "Не определено", kk: "Анықталмады" }
    SECTION_NOTES { en: "Notes", ru: "Примечания", kk: "Ескертпелер" }
    WATCH_LINE {
        en: "t={t}ms rss={rss} peak={peak} cpu={cpu} cgroup.current={current} cgroup.peak={cpeak}",
        ru: "t={t}мс rss={rss} пик={peak} cpu={cpu} cgroup.current={current} cgroup.peak={cpeak}",
        kk: "t={t}мс rss={rss} шың={peak} cpu={cpu} cgroup.current={current} cgroup.peak={cpeak}",
    }

    // hardware analyze / recommend
    TOTAL { en: "total", ru: "всего", kk: "барлығы" }
    AVAILABLE { en: "available", ru: "доступно", kk: "қолжетімді" }
    EFFECTIVE { en: "effective", ru: "действует", kk: "қолданыстағы" }
    PHYS_LOGICAL { en: "{physical} physical / {logical} logical", ru: "{physical} физ. / {logical} логич.", kk: "{physical} физ. / {logical} логик." }
    BANDWIDTH { en: "bandwidth (read)", ru: "пропускная способность (чтение)", kk: "өткізу қабілеті (оқу)" }
    GBPS_MEASURED { en: "{value} GB/s measured", ru: "{value} ГБ/с (измерено)", kk: "{value} ГБ/с (өлшенген)" }
    SECTION_STORAGE { en: "storage", ru: "накопители", kk: "жинақтағыштар" }
    READ_TEST { en: "read test {dir}", ru: "тест чтения {dir}", kk: "оқу тесті {dir}" }
    MBPS { en: "{value} MB/s", ru: "{value} МБ/с", kk: "{value} МБ/с" }
    FULL_REPORT { en: "full report: --json", ru: "полный отчёт: --json", kk: "толық есеп: --json" }
    FIT { en: "fit", ru: "размещение", kk: "сыюы" }
    THREADS { en: "threads", ru: "потоки", kk: "ағындар" }
    CONTEXT { en: "context", ru: "контекст", kk: "контекст" }
    MAX_CONTEXT_FITS { en: "max context that fits", ru: "макс. помещающийся контекст", kk: "сыятын ең үлкен контекст" }
    PARALLEL_REQUESTS { en: "parallel requests", ru: "параллельные запросы", kk: "параллель сұраулар" }
}
