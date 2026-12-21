//! Unit conversion with exact rational factors (all definitions are exact by statute:
//! 1 in = 0.0254 m, 1 lb = 0.45359237 kg, 1 US gal = 3.785411784 L, ...).
//!
//! Dimensions: length, mass, volume, temperature (affine), area, speed, data size, time.
//! Ambiguous units are refused: bare "gallon"/"pint"/"fl oz"/"cup"/"ton", month/year,
//! lowercase `mb`/`kb`/`gb` (bit or byte?), bare "градусов", `EST`-like symbols.
//! `KB/MB/GB/TB` are decimal SI multiples (1 MB = 10^6 B); `KiB/MiB/GiB/TiB` are binary.
//! Results are always exact: a terminating decimal, `p/q = 16.(6)` for short periods, or
//! `p/q = 3.106855961…` (exact fraction plus a truncated expansion); a requested precision
//! ("с точностью до 2 знаков") rounds half away from zero.

use crate::common::{AlgoResult, Answer, Input, Lang, Module, NotApplicable, na, refuse};
use crate::num::{self, Q, Scan};
use crate::pattern::Pattern;
use crate::words;
use num_traits::Signed;
use std::collections::HashMap;
use std::sync::LazyLock;

const M: Module = Module::Units;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dim {
    Length,
    Mass,
    Volume,
    Temperature,
    Area,
    Speed,
    Data,
    Time,
}

impl Dim {
    fn name(self, lang: Lang) -> &'static str {
        use Dim::*;
        match (self, lang) {
            (Length, Lang::Ru) => "длина",
            (Mass, Lang::Ru) => "масса",
            (Volume, Lang::Ru) => "объём",
            (Temperature, Lang::Ru) => "температура",
            (Area, Lang::Ru) => "площадь",
            (Speed, Lang::Ru) => "скорость",
            (Data, Lang::Ru) => "объём данных",
            (Time, Lang::Ru) => "время",
            (Length, Lang::En) => "length",
            (Mass, Lang::En) => "mass",
            (Volume, Lang::En) => "volume",
            (Temperature, Lang::En) => "temperature",
            (Area, Lang::En) => "area",
            (Speed, Lang::En) => "speed",
            (Data, Lang::En) => "data size",
            (Time, Lang::En) => "time",
        }
    }
}

/// (id, dimension, factor to the base unit, offset (temperature), RU symbol, EN symbol,
/// folded word forms `|`-separated (multiword forms use spaces), case-sensitive symbols).
type Def = (&'static str, Dim, &'static str, &'static str, &'static str, &'static str, &'static str, &'static str);

const DEFS: &[Def] = &[
    // Length, base metre.
    (
        "mm",
        Dim::Length,
        "0.001",
        "0",
        "мм",
        "mm",
        "мм|миллиметр|миллиметра|миллиметров|миллиметры|миллиметре|mm|millimeter|millimeters|millimetre|millimetres",
        "",
    ),
    (
        "cm",
        Dim::Length,
        "0.01",
        "0",
        "см",
        "cm",
        "см|сантиметр|сантиметра|сантиметров|сантиметры|сантиметре|cm|centimeter|centimeters|centimetre|centimetres",
        "",
    ),
    (
        "dm",
        Dim::Length,
        "0.1",
        "0",
        "дм",
        "dm",
        "дм|дециметр|дециметра|дециметров|дециметры|дециметре|dm|decimeter|decimeters|decimetre|decimetres",
        "",
    ),
    ("m", Dim::Length, "1", "0", "м", "m", "м|метр|метра|метров|метры|метре|m|meter|meters|metre|metres", ""),
    (
        "km",
        Dim::Length,
        "1000",
        "0",
        "км",
        "km",
        "км|километр|километра|километров|километры|километре|km|kilometer|kilometers|kilometre|kilometres",
        "",
    ),
    ("in", Dim::Length, "0.0254", "0", "in", "in", "дюйм|дюйма|дюймов|дюймы|дюйме|inch|inches", ""),
    ("ft", Dim::Length, "0.3048", "0", "ft", "ft", "фут|фута|футов|футы|футе|ft|foot|feet", ""),
    ("yd", Dim::Length, "0.9144", "0", "yd", "yd", "ярд|ярда|ярдов|ярды|ярде|yd|yard|yards", ""),
    ("mi", Dim::Length, "1609.344", "0", "mi", "mi", "миля|мили|миль|милю|миле|mi|mile|miles", ""),
    (
        "nmi",
        Dim::Length,
        "1852",
        "0",
        "nmi",
        "nmi",
        "морская миля|морские мили|морских миль|морской мили|морскую милю|nmi|nautical mile|nautical miles",
        "",
    ),
    // Mass, base kilogram.
    (
        "mg",
        Dim::Mass,
        "0.000001",
        "0",
        "мг",
        "mg",
        "мг|миллиграмм|миллиграмма|миллиграммов|миллиграммы|миллиграмме|mg|milligram|milligrams",
        "",
    ),
    ("g", Dim::Mass, "0.001", "0", "г", "g", "г|гр|грамм|грамма|граммов|граммы|грамме|g|gram|grams|gramme|grammes", ""),
    (
        "kg",
        Dim::Mass,
        "1",
        "0",
        "кг",
        "kg",
        "кг|килограмм|килограмма|килограммов|килограммы|килограмме|kg|kilogram|kilograms|kilogramme|kilogrammes",
        "",
    ),
    ("t", Dim::Mass, "1000", "0", "т", "t", "т|тонна|тонны|тонн|тонну|тонне|tonne|tonnes|metric ton|metric tons", ""),
    ("q", Dim::Mass, "100", "0", "ц", "q", "ц|центнер|центнера|центнеров|центнеры|центнере", ""),
    ("lb", Dim::Mass, "0.45359237", "0", "lb", "lb", "фунт|фунта|фунтов|фунты|фунте|lb|lbs|pound|pounds", ""),
    ("oz", Dim::Mass, "0.028349523125", "0", "oz", "oz", "унция|унции|унций|унцию|oz|ounce|ounces", ""),
    ("st", Dim::Mass, "6.35029318", "0", "st", "st", "стоун|стоуна|стоунов|стоуне|stone|stones", ""),
    // Volume, base litre.
    (
        "ml",
        Dim::Volume,
        "0.001",
        "0",
        "мл",
        "mL",
        "мл|миллилитр|миллилитра|миллилитров|миллилитры|миллилитре|ml|milliliter|milliliters|millilitre|millilitres",
        "",
    ),
    (
        "cl",
        Dim::Volume,
        "0.01",
        "0",
        "сл",
        "cL",
        "cl|centiliter|centiliters|centilitre|centilitres|сантилитр|сантилитра|сантилитров",
        "",
    ),
    (
        "dl",
        Dim::Volume,
        "0.1",
        "0",
        "дл",
        "dL",
        "dl|deciliter|deciliters|decilitre|decilitres|децилитр|децилитра|децилитров",
        "",
    ),
    ("l", Dim::Volume, "1", "0", "л", "L", "л|литр|литра|литров|литры|литре|l|liter|liters|litre|litres", ""),
    (
        "m3",
        Dim::Volume,
        "1000",
        "0",
        "м³",
        "m³",
        "м³|м3|куб м|куб. м|кубометр|кубометра|кубометров|кубометры|кубический метр|кубических метров|кубического метра|кубические метры|m³|m3|cubic meter|cubic meters|cubic metre|cubic metres",
        "",
    ),
    (
        "cm3",
        Dim::Volume,
        "0.001",
        "0",
        "см³",
        "cm³",
        "см³|см3|куб см|кубический сантиметр|кубических сантиметров|кубического сантиметра|cm³|cm3|cc|cubic centimeter|cubic centimeters|cubic centimetre|cubic centimetres",
        "",
    ),
    (
        "galus",
        Dim::Volume,
        "3.785411784",
        "0",
        "US gal",
        "US gal",
        "us gallon|us gallons|us gal|американский галлон|американских галлонов|американского галлона|американских галлона|американские галлоны|галлон сша|галлоны сша|галлонов сша|галлона сша",
        "",
    ),
    (
        "galuk",
        Dim::Volume,
        "4.54609",
        "0",
        "imp gal",
        "imp gal",
        "imperial gallon|imperial gallons|uk gallon|uk gallons|imp gal|британский галлон|британских галлонов|британского галлона|британские галлоны|имперский галлон|имперские галлоны|имперских галлонов|английский галлон|английских галлонов",
        "",
    ),
    (
        "flozus",
        Dim::Volume,
        "0.0295735295625",
        "0",
        "US fl oz",
        "US fl oz",
        "us fl oz|us fluid ounce|us fluid ounces",
        "",
    ),
    (
        "flozuk",
        Dim::Volume,
        "0.0284130625",
        "0",
        "imp fl oz",
        "imp fl oz",
        "imperial fl oz|uk fl oz|imperial fluid ounce|imperial fluid ounces|uk fluid ounce|uk fluid ounces",
        "",
    ),
    ("ptus", Dim::Volume, "0.473176473", "0", "US pt", "US pt", "us pint|us pints", ""),
    ("ptuk", Dim::Volume, "0.56826125", "0", "imp pt", "imp pt", "imperial pint|imperial pints|uk pint|uk pints", ""),
    // Temperature, base kelvin: K = v·factor + offset.
    (
        "c",
        Dim::Temperature,
        "1",
        "273.15",
        "°C",
        "°C",
        "°c|°с|℃|градус цельсия|градуса цельсия|градусов цельсия|градусы цельсия|градусах цельсия|градус по цельсию|градуса по цельсию|градусов по цельсию|по цельсию|цельсия|цельсий|цельсию|celsius|degree celsius|degrees celsius|degrees c|deg c",
        "C",
    ),
    (
        "f",
        Dim::Temperature,
        "5/9",
        "45967/180",
        "°F",
        "°F",
        "°f|℉|градус фаренгейта|градуса фаренгейта|градусов фаренгейта|градусы фаренгейта|градусах фаренгейта|градус по фаренгейту|градуса по фаренгейту|градусов по фаренгейту|по фаренгейту|фаренгейт|фаренгейта|фаренгейту|fahrenheit|degree fahrenheit|degrees fahrenheit|degrees f|deg f",
        "F",
    ),
    ("k", Dim::Temperature, "1", "0", "K", "K", "кельвин|кельвина|кельвинов|кельвины|кельвинах|kelvin|kelvins|°k", "K"),
    // Area, base square metre.
    (
        "mm2",
        Dim::Area,
        "0.000001",
        "0",
        "мм²",
        "mm²",
        "мм²|мм2|кв мм|кв. мм|квадратный миллиметр|квадратных миллиметров|квадратного миллиметра|mm²|mm2|sq mm|square millimeter|square millimeters|square millimetre|square millimetres",
        "",
    ),
    (
        "cm2",
        Dim::Area,
        "0.0001",
        "0",
        "см²",
        "cm²",
        "см²|см2|кв см|кв. см|квадратный сантиметр|квадратных сантиметров|квадратного сантиметра|квадратные сантиметры|cm²|cm2|sq cm|square centimeter|square centimeters|square centimetre|square centimetres",
        "",
    ),
    (
        "dm2",
        Dim::Area,
        "0.01",
        "0",
        "дм²",
        "dm²",
        "дм²|дм2|кв дм|квадратный дециметр|квадратных дециметров|квадратного дециметра|dm²|dm2",
        "",
    ),
    (
        "m2",
        Dim::Area,
        "1",
        "0",
        "м²",
        "m²",
        "м²|м2|кв м|кв.м|кв. м|квадратный метр|квадратных метров|квадратного метра|квадратные метры|квадратном метре|m²|m2|sq m|sqm|square meter|square meters|square metre|square metres",
        "",
    ),
    (
        "km2",
        Dim::Area,
        "1000000",
        "0",
        "км²",
        "km²",
        "км²|км2|кв км|кв. км|квадратный километр|квадратных километров|квадратного километра|квадратные километры|km²|km2|sq km|square kilometer|square kilometers|square kilometre|square kilometres",
        "",
    ),
    ("ha", Dim::Area, "10000", "0", "га", "ha", "га|гектар|гектара|гектаров|гектары|гектаре|ha|hectare|hectares", ""),
    ("ar", Dim::Area, "100", "0", "а", "a", "сотка|сотки|соток|сотку|сотке|ар|ара|аров|ares", ""),
    (
        "in2",
        Dim::Area,
        "0.00064516",
        "0",
        "in²",
        "in²",
        "in²|in2|sq in|square inch|square inches|квадратный дюйм|квадратных дюймов|квадратного дюйма",
        "",
    ),
    (
        "ft2",
        Dim::Area,
        "0.09290304",
        "0",
        "ft²",
        "ft²",
        "ft²|ft2|sq ft|square foot|square feet|квадратный фут|квадратных футов|квадратного фута",
        "",
    ),
    (
        "yd2",
        Dim::Area,
        "0.83612736",
        "0",
        "yd²",
        "yd²",
        "yd²|yd2|sq yd|square yard|square yards|квадратный ярд|квадратных ярдов|квадратного ярда",
        "",
    ),
    ("acre", Dim::Area, "4046.8564224", "0", "acre", "acre", "акр|акра|акров|акры|акре|acre|acres", ""),
    (
        "mi2",
        Dim::Area,
        "2589988.110336",
        "0",
        "mi²",
        "mi²",
        "mi²|mi2|sq mi|square mile|square miles|квадратная миля|квадратных миль|квадратной мили|квадратные мили",
        "",
    ),
    // Speed, base metre per second.
    (
        "kmh",
        Dim::Speed,
        "5/18",
        "0",
        "км/ч",
        "km/h",
        "км/ч|км/час|километров в час|километра в час|километр в час|километры в час|km/h|kmh|kph|km per hour|kilometers per hour|kilometres per hour|kilometer per hour|kilometre per hour",
        "",
    ),
    (
        "mps",
        Dim::Speed,
        "1",
        "0",
        "м/с",
        "m/s",
        "м/с|м/сек|метров в секунду|метра в секунду|метр в секунду|метры в секунду|m/s|mps|meters per second|metres per second|meter per second|metre per second",
        "",
    ),
    (
        "mph",
        Dim::Speed,
        "0.44704",
        "0",
        "mph",
        "mph",
        "mph|miles per hour|mile per hour|миль в час|мили в час|миля в час|ми/ч",
        "",
    ),
    ("kn", Dim::Speed, "463/900", "0", "kn", "kn", "узел|узла|узлов|узлы|knot|knots|kn|kt", ""),
    ("fps", Dim::Speed, "0.3048", "0", "ft/s", "ft/s", "ft/s|feet per second|foot per second|футов в секунду", ""),
    // Data, base bit.
    ("bit", Dim::Data, "1", "0", "бит", "bit", "бит|бита|битов|биты|bit|bits", ""),
    ("byte", Dim::Data, "8", "0", "Б", "B", "байт|байта|байтов|байты|байте|byte|bytes", "Б|B"),
    (
        "kb",
        Dim::Data,
        "8000",
        "0",
        "КБ",
        "kB",
        "килобайт|килобайта|килобайтов|килобайты|килобайте|kilobyte|kilobytes",
        "КБ|кБ|Кбайт|кбайт|KB|kB",
    ),
    (
        "kib",
        Dim::Data,
        "8192",
        "0",
        "КиБ",
        "KiB",
        "кибибайт|кибибайта|кибибайтов|кибибайте|kibibyte|kibibytes",
        "КиБ|KiB",
    ),
    (
        "mb",
        Dim::Data,
        "8000000",
        "0",
        "МБ",
        "MB",
        "мегабайт|мегабайта|мегабайтов|мегабайты|мегабайте|megabyte|megabytes",
        "МБ|Мбайт|MB",
    ),
    (
        "mib",
        Dim::Data,
        "8388608",
        "0",
        "МиБ",
        "MiB",
        "мебибайт|мебибайта|мебибайтов|мебибайте|mebibyte|mebibytes",
        "МиБ|MiB",
    ),
    (
        "gb",
        Dim::Data,
        "8000000000",
        "0",
        "ГБ",
        "GB",
        "гигабайт|гигабайта|гигабайтов|гигабайты|гигабайте|gigabyte|gigabytes",
        "ГБ|Гбайт|GB",
    ),
    (
        "gib",
        Dim::Data,
        "8589934592",
        "0",
        "ГиБ",
        "GiB",
        "гибибайт|гибибайта|гибибайтов|гибибайте|gibibyte|gibibytes",
        "ГиБ|GiB",
    ),
    (
        "tb",
        Dim::Data,
        "8000000000000",
        "0",
        "ТБ",
        "TB",
        "терабайт|терабайта|терабайтов|терабайты|терабайте|terabyte|terabytes",
        "ТБ|Тбайт|TB",
    ),
    (
        "tib",
        Dim::Data,
        "8796093022208",
        "0",
        "ТиБ",
        "TiB",
        "тебибайт|тебибайта|тебибайтов|тебибайте|tebibyte|tebibytes",
        "ТиБ|TiB",
    ),
    (
        "kbit",
        Dim::Data,
        "1000",
        "0",
        "Кбит",
        "kbit",
        "килобит|килобита|килобитов|кбит|kbit|kilobit|kilobits",
        "Кбит|Kbit",
    ),
    (
        "mbit",
        Dim::Data,
        "1000000",
        "0",
        "Мбит",
        "Mbit",
        "мегабит|мегабита|мегабитов|мегабиты|мбит|mbit|megabit|megabits",
        "Мбит|Mbit|Mb",
    ),
    (
        "gbit",
        Dim::Data,
        "1000000000",
        "0",
        "Гбит",
        "Gbit",
        "гигабит|гигабита|гигабитов|гигабиты|гбит|gbit|gigabit|gigabits",
        "Гбит|Gbit|Gb",
    ),
    // Time, base second (a day is 86 400 s; no leap seconds).
    (
        "ms",
        Dim::Time,
        "0.001",
        "0",
        "мс",
        "ms",
        "мс|миллисекунда|миллисекунды|миллисекунд|миллисекунду|ms|millisecond|milliseconds",
        "",
    ),
    ("s", Dim::Time, "1", "0", "с", "s", "сек|секунда|секунды|секунд|секунду|секунде|s|sec|secs|second|seconds", ""),
    ("min", Dim::Time, "60", "0", "мин", "min", "мин|минута|минуты|минут|минуту|минуте|min|mins|minute|minutes", ""),
    ("h", Dim::Time, "3600", "0", "ч", "h", "ч|час|часа|часов|часы|часе|h|hr|hrs|hour|hours", ""),
    ("day", Dim::Time, "86400", "0", "сут", "d", "сут|сутки|суток|сутках|день|дня|дней|дне|day|days", ""),
    ("week", Dim::Time, "604800", "0", "нед", "wk", "нед|неделя|недели|недель|неделю|неделе|wk|week|weeks", ""),
];

/// Words that look like units but are ambiguous.
const AMBIGUOUS: &[&str] = &[
    "галлон",
    "галлона",
    "галлонов",
    "галлоны",
    "gallon",
    "gallons",
    "gal",
    "пинта",
    "пинты",
    "пинт",
    "pint",
    "pints",
    "fl oz",
    "fluid ounce",
    "fluid ounces",
    "кварта",
    "quart",
    "quarts",
    "cup",
    "cups",
    "чашка",
    "чашки",
    "стакан",
    "стакана",
    "стаканов",
    "ton",
    "tons",
    "месяц",
    "месяца",
    "месяцев",
    "месяце",
    "год",
    "года",
    "лет",
    "году",
    "month",
    "months",
    "year",
    "years",
    "градус",
    "градуса",
    "градусов",
    "градусы",
    "degree",
    "degrees",
    "мб",
    "кб",
    "гб",
    "тб",
    "mb",
    "kb",
    "gb",
    "tb",
    "баррель",
    "barrel",
    "barrels",
    "°",
];

struct Unit {
    id: &'static str,
    dim: Dim,
    factor: Q,
    offset: Q,
    sym_ru: &'static str,
    sym_en: &'static str,
}

struct Tables {
    units: HashMap<&'static str, Unit>,
    /// Folded multiword/single forms → unit id, longest first.
    phrases: Vec<(Vec<&'static str>, &'static str)>,
    /// Case-sensitive symbols → unit id.
    case_syms: HashMap<&'static str, &'static str>,
}

fn parse_q(s: &str) -> Q {
    match s.split_once('/') {
        Some((a, b)) => num::parse_plain(a).unwrap_or_default() / num::parse_plain(b).unwrap_or_else(|| num::int(1)),
        None => num::parse_plain(s).unwrap_or_default(),
    }
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let mut units = HashMap::new();
    let mut phrases = Vec::new();
    let mut case_syms = HashMap::new();
    for &(id, dim, factor, offset, sym_ru, sym_en, forms, syms) in DEFS {
        units.insert(id, Unit { id, dim, factor: parse_q(factor), offset: parse_q(offset), sym_ru, sym_en });
        for f in forms.split('|') {
            phrases.push((f.split(' ').collect::<Vec<_>>(), id));
            // Plural oblique cases ("в 90 дюймах", "милями", "к часам") from the genitive
            // plural of single-word Russian forms.
            if !f.contains(' ') && f.chars().count() > 3 && f.chars().all(|c| ('а'..='я').contains(&c)) {
                let stem = if let Some(st) = f.strip_suffix("ов") {
                    Some((st.to_string(), "а"))
                } else if let Some(st) = f.strip_suffix("ий") {
                    Some((format!("{st}и"), "я"))
                } else if let Some(st) = f.strip_suffix('ь') {
                    Some((st.to_string(), "я"))
                } else if ["минут", "секунд", "тонн"].contains(&f) {
                    Some((f.to_string(), "а"))
                } else {
                    None
                };
                if let Some((st, v)) = stem {
                    for end in ["х", "ми", "м"] {
                        let form: &'static str = Box::leak(format!("{st}{v}{end}").into_boxed_str());
                        if !forms.split('|').any(|x| x == form) {
                            phrases.push((vec![form], id));
                        }
                    }
                }
            }
        }
        for s in syms.split('|').filter(|s| !s.is_empty()) {
            case_syms.insert(s, id);
        }
    }
    phrases.sort_by_key(|(p, _)| std::cmp::Reverse(p.len()));
    Tables { units, phrases, case_syms }
});

#[derive(Debug, Clone)]
enum U {
    Num(Q),
    Unit(&'static str),
    Ambig(String),
    Word(String),
}

#[derive(Debug, Clone)]
enum Cap {
    Q(Q),
    Unit(&'static str),
    Ambig(String),
}

static PATTERNS: LazyLock<Vec<Pattern>> = LazyLock::new(|| {
    let p = Pattern::new;
    vec![
        p(
            "conv",
            "[переведи|перевести|переведите|конвертируй|сконвертируй|преобразуй|convert|сколько будет|what is|how much is] [скорость|расстояние|длину|массу|вес|температуру|объем|площадь|a speed of|the speed of|a distance of|the distance of|a length of|a mass of|a weight of|a temperature of|the temperature of|a volume of|an area of|speed|distance|temperature] {q} {unit} (в|во|to|in|into) {unit}",
        ),
        p("conv", "{q} {unit} (=|равно|равны) [?|сколько] [в|во] {unit}"),
        p("conv", "{q} {unit} [это] сколько [это] [будет] (в|во) {unit}"),
        p("conv", "{q} {unit} это сколько {unit}"),
        p("conv", "{q} {unit} (is|are|equals) how many {unit}"),
        p("conv", "(express|convert) {q} {unit} in {unit}"),
        p("inv", "сколько {unit} (в|во|составляет|составят|содержится в|содержат|будет в) {q} {unit}"),
        p("inv", "how many {unit} (are in|in|are there in|is|are|make|make up) {q} {unit}"),
        p("inv2", "сколько {unit} (в|во|составляет|составят|будет в) {q} {unit} [и] {q} {unit}"),
        p("inv2", "how many {unit} (are in|in|are there in|is|are|make|make up) {q} {unit} [and] {q} {unit}"),
        p(
            "conv2",
            "[переведи|перевести|переведите|конвертируй|сконвертируй|преобразуй|convert|сколько будет|what is|how much is] {q} {unit} [и|and] {q} {unit} (в|во|to|in|into) {unit}",
        ),
        p("inv1", "сколько {unit} (в|во) [одном|одной|одних] {unit}"),
        p("inv1", "how many {unit} (are in|in|are there in|make|make up|make a|make an|make one) [a|an|one] {unit}"),
    ]
});

/// The supported phrasings (documentation, Router).
pub fn grammar() -> Vec<(&'static str, &'static str)> {
    PATTERNS.iter().map(|p| (p.id, p.src)).collect()
}

fn word(t: &U) -> Option<&str> {
    match t {
        U::Word(w) => Some(w.as_str()),
        _ => None,
    }
}

pub fn solve(input: &Input<'_>) -> AlgoResult {
    let text = input.text.trim();
    if text.len() > 300 {
        return Err(na("too long for a unit conversion"));
    }
    let stripped = strip_factor_notes(text, input)?;
    let toks = tokenize(&stripped, input)?;
    if !toks.iter().any(|t| matches!(t, U::Unit(_) | U::Ambig(_)) || matches!(t, U::Word(w) if w == "in")) {
        return Err(na("no units"));
    }
    let (toks, places) = precision_suffix(toks);
    for p in PATTERNS.iter() {
        let Some(caps) = p.matches(&toks, &word, &slot) else {
            continue;
        };
        if let Some(r) = caps.iter().find_map(|(_, c)| if let Cap::Ambig(r) = c { Some(r.clone()) } else { None }) {
            return Err(refuse(r));
        }
        let qs: Vec<Q> =
            caps.iter().filter_map(|(_, c)| if let Cap::Q(q) = c { Some(q.clone()) } else { None }).collect();
        let us: Vec<&str> =
            caps.iter().filter_map(|(_, c)| if let Cap::Unit(u) = c { Some(*u) } else { None }).collect();
        let (value, from, to) = match p.id {
            "conv" => (qs[0].clone(), us[0], us[1]),
            "inv" => (qs[0].clone(), us[1], us[0]),
            "inv2" | "conv2" => {
                // "6 ч 4 мин", "5 ft 11 in": a larger unit then a smaller one of the same
                // dimension, the second part below one first unit; expressed in the second.
                let (a, b, to) = if p.id == "inv2" { (us[1], us[2], us[0]) } else { (us[0], us[1], us[2]) };
                let t = &*TABLES;
                let (ua, ub) = (&t.units[a], &t.units[b]);
                if ua.dim != ub.dim || ua.dim == Dim::Temperature || ua.factor <= ub.factor {
                    return Err(refuse("a compound quantity needs a larger unit followed by a smaller one"));
                }
                if qs[1] < num::int(0) || &qs[1] * &ub.factor >= ua.factor {
                    return Err(refuse("the smaller part is not below one larger unit"));
                }
                let total = (&qs[0] * &ua.factor + &qs[1] * &ub.factor) / &ub.factor;
                (total, b, to)
            }
            _ => (num::int(1), us[1], us[0]),
        };
        return convert(input.lang, value, from, to, places, matches!(p.id, "inv2" | "conv2"));
    }
    let recognized = toks.iter().filter(|t| matches!(t, U::Unit(_))).count() >= 2;
    Err(NotApplicable { reason: "no supported conversion phrasing".into(), recognized })
}

/// Remove parenthesised conversion factors the user states ("(1 inch = 2.54 cm)",
/// "(1 миля = 1,609344 км)") when they agree exactly with the built-in definition; a
/// different factor (a custom or wrong definition) refuses instead of silently using ours.
fn strip_factor_notes(text: &str, input: &Input<'_>) -> Result<String, NotApplicable> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('(') {
        let Some(close) = rest[open..].find(')').map(|c| open + c) else {
            break;
        };
        let inner = &rest[open + 1..close];
        if inner.contains('=') {
            let toks = tokenize(inner, input)?;
            let (lhs, rhs) = match toks.iter().position(|t| matches!(t, U::Word(w) if w == "=")) {
                Some(p) => (&toks[..p], &toks[p + 1..]),
                None => return Err(refuse("cannot read the stated conversion factor")),
            };
            let (a_n, a) = match lhs {
                [U::Unit(a)] => (num::int(1), *a),
                [U::Num(n), U::Unit(a)] => (n.clone(), *a),
                _ => return Err(refuse("cannot read the stated conversion factor")),
            };
            let (b_n, b) = match rhs {
                [U::Num(n), U::Unit(b)] => (n.clone(), *b),
                _ => return Err(refuse("cannot read the stated conversion factor")),
            };
            let t = &*TABLES;
            let (ua, ub) = (&t.units[a], &t.units[b]);
            if ua.dim != ub.dim || ua.dim == Dim::Temperature || num_traits::Zero::is_zero(&a_n) {
                return Err(refuse("the stated conversion factor is not a linear factor of one dimension"));
            }
            let ours = &a_n * &ua.factor / &ub.factor;
            if ours != b_n {
                return Err(refuse("the stated conversion factor differs from the exact definition"));
            }
            out.push_str(&rest[..open]);
            rest = &rest[close + 1..];
            continue;
        }
        out.push_str(&rest[..close + 1]);
        rest = &rest[close + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

fn slot(name: &str, t: &U) -> Option<Cap> {
    match (name, t) {
        ("q", U::Num(q)) => Some(Cap::Q(q.clone())),
        ("unit", U::Unit(u)) => Some(Cap::Unit(u)),
        ("unit", U::Ambig(r)) => Some(Cap::Ambig(r.clone())),
        // "in" is both a preposition and the inch symbol; "с" is a preposition and seconds.
        ("unit", U::Word(w)) if w == "in" => Some(Cap::Unit("in")),
        ("unit", U::Word(w)) if w == "с" => Some(Cap::Unit("s")),
        _ => None,
    }
}

fn convert(lang: Lang, value: Q, from: &str, to: &str, places: Option<u32>, compound: bool) -> AlgoResult {
    let t = &*TABLES;
    let (f, g) = (&t.units[from], &t.units[to]);
    if f.dim != g.dim {
        return Err(refuse(format!("cannot convert {} to {}", f.dim.name(lang), g.dim.name(lang))));
    }
    if f.id == g.id && !compound {
        return Err(refuse("the same unit on both sides"));
    }
    let base = &value * &f.factor + &f.offset;
    if f.dim == Dim::Temperature && base.is_negative() {
        return Err(refuse("below absolute zero"));
    }
    if f.dim != Dim::Temperature && value.is_negative() {
        return Err(refuse("negative quantity"));
    }
    let result = (base - &g.offset) / &g.factor;
    if num::too_big(&result) {
        return Err(refuse("result too large"));
    }
    let sym = match lang {
        Lang::Ru => g.sym_ru,
        Lang::En => g.sym_en,
    };
    let number = match places {
        Some(p) => num::round_places(&result, p),
        None => exact_or_rounded(&result),
    };
    let mut text = format!("{number} {sym}");
    let decimal_bytes = ["kb", "mb", "gb", "tb"];
    if f.dim == Dim::Data && (decimal_bytes.contains(&f.id) || decimal_bytes.contains(&g.id)) {
        text.push_str(lang.pick(
            " (КБ/МБ/ГБ/ТБ — десятичные приставки СИ; двоичные — КиБ/МиБ/ГиБ/ТиБ)",
            " (kB/MB/GB/TB are decimal SI prefixes; binary ones are KiB/MiB/GiB/TiB)",
        ));
    }
    let a = Answer::text(M, text);
    // A bare value exists only for a decimal (not for `p/q = 3.10…`).
    Ok(if number.contains(' ') { a } else { a.with_bare(number) })
}

/// Always exact: a decimal, `p/q = 3.(3)`, or `p/q = 3.106855961…` (truncated expansion).
fn exact_or_rounded(q: &Q) -> String {
    num::format_exact(q)
}

/// "…, с точностью до 2 знаков", "… to 3 decimal places".
fn precision_suffix(mut toks: Vec<U>) -> (Vec<U>, Option<u32>) {
    let w = |t: &U| -> Option<String> {
        match t {
            U::Word(w) => Some(w.clone()),
            _ => None,
        }
    };
    let n = toks.len();
    // RU: с точностью до N знаков [после запятой]
    for start in 0..n {
        let ws: Vec<Option<String>> = toks[start..].iter().map(w).collect();
        let get = |k: usize| ws.get(k).cloned().flatten();
        let numat = |k: usize| -> Option<u32> {
            match toks.get(start + k) {
                Some(U::Num(q)) => num::to_i64(q).filter(|v| (0..=20).contains(v)).map(|v| v as u32),
                _ => None,
            }
        };
        let ru =
            get(0).as_deref() == Some("с") && get(1).as_deref() == Some("точностью") && get(2).as_deref() == Some("до");
        if ru && let Some(p) = numat(3) {
            let mut k = 4;
            if matches!(get(k).as_deref(), Some("знаков" | "знака" | "знак")) {
                k += 1;
                if get(k).as_deref() == Some("после") && matches!(get(k + 1).as_deref(), Some("запятой" | "точки"))
                {
                    k += 2;
                }
                if start + k == n {
                    toks.truncate(start);
                    return (toks, Some(p));
                }
            }
        }
        let en_to = match (get(0).as_deref(), get(1).as_deref()) {
            (Some("rounded" | "round" | "accurate" | "correct"), Some("to")) => Some(2),
            (Some("to"), _) => Some(1),
            _ => None,
        };
        if let Some(k) = en_to
            && let Some(p) = numat(k)
            && matches!(get(k + 1).as_deref(), Some("decimal" | "dp" | "places" | "decimals"))
        {
            let end = if get(k + 1).as_deref() == Some("decimal") { k + 3 } else { k + 2 };
            if start + end == n {
                toks.truncate(start);
                return (toks, Some(p));
            }
        }
    }
    (toks, None)
}

/// Raw lexeme with its original and folded forms.
struct Lex {
    orig: String,
    low: String,
}

fn tokenize(text: &str, input: &Input<'_>) -> Result<Vec<U>, NotApplicable> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut lex: Vec<Result<Lex, Q>> = Vec::new();
    let mut k = 0;
    let is_word_char = |c: char| c.is_alphabetic() || matches!(c, '°' | '²' | '³' | '℃' | '℉');
    while k < chars.len() {
        let (i, c) = chars[k];
        if c.is_ascii_digit() || (matches!(c, '-' | '−') && chars.get(k + 1).is_some_and(|x| x.1.is_ascii_digit())) {
            let neg = !c.is_ascii_digit();
            if neg && k > 0 && !chars[k - 1].1.is_whitespace() && chars[k - 1].1 != '(' {
                lex.push(Ok(Lex { orig: "-".into(), low: "-".into() }));
                k += 1;
                continue;
            }
            let start = if neg { chars[k + 1].0 } else { i };
            let (q, len) = match num::scan_number(&text[start..], input.detected, true) {
                Scan::Num(q, len) => (q, len),
                Scan::Ambiguous(r) => return Err(refuse(r)),
            };
            lex.push(Err(if neg { -q } else { q }));
            let end = start + len;
            while k < chars.len() && chars[k].0 < end {
                k += 1;
            }
            continue;
        }
        if is_word_char(c) {
            let mut j = k + 1;
            while j < chars.len() {
                let ch = chars[j].1;
                let next_word = chars.get(j + 1).is_some_and(|x| is_word_char(x.1));
                if is_word_char(ch) || (matches!(ch, '/' | '.' | '\'' | '-') && next_word) {
                    j += 1;
                } else if matches!(ch, '2' | '3') && !chars.get(j + 1).is_some_and(|x| x.1.is_alphanumeric()) {
                    // m2, km2, cm3
                    j += 1;
                    break;
                } else {
                    break;
                }
            }
            let end = chars.get(j).map(|x| x.0).unwrap_or(text.len());
            let orig = text[i..end].to_string();
            // Abbreviation dot ("кв.", "сек.") is dropped.
            if chars.get(j).map(|x| x.1) == Some('.') {
                j += 1;
            }
            let low: String = orig.to_lowercase().replace('ё', "е");
            lex.push(Ok(Lex { orig, low }));
            k = j;
            continue;
        }
        match c {
            '=' => lex.push(Ok(Lex { orig: "=".into(), low: "=".into() })),
            '+' => lex.push(Ok(Lex { orig: "+".into(), low: "+".into() })),
            '$' | '€' | '₽' | '£' | '%' | '#' | '@' => {
                lex.push(Ok(Lex { orig: c.to_string(), low: c.to_string() }));
            }
            _ => {}
        }
        k += 1;
    }
    // Number words ("пять километров").
    let t = &*TABLES;
    let mut out: Vec<U> = Vec::with_capacity(lex.len());
    let mut i = 0;
    while i < lex.len() {
        let Ok(l) = &lex[i] else {
            if let Err(q) = &lex[i] {
                out.push(U::Num(q.clone()));
            }
            i += 1;
            continue;
        };
        // Case-sensitive symbols first (MB vs Mb, K, C, F).
        if let Some(id) = t.case_syms.get(l.orig.as_str()) {
            out.push(U::Unit(id));
            i += 1;
            continue;
        }
        // Folded phrases, longest first.
        let mut matched = false;
        for (ph, id) in &t.phrases {
            if ph.len() > lex.len() - i {
                continue;
            }
            let ok = ph.iter().enumerate().all(|(k, w)| matches!(&lex[i + k], Ok(x) if x.low == *w));
            if ok {
                // Single uppercase letters are only units via `case_syms`.
                if ph.len() == 1 && ["c", "f", "k"].contains(&ph[0]) {
                    break;
                }
                out.push(U::Unit(id));
                i += ph.len();
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }
        // Two-word ambiguous forms ("fl oz", "fluid ounce").
        if let Some(Ok(next)) = lex.get(i + 1) {
            let two = format!("{} {}", l.low, next.low);
            if AMBIGUOUS.contains(&two.as_str()) {
                out.push(U::Ambig(format!("`{two}` is ambiguous (US or imperial?)")));
                i += 2;
                continue;
            }
        }
        if AMBIGUOUS.contains(&l.low.as_str()) {
            out.push(U::Ambig(format!("unit `{}` is ambiguous", l.orig)));
            i += 1;
            continue;
        }
        // Number words.
        let run: Vec<&str> = lex[i..].iter().map_while(|x| x.as_ref().ok().map(|l| l.low.as_str())).collect();
        if let Some((v, used)) = words::parse(&run) {
            out.push(U::Num(num::int(v as i64)));
            i += used;
            continue;
        }
        out.push(U::Word(l.low.clone()));
        i += 1;
    }
    // Drop a trailing "?" artefact and "пожалуйста/please".
    out.retain(|u| !matches!(u, U::Word(w) if w == "пожалуйста" || w == "please"));
    // "5 тысяч метров": digits followed by a scale word.
    let mut merged: Vec<U> = Vec::with_capacity(out.len());
    for u in out {
        if let (U::Word(w), Some(U::Num(q))) = (&u, merged.last_mut())
            && let Some(s) = words::scale_word(w)
        {
            *q = &*q * num::int(s as i64);
            continue;
        }
        merged.push(u);
    }
    Ok(merged)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(s: &str) -> String {
        match solve(&Input::new(s)) {
            Ok(a) => a.text,
            Err(e) => panic!("`{s}` -> NotApplicable: {e}"),
        }
    }

    #[test]
    fn stated_factors_compounds_and_cases() {
        assert_eq!(ok("сколько сантиметров в 12 дюймах (1 дюйм = 2,54 см)"), "30.48 см");
        assert_eq!(ok("convert 3 feet to meters (1 ft = 0.3048 m)"), "0.9144 m");
        // A different stated factor is not silently replaced by ours.
        assert!(solve(&Input::new("convert 3 feet to meters (1 ft = 0.3 m)")).is_err());
        assert_eq!(ok("how many minutes are in 2 h 15 min"), "135 min");
        assert_eq!(ok("сколько граммов в 1 кг 250 г"), "1250 г");
        assert!(solve(&Input::new("сколько минут в 2 ч 75 мин")).is_err());
        assert_eq!(ok("convert a speed of 72 km/h to m/s"), "20 m/s");
        assert_eq!(ok("сколько метров в 3 милях"), "4828.032 м");
    }

    #[test]
    fn conversions() {
        assert_eq!(ok("переведи 5 км в мили"), "78125/25146 = 3.106855961… mi");
        assert_eq!(ok("5 km to m"), "5000 m");
        assert_eq!(ok("1 mile in km"), "1.609344 km");
        assert_eq!(ok("сколько метров в 5 км"), "5000 м");
        assert_eq!(ok("сколько сантиметров в метре"), "100 см");
        assert_eq!(ok("how many feet in a mile"), "5280 ft");
        assert_eq!(ok("100 °C в F"), "212 °F");
        assert_eq!(ok("-40 °F to °C"), "-40 °C");
        assert_eq!(ok("0 K в градусы Цельсия"), "-273.15 °C");
        assert_eq!(ok("convert 98.6 degrees fahrenheit to celsius"), "37 °C");
        assert_eq!(ok("60 км/ч в м/с"), "50/3 = 16.(6) м/с");
        assert_eq!(ok("1 GiB in MiB"), "1024 MiB");
        assert!(ok("1 GB in MB").starts_with("1000 MB"));
        assert_eq!(ok("2 часа в минуты"), "120 мин");
        assert_eq!(ok("1 гектар в сотки"), "100 а");
        assert_eq!(ok("10 sq ft to m2"), "0.9290304 m²");
        assert_eq!(ok("convert 5 stone to kg"), "31.7514659 kg");
        assert_eq!(ok("5 km to miles to 2 decimal places"), "3.11 mi");
        assert_eq!(ok("пять километров в метры"), "5000 м");
        assert_eq!(ok("12 in to cm"), "30.48 cm");
        assert_eq!(ok("1 US gallon to liters"), "3.785411784 L");
    }

    #[test]
    fn refusals() {
        for s in [
            "convert 5 stones",
            "5 gallons to liters",
            "1 mb в кб",
            "сколько секунд в году",
            "5 km to kg",
            "-5 K to C",
            "1 ton to kg",
            "1,5 km to m",
            "convert 5 cups to ml",
            "1 pint in ml",
        ] {
            assert!(solve(&Input::new(s)).is_err(), "`{s}` must be NotApplicable, got {:?}", solve(&Input::new(s)));
        }
    }
}
