//! Dates and times (RU/EN): differences, weekdays, shifts, leap years, days in a month,
//! time-of-day arithmetic, Unix timestamps and time-zone conversion with the embedded tzdb.
//!
//! Rules:
//! - accepted date forms: `2024-03-01`, `2024/03/01`, `01.03.2024`, `1 марта 2024 [г.|года]`,
//!   `March 1, 2024`, `1 March 2024`, `1st of March 2024`; `2/3/2024`, `01-03-2024` and
//!   two-digit years are ambiguous → `NotApplicable`;
//! - a date without a year is completed only from the other date of the same request when
//!   the order stays chronological; a difference of two year-less dates is answered only
//!   when it does not depend on the year;
//! - month/year shifts clamp to the last day of the month (`2025-01-31 + 1 месяц =
//!   2025-02-28`) and the answer says so;
//! - relative dates ("завтра", "через 3 дня") need `сегодня <дата>` in the request or an
//!   injected clock; otherwise `NotApplicable`;
//! - time-zone conversion without a date is answered only when both zones have had a
//!   constant UTC offset since 2025-01-01 in the bundled tzdb; DST gaps/folds are refused;
//! - Gregorian calendar only, years 1583..=9999: earlier dates are refused (Julian vs
//!   Gregorian is ambiguous there).

use crate::common::{AlgoResult, Answer, Input, Lang, Module, NotApplicable, fold, na, refuse, trim_question, words};
use crate::pattern::Pattern;
use jiff::civil::{Date, DateTime, Time, Weekday};
use jiff::tz::{Offset, TimeZone};
use jiff::{Span, Timestamp};
use std::sync::LazyLock;

const M: Module = Module::DateTime;

#[derive(Debug, Clone)]
enum D {
    Date(Date),
    NoYear(i8, i8),
    MonthYear(i16, i8),
    Month(i8),
    Num(i64, usize),
    Time(Time),
    DateTime(DateTime),
    Zone(Zone),
    /// An ambiguous or invalid date literal (`2/3/2024`, `30 февраля 2024`).
    BadDate(String),
    /// Another ambiguity (time-zone abbreviation).
    Ambig(String),
    Word(String),
}

#[derive(Debug, Clone)]
struct Zone {
    tz: TimeZone,
    label: String,
}

#[derive(Debug, Clone)]
enum DateLike {
    Full(Date),
    NoYear(i8, i8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unit {
    Day,
    Week,
    Month,
    Year,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TUnit {
    Hour,
    Minute,
}

#[derive(Debug, Clone)]
enum Cap {
    Date(DateLike),
    Ambig(String),
    N(i64),
    Unit(Unit),
    TUnit(TUnit),
    Time(Time),
    DateTime(DateTime),
    Zone(Zone),
    Month(i8, Option<i16>),
    Rel(i64),
}

pub fn solve(input: &Input<'_>) -> AlgoResult {
    let folded = fold(input.text);
    let s = trim_question(&folded);
    if s.len() > 400 {
        return Err(na("too long for a date question"));
    }
    let s = strip_convention_notes(s)?;
    let toks = tokenize(&s);
    if toks.iter().any(|t| matches!(t, D::Ambig(_) | D::BadDate(_))) && !toks.iter().any(is_date_word) {
        return Err(na("no date/time task"));
    }
    // "сегодня 2024-03-01, ..." / "today is March 1, 2024, ..." sets the reference date;
    // "сейчас 14:30. ..." / "it is 14:30 now. ..." the current time.
    let (reference, rest) = split_reference(&toks);
    let (ref_time, rest) = split_ref_time(rest);
    let lang = input.lang;
    for p in PATTERNS.iter() {
        let Some(caps) = p.matches(rest, &|t: &D| word(t), &slot) else {
            continue;
        };
        if let Some(r) = caps.iter().find_map(|(_, c)| if let Cap::Ambig(r) = c { Some(r.clone()) } else { None }) {
            return Err(refuse(r));
        }
        let today = || -> Result<Date, NotApplicable> {
            if let Some(d) = reference {
                return Ok(d);
            }
            match input.clock {
                Some(c) => Ok(c.now().date()),
                None => Err(refuse(
                    "a relative date needs a reference: write \"сегодня <дата>\" or enable the engine clock",
                )),
            }
        };
        let id = p.id;
        return match id {
            "diff" | "diff_incl" | "diffw" => diff(lang, &caps, id),
            "diff_ambig" => {
                Err(refuse("«с … по …» is ambiguous (inclusive or not): add «включительно» or use «между … и …»"))
            }
            "wd" => {
                let d = full_date(&caps, 0)?;
                Ok(Answer::text(M, weekday_name(d.weekday(), lang)))
            }
            "shift+" | "shift-" => {
                let d = full_date(&caps, 0)?;
                shift(lang, d, &caps, if id == "shift+" { 1 } else { -1 })
            }
            "leap" => leap(lang, &caps),
            "diy" => days_in_year(lang, &caps),
            "dim" => days_in_month(lang, &caps),
            "doy" => {
                let d = full_date(&caps, 0)?;
                let n = i64::from(d.day_of_year());
                let text = match lang {
                    Lang::Ru => format!("{n}-й день года"),
                    Lang::En => format!("day {n} of the year"),
                };
                Ok(Answer::text(M, text).with_bare(n.to_string()))
            }
            "now_shift+" | "now_shift-" => {
                let now = match ref_time {
                    Some(t) => t,
                    None => match input.clock {
                        Some(c) => c.now().time(),
                        None => {
                            return Err(refuse(
                                "the current time is not known: write \"сейчас 14:30\" or enable the engine clock",
                            ));
                        }
                    },
                };
                let mut with_now = vec![("time".to_string(), Cap::Time(now))];
                with_now.extend(caps.iter().cloned());
                tshift(lang, &with_now, if id == "now_shift+" { 1 } else { -1 })
            }
            "tdiff" => tdiff(lang, &caps, toks.iter().any(|t| matches!(word(t), Some("минут" | "minutes")))),
            "tshift+" | "tshift-" => tshift(lang, &caps, if id == "tshift+" { 1 } else { -1 }),
            "unix" => unix(&caps),
            "tz" => tz_convert(lang, &caps),
            "rel_day" | "rel_wd" => {
                let off = caps.iter().find_map(|(_, c)| if let Cap::Rel(o) = c { Some(*o) } else { None }).unwrap_or(0);
                let d = add_days(today()?, off)?;
                if id == "rel_wd" {
                    Ok(Answer::text(M, format!("{} ({})", weekday_name(d.weekday(), lang), iso(d)))
                        .with_bare(weekday_name(d.weekday(), lang)))
                } else {
                    Ok(Answer::text(M, date_with_weekday(d, lang)).with_bare(iso(d)))
                }
            }
            "rel_shift+" | "rel_shift-" | "rel_wd_shift+" => {
                let d = today()?;
                let a = shift(lang, d, &caps, if id == "rel_shift-" { -1 } else { 1 })?;
                if id == "rel_wd_shift+" {
                    // Weekday question: weekday first.
                    let n = caps.iter().find_map(|(_, c)| if let Cap::N(n) = c { Some(*n) } else { None }).unwrap_or(0);
                    let unit = caps.iter().find_map(|(_, c)| if let Cap::Unit(u) = c { Some(*u) } else { None });
                    let (r, _) = apply_shift(d, n, unit.unwrap_or(Unit::Day))?;
                    return Ok(Answer::text(M, format!("{} ({})", weekday_name(r.weekday(), lang), iso(r)))
                        .with_bare(weekday_name(r.weekday(), lang)));
                }
                Ok(a)
            }
            "rel_until" | "rel_since" => {
                let d = full_date(&caps, 0)?;
                let t = today()?;
                let days = days_between(t, d)?;
                let days = if id == "rel_until" { days } else { -days };
                if days < 0 {
                    return Err(refuse("the date is on the other side of the reference date"));
                }
                Ok(Answer::text(M, count_days(days, lang)).with_bare(days.to_string()))
            }
            _ => Err(refuse("internal: unknown pattern")),
        };
    }
    let recognized = toks.iter().any(|t| matches!(t, D::Date(_) | D::DateTime(_) | D::Time(_) | D::Zone(_)))
        && toks.iter().any(is_date_word);
    Err(NotApplicable { reason: "no supported date/time phrasing".into(), recognized })
}

fn is_date_word(t: &D) -> bool {
    matches!(
        word(t),
        Some(
            "дней"
                | "день"
                | "дня"
                | "суток"
                | "недели"
                | "недель"
                | "високосный"
                | "високосным"
                | "days"
                | "day"
                | "weeks"
                | "weekday"
                | "leap"
                | "время"
                | "времени"
                | "time"
                | "через"
                | "после"
                | "до"
                | "after"
                | "before"
        )
    )
}

fn word(t: &D) -> Option<&str> {
    match t {
        D::Word(w) => Some(w),
        _ => None,
    }
}

fn slot(name: &str, t: &D) -> Option<Cap> {
    match (name, t) {
        ("date", D::Date(d)) => Some(Cap::Date(DateLike::Full(*d))),
        ("date", D::NoYear(m, d)) => Some(Cap::Date(DateLike::NoYear(*m, *d))),
        ("date", D::BadDate(r)) => Some(Cap::Ambig(r.clone())),
        ("tz", D::Ambig(r)) => Some(Cap::Ambig(r.clone())),
        ("n", D::Num(n, _)) if (0..=1_000_000).contains(n) => Some(Cap::N(*n)),
        ("year", D::Num(n, _)) if (GREGORIAN_FROM as i64..=9999).contains(n) => Some(Cap::N(*n)),
        ("ts", D::Num(n, digits)) => Some(Cap::N(if *digits > 11 { -1 } else { *n })),
        ("unit", D::Word(w)) => unit_word(w).map(Cap::Unit),
        ("tunit", D::Word(w)) => tunit_word(w).map(Cap::TUnit),
        ("time", D::Time(t)) => Some(Cap::Time(*t)),
        ("time", D::DateTime(dt)) => Some(Cap::DateTime(*dt)),
        ("tz", D::Zone(z)) => Some(Cap::Zone(z.clone())),
        ("month", D::Month(m)) => Some(Cap::Month(*m, None)),
        ("month", D::MonthYear(y, m)) => Some(Cap::Month(*m, Some(*y))),
        ("rel", D::Word(w)) => rel_word(w).map(Cap::Rel),
        _ => None,
    }
}

fn unit_word(w: &str) -> Option<Unit> {
    Some(match w {
        "день" | "дня" | "дней" | "сутки" | "суток" | "day" | "days" => Unit::Day,
        "неделя" | "недели" | "недель" | "неделю" | "week" | "weeks" => Unit::Week,
        "месяц" | "месяца" | "месяцев" | "month" | "months" => Unit::Month,
        "год" | "года" | "лет" | "year" | "years" => Unit::Year,
        _ => return None,
    })
}

fn tunit_word(w: &str) -> Option<TUnit> {
    Some(match w {
        "час" | "часа" | "часов" | "ч" | "hour" | "hours" | "h" => TUnit::Hour,
        "минута" | "минуты" | "минут" | "минуту" | "мин" | "minute" | "minutes" | "min" => {
            TUnit::Minute
        }
        _ => return None,
    })
}

fn rel_word(w: &str) -> Option<i64> {
    Some(match w {
        "сегодня" | "today" | "today's" => 0,
        "завтра" | "tomorrow" | "tomorrow's" => 1,
        "вчера" | "yesterday" | "yesterday's" => -1,
        "послезавтра" => 2,
        "позавчера" => -2,
        _ => return None,
    })
}

static PATTERNS: LazyLock<Vec<Pattern>> = LazyLock::new(|| {
    let p = Pattern::new;
    vec![
        // Differences between two dates.
        p(
            "diff_incl",
            "сколько (дней|суток) [прошло|пройдет|будет|проходит] (с|от|между) {date} (по|до|и) {date} включительно",
        ),
        p("diff_incl", "how many days [are there] (between|from) {date} (and|to|through|until) {date} inclusive"),
        p("diff_ambig", "сколько (дней|суток) [прошло|пройдет|будет|проходит] с {date} по {date}"),
        p("diff", "сколько (дней|суток) [прошло|пройдет|будет|осталось|проходит] (между|от) {date} (и|до) {date}"),
        p("diff", "сколько (дней|суток) (прошло|пройдет|будет|проходит) с {date} до {date}"),
        p("diff", "(количество|число) дней (между|от) {date} (и|до) {date}"),
        p("diff", "разница [в днях] между [датами] {date} и {date} [в днях]"),
        p(
            "diff",
            "how many days [are there|have passed|passed|is it|are] (between|from) {date} (and|to|until|till) {date}",
        ),
        p("diff", "(number|count) of days (between|from) {date} (and|to) {date}"),
        p("diff", "days between {date} and {date}"),
        p("diff", "[the] difference (between|in days between) {date} and {date} [in days]"),
        p("diffw", "сколько [полных] недель (между|от) {date} (и|до) {date}"),
        p("diffw", "how many [full] weeks [are there] (between|from) {date} (and|to) {date}"),
        // Weekday of a date.
        p("wd", "какой день недели [был|будет|это|приходится на|выпадает на] {date}"),
        p("wd", "какой день (был|будет) {date}"),
        p("wd", "день недели [для|на] {date}"),
        p("wd", "{date} [это] какой день недели"),
        p("wd", "(на|в) какой день недели (приходится|выпадает|выпало|пришлось|пришелся|придется|был|будет) {date}"),
        p("wd", "(what|which) day of the week (is|was|will be|falls on|fell on|is it on) {date}"),
        p("wd", "what weekday (is|was|will be) {date}"),
        p("wd", "what day (is|was|will be) {date}"),
        p("wd", "day of the week (for|of|on) {date}"),
        p("wd", "[on] what day of the week (does|did|will) {date} fall"),
        p("wd", "{date} is what day of the week"),
        // Shifts.
        p(
            "shift+",
            "[какая дата|какое число|что за дата|какой день] [будет|была] через {n} {unit} (после|от|с) {date}",
        ),
        p("shift+", "{date} (плюс|+) {n} {unit}"),
        p("shift-", "{date} (минус|-) {n} {unit}"),
        p("shift+", "(плюс|+) {n} {unit} (от|к) {date}"),
        p("shift-", "(минус|-) {n} {unit} (от|к) {date}"),
        p("shift+", "[какая дата будет|какое число будет] {n} {unit} после {date}"),
        p("shift-", "[какая дата была|какое число было|какая дата будет] за {n} {unit} до {date}"),
        p("shift+", "(прибавь|добавь|прибавить|добавить) {n} {unit} к {date}"),
        p("shift+", "к {date} (прибавь|добавь|прибавить|добавить) {n} {unit}"),
        p("shift-", "(вычти|отними|вычесть|отнять) {n} {unit} (из|от) {date}"),
        p("shift+", "[what (date|day) (is|will it be|was it|was|will be)] {n} {unit} (after|from) {date}"),
        p("shift-", "[what (date|day) (is|was|will it be|was it|will be)] {n} {unit} before {date}"),
        p("shift+", "add {n} {unit} to {date}"),
        p("shift-", "subtract {n} {unit} from {date}"),
        p("shift+", "{date} (plus|+) {n} {unit}"),
        p("shift-", "{date} (minus|-) {n} {unit}"),
        p("shift+", "(plus|+) {n} {unit} (from|to) {date}"),
        // Leap years.
        p(
            "leap",
            "[является ли] [год] {year} [год|года] [является|был|будет] (високосный|високосным) [год|годом] [или нет]",
        ),
        p("leap", "(високосный|високосным) ли [был|будет|является] [год] {year} [год]"),
        p("leap", "(был|будет) ли [год] {year} [год] високосным [годом]"),
        p("leap", "(является|являлся|будет являться) ли [год] {year} [год] високосным [годом]"),
        p("leap", "[год] {year} [год] (високосный|високосным) [год] [или нет]"),
        p("leap", "(is|was|will) [the year] {year} [be] a leap year"),
        p("leap", "[is] [the year] {year} a leap year"),
        p("leap", "{year} leap year"),
        // Days in a year.
        p("diy", "сколько дней (в|было в|будет в) {year} году"),
        p("diy", "(количество|число) дней в {year} году"),
        p("diy", "how many days (are|were|will be|are there|were there|will there be) in [the year] {year}"),
        p("diy", "how many days in [the year] {year}"),
        p("diy", "(number|count) of days in [the year] {year}"),
        // Days in a month.
        p("dim", "сколько дней (в|было в|будет в) {month} [году]"),
        p("dim", "(количество|число) дней в {month}"),
        p("dim", "how many days (are|were|will be|are there|were there|will there be) in {month}"),
        p("dim", "how many days in {month}"),
        p("dim", "how many days (does|did) {month} have"),
        p("dim", "(number|count) of days in {month}"),
        // Day of the year (1-based: 1 January is day 1).
        p(
            "doy",
            "какой [по счету|порядковый] (день|номер дня) (года|в году) [приходится на|выпадает на|это|будет|был|является] {date}",
        ),
        p("doy", "(какой|каков) [порядковый] номер дня (года|в году) [у|для|приходится на|это] {date}"),
        p("doy", "{date} [это] какой [по счету|порядковый] день (года|в году)"),
        p("doy", "[порядковый] номер дня (года|в году) [для|у] {date}"),
        p("doy", "(which|what) day of the year (is|was|will be|is it on|falls on|fell on) {date}"),
        p("doy", "(what|which) (is|was) the day of the year (for|of|on) {date}"),
        p("doy", "[the] day of the year (for|of|on) {date}"),
        p("doy", "{date} is (which|what) day of the year"),
        p("doy", "(what|which) day number (is|was) {date} [in the year|in its year]"),
        // Time of day relative to the current time ("Сейчас 05:34. ..." or the clock).
        p(
            "now_shift+",
            "(сколько времени|сколько будет времени|который час|какое время|который будет час|сколько будет на часах) [будет] через {n} {tunit} [[и] {n} {tunit}]",
        ),
        p(
            "now_shift-",
            "(сколько времени|который час|какое время|сколько было времени) было {n} {tunit} [[и] {n} {tunit}] назад",
        ),
        p(
            "now_shift+",
            "what time (will it be|is it going to be|will the clock show|will it show) (in|after) {n} {tunit} [[and] {n} {tunit}]",
        ),
        p("now_shift+", "what time (will it be|is it) {n} {tunit} [[and] {n} {tunit}] from now"),
        p("now_shift-", "what time (was it|was) {n} {tunit} [[and] {n} {tunit}] ago"),
        // Time of day.
        p("tdiff", "сколько (времени|часов|минут) (между|от|с) {time} (и|до) {time}"),
        p(
            "tdiff",
            "how (many hours|many minutes|much time) [are there|is there] (between|from) {time} (and|to|until) {time}",
        ),
        p("tshift+", "{time} (плюс|+) {n} {tunit} [[и] {n} {tunit}]"),
        p("tshift-", "{time} (минус|-) {n} {tunit} [[и] {n} {tunit}]"),
        p(
            "tshift+",
            "[сколько времени будет|который час будет|какое время будет] через {n} {tunit} [[и] {n} {tunit}] после {time}",
        ),
        p("tshift+", "{n} {tunit} [[и] {n} {tunit}] после {time}"),
        p("tshift-", "[за] {n} {tunit} [[и] {n} {tunit}] до {time}"),
        p("tshift+", "[what time (is it|will it be|is)] {n} {tunit} [[and] {n} {tunit}] after {time}"),
        p("tshift-", "[what time (is it|was it|was|is)] {n} {tunit} [[and] {n} {tunit}] before {time}"),
        p("tshift+", "{time} (plus|+) {n} {tunit} [[and] {n} {tunit}]"),
        p("tshift-", "{time} (minus|-) {n} {tunit} [[and] {n} {tunit}]"),
        // Unix timestamps.
        p(
            "unix",
            "[переведи|преобразуй|конвертируй] (unix|unix-время|unix-времени|unix-timestamp|timestamp) [время|времени|timestamp|метка] {ts} [в (дату|utc)]",
        ),
        p("unix", "дата (по|для|из) (unix|unix-времени|timestamp|unix-timestamp) [времени|timestamp] {ts}"),
        p("unix", "[convert] (unix|unix-time|unix-timestamp) [timestamp|time|epoch] {ts} [to (date|utc|a date)]"),
        p("unix", "[convert] (timestamp|epoch) {ts} to (date|utc|a date)"),
        p("unix", "[convert] {ts} [unix] (timestamp|epoch|unix-time|unix-timestamp) to (date|utc|a date)"),
        p("unix", "[convert] [the] unix (timestamp|time) {ts} to (date|utc|a date)"),
        p("unix", "[переведи|преобразуй|конвертируй] {ts} [unix] (timestamp|unix-время|unix-timestamp) в (дату|utc)"),
        // Time zones.
        p(
            "tz",
            "(сколько времени|который час|какое время) [будет] (в|по) {tz} (когда|если) (в|по) {tz} [будет] {time}",
        ),
        p("tz", "{time} (по|в|из) {tz} [это] (сколько|какое время|который час) (по|в) {tz}"),
        p("tz", "[переведи|перевести|конвертируй|сконвертируй] {time} [по|в|из] {tz} (в|на) [время] {tz}"),
        p("tz", "what time (is it|will it be|is) in {tz} (when|if) (it is|it's|it will be) {time} in {tz}"),
        p("tz", "[convert] {time} [in] {tz} [time] (to|in|into) {tz} [time]"),
        p("tz", "{time} in {tz} is what time in {tz}"),
        p("tz", "what is {time} [in] {tz} [time] in {tz} [time]"),
        // Relative to "today" (reference date or clock).
        p("rel_day", "какое (сегодня|завтра|вчера|послезавтра|позавчера) число"),
        p("rel_day", "(какая дата|какое число) [будет|была|было] {rel}"),
        p("rel_day", "какой {rel} день"),
        p("rel_day", "what (date|day) (is it|is|was it|was|will it be) {rel}"),
        p("rel_day", "what (is|was|will be) the date {rel}"),
        p("rel_day", "(what is|what's) {rel} date"),
        p("rel_day", "what day is {rel}"),
        p("rel_wd", "какой день недели [будет|был] {rel}"),
        p("rel_wd", "какой {rel} день недели"),
        p("rel_wd", "what day of the week (is it|is|was it|was|will it be|will be) {rel}"),
        p("rel_shift+", "(какое число|какая дата|что за дата) будет через {n} {unit}"),
        p("rel_wd_shift+", "какой день недели будет через {n} {unit}"),
        p("rel_shift+", "через {n} {unit}"),
        p("rel_shift+", "what (date|day) (is it|will it be|is) {n} {unit} from (now|today)"),
        p("rel_shift+", "what (date|day) will it be in {n} {unit}"),
        p("rel_shift+", "{n} {unit} from (today|now)"),
        p("rel_shift-", "(какое число|какая дата) (было|была) {n} {unit} назад"),
        p("rel_shift-", "{n} {unit} назад"),
        p("rel_shift-", "what (date|day) (was it|was) {n} {unit} ago"),
        p("rel_shift-", "{n} {unit} ago"),
        p("rel_until", "сколько (дней|суток) [осталось] до {date}"),
        p("rel_until", "how many days (until|till|left until|are left until|remain until) {date}"),
        p("rel_until", "days until {date}"),
        p("rel_since", "сколько (дней|суток) прошло (с|со) {date}"),
        p("rel_since", "how many days (have passed|passed|since) [since] {date}"),
    ]
});

/// Dates found in free text as ISO strings (`2024-03-01`, `2024-03-01T15:30`, `--03-01`
/// for a date without a year, `2024-02` for a month). `Err` when a date literal is
/// ambiguous or invalid.
pub(crate) fn find_dates(text: &str) -> Result<Vec<String>, String> {
    let folded = fold(text);
    let mut out = Vec::new();
    for t in tokenize(&folded) {
        match t {
            D::Date(d) => out.push(iso(d)),
            D::DateTime(dt) => out.push(format!("{}T{}", iso(dt.date()), hm(secs(dt.time())))),
            D::NoYear(m, d) => out.push(format!("--{m:02}-{d:02}")),
            D::MonthYear(y, m) => out.push(format!("{y:04}-{m:02}")),
            D::BadDate(r) => return Err(r),
            _ => {}
        }
    }
    Ok(out)
}

/// The supported phrasings as `(operation id, pattern)` pairs (documentation, Router).
pub fn grammar() -> Vec<(&'static str, &'static str)> {
    PATTERNS.iter().map(|p| (p.id, p.src)).collect()
}

// ---------------------------------------------------------------------------------------
// Tokenizer

const MONTHS: [(&str, i8); 58] = [
    ("январь", 1),
    ("января", 1),
    ("январе", 1),
    ("янв", 1),
    ("февраль", 2),
    ("февраля", 2),
    ("феврале", 2),
    ("фев", 2),
    ("февр", 2),
    ("март", 3),
    ("марта", 3),
    ("марте", 3),
    ("апрель", 4),
    ("апреля", 4),
    ("апреле", 4),
    ("апр", 4),
    ("май", 5),
    ("мая", 5),
    ("мае", 5),
    ("июнь", 6),
    ("июня", 6),
    ("июне", 6),
    ("июль", 7),
    ("июля", 7),
    ("июле", 7),
    ("август", 8),
    ("августа", 8),
    ("августе", 8),
    ("авг", 8),
    ("сентябрь", 9),
    ("сентября", 9),
    ("сентябре", 9),
    ("сент", 9),
    ("октябрь", 10),
    ("октября", 10),
    ("октябре", 10),
    ("окт", 10),
    ("ноябрь", 11),
    ("ноября", 11),
    ("ноябре", 11),
    ("нояб", 11),
    ("декабрь", 12),
    ("декабря", 12),
    ("декабре", 12),
    ("дек", 12),
    ("january", 1),
    ("february", 2),
    ("march", 3),
    ("april", 4),
    ("may", 5),
    ("june", 6),
    ("july", 7),
    ("august", 8),
    ("september", 9),
    ("october", 10),
    ("november", 11),
    ("december", 12),
    ("sept", 9),
];

fn month_word(w: &str) -> Option<i8> {
    if let Some(&(_, m)) = MONTHS.iter().find(|(n, _)| *n == w) {
        return Some(m);
    }
    Some(match w {
        "jan" => 1,
        "feb" => 2,
        "mar" => 3,
        "apr" => 4,
        "jun" => 6,
        "jul" => 7,
        "aug" => 8,
        "sep" => 9,
        "oct" => 10,
        "nov" => 11,
        "dec" => 12,
        _ => return None,
    })
}

/// City / zone names: folded word sequences → IANA zone.
const CITIES: &[(&[&str], &str)] = &[
    (&["москва", "москвы", "москве", "москву", "московскому", "московское", "мск", "msk", "moscow"], "Europe/Moscow"),
    (&["санкт-петербург", "санкт-петербурге", "петербург", "петербурге", "питер", "питере", "спб"], "Europe/Moscow"),
    (&["калининград", "калининграде", "калининграда", "kaliningrad"], "Europe/Kaliningrad"),
    (&["самара", "самаре", "самары", "samara"], "Europe/Samara"),
    (&["екатеринбург", "екатеринбурге", "екатеринбурга", "yekaterinburg"], "Asia/Yekaterinburg"),
    (&["омск", "омске", "омска", "omsk"], "Asia/Omsk"),
    (&["новосибирск", "новосибирске", "новосибирска", "novosibirsk"], "Asia/Novosibirsk"),
    (&["красноярск", "красноярске", "красноярска", "krasnoyarsk"], "Asia/Krasnoyarsk"),
    (&["иркутск", "иркутске", "иркутска", "irkutsk"], "Asia/Irkutsk"),
    (&["якутск", "якутске", "якутска", "yakutsk"], "Asia/Yakutsk"),
    (&["владивосток", "владивостоке", "владивостока", "vladivostok"], "Asia/Vladivostok"),
    (&["магадан", "магадане", "магадана", "magadan"], "Asia/Magadan"),
    (&["алматы", "алма-ата", "алма-ате", "almaty", "астана", "астане", "астаны", "astana"], "Asia/Almaty"),
    (&["ташкент", "ташкенте", "ташкента", "tashkent"], "Asia/Tashkent"),
    (&["бишкек", "бишкеке", "бишкека", "bishkek"], "Asia/Bishkek"),
    (&["баку", "baku"], "Asia/Baku"),
    (&["тбилиси", "tbilisi"], "Asia/Tbilisi"),
    (&["ереван", "ереване", "еревана", "yerevan"], "Asia/Yerevan"),
    (&["минск", "минске", "минска", "minsk"], "Europe/Minsk"),
    (&["киев", "киеве", "киева", "kyiv", "kiev"], "Europe/Kyiv"),
    (&["стамбул", "стамбуле", "стамбула", "istanbul"], "Europe/Istanbul"),
    (&["лондон", "лондоне", "лондона", "london"], "Europe/London"),
    (&["париж", "париже", "парижа", "paris"], "Europe/Paris"),
    (&["берлин", "берлине", "берлина", "berlin"], "Europe/Berlin"),
    (&["рим", "риме", "рима", "rome"], "Europe/Rome"),
    (&["мадрид", "мадриде", "мадрида", "madrid"], "Europe/Madrid"),
    (&["амстердам", "амстердаме", "амстердама", "amsterdam"], "Europe/Amsterdam"),
    (&["прага", "праге", "праги", "prague"], "Europe/Prague"),
    (&["варшава", "варшаве", "варшавы", "warsaw"], "Europe/Warsaw"),
    (&["хельсинки", "helsinki"], "Europe/Helsinki"),
    (&["афины", "афинах", "athens"], "Europe/Athens"),
    (&["дубай", "дубае", "дубая", "dubai"], "Asia/Dubai"),
    (&["токио", "tokyo"], "Asia/Tokyo"),
    (&["сеул", "сеуле", "сеула", "seoul"], "Asia/Seoul"),
    (&["пекин", "пекине", "пекина", "шанхай", "шанхае", "шанхая", "beijing", "shanghai"], "Asia/Shanghai"),
    (&["гонконг", "гонконге", "гонконга"], "Asia/Hong_Kong"),
    (&["сингапур", "сингапуре", "сингапура", "singapore"], "Asia/Singapore"),
    (&["дели", "нью-дели", "мумбаи", "delhi", "mumbai"], "Asia/Kolkata"),
    (&["бангкок", "бангкоке", "бангкока", "bangkok"], "Asia/Bangkok"),
    (&["джакарта", "джакарте", "джакарты", "jakarta"], "Asia/Jakarta"),
    (&["сидней", "сиднее", "сиднея", "sydney"], "Australia/Sydney"),
    (&["нью-йорк", "нью-йорке", "нью-йорка", "nyc"], "America/New_York"),
    (&["чикаго", "chicago"], "America/Chicago"),
    (&["денвер", "денвере", "денвера", "denver"], "America/Denver"),
    (&["лос-анджелес", "лос-анджелесе", "лос-анджелеса", "сан-франциско"], "America/Los_Angeles"),
    (&["торонто", "toronto"], "America/Toronto"),
    (&["ванкувер", "ванкувере", "ванкувера", "vancouver"], "America/Vancouver"),
    (&["мехико"], "America/Mexico_City"),
    (&["сан-паулу"], "America/Sao_Paulo"),
    (&["буэнос-айрес", "буэнос-айресе"], "America/Argentina/Buenos_Aires"),
    (&["каир", "каире", "каира", "cairo"], "Africa/Cairo"),
    (&["йоханнесбург", "johannesburg"], "Africa/Johannesburg"),
    (&["utc", "gmt", "гринвичу"], "UTC"),
];

/// Two-word English names.
const CITIES2: &[(&str, &str, &str)] = &[
    ("new", "york", "America/New_York"),
    ("los", "angeles", "America/Los_Angeles"),
    ("san", "francisco", "America/Los_Angeles"),
    ("hong", "kong", "Asia/Hong_Kong"),
    ("new", "delhi", "Asia/Kolkata"),
    ("mexico", "city", "America/Mexico_City"),
    ("buenos", "aires", "America/Argentina/Buenos_Aires"),
    ("sao", "paulo", "America/Sao_Paulo"),
    ("são", "paulo", "America/Sao_Paulo"),
    ("st", "petersburg", "Europe/Moscow"),
    ("saint", "petersburg", "Europe/Moscow"),
];

/// Abbreviations that name several zones or ignore DST in everyday use.
const AMBIGUOUS_TZ: &[&str] =
    &["est", "edt", "cst", "cdt", "mst", "mdt", "pst", "pdt", "ist", "bst", "cet", "cest", "eet", "eest", "aest"];

fn zone(name: &str) -> Option<Zone> {
    let tz = if name == "UTC" { TimeZone::UTC } else { TimeZone::get(name).ok()? };
    Some(Zone { tz, label: name.to_string() })
}

fn tokenize(s: &str) -> Vec<D> {
    // IANA names (`europe/moscow`, `america/new_york`) before word splitting.
    let mut zones: Vec<Zone> = Vec::new();
    let mut text = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find('/') {
        let (before, after) = rest.split_at(pos);
        let area_start = before
            .char_indices()
            .rev()
            .find(|(_, c)| !c.is_ascii_alphabetic())
            .map(|(i, c)| i + c.len_utf8())
            .unwrap_or(0);
        let area = &before[area_start..];
        let loc_len = after[1..]
            .find(|c: char| !(c.is_ascii_alphabetic() || c == '_' || c == '/' || c == '-'))
            .unwrap_or(after.len() - 1);
        let loc = &after[1..1 + loc_len];
        if area.len() >= 3 && !loc.is_empty() {
            let name = format!("{area}/{loc}");
            if let Ok(tz) = TimeZone::get(&name) {
                let label = tz.iana_name().unwrap_or(&name).to_string();
                text.push_str(&before[..area_start]);
                text.push_str(&format!(" ianatz{} ", placeholder(zones.len())));
                zones.push(Zone { tz, label });
                rest = &after[1 + loc_len..];
                continue;
            }
        }
        text.push_str(before);
        text.push('/');
        rest = &after[1..];
    }
    text.push_str(rest);

    let raw: Vec<&str> = words(&text);
    let mut out: Vec<D> = Vec::with_capacity(raw.len());
    let mut i = 0;
    let num = |w: &str| -> Option<i64> {
        if !w.is_empty() && w.len() <= 18 && w.bytes().all(|c| c.is_ascii_digit()) { w.parse().ok() } else { None }
    };
    let day_num = |w: &str| -> Option<i8> {
        let d = w
            .strip_suffix("st")
            .or_else(|| w.strip_suffix("nd"))
            .or_else(|| w.strip_suffix("rd"))
            .or_else(|| w.strip_suffix("th"))
            .or_else(|| w.strip_suffix("-го"))
            .or_else(|| w.strip_suffix("-е"))
            .unwrap_or(w);
        let n = num(d)?;
        if (1..=31).contains(&n) && d.len() <= 2 { Some(n as i8) } else { None }
    };
    let year_at = |j: usize| -> Option<i16> {
        let w = *raw.get(j)?;
        if w.len() == 4 { num(w).map(|y| y as i16) } else { None }
    };
    while i < raw.len() {
        let w = raw[i];
        // Placeholder for an IANA zone.
        if let Some(idx) = w.strip_prefix("ianatz").and_then(unplaceholder) {
            if let Some(z) = zones.get(idx) {
                out.push(D::Zone(z.clone()));
            }
            i += 1;
            continue;
        }
        // Two-word city names.
        if let Some(next) = raw.get(i + 1)
            && let Some((_, _, tz)) = CITIES2.iter().find(|(a, b, _)| *a == w && b == next)
            && let Some(z) = zone(tz)
        {
            out.push(D::Zone(z));
            i += 2;
            continue;
        }
        if let Some((_, tz)) = CITIES.iter().find(|(forms, _)| forms.contains(&w)) {
            // UTC/GMT with an offset: "utc+3", "gmt-5:30".
            if *tz == "UTC"
                && let (Some(sign @ ("+" | "-")), Some(off)) = (raw.get(i + 1).copied(), raw.get(i + 2).copied())
            {
                let (h, m) = match off.split_once(':') {
                    Some((h, m)) => (num(h), num(m)),
                    None => (num(off), Some(0)),
                };
                if let (Some(h), Some(m)) = (h, m)
                    && h <= 14
                    && m < 60
                {
                    let secs = (h * 3600 + m * 60) as i32 * if sign == "-" { -1 } else { 1 };
                    if let Ok(o) = Offset::from_seconds(secs) {
                        out.push(D::Zone(Zone { tz: TimeZone::fixed(o), label: format!("UTC{}", fmt_offset(o)) }));
                        i += 3;
                        continue;
                    }
                }
            }
            if let Some(z) = zone(tz) {
                out.push(D::Zone(z));
                i += 1;
                continue;
            }
        }
        if AMBIGUOUS_TZ.contains(&w) {
            out.push(D::Ambig(format!("time-zone abbreviation `{w}` is ambiguous; name a city or UTC offset")));
            i += 1;
            continue;
        }
        // Numeric date forms.
        if let Some(d) = numeric_date(w) {
            out.push(d);
            i += 1;
            // Optional "г."/"года" after a full date.
            if matches!(raw.get(i), Some(&("г" | "года" | "год"))) {
                i += 1;
            }
            continue;
        }
        // Times: 15:30, 15:30:00, 3pm, 3 pm.
        if let Some(t) = time_token(w, raw.get(i + 1).copied()) {
            let (t, used) = t;
            i += used;
            // Date followed by a time → DateTime.
            if let Some(D::Date(d)) = out.last() {
                let d = *d;
                out.pop();
                out.push(D::DateTime(DateTime::from_parts(d, t)));
            } else if matches!(out.last(), Some(D::Word(w)) if w == "в" || w == "at")
                && matches!(out.get(out.len().wrapping_sub(2)), Some(D::Date(_)))
            {
                out.pop();
                if let Some(D::Date(d)) = out.pop() {
                    out.push(D::DateTime(DateTime::from_parts(d, t)));
                }
            } else {
                out.push(D::Time(t));
            }
            continue;
        }
        // "1 марта 2024", "1st of March 2024", "1-го марта".
        if let Some(day) = day_num(w) {
            let mut j = i + 1;
            if raw.get(j) == Some(&"of") {
                j += 1;
            }
            if let Some(m) = raw.get(j).and_then(|x| month_word(x)) {
                j += 1;
                if raw.get(j) == Some(&",") {
                    j += 1;
                }
                if let Some(y) = year_at(j) {
                    j += 1;
                    if matches!(raw.get(j), Some(&("г" | "года" | "год"))) {
                        j += 1;
                    }
                    out.push(make_date(y, m, day));
                } else {
                    out.push(D::NoYear(m, day));
                }
                i = j;
                continue;
            }
        }
        // "March 1, 2024", "March 2024", "March".
        if let Some(m) = month_word(w) {
            let mut j = i + 1;
            if let Some(day) = raw.get(j).and_then(|x| day_num(x)) {
                j += 1;
                if raw.get(j) == Some(&",") {
                    j += 1;
                }
                if let Some(y) = year_at(j) {
                    out.push(make_date(y, m, day));
                    i = j + 1;
                } else {
                    out.push(D::NoYear(m, day));
                    i = j;
                }
                continue;
            }
            if let Some(y) = year_at(j) {
                j += 1;
                if matches!(raw.get(j), Some(&("г" | "года" | "год"))) {
                    j += 1;
                }
                out.push(D::MonthYear(y, m));
                i = j;
                continue;
            }
            out.push(D::Month(m));
            i += 1;
            continue;
        }
        if let Some(n) = num(w) {
            out.push(D::Num(n, w.len()));
            i += 1;
            continue;
        }
        match w {
            "," | "?" | "." | "!" | ";" | "—" | "–" | "(" | ")" | "\"" | "«" | "»" | ":" => {}
            "+" | "-" => out.push(D::Word(w.to_string())),
            _ => {
                let seps = w.chars().filter(|c| matches!(c, '/' | '.' | '-')).count();
                if w.chars().any(|c| c.is_ascii_digit()) && (seps >= 2 || w.contains('/')) {
                    out.push(D::BadDate(format!("`{w}` is not an unambiguous date")));
                } else {
                    out.push(D::Word(w.to_string()));
                }
            }
        }
        i += 1;
    }
    out
}

/// Index → letters (`a`, `b`, ..., `ba`), so the placeholder stays one word.
fn placeholder(mut n: usize) -> String {
    let mut s = String::new();
    loop {
        s.insert(0, (b'a' + (n % 26) as u8) as char);
        n /= 26;
        if n == 0 {
            return s;
        }
    }
}

fn unplaceholder(s: &str) -> Option<usize> {
    if s.is_empty() || !s.bytes().all(|c| c.is_ascii_lowercase()) {
        return None;
    }
    s.bytes().try_fold(0usize, |acc, c| acc.checked_mul(26)?.checked_add((c - b'a') as usize))
}

/// First full year of the Gregorian calendar. Earlier dates depend on the calendar in use
/// (Julian or proleptic Gregorian), so they are refused rather than guessed.
const GREGORIAN_FROM: i16 = 1583;

fn make_date(y: i16, m: i8, d: i8) -> D {
    if y < GREGORIAN_FROM {
        return D::BadDate(format!("{y}: dates before {GREGORIAN_FROM} depend on the calendar (Julian or Gregorian)"));
    }
    match Date::new(y, m, d) {
        Ok(d) => D::Date(d),
        Err(_) => D::BadDate(format!("{y:04}-{m:02}-{d:02} is not a valid date")),
    }
}

/// ISO, dotted, slashed date literals.
fn numeric_date(w: &str) -> Option<D> {
    let parts: Vec<&str> = w.split(['-', '.', '/']).collect();
    if parts.len() != 3 || !parts.iter().all(|p| !p.is_empty() && p.bytes().all(|c| c.is_ascii_digit())) {
        return None;
    }
    let sep = w.chars().find(|c| matches!(c, '-' | '.' | '/'))?;
    if w.chars().filter(|c| matches!(c, '-' | '.' | '/')).any(|c| c != sep) {
        return Some(D::BadDate(format!("`{w}` mixes separators")));
    }
    let n = |p: &str| p.parse::<i64>().ok();
    let (a, b, c) = (parts[0], parts[1], parts[2]);
    match (a.len(), sep, c.len()) {
        // YYYY-MM-DD, YYYY/MM/DD, YYYY.MM.DD
        (4, _, 1..=2) if b.len() <= 2 => Some(make_date(n(a)? as i16, n(b)? as i8, n(c)? as i8)),
        // DD.MM.YYYY (day first, the RU/European dotted convention)
        (1..=2, '.', 4) if b.len() <= 2 => Some(make_date(n(c)? as i16, n(b)? as i8, n(a)? as i8)),
        (1..=2, _, 1..=4) if b.len() <= 2 => {
            Some(D::BadDate(format!("`{w}` is ambiguous (day/month order or a two-digit year); use YYYY-MM-DD")))
        }
        _ => None,
    }
}

/// `15:30`, `15:30:45`, `3pm`, `3 pm`, `11:30 am`. Returns the time and words consumed.
fn time_token(w: &str, next: Option<&str>) -> Option<(Time, usize)> {
    let (core, suffix_in_word) = if let Some(c) = w.strip_suffix("am") {
        (c, Some(false))
    } else if let Some(c) = w.strip_suffix("pm") {
        (c, Some(true))
    } else {
        (w, None)
    };
    let (pm, used) = match (suffix_in_word, next) {
        (Some(pm), _) => (Some(pm), 1),
        (None, Some("am")) => (Some(false), 2),
        (None, Some("pm")) => (Some(true), 2),
        _ => (None, 1),
    };
    let parts: Vec<&str> = core.split(':').collect();
    if parts.iter().any(|p| p.is_empty() || p.len() > 2 || !p.bytes().all(|c| c.is_ascii_digit())) {
        return None;
    }
    let nums: Vec<i8> = parts.iter().filter_map(|p| p.parse().ok()).collect();
    let (mut h, m, s) = match nums.as_slice() {
        [h, m] if parts[1].len() == 2 => (*h, *m, 0),
        [h, m, s] if parts[1].len() == 2 && parts[2].len() == 2 => (*h, *m, *s),
        [h] if pm.is_some() => (*h, 0, 0),
        _ => return None,
    };
    if let Some(pm) = pm {
        if !(1..=12).contains(&h) {
            return None;
        }
        h = match (h, pm) {
            (12, false) => 0,
            (12, true) => 12,
            (h, true) => h + 12,
            (h, false) => h,
        };
    }
    Time::new(h, m, s, 0).ok().map(|t| (t, used))
}

fn split_reference(toks: &[D]) -> (Option<Date>, &[D]) {
    let starts: &[&[&str]] = &[&["сегодня"], &["today", "is"], &["today's", "date", "is"], &["дано", "сегодня"]];
    for st in starts {
        if toks.len() > st.len() + 1
            && st.iter().enumerate().all(|(k, w)| word(&toks[k]) == Some(w))
            && let D::Date(d) = toks[st.len()]
        {
            let mut rest = &toks[st.len() + 1..];
            if let Some(D::Word(w)) = rest.first()
                && (w == "," || w == "и" || w == "and")
            {
                rest = &rest[1..];
            }
            return (Some(d), rest);
        }
    }
    (None, toks)
}

/// "сейчас 14:30", "время 14:30", "it is 14:30 now", "the time is 14:30" at the start.
fn split_ref_time(toks: &[D]) -> (Option<Time>, &[D]) {
    let starts: &[&[&str]] = &[
        &["сейчас"],
        &["сейчас", "время"],
        &["время", "сейчас"],
        &["текущее", "время"],
        &["на", "часах"],
        &["it", "is"],
        &["it's"],
        &["now", "it", "is"],
        &["now", "it's"],
        &["the", "time", "is"],
        &["the", "current", "time", "is"],
        &["current", "time"],
    ];
    for st in starts {
        if toks.len() > st.len() + 1
            && st.iter().enumerate().all(|(k, w)| word(&toks[k]) == Some(w))
            && let D::Time(t) = toks[st.len()]
        {
            let mut rest = &toks[st.len() + 1..];
            while let Some(D::Word(w)) = rest.first()
                && matches!(w.as_str(), "now" | "сейчас" | "," | "и" | "and")
            {
                rest = &rest[1..];
            }
            return (Some(t), rest);
        }
    }
    (None, toks)
}

/// Remove parenthesised notes that state the day-of-year convention this module uses
/// ("(1 января — первый)", "(January 1 is day 1)"); a note with another convention
/// ("day 0") refuses.
fn strip_convention_notes(s: &str) -> Result<String, NotApplicable> {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(open) = rest.find('(') {
        let Some(close) = rest[open..].find(')').map(|c| open + c) else {
            break;
        };
        let inner = &rest[open + 1..close];
        let jan1 = ["1 января", "1-е января", "january 1", "jan 1", "1 january", "1st of january", "january 1st"]
            .iter()
            .any(|k| inner.contains(k));
        if jan1 {
            let one_based = ["перв", "day 1", "day one", "first", "= 1", "номер 1", "день 1", "1-й"]
                .iter()
                .any(|k| inner.contains(k));
            let zero_based =
                ["нулев", "day 0", "day zero", "= 0", "номер 0", "день 0"].iter().any(|k| inner.contains(k));
            if zero_based || !one_based {
                return Err(refuse("only the 1-based day-of-year convention is supported"));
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

// ---------------------------------------------------------------------------------------
// Operations

fn iso(d: Date) -> String {
    format!("{:04}-{:02}-{:02}", d.year(), d.month(), d.day())
}

fn weekday_name(w: Weekday, lang: Lang) -> &'static str {
    let i = (w.to_monday_one_offset() - 1) as usize;
    const RU: [&str; 7] = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"];
    const EN: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
    match lang {
        Lang::Ru => RU[i],
        Lang::En => EN[i],
    }
}

fn date_with_weekday(d: Date, lang: Lang) -> String {
    format!("{} ({})", iso(d), weekday_name(d.weekday(), lang))
}

/// Russian plural form for `n`.
pub(crate) fn plural_ru<'a>(n: i64, one: &'a str, few: &'a str, many: &'a str) -> &'a str {
    let n = n.unsigned_abs();
    let (d10, d100) = (n % 10, n % 100);
    if d10 == 1 && d100 != 11 {
        one
    } else if (2..=4).contains(&d10) && !(12..=14).contains(&d100) {
        few
    } else {
        many
    }
}

fn count_days(n: i64, lang: Lang) -> String {
    match lang {
        Lang::Ru => format!("{n} {}", plural_ru(n, "день", "дня", "дней")),
        Lang::En => format!("{n} {}", if n == 1 { "day" } else { "days" }),
    }
}

fn dates(caps: &[(String, Cap)]) -> Vec<DateLike> {
    caps.iter().filter_map(|(_, c)| if let Cap::Date(d) = c { Some(d.clone()) } else { None }).collect()
}

fn full_date(caps: &[(String, Cap)], idx: usize) -> Result<Date, NotApplicable> {
    match dates(caps).get(idx) {
        Some(DateLike::Full(d)) => Ok(*d),
        Some(DateLike::NoYear(..)) => Err(refuse("the year is missing")),
        None => Err(refuse("internal: no date captured")),
    }
}

fn days_between(a: Date, b: Date) -> Result<i64, NotApplicable> {
    a.until(b).map(|s| s.get_days() as i64).map_err(|e| refuse(format!("date arithmetic failed: {e}")))
}

fn add_days(d: Date, n: i64) -> Result<Date, NotApplicable> {
    let span = Span::new().try_days(n).map_err(|_| refuse("shift out of range"))?;
    d.checked_add(span).map_err(|_| refuse("the resulting date is out of range"))
}

fn diff(lang: Lang, caps: &[(String, Cap)], id: &str) -> AlgoResult {
    let ds = dates(caps);
    let (a, b) = match (&ds[0], &ds[1]) {
        (DateLike::Full(a), DateLike::Full(b)) => (*a, *b),
        (DateLike::NoYear(m, d), DateLike::Full(b)) => {
            if (*m, *d) > (b.month(), b.day()) {
                return Err(refuse("the first date has no year and the order is not chronological"));
            }
            (Date::new(b.year(), *m, *d).map_err(|_| refuse("invalid date"))?, *b)
        }
        (DateLike::Full(a), DateLike::NoYear(m, d)) => {
            if (a.month(), a.day()) > (*m, *d) {
                return Err(refuse("the second date has no year and the order is not chronological"));
            }
            (*a, Date::new(a.year(), *m, *d).map_err(|_| refuse("invalid date"))?)
        }
        (DateLike::NoYear(m1, d1), DateLike::NoYear(m2, d2)) => {
            if (m1, d1) > (m2, d2) {
                return Err(refuse("dates without a year in reverse order are ambiguous"));
            }
            // Answer only if the difference is the same in a leap and a common year.
            let mk = |y: i16, m: i8, d: i8| Date::new(y, m, d).map_err(|_| refuse("invalid date without a year"));
            let x = days_between(mk(2023, *m1, *d1)?, mk(2023, *m2, *d2)?)?;
            let y = days_between(mk(2024, *m1, *d1)?, mk(2024, *m2, *d2)?)?;
            if x != y {
                return Err(refuse("the difference depends on the year (February 29); give the year"));
            }
            (mk(2023, *m1, *d1)?, mk(2023, *m2, *d2)?)
        }
    };
    let days = days_between(a, b)?.abs();
    let text = match (id, lang) {
        ("diffw", Lang::Ru) => {
            let (w, d) = (days / 7, days % 7);
            let weeks = format!("{w} {}", plural_ru(w, "неделя", "недели", "недель"));
            if d == 0 {
                format!("{weeks} ({})", count_days(days, lang))
            } else {
                format!("{weeks} и {} ({})", count_days(d, lang), count_days(days, lang))
            }
        }
        ("diffw", Lang::En) => {
            let (w, d) = (days / 7, days % 7);
            let weeks = format!("{w} {}", if w == 1 { "week" } else { "weeks" });
            if d == 0 {
                format!("{weeks} ({})", count_days(days, lang))
            } else {
                format!("{weeks} and {} ({})", count_days(d, lang), count_days(days, lang))
            }
        }
        ("diff_incl", Lang::Ru) => format!("{} (включая обе даты)", count_days(days + 1, lang)),
        ("diff_incl", Lang::En) => format!("{} (both dates included)", count_days(days + 1, lang)),
        (_, Lang::Ru) => format!("{} (если считать обе даты включительно — на один больше)", count_days(days, lang)),
        (_, Lang::En) => format!("{} (one more if both dates are counted)", count_days(days, lang)),
    };
    Ok(match id {
        "diff" => Answer::text(M, text).with_bare(days.to_string()),
        "diff_incl" => Answer::text(M, text).with_bare((days + 1).to_string()),
        _ => Answer::text(M, text),
    })
}

/// Apply a signed shift. Returns the date and whether the day was clamped.
fn apply_shift(d: Date, n: i64, unit: Unit) -> Result<(Date, bool), NotApplicable> {
    let span = match unit {
        Unit::Day => Span::new().try_days(n),
        Unit::Week => Span::new().try_days(n.checked_mul(7).ok_or_else(|| refuse("shift out of range"))?),
        Unit::Month => Span::new().try_months(n),
        Unit::Year => Span::new().try_years(n),
    }
    .map_err(|_| refuse("shift out of range"))?;
    let r = d.checked_add(span).map_err(|_| refuse("the resulting date is out of range"))?;
    if r.year() < GREGORIAN_FROM {
        return Err(refuse("the resulting date is before the Gregorian calendar"));
    }
    let clamped = matches!(unit, Unit::Month | Unit::Year) && r.day() != d.day();
    Ok((r, clamped))
}

fn shift(lang: Lang, d: Date, caps: &[(String, Cap)], sign: i64) -> AlgoResult {
    let n = caps.iter().find_map(|(_, c)| if let Cap::N(n) = c { Some(*n) } else { None }).unwrap_or(0);
    let unit = caps
        .iter()
        .find_map(|(_, c)| if let Cap::Unit(u) = c { Some(*u) } else { None })
        .ok_or_else(|| refuse("internal: no unit"))?;
    let (r, clamped) = apply_shift(d, sign * n, unit)?;
    let mut text = date_with_weekday(r, lang);
    if clamped {
        text.push_str(lang.pick(
            " — такого числа в итоговом месяце нет, взят последний день месяца",
            " — the target month has no such day, so its last day is used",
        ));
    }
    Ok(Answer::text(M, text).with_bare(iso(r)))
}

fn leap(lang: Lang, caps: &[(String, Cap)]) -> AlgoResult {
    let y = caps.iter().find_map(|(_, c)| if let Cap::N(n) = c { Some(*n) } else { None }).unwrap_or(0);
    let date = Date::new(y as i16, 1, 1).map_err(|_| refuse("year out of range"))?;
    let leap = date.in_leap_year();
    let days = if leap { 366 } else { 365 };
    let text = match (lang, leap) {
        (Lang::Ru, true) => format!("Да, {y} — високосный год ({days} дней)."),
        (Lang::Ru, false) => format!("Нет, {y} — не високосный год ({days} дней)."),
        (Lang::En, true) => format!("Yes, {y} is a leap year ({days} days)."),
        (Lang::En, false) => format!("No, {y} is not a leap year ({days} days)."),
    };
    let bare = match (lang, leap) {
        (Lang::Ru, true) => "Да",
        (Lang::Ru, false) => "Нет",
        (Lang::En, true) => "Yes",
        (Lang::En, false) => "No",
    };
    Ok(Answer::text(M, text).with_bare(bare))
}

fn days_in_year(lang: Lang, caps: &[(String, Cap)]) -> AlgoResult {
    let y = caps.iter().find_map(|(_, c)| if let Cap::N(n) = c { Some(*n) } else { None }).unwrap_or(0);
    let date = Date::new(y as i16, 1, 1).map_err(|_| refuse("year out of range"))?;
    let n = if date.in_leap_year() { 366 } else { 365 };
    Ok(Answer::text(M, count_days(n, lang)).with_bare(n.to_string()))
}

fn days_in_month(lang: Lang, caps: &[(String, Cap)]) -> AlgoResult {
    let (m, y) = caps
        .iter()
        .find_map(|(_, c)| if let Cap::Month(m, y) = c { Some((*m, *y)) } else { None })
        .ok_or_else(|| refuse("internal: no month"))?;
    let n = match y {
        Some(y) if y < GREGORIAN_FROM => return Err(refuse("years before 1583 depend on the calendar")),
        Some(y) => Date::new(y, m, 1).map_err(|_| refuse("invalid year"))?.days_in_month(),
        None if m == 2 => return Err(refuse("February has 28 or 29 days depending on the year; give the year")),
        None => Date::new(2023, m, 1).map_err(|_| refuse("invalid month"))?.days_in_month(),
    };
    let n = n as i64;
    Ok(Answer::text(M, count_days(n, lang)).with_bare(n.to_string()))
}

fn times(caps: &[(String, Cap)]) -> Vec<Time> {
    caps.iter().filter_map(|(_, c)| if let Cap::Time(t) = c { Some(*t) } else { None }).collect()
}

fn secs(t: Time) -> i64 {
    t.hour() as i64 * 3600 + t.minute() as i64 * 60 + t.second() as i64
}

fn hm(total_secs: i64) -> String {
    let s = total_secs.rem_euclid(86_400);
    if s % 60 == 0 {
        format!("{:02}:{:02}", s / 3600, (s / 60) % 60)
    } else {
        format!("{:02}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
    }
}

fn tdiff(lang: Lang, caps: &[(String, Cap)], in_minutes: bool) -> AlgoResult {
    let ts = times(caps);
    if ts.len() != 2 {
        return Err(refuse("time difference needs two times of day"));
    }
    let (a, b) = (secs(ts[0]), secs(ts[1]));
    let overnight = b < a;
    let d = if overnight { b + 86_400 - a } else { b - a };
    let (h, m, s) = (d / 3600, (d / 60) % 60, d % 60);
    if s != 0 {
        return Err(refuse("seconds in a time difference are not supported"));
    }
    let total_min = d / 60;
    let text = match lang {
        Lang::Ru => format!("{h} ч {m} мин ({total_min} мин){}", if overnight { ", через полночь" } else { "" }),
        Lang::En => format!("{h} h {m} min ({total_min} min){}", if overnight { ", across midnight" } else { "" }),
    };
    let a = Answer::text(M, text);
    Ok(if in_minutes { a.with_bare(total_min.to_string()) } else { a })
}

fn tshift(lang: Lang, caps: &[(String, Cap)], sign: i64) -> AlgoResult {
    let t = times(caps).first().copied().ok_or_else(|| refuse("internal: no time"))?;
    let mut delta = 0i64;
    let mut n_pending: Option<i64> = None;
    for (_, c) in caps {
        match c {
            Cap::N(n) => n_pending = Some(*n),
            Cap::TUnit(u) => {
                let n = n_pending.take().ok_or_else(|| refuse("internal: unit without number"))?;
                delta += n * if *u == TUnit::Hour { 3600 } else { 60 };
            }
            _ => {}
        }
    }
    let total = secs(t) + sign * delta;
    let days = total.div_euclid(86_400);
    let mut text = hm(total);
    if days != 0 {
        text.push_str(&match lang {
            Lang::Ru => {
                format!(" ({}{} {})", if days > 0 { "+" } else { "" }, days, plural_ru(days, "день", "дня", "дней"))
            }
            Lang::En => format!(
                " ({}{} {})",
                if days > 0 { "+" } else { "" },
                days,
                if days.abs() == 1 { "day" } else { "days" }
            ),
        });
    }
    Ok(Answer::text(M, text).with_bare(hm(total)))
}

fn unix(caps: &[(String, Cap)]) -> AlgoResult {
    let n = caps.iter().find_map(|(_, c)| if let Cap::N(n) = c { Some(*n) } else { None }).unwrap_or(-1);
    if n < 0 {
        return Err(refuse("timestamp too long: seconds or milliseconds? (only seconds up to 11 digits are accepted)"));
    }
    let ts = Timestamp::from_second(n).map_err(|_| refuse("timestamp out of range"))?;
    let z = ts.to_zoned_datetime(TimeZone::UTC);
    let dt = z.datetime();
    Ok(Answer::text(
        M,
        format!("{} {:02}:{:02}:{:02} UTC", iso(dt.date()), dt.time().hour(), dt.time().minute(), dt.time().second()),
    )
    .with_bare(format!(
        "{} {:02}:{:02}:{:02}",
        iso(dt.date()),
        dt.time().hour(),
        dt.time().minute(),
        dt.time().second()
    )))
}

fn fmt_offset(o: Offset) -> String {
    let s = o.seconds();
    let sign = if s < 0 { '-' } else { '+' };
    let a = s.unsigned_abs();
    format!("{sign}{:02}:{:02}", a / 3600, (a / 60) % 60)
}

/// True when the zone's offset has been constant since 2025-01-01 (bundled tzdb).
fn constant_offset(tz: &TimeZone) -> bool {
    let start = Timestamp::from_second(1_735_689_600).expect("valid timestamp");
    tz.following(start).next().is_none()
}

fn tz_convert(lang: Lang, caps: &[(String, Cap)]) -> AlgoResult {
    let zones: Vec<Zone> =
        caps.iter().filter_map(|(_, c)| if let Cap::Zone(z) = c { Some(z.clone()) } else { None }).collect();
    if zones.len() != 2 {
        return Err(refuse("internal: two zones expected"));
    }
    // RU pattern 1 ("сколько времени в A, когда в B T") lists the target first.
    let target_first = caps.first().is_some_and(|(n, _)| n == "tz");
    let (from, to) = if target_first { (&zones[1], &zones[0]) } else { (&zones[0], &zones[1]) };
    let when = caps.iter().find_map(|(_, c)| match c {
        Cap::Time(t) => Some((None, *t)),
        Cap::DateTime(dt) => Some((Some(dt.date()), dt.time())),
        _ => None,
    });
    let (date, time) = when.ok_or_else(|| refuse("internal: no time"))?;
    match date {
        Some(d) => {
            let dt = DateTime::from_parts(d, time);
            let src = from.tz.to_ambiguous_zoned_datetime(dt).unambiguous().map_err(|_| {
                refuse("this local time does not exist or is ambiguous (DST change) in the source zone")
            })?;
            let dst = src.with_time_zone(to.tz.clone());
            let ddt = dst.datetime();
            Ok(Answer::text(
                M,
                format!("{} {} ({}, UTC{})", iso(ddt.date()), hm(secs(ddt.time())), to.label, fmt_offset(dst.offset())),
            )
            .with_bare(format!("{} {}", iso(ddt.date()), hm(secs(ddt.time())))))
        }
        None => {
            if !constant_offset(&from.tz) || !constant_offset(&to.tz) {
                return Err(refuse("the offset depends on the date (DST); give the date"));
            }
            let now = Timestamp::from_second(1_767_225_600).expect("valid timestamp");
            let (fo, to_off) = (from.tz.to_offset(now), to.tz.to_offset(now));
            let total = secs(time) - fo.seconds() as i64 + to_off.seconds() as i64;
            let days = total.div_euclid(86_400);
            let day_note = match (days, lang) {
                (0, _) => "",
                (1, Lang::Ru) => " следующего дня",
                (-1, Lang::Ru) => " предыдущего дня",
                (1, Lang::En) => " the next day",
                (_, Lang::En) => " the previous day",
                (_, Lang::Ru) => " другого дня",
            };
            Ok(Answer::text(M, format!("{}{day_note} ({}, UTC{})", hm(total), to.label, fmt_offset(to_off)))
                .with_bare(hm(total)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::FixedClock;

    fn ok(s: &str) -> String {
        match solve(&Input::new(s)) {
            Ok(a) => a.text,
            Err(e) => panic!("`{s}` -> NotApplicable: {e}"),
        }
    }

    #[test]
    fn differences() {
        assert!(ok("сколько дней между 1 марта 2024 и 15 апреля 2024").starts_with("45 дней"));
        assert!(ok("сколько дней между 1 марта и 15 апреля 2024").starts_with("45 дней"));
        assert!(ok("how many days between 2024-01-01 and 2024-12-31").starts_with("365 days"));
        assert!(ok("сколько дней между 01.01.2023 и 01.01.2024").starts_with("365 дней"));
        assert!(ok("how many days between March 1 and April 15").starts_with("45 days"));
        assert!(solve(&Input::new("how many days between February 1 and March 1")).is_err());
        assert!(ok("сколько дней с 1 марта 2024 по 10 марта 2024 включительно").starts_with("10 дней"));
        assert!(solve(&Input::new("сколько дней с 1 марта 2024 по 10 марта 2024")).is_err());
        assert!(ok("сколько недель между 2024-01-01 и 2024-02-15").starts_with("6 недель и 3 дня"));
    }

    #[test]
    fn weekdays_and_shifts() {
        assert_eq!(ok("какой день недели был 1 марта 2024"), "пятница");
        assert_eq!(ok("what day of the week is 2026-12-02?"), "Wednesday");
        assert_eq!(ok("what day of the week was July 4, 1776"), "Thursday");
        assert!(ok("+90 дней от 2025-01-31").starts_with("2025-05-01"));
        assert!(ok("2025-01-31 + 1 месяц").starts_with("2025-02-28"));
        assert!(ok("2025-01-31 + 1 месяц").contains("последний день"));
        assert!(ok("what date is 10 days before March 5, 2024").starts_with("2024-02-24"));
        assert!(ok("какая дата будет через 2 недели после 25.12.2024").starts_with("2025-01-08"));
    }

    #[test]
    fn day_of_year_and_now_relative_time() {
        assert_eq!(ok("какой по счёту день года 31 декабря 2024"), "366-й день года");
        assert_eq!(ok("what day of the year is March 1, 2023"), "day 60 of the year");
        assert_eq!(ok("номер дня в году для 2025-02-10 (1 января — день 1)"), "41-й день года");
        assert!(solve(&Input::new("which day of the year is 2023-01-05 (January 1 is day 0)")).is_err());
        assert_eq!(ok("Сейчас 22:50. Который час будет через 1 час 25 минут?"), "00:15 (+1 день)");
        assert_eq!(ok("It's 9:05 now. What time will it be in 3 hours?"), "12:05");
        assert_eq!(ok("the time is 07:00, what time was it 30 minutes ago"), "06:30");
        // Without the current time (no clock) there is no answer.
        assert!(solve(&Input::new("what time will it be in 2 hours")).is_err());
    }

    #[test]
    fn leap_and_months() {
        assert!(ok("2024 високосный год?").starts_with("Да"));
        assert!(ok("is 1900 a leap year").starts_with("No"));
        assert!(ok("является ли 2000 високосным").starts_with("Да"));
        assert_eq!(ok("сколько дней в феврале 2024 года"), "29 дней");
        assert_eq!(ok("how many days in April"), "30 days");
        assert!(solve(&Input::new("сколько дней в феврале")).is_err());
    }

    #[test]
    fn slash_after_non_ascii_does_not_panic() {
        // Regression: the IANA-name scan sliced inside a multi-byte letter before `/`.
        for s in ["Переведи 60 км/ч в м/с", "сколько дней между 1 марта/2024", "ё/ё", "é/Moscow"]
        {
            let _ = solve(&Input::new(s));
        }
    }

    #[test]
    fn relative_needs_reference() {
        assert!(solve(&Input::new("what day is tomorrow")).is_err());
        assert!(solve(&Input::new("какое число будет через 10 дней")).is_err());
        assert!(ok("сегодня 2024-02-28, какое число будет через 2 дня").starts_with("2024-03-01"));
        let clock = FixedClock(Timestamp::from_second(1_709_251_200).unwrap().to_zoned_datetime(TimeZone::UTC));
        let a = solve(&Input::new("what day is tomorrow").with_clock(Some(&clock))).unwrap();
        assert!(a.text.starts_with("2024-03-02"), "{}", a.text);
    }

    #[test]
    fn time_and_zones() {
        assert!(ok("сколько времени между 9:15 и 17:40").starts_with("8 ч 25 мин"));
        assert_eq!(ok("15:30 + 2 часа 45 минут"), "18:15");
        assert!(ok("23:00 + 2 часа").starts_with("01:00 (+1"));
        assert!(ok("convert unix timestamp 1700000000 to date").starts_with("2023-11-14 22:13:20 UTC"));
        assert!(ok("сколько времени в Токио, когда в Москве 15:00").starts_with("21:00"));
        assert!(ok("convert 2024-07-01 12:00 London to Tokyo").starts_with("2024-07-01 20:00"));
        assert!(ok("convert 2024-01-15 12:00 London to Tokyo").starts_with("2024-01-15 21:00"));
        assert!(solve(&Input::new("convert 12:00 London to Tokyo")).is_err());
        assert!(solve(&Input::new("convert 12:00 EST to Tokyo")).is_err());
        assert!(ok("15:00 utc+3 in utc").starts_with("12:00"));
        assert!(solve(&Input::new("convert 2024-03-31 01:30 Europe/London to UTC")).is_err());
    }

    #[test]
    fn ambiguous_dates_refused() {
        for s in [
            "what day of the week is 2/3/2024",
            "сколько дней между 01.03.24 и 01.04.24",
            "какой день недели 01-03-2024",
            "какой день недели 30 февраля 2024",
            "what day of the week is March 1",
            "1 марта 2024",
        ] {
            assert!(solve(&Input::new(s)).is_err(), "`{s}` must be NotApplicable");
        }
    }
}
