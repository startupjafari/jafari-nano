//! Localization of the human output of the CLI (TD-052): Kazakh, Russian, English.
//!
//! - [`Lang`] is chosen once per process: `--lang` > `JAFARI_NANO_LANG` > the POSIX locale
//!   (`LC_ALL`, `LC_MESSAGES`, `LANG`) > English. See [`detect`].
//! - Messages are typed constants ([`Msg`]) declared with [`messages!`] in `catalog/*.rs`:
//!   every message has all three languages by construction (the macro requires `en`, `ru`
//!   and `kk`), and a test checks that the placeholders (`{name}`) agree.
//! - `--json` output is never translated: JSON values are built from data, and the few
//!   human strings inside JSON (doctor summaries, error messages) stay English
//!   ([`Msg::en`], [`Msg::both`]).
//! - Errors keep their English text (it goes into `--json` and logs); the human renderer
//!   localizes the frame by error code and swaps in the localized detail of messages the CLI
//!   produced itself ([`err`], [`localize_detail`]).
//! - clap help texts are translated at runtime ([`help`]).

pub mod catalog;
pub mod help;

use std::ffi::OsString;
use std::fmt::Display;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

/// Environment variable that selects the language (below `--lang`).
pub const LANG_ENV: &str = "JAFARI_NANO_LANG";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, clap::ValueEnum)]
pub enum Lang {
    /// Қазақша.
    Kk,
    /// Русский.
    Ru,
    /// English.
    En,
}

impl Lang {
    #[cfg(test)]
    pub const ALL: [Lang; 3] = [Lang::Kk, Lang::Ru, Lang::En];

    #[cfg(test)]
    pub fn code(self) -> &'static str {
        match self {
            Lang::Kk => "kk",
            Lang::Ru => "ru",
            Lang::En => "en",
        }
    }

    /// A language tag or POSIX locale name: `kk`, `kk-KZ`, `ru_RU.UTF-8`, `en_US@euro`.
    /// Only the primary subtag counts; anything else (`C`, `POSIX`, `de_DE`) is `None`.
    pub fn parse(s: &str) -> Option<Lang> {
        let primary = s.trim().split(['_', '-', '.', '@']).next().unwrap_or("").to_ascii_lowercase();
        match primary.as_str() {
            "kk" | "kaz" => Some(Lang::Kk),
            "ru" | "rus" => Some(Lang::Ru),
            "en" | "eng" => Some(Lang::En),
            _ => None,
        }
    }

    fn from_u8(v: u8) -> Lang {
        match v {
            1 => Lang::Kk,
            2 => Lang::Ru,
            _ => Lang::En,
        }
    }

    fn as_u8(self) -> u8 {
        match self {
            Lang::En => 0,
            Lang::Kk => 1,
            Lang::Ru => 2,
        }
    }
}

static CURRENT: AtomicU8 = AtomicU8::new(0);

/// The language of this process (English until [`set_lang`]).
pub fn lang() -> Lang {
    OVERRIDE.with(|o| o.get()).unwrap_or_else(|| Lang::from_u8(CURRENT.load(Ordering::Relaxed)))
}

pub fn set_lang(l: Lang) {
    CURRENT.store(l.as_u8(), Ordering::Relaxed);
}

thread_local! {
    /// Per-thread override (see [`with_lang`]); wins over the process language.
    static OVERRIDE: std::cell::Cell<Option<Lang>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with the language of this thread set to `l` (English values for JSON built by
/// code that formats through the catalog, e.g. byte sizes).
pub fn with_lang<T>(l: Lang, f: impl FnOnce() -> T) -> T {
    let prev = OVERRIDE.with(|o| o.replace(Some(l)));
    let out = f();
    OVERRIDE.with(|o| o.set(prev));
    out
}

/// The value of `--lang` on the command line, if any (`--lang kk` or `--lang=kk`). The
/// scan stops at `--` and at the `benchmark` passthrough, whose arguments are not ours.
fn lang_flag(args: &[OsString]) -> Option<&str> {
    let mut it = args.iter().skip(1).filter_map(|a| a.to_str());
    while let Some(a) = it.next() {
        match a {
            "--" | "benchmark" => return None,
            "--lang" => return it.next(),
            _ => {
                if let Some(v) = a.strip_prefix("--lang=") {
                    return Some(v);
                }
            }
        }
    }
    None
}

/// The language for this invocation: `--lang` > `JAFARI_NANO_LANG` > `LC_ALL` >
/// `LC_MESSAGES` > `LANG` > English. For the locale variables the first non-empty one
/// decides (POSIX precedence), so `LC_ALL=C` means English even with `LANG=ru_RU.UTF-8`.
/// An invalid `--lang` value falls through here; clap then reports it.
pub fn detect(args: &[OsString], env: impl Fn(&str) -> Option<String>) -> Lang {
    if let Some(l) = lang_flag(args).and_then(Lang::parse) {
        return l;
    }
    if let Some(l) = env(LANG_ENV).as_deref().and_then(Lang::parse) {
        return l;
    }
    for var in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Some(v) = env(var).filter(|v| !v.trim().is_empty()) {
            return Lang::parse(&v).unwrap_or(Lang::En);
        }
    }
    Lang::En
}

/// One user-facing message in the three languages. Placeholders are `{name}`; values are
/// formatted by the caller (numbers, sizes), so the templates carry no format specs.
#[derive(Debug, Clone, Copy)]
pub struct Msg {
    /// `module::NAME`, for tests and diagnostics.
    pub id: &'static str,
    pub en: &'static str,
    pub ru: &'static str,
    pub kk: &'static str,
}

/// Placeholder values: `(name, value)`.
pub type Args<'a> = [(&'a str, &'a dyn Display)];

impl Msg {
    pub fn text_in(&self, l: Lang) -> &'static str {
        match l {
            Lang::En => self.en,
            Lang::Ru => self.ru,
            Lang::Kk => self.kk,
        }
    }

    /// The template in the current language.
    pub fn s(&self) -> &'static str {
        self.text_in(lang())
    }

    pub fn fmt_in(&self, l: Lang, args: &Args<'_>) -> String {
        fill(self.text_in(l), args)
    }

    /// Formatted in the current language.
    pub fn fmt(&self, args: &Args<'_>) -> String {
        self.fmt_in(lang(), args)
    }

    /// Formatted in English (machine-facing text: JSON, logs, error values).
    pub fn en(&self, args: &Args<'_>) -> String {
        self.fmt_in(Lang::En, args)
    }

    /// `(English, current language)`.
    pub fn both(&self, args: &Args<'_>) -> (String, String) {
        (self.en(args), self.fmt(args))
    }
}

/// Replace `{name}` with the value of `name`. Unknown names and other braces (`{"a": 1}`,
/// `{...}`) are kept as they are.
pub fn fill(template: &str, args: &Args<'_>) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        let end = after.find('}');
        let name = end.map(|e| &after[..e]);
        match name.and_then(|n| args.iter().find(|(k, _)| *k == n)) {
            Some((_, v)) => {
                use std::fmt::Write as _;
                let _ = write!(out, "{v}");
                rest = &after[end.unwrap_or(0) + 1..];
            }
            None => {
                out.push('{');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Placeholder names of a template: `{ident}` with `ident` = `[a-z_][a-z0-9_]*`.
pub fn placeholders(template: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        let after = &rest[start + 1..];
        if let Some(end) = after.find('}') {
            let name = &after[..end];
            let ident = !name.is_empty()
                && name.chars().next().is_some_and(|c| c.is_ascii_lowercase() || c == '_')
                && name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
            if ident && !out.contains(&name) {
                out.push(name);
            }
        }
        rest = after;
    }
    out.sort_unstable();
    out
}

/// Declare messages: `NAME { en: "...", ru: "...", kk: "..." }`. Generates one `pub const`
/// per message and `ALL` (for the catalog tests).
#[macro_export]
macro_rules! messages {
    ($( $(#[$meta:meta])* $name:ident { en: $en:expr, ru: $ru:expr, kk: $kk:expr $(,)? } )*) => {
        $(
            $(#[$meta])*
            pub const $name: $crate::i18n::Msg = $crate::i18n::Msg {
                id: concat!(module_path!(), "::", stringify!($name)),
                en: $en,
                ru: $ru,
                kk: $kk,
            };
        )*
        /// Every message of this module.
        #[allow(dead_code)]
        pub const ALL: &[$crate::i18n::Msg] = &[$($name),*];
    };
}

/// `tr!(MSG)` → the text in the current language; `tr!(MSG, id = x, n = 3)` → formatted.
#[macro_export]
macro_rules! tr {
    ($m:expr) => {
        $m.s().to_string()
    };
    ($m:expr, $($k:ident = $v:expr),+ $(,)?) => {
        $m.fmt(&[$((stringify!($k), &$v as &dyn ::std::fmt::Display)),+])
    };
}

/// `tr_en!` → English (JSON values, error values).
#[macro_export]
macro_rules! tr_en {
    ($m:expr) => {
        $m.en.to_string()
    };
    ($m:expr, $($k:ident = $v:expr),+ $(,)?) => {
        $m.en(&[$((stringify!($k), &$v as &dyn ::std::fmt::Display)),+])
    };
}

/// `tr_both!` → `(English, current language)`.
#[macro_export]
macro_rules! tr_both {
    ($m:expr) => {
        ($m.en.to_string(), $m.s().to_string())
    };
    ($m:expr, $($k:ident = $v:expr),+ $(,)?) => {
        $m.both(&[$((stringify!($k), &$v as &dyn ::std::fmt::Display)),+])
    };
}

/// `err!(MSG, ...)` → the English text for a `NanoError` value; the localized text is
/// remembered so the human error renderer can show it ([`localize_detail`]).
#[macro_export]
macro_rules! err {
    ($m:expr) => {
        $crate::i18n::remember($m.en.to_string(), $m.s().to_string())
    };
    ($m:expr, $($k:ident = $v:expr),+ $(,)?) => {{
        let (en, loc) = $m.both(&[$((stringify!($k), &$v as &dyn ::std::fmt::Display)),+]);
        $crate::i18n::remember(en, loc)
    }};
}

/// English → localized texts of errors raised by this process. A CLI run raises a handful;
/// the cap only guards a long `chat` session.
static ERRORS: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());
const MAX_REMEMBERED: usize = 256;

/// Remember the translation of an English error text; returns the English text.
pub fn remember(en: String, localized: String) -> String {
    if en != localized
        && let Ok(mut v) = ERRORS.lock()
    {
        if v.len() >= MAX_REMEMBERED {
            v.remove(0);
        }
        if !v.iter().any(|(e, _)| *e == en) {
            v.push((en.clone(), localized));
        }
    }
    en
}

/// The detail of an error in the current language: every remembered English fragment it
/// contains is replaced by its translation (errors nest: "cannot reach …: <inner>").
/// Anything else (messages from libraries, the daemon, the OS) stays as it is.
pub fn localize_detail(text: &str) -> String {
    let Ok(v) = ERRORS.lock() else { return text.to_string() };
    let mut out = text.to_string();
    // Longest first, so an outer message wins over a fragment of it.
    let mut pairs: Vec<&(String, String)> = v.iter().filter(|(en, _)| out.contains(en.as_str())).collect();
    pairs.sort_by_key(|(en, _)| std::cmp::Reverse(en.len()));
    for (en, loc) in pairs {
        out = out.replace(en.as_str(), loc);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lang_parse_and_detect() {
        assert_eq!(Lang::parse("kk_KZ.UTF-8"), Some(Lang::Kk));
        assert_eq!(Lang::parse("ru-RU"), Some(Lang::Ru));
        assert_eq!(Lang::parse("EN"), Some(Lang::En));
        assert_eq!(Lang::parse("C.UTF-8"), None);
        assert_eq!(Lang::parse("de_DE"), None);
        let os = |a: &[&str]| a.iter().map(OsString::from).collect::<Vec<_>>();
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
        };
        assert_eq!(detect(&os(&["x", "--lang", "kk"]), env(&[(LANG_ENV, "ru")])), Lang::Kk);
        assert_eq!(detect(&os(&["x", "info", "--lang=ru"]), env(&[])), Lang::Ru);
        assert_eq!(detect(&os(&["x"]), env(&[(LANG_ENV, "ru"), ("LANG", "kk_KZ")])), Lang::Ru);
        assert_eq!(detect(&os(&["x"]), env(&[("LANG", "kk_KZ.UTF-8")])), Lang::Kk);
        assert_eq!(detect(&os(&["x"]), env(&[("LC_ALL", "C"), ("LANG", "ru_RU.UTF-8")])), Lang::En);
        assert_eq!(detect(&os(&["x"]), env(&[("LC_ALL", ""), ("LC_MESSAGES", "ru_RU")])), Lang::Ru);
        assert_eq!(detect(&os(&["x", "--lang", "xx"]), env(&[("LANG", "ru_RU")])), Lang::Ru, "invalid flag");
        assert_eq!(detect(&os(&["x", "benchmark", "--lang", "kk"]), env(&[])), Lang::En, "passthrough");
        assert_eq!(detect(&os(&["x"]), env(&[])), Lang::En);
    }

    #[test]
    fn fill_and_placeholders() {
        let n = 3;
        assert_eq!(fill("{n} of {id}: {\"error\": {...}}", &[("n", &n), ("id", &"m")]), "3 of m: {\"error\": {...}}");
        assert_eq!(fill("{missing} {", &[]), "{missing} {");
        assert_eq!(placeholders("{b} {a} {a} {\"x\"} {...} {Not}"), vec!["a", "b"]);
    }

    #[test]
    fn remembered_errors_are_localized_inside_other_text() {
        let en = remember("no daemon is running (test)".into(), "демон іске қосылмаған (test)".into());
        let wrapped = format!("not ready: {en}; retry");
        assert_eq!(localize_detail(&wrapped), "not ready: демон іске қосылмаған (test); retry");
        assert_eq!(localize_detail("unrelated"), "unrelated");
    }
}
