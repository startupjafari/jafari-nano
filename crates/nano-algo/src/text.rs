//! Text transforms: sort (lines/words/numbers), unique, reverse, change case, counts
//! (characters, letters, words, lines, occurrences), trim/squeeze whitespace, filter lines.
//!
//! Request shape: `<command>: <payload>`, `<command>\n<payload lines>` or a command with
//! a quoted payload (`переверни строку «привет»`). The command must be recognized exactly.
//!
//! Definitions (documented, deterministic):
//! - characters = extended grapheme clusters (UAX #29), so `й`, `ё`, emoji count as one;
//! - a word = a whitespace-separated token containing at least one letter or digit;
//! - alphabetical order (RU/EN collation): punctuation < digits < Latin < Cyrillic;
//!   case-insensitive first, `ё` sorts with `е` (then after it), Latin diacritics with the
//!   base letter; ties: lowercase before uppercase, then code points. Letters of other
//!   scripts → `NotApplicable`;
//! - lists of numbers sort numerically; "unique" keeps the first occurrence.

use crate::common::{AlgoResult, Answer, Input, Lang, Module, NotApplicable, na, refuse};
use crate::datetime::plural_ru;
use crate::num;
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

const M: Module = Module::Text;
const MAX_PAYLOAD: usize = 100_000;

/// Split a request into (folded command, payload). `None` when there is no clear payload.
pub(crate) fn split_command(text: &str) -> Option<(String, String)> {
    let text = text.trim();
    let fold = |s: &str| s.to_lowercase().replace('ё', "е");
    if let Some((first, rest)) = text.split_once('\n') {
        let first = first.trim();
        // "команда: payload\nmore payload" — the payload starts after the colon.
        if let Some((cmd, inline)) = first.split_once(':')
            && !inline.trim().is_empty()
            && !looks_like_text_with_colon(cmd)
        {
            return Some((fold(cmd), format!("{}\n{}", inline.trim_start(), rest)));
        }
        let cmd = first.trim_end_matches(':');
        return Some((fold(cmd), rest.to_string()));
    }
    if let Some((cmd, payload)) = text.split_once(':')
        && !looks_like_text_with_colon(cmd)
    {
        let payload = strip_quotes(payload.trim());
        return Some((fold(cmd), payload.to_string()));
    }
    // Quoted payload: the last quoted span.
    for (open, close) in [('«', '»'), ('"', '"'), ('“', '”'), ('\'', '\'')] {
        if let Some(e) = text.rfind(close)
            && let Some(s) = text[..e].rfind(open)
            && s + open.len_utf8() <= e
        {
            let payload = &text[s + open.len_utf8()..e];
            let cmd = format!("{} {}", &text[..s], &text[e + close.len_utf8()..]);
            return Some((fold(cmd.trim()), payload.to_string()));
        }
    }
    None
}

/// "15:30" style colons inside the command are not separators.
fn looks_like_text_with_colon(cmd: &str) -> bool {
    cmd.trim().is_empty() || cmd.ends_with(|c: char| c.is_ascii_digit())
}

/// `«text»`, `"text"`, `“text”` (optionally followed by sentence punctuation) → `text`.
fn strip_quotes(s: &str) -> &str {
    let t = s.trim_end_matches(['.', '!', '?', ' ']);
    for (o, c) in [('«', '»'), ('"', '"'), ('“', '”')] {
        if let Some(inner) = t.strip_prefix(o).and_then(|x| x.strip_suffix(c))
            && !inner.contains(o)
            && !inner.contains(c)
        {
            return inner;
        }
    }
    s
}

/// Words a text command may consist of (besides quoted arguments): operation phrases and
/// neutral words. Anything else ("первый", "аббревиатуру", "acronym") means the command asks
/// for something this module does not do, so it refuses instead of half-answering.
const ALLOWED: &[&str] = &[
    // RU verbs, objects, prepositions.
    "преобразуй",
    "преобразуйте",
    "переведи",
    "переведите",
    "сделай",
    "сделайте",
    "напиши",
    "напишите",
    "выведи",
    "выведите",
    "верни",
    "верните",
    "запиши",
    "перепиши",
    "приведи",
    "приведите",
    "дай",
    "покажи",
    "в",
    "во",
    "на",
    "по",
    "из",
    "и",
    "с",
    "со",
    "для",
    "к",
    "от",
    "до",
    "это",
    "этот",
    "эту",
    "эти",
    "этих",
    "этом",
    "этой",
    "следующий",
    "следующую",
    "следующие",
    "следующих",
    "данный",
    "данную",
    "данные",
    "строку",
    "строка",
    "строки",
    "строке",
    "строк",
    "строках",
    "текст",
    "текста",
    "тексте",
    "слово",
    "слова",
    "слов",
    "словах",
    "слове",
    "буква",
    "буквы",
    "букву",
    "букв",
    "символ",
    "символа",
    "символов",
    "символы",
    "регистр",
    "регистре",
    "верхний",
    "верхнем",
    "нижний",
    "нижнем",
    "заглавной",
    "заглавными",
    "большой",
    "большими",
    "прописными",
    "строчными",
    "маленькими",
    "капсом",
    "каждое",
    "каждого",
    "каждом",
    "переверни",
    "переверните",
    "разверни",
    "задом",
    "наперед",
    "порядок",
    "порядке",
    "обратном",
    "обратный",
    "отсортируй",
    "отсортируйте",
    "сортируй",
    "отсортировать",
    "упорядочь",
    "упорядочи",
    "алфавиту",
    "алфавитном",
    "возрастанию",
    "убыванию",
    "числа",
    "чисел",
    "удали",
    "удалите",
    "убери",
    "уберите",
    "дубликаты",
    "повторы",
    "повторяющиеся",
    "уникальные",
    "без",
    "повторов",
    "учета",
    "сколько",
    "раз",
    "встречается",
    "встречаются",
    "повторяется",
    "встретилось",
    "количество",
    "число",
    "посчитай",
    "подсчитай",
    "длина",
    "длину",
    "пробелов",
    "пробелами",
    "пробел",
    "пробелы",
    "лишние",
    "краям",
    "обрежь",
    "обрезать",
    "оставь",
    "только",
    "содержащие",
    "содержат",
    "которые",
    "подстрока",
    "подстроку",
    "последовательность",
    "через",
    "запятую",
    "пожалуйста",
    "включая",
    "учитывая",
    "все",
    "всех",
    "замени",
    "замените",
    "заменить",
    "поменяй",
    "составь",
    "составьте",
    "аббревиатуру",
    "аббревиатура",
    "первых",
    "буквами",
    "буквам",
    "первую",
    "первые",
    // EN.
    "convert",
    "change",
    "turn",
    "make",
    "put",
    "transform",
    "write",
    "output",
    "return",
    "give",
    "show",
    "rewrite",
    "to",
    "into",
    "in",
    "the",
    "a",
    "an",
    "this",
    "these",
    "following",
    "given",
    "string",
    "strings",
    "text",
    "word",
    "words",
    "letter",
    "letters",
    "character",
    "characters",
    "char",
    "chars",
    "case",
    "uppercase",
    "upper",
    "lowercase",
    "lower",
    "capital",
    "caps",
    "title",
    "titlecase",
    "capitalize",
    "first letter",
    "each",
    "every",
    "all",
    "reverse",
    "reversed",
    "backwards",
    "mirror",
    "order",
    "sort",
    "sorted",
    "alphabetically",
    "alphabetical",
    "alphabetize",
    "ascending",
    "descending",
    "numbers",
    "number of",
    "remove",
    "delete",
    "duplicates",
    "duplicate",
    "deduplicate",
    "dedupe",
    "unique",
    "how",
    "many",
    "times",
    "does",
    "do",
    "occur",
    "occurs",
    "appear",
    "appears",
    "count",
    "length",
    "of",
    "without",
    "spaces",
    "space",
    "excluding",
    "not",
    "counting",
    "are",
    "is",
    "there",
    "extra",
    "whitespace",
    "trim",
    "strip",
    "collapse",
    "normalize",
    "squeeze",
    "lines",
    "line",
    "keep",
    "only",
    "containing",
    "contain",
    "contains",
    "that",
    "filter",
    "drop",
    "exclude",
    "separated",
    "by",
    "comma",
    "commas",
    "please",
    "insensitive",
    "ignoring",
    "ignore",
    "substring",
    "sequence",
    "and",
    "them",
    "it",
    "with",
    "z",
    "including",
    "replace",
    "substitute",
    "from",
    "first",
    "acronym",
    "abbreviation",
    "initials",
];

/// Quoted argument inside the command (`слово «кот»`, `'error'`).
fn quoted_arg(cmd: &str) -> Option<String> {
    for (o, c) in [('«', '»'), ('"', '"'), ('“', '”'), ('\'', '\''), ('`', '`')] {
        if let Some(s) = cmd.find(o) {
            let after = &cmd[s + o.len_utf8()..];
            if let Some(e) = after.find(c) {
                let arg = &after[..e];
                if !arg.is_empty() {
                    return Some(arg.to_string());
                }
            }
        }
    }
    None
}

/// All quoted arguments inside the command, in order.
fn quoted_args(cmd: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut close: Option<char> = None;
    let mut cur = String::new();
    for ch in cmd.chars() {
        match close {
            Some(c) if ch == c => {
                out.push(std::mem::take(&mut cur));
                close = None;
            }
            Some(_) => cur.push(ch),
            None => {
                close = match ch {
                    '«' => Some('»'),
                    '"' => Some('"'),
                    '“' => Some('”'),
                    '`' => Some('`'),
                    _ => None,
                }
            }
        }
    }
    out
}

fn has(cmd: &str, keys: &[&str]) -> bool {
    keys.iter().any(|k| cmd.contains(k))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unit {
    Lines,
    Words,
    Chars,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Op {
    Sort(Option<Unit>, bool),
    Unique(Option<Unit>, bool),
    Reverse(Unit),
    ReverseEachWord,
    Upper,
    Lower,
    Title,
    Capitalize,
    CountChars(bool),
    CountLetters,
    CountWords,
    CountLines,
    Occurrences(Occ, String),
    Trim,
    Squeeze,
    Filter(bool, String, bool),
    RemoveSpaces,
    /// (from, to, whole words only)
    Replace(String, String, bool),
    Acronym,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Occ {
    Word,
    Letter,
    Substring,
}

fn unit_of(cmd: &str) -> Option<Unit> {
    if has(cmd, &["строки", "строк", "lines", "line"]) {
        Some(Unit::Lines)
    } else if has(cmd, &["слова", "слов", "words", "numbers", "числа", "чисел", "items", "элементы", "список", "list"])
    {
        Some(Unit::Words)
    } else {
        None
    }
}

fn classify(cmd: &str) -> Result<Option<Op>, NotApplicable> {
    let mut ops: Vec<Op> = Vec::new();
    let ci = has(
        cmd,
        &[
            "без учета регистра",
            "без учёта регистра",
            "case-insensitive",
            "case insensitive",
            "ignoring case",
            "ignore case",
        ],
    );
    let desc = has(
        cmd,
        &[
            "по убыванию",
            "в обратном порядке",
            "обратном алфавитном",
            "descending",
            "reverse",
            "z to a",
            "от я до а",
            "largest first",
        ],
    );
    let sort = has(
        cmd,
        &[
            "отсортируй",
            "сортируй",
            "отсортировать",
            "упорядочь",
            "упорядочи",
            "sort",
            "alphabetize",
            "по алфавиту",
            "alphabetical order",
            "in order",
        ],
    );
    if sort {
        ops.push(Op::Sort(unit_of(cmd), desc));
    }
    if has(
        cmd,
        &[
            "удали дубликаты",
            "убери дубликаты",
            "удали повторы",
            "убери повторы",
            "удали повторяющиеся",
            "убери повторяющиеся",
            "уникальные",
            "без повторов",
            "remove duplicates",
            "remove duplicate",
            "deduplicate",
            "dedupe",
            "unique",
        ],
    ) {
        ops.push(Op::Unique(unit_of(cmd), ci));
    }
    let rev_verb = has(cmd, &["переверни", "разверни", "задом наперед", "задом наперёд", "backwards", "mirror"]);
    if rev_verb || (!sort && has(cmd, &["в обратном порядке", "reverse"])) {
        if has(cmd, &["каждое слово", "each word", "every word"]) {
            ops.push(Op::ReverseEachWord);
        } else if has(cmd, &["порядок слов", "слова", "word order", "the words", "words"]) {
            ops.push(Op::Reverse(Unit::Words));
        } else if has(cmd, &["порядок строк", "строки", "the lines", "lines", "line order"]) {
            ops.push(Op::Reverse(Unit::Lines));
        } else {
            ops.push(Op::Reverse(Unit::Chars));
        }
    }
    if has(
        cmd,
        &[
            "в верхний регистр",
            "верхнем регистре",
            "заглавными буквами",
            "прописными",
            "капсом",
            "uppercase",
            "upper case",
            "to upper",
            "all caps",
            "capital letters",
        ],
    ) {
        ops.push(Op::Upper);
    }
    if has(
        cmd,
        &[
            "в нижний регистр",
            "нижнем регистре",
            "строчными",
            "маленькими буквами",
            "lowercase",
            "lower case",
            "to lower",
        ],
    ) {
        ops.push(Op::Lower);
    }
    let every_word = has(
        cmd,
        &["каждое слово", "каждого слова", "всех слов", "every word", "each word", "all words", "all the words"],
    );
    if has(
        cmd,
        &[
            "каждое слово с заглавной",
            "каждое слово с большой",
            "с заглавной буквы каждое слово",
            "с большой буквы каждое слово",
            "title case",
            "titlecase",
            "capitalize each word",
            "capitalize every word",
            "capitalize all words",
        ],
    ) || (every_word && has(cmd, &["capitalize", "заглавн", "с большой"]))
    {
        ops.push(Op::Title);
    } else if has(
        cmd,
        &[
            "с заглавной буквы",
            "с большой буквы",
            "capitalize the first letter",
            "sentence case",
            "capitalize first letter",
        ],
    ) {
        ops.push(Op::Capitalize);
    }
    let occ_markers = [
        "сколько раз встречается",
        "сколько раз встречаются",
        "сколько раз повторяется",
        "сколько раз встретилось",
        "сколько раз",
        "how many times",
        "count occurrences",
        "count the occurrences",
        "number of occurrences",
    ];
    if has(cmd, &occ_markers) {
        let target = quoted_arg(cmd).ok_or_else(|| refuse("occurrence count needs a quoted target"))?;
        // The noun right before the quoted target decides: `the letter "e" … in the word "x"`.
        let before = cmd[..cmd.find(['«', '"', '“', '\'', '`']).unwrap_or(cmd.len())].trim_end();
        let noun = before.rsplit(' ').next().unwrap_or("");
        let kind = match noun {
            "слово" | "слова" | "word" => Occ::Word,
            "буква" | "букву" | "буквы" | "символ" | "символа" | "letter" | "character" | "char" => {
                Occ::Letter
            }
            "подстрока" | "подстроку" | "последовательность" | "substring" | "sequence" => {
                Occ::Substring
            }
            _ if target.graphemes(true).count() == 1 => Occ::Letter,
            _ => return Err(refuse("say whether the target is a word or a substring")),
        };
        ops.push(Op::Occurrences(kind, target));
    } else if has(
        cmd,
        &[
            "сколько символов",
            "количество символов",
            "число символов",
            "посчитай символы",
            "подсчитай символы",
            "how many characters",
            "count the characters",
            "count characters",
            "number of characters",
            "character count",
            "длина строки",
            "length of the string",
            "length of the text",
            "длину строки",
        ],
    ) {
        ops.push(Op::CountChars(has(
            cmd,
            &["без пробелов", "without spaces", "excluding spaces", "not counting spaces", "no spaces"],
        )));
    } else if has(
        cmd,
        &[
            "сколько букв",
            "количество букв",
            "число букв",
            "how many letters",
            "count the letters",
            "count letters",
            "number of letters",
        ],
    ) {
        ops.push(Op::CountLetters);
    } else if has(
        cmd,
        &[
            "сколько слов",
            "количество слов",
            "число слов",
            "посчитай слова",
            "подсчитай слова",
            "how many words",
            "count the words",
            "count words",
            "number of words",
            "word count",
        ],
    ) {
        ops.push(Op::CountWords);
    } else if has(
        cmd,
        &[
            "сколько строк",
            "количество строк",
            "число строк",
            "посчитай строки",
            "how many lines",
            "count the lines",
            "count lines",
            "number of lines",
            "line count",
        ],
    ) {
        ops.push(Op::CountLines);
    }
    if has(
        cmd,
        &[
            "убери лишние пробелы",
            "удали лишние пробелы",
            "remove extra spaces",
            "remove extra whitespace",
            "collapse whitespace",
            "normalize whitespace",
            "collapse spaces",
            "squeeze spaces",
        ],
    ) {
        ops.push(Op::Squeeze);
    } else if has(
        cmd,
        &[
            "обрежь пробелы",
            "обрезать пробелы",
            "убери пробелы по краям",
            "удали пробелы по краям",
            "trim whitespace",
            "trim the whitespace",
            "trim spaces",
            "trim each line",
            "trim the lines",
            "trim lines",
            "strip whitespace",
        ],
    ) {
        ops.push(Op::Trim);
    }
    let keep_markers = [
        "оставь только строки, содержащие",
        "оставь строки, содержащие",
        "оставь только строки с",
        "оставь строки с",
        "строки, которые содержат",
        "строки, содержащие",
        "filter lines containing",
        "keep only lines containing",
        "keep lines containing",
        "keep only the lines containing",
        "lines that contain",
        "lines containing",
        "show lines containing",
    ];
    let drop_markers = [
        "удали строки, содержащие",
        "убери строки, содержащие",
        "удали строки с",
        "убери строки с",
        "remove lines containing",
        "delete lines containing",
        "drop lines containing",
        "exclude lines containing",
        "remove the lines containing",
        "delete the lines containing",
    ];
    let is_drop = has(cmd, &drop_markers);
    if is_drop || has(cmd, &keep_markers) {
        let target = quoted_arg(cmd).ok_or_else(|| refuse("line filter needs a quoted substring"))?;
        ops.push(Op::Filter(!is_drop, target, ci));
    }
    let squeeze_or_trim = ops.iter().any(|o| matches!(o, Op::Squeeze | Op::Trim));
    if !squeeze_or_trim
        && has(
            cmd,
            &[
                "удали все пробелы",
                "удали пробелы",
                "убери все пробелы",
                "убери пробелы",
                "удалите все пробелы",
                "remove all spaces",
                "remove spaces",
                "remove the spaces",
                "delete all spaces",
                "delete spaces",
                "strip all spaces",
            ],
        )
    {
        ops.push(Op::RemoveSpaces);
    }
    if has(cmd, &["замени", "заменить", "поменяй", "replace", "substitute"]) {
        // The payload may be quoted too; `solve` re-reads the arguments from the original text.
        let args = quoted_args(cmd);
        let (Some(from), Some(to)) = (args.first(), args.get(1)) else {
            return Err(refuse("replacement needs a quoted target and a quoted replacement"));
        };
        if from.is_empty() {
            return Err(refuse("empty replacement target"));
        }
        let whole = has(cmd, &["слово", "word"]);
        ops.push(Op::Replace(from.clone(), to.clone(), whole));
    }
    if has(cmd, &["аббревиатур", "acronym", "abbreviation", "initials"]) {
        // "заглавными буквами" / "in capital letters" is part of the acronym request.
        // "из первых букв", "с заглавной" describe the acronym, not another operation.
        ops.retain(|o| !matches!(o, Op::Upper | Op::Title | Op::Capitalize));
        ops.push(Op::Acronym);
    }
    // Occurrence counting mentions words like "слово"; drop accidental sort/reverse hits.
    match ops.len() {
        0 => Ok(None),
        1 => Ok(ops.pop()),
        _ => Err(refuse("several text operations requested at once")),
    }
}

pub fn solve(input: &Input<'_>) -> AlgoResult {
    let Some((cmd, payload)) = split_command(input.text) else {
        return Err(na("no command/payload structure"));
    };
    if cmd.len() > 200 {
        return Err(na("command too long"));
    }
    if payload.len() > MAX_PAYLOAD {
        return Err(refuse("text too long"));
    }
    // JSON payloads belong to the JSON module.
    if cmd.contains("json") {
        return Err(na("JSON command"));
    }
    let Some(op) = classify(&cmd)? else {
        return Err(na("no text command"));
    };
    // The command is folded (lowercase, `ё` → `е`); replacement arguments keep their case.
    let op = match op {
        Op::Replace(_, _, whole) => {
            let mut args = quoted_args(input.text);
            if args.len() == 3 && args.last().is_some_and(|a| a.trim() == payload.trim()) {
                args.pop();
            }
            match <[String; 2]>::try_from(args) {
                Ok([from, to]) if !from.is_empty() => Op::Replace(from, to, whole),
                _ => return Err(refuse("replacement needs a quoted target and a quoted replacement")),
            }
        }
        other => other,
    };
    let extra = crate::common::uncovered(&crate::common::strip_quoted(&cmd), ALLOWED, &[], &[]);
    if !extra.is_empty() {
        return Err(refuse(format!("the command has words this module does not interpret: {}", extra.join(", "))));
    }
    let lang = input.command_language(&cmd).1;
    let payload = payload.trim_end_matches(['\n', '\r']);
    if payload.trim().is_empty() {
        return Err(refuse("empty text"));
    }
    // A payload that opens a quote must end with it (text after the quote is ambiguous).
    if payload.trim_start().starts_with(['«', '“'])
        || (payload.trim_start().starts_with('"') && payload.matches('"').count() >= 2)
    {
        return Err(refuse("text after the quoted fragment: which part is the text?"));
    }
    // A final period of an unquoted single-line payload: sentence end or part of the text?
    let unquoted_tail_punct = !payload.contains('\n') && payload.ends_with(['.', '!', '?']);
    let is_count =
        matches!(op, Op::CountChars(_) | Op::CountLetters | Op::CountWords | Op::CountLines | Op::Occurrences(..));
    let payload: &str = match op {
        Op::Sort(..) | Op::Unique(..) | Op::Reverse(Unit::Words) | Op::ReverseEachWord if unquoted_tail_punct => {
            let p = payload.trim_end_matches(['.', '!', '?']);
            if p.contains(['.', '!', '?']) {
                return Err(refuse("punctuation inside the list: is it part of the items?"));
            }
            p
        }
        Op::Reverse(Unit::Chars) | Op::CountChars(_) if unquoted_tail_punct => {
            return Err(refuse("is the final punctuation part of the text? Quote the text"));
        }
        _ => payload,
    };
    let text = match op {
        Op::Sort(unit, desc) => {
            let (items, joiner) = items(payload, unit)?;
            sorted(items, desc)?.join(joiner)
        }
        Op::Unique(unit, ci) => {
            let (items, joiner) = items(payload, unit)?;
            let mut seen: Vec<String> = Vec::new();
            let mut out = Vec::new();
            for it in items {
                let key = if ci { it.to_lowercase() } else { it.to_string() };
                if !seen.contains(&key) {
                    seen.push(key);
                    out.push(it);
                }
            }
            out.join(joiner)
        }
        Op::Reverse(Unit::Chars) => payload.graphemes(true).rev().collect(),
        Op::Reverse(unit) => {
            let (mut items, joiner) = items(payload, Some(unit))?;
            items.reverse();
            items.join(joiner)
        }
        Op::ReverseEachWord => map_words(payload, |w| w.graphemes(true).rev().collect()),
        Op::Upper => payload.to_uppercase(),
        Op::Lower => payload.to_lowercase(),
        Op::Title => map_words(payload, capitalize),
        Op::Capitalize => {
            let mut g = payload.graphemes(true);
            match g.next() {
                Some(first) => format!("{}{}", first.to_uppercase(), g.as_str()),
                None => String::new(),
            }
        }
        Op::CountChars(no_spaces) => {
            let n =
                payload.graphemes(true).filter(|g| !(no_spaces && g.chars().all(char::is_whitespace))).count() as i64;
            match lang {
                Lang::Ru => format!(
                    "{n} {} ({})",
                    plural_ru(n, "символ", "символа", "символов"),
                    if no_spaces { "без пробелов" } else { "с пробелами" }
                ),
                Lang::En => format!(
                    "{n} {} ({})",
                    if n == 1 { "character" } else { "characters" },
                    if no_spaces { "without spaces" } else { "including spaces" }
                ),
            }
        }
        Op::CountLetters => {
            let n =
                payload.graphemes(true).filter(|g| g.chars().next().is_some_and(char::is_alphabetic)).count() as i64;
            match lang {
                Lang::Ru => format!("{n} {}", plural_ru(n, "буква", "буквы", "букв")),
                Lang::En => format!("{n} {}", if n == 1 { "letter" } else { "letters" }),
            }
        }
        Op::CountWords => {
            let n = payload.split_whitespace().filter(|w| w.chars().any(char::is_alphanumeric)).count() as i64;
            match lang {
                Lang::Ru => format!("{n} {}", plural_ru(n, "слово", "слова", "слов")),
                Lang::En => format!("{n} {}", if n == 1 { "word" } else { "words" }),
            }
        }
        Op::CountLines => {
            let n = payload.split('\n').count() as i64;
            match lang {
                Lang::Ru => format!("{n} {}", plural_ru(n, "строка", "строки", "строк")),
                Lang::En => format!("{n} {}", if n == 1 { "line" } else { "lines" }),
            }
        }
        Op::Occurrences(kind, target) => {
            let n = occurrences(payload, &target, kind)? as i64;
            match lang {
                Lang::Ru => format!("{n} {}", plural_ru(n, "раз", "раза", "раз")),
                Lang::En => format!("{n} {}", if n == 1 { "time" } else { "times" }),
            }
        }
        Op::Trim => payload.split('\n').map(|l| l.trim()).collect::<Vec<_>>().join("\n"),
        Op::Squeeze => payload
            .split('\n')
            .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect::<Vec<_>>()
            .join("\n"),
        Op::RemoveSpaces => payload.chars().filter(|c| *c != ' ' && *c != '\u{a0}').collect(),
        Op::Replace(from, to, whole) => {
            if whole {
                if from.split_whitespace().count() != 1 {
                    return Err(refuse("whole-word replacement of several words"));
                }
                let mut out = String::with_capacity(payload.len());
                let mut word = String::new();
                let flush = |w: &mut String, out: &mut String| {
                    if *w == from {
                        out.push_str(&to);
                    } else {
                        out.push_str(w);
                    }
                    w.clear();
                };
                for ch in payload.chars() {
                    if ch.is_alphanumeric() || ch == '_' || ch == '-' {
                        word.push(ch);
                    } else {
                        flush(&mut word, &mut out);
                        out.push(ch);
                    }
                }
                flush(&mut word, &mut out);
                out
            } else {
                payload.replace(&from, &to)
            }
        }
        Op::Acronym => {
            let words: Vec<&str> = payload.split_whitespace().collect();
            if words.len() < 2 || words.iter().any(|w| !w.chars().next().is_some_and(char::is_alphabetic)) {
                return Err(refuse("an acronym needs at least two words starting with letters"));
            }
            words.iter().filter_map(|w| w.chars().next()).flat_map(char::to_uppercase).collect()
        }
        Op::Filter(keep, target, ci) => {
            let t = if ci { target.to_lowercase() } else { target.clone() };
            let lines: Vec<&str> = payload
                .split('\n')
                .filter(|l| {
                    let hit = if ci { l.to_lowercase().contains(&t) } else { l.contains(&t) };
                    hit == keep
                })
                .collect();
            if lines.is_empty() {
                lang.pick("Нет подходящих строк.", "No matching lines.").to_string()
            } else {
                lines.join("\n")
            }
        }
    };
    if is_count {
        let n = text.split(' ').next().unwrap_or("").to_string();
        return Ok(Answer::text(M, text).with_bare(n));
    }
    Ok(Answer::text(M, text))
}

/// Python-`str.capitalize`-like: first character upper, the rest lower.
fn capitalize(w: &str) -> String {
    let mut c = w.chars();
    match c.next() {
        Some(f) => f.to_uppercase().chain(c.flat_map(char::to_lowercase)).collect(),
        None => String::new(),
    }
}

/// Apply `f` to every whitespace-separated word, keeping the whitespace.
fn map_words(s: &str, f: impl Fn(&str) -> String) -> String {
    let mut out = String::with_capacity(s.len());
    let mut word = String::new();
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !word.is_empty() {
                out.push_str(&f(&word));
                word.clear();
            }
            out.push(ch);
        } else {
            word.push(ch);
        }
    }
    if !word.is_empty() {
        out.push_str(&f(&word));
    }
    out
}

/// Items of a list: lines, or words separated by commas or whitespace.
fn items(payload: &str, unit: Option<Unit>) -> Result<(Vec<&str>, &'static str), NotApplicable> {
    let unit = unit.unwrap_or(if payload.contains('\n') { Unit::Lines } else { Unit::Words });
    match unit {
        Unit::Lines => Ok((payload.split('\n').map(|l| l.trim_end_matches('\r')).collect(), "\n")),
        _ => {
            if payload.contains('\n') {
                return Err(refuse("words across several lines: sort lines or words?"));
            }
            if payload.contains([',', ';']) {
                let sep = if payload.contains(';') { ';' } else { ',' };
                if payload.contains(',') && payload.contains(';') {
                    return Err(refuse("mixed separators"));
                }
                let parts: Vec<&str> = payload.split(sep).map(str::trim).collect();
                if parts.iter().any(|p| p.is_empty() || p.contains(char::is_whitespace)) {
                    return Err(refuse("ambiguous separators (commas and spaces)"));
                }
                Ok((parts, if sep == ';' { "; " } else { ", " }))
            } else {
                Ok((payload.split_whitespace().collect(), " "))
            }
        }
    }
}

/// Collation key: (primary, secondary, tertiary) weight vectors.
/// Collation key: primary (letters), secondary (diacritics, ё after е), tertiary (case).
type CollKey = (Vec<u32>, Vec<u32>, Vec<u32>);

fn coll_key(s: &str) -> Result<CollKey, NotApplicable> {
    const CYR: &str = "абвгдежзийклмнопрстуфхцчшщъыьэюя";
    let mut p = Vec::new();
    let mut sec = Vec::new();
    let mut ter = Vec::new();
    for ch in s.nfc() {
        let upper = ch.is_uppercase();
        let lower: char = ch.to_lowercase().next().unwrap_or(ch);
        let (base, mark) = match lower {
            'ё' => ('е', 1),
            'й' => ('й', 0),
            c if c.is_ascii() => (c, 0),
            c => {
                let mut d = std::iter::once(c).nfd();
                let b = d.next().unwrap_or(c);
                let m: u32 = d.map(|x| x as u32).sum();
                if b.is_ascii_alphabetic() { (b, m) } else { (c, 0) }
            }
        };
        let w = if base.is_ascii_lowercase() {
            0x30_0000 + base as u32
        } else if let Some(idx) = CYR.chars().position(|c| c == base) {
            0x40_0000 + idx as u32
        } else if base.is_ascii_digit() {
            0x20_0000 + base as u32
        } else if base.is_alphabetic() {
            return Err(refuse("letters outside Latin/Cyrillic: alphabetical order is locale-specific"));
        } else if base.is_numeric() {
            0x50_0000 + base as u32
        } else {
            0x10_0000 + base as u32
        };
        p.push(w);
        sec.push(mark);
        ter.push(upper as u32);
    }
    Ok((p, sec, ter))
}

fn sorted(items: Vec<&str>, desc: bool) -> Result<Vec<&str>, NotApplicable> {
    // Numeric when every item is a plain number.
    let nums: Option<Vec<num::Q>> = items
        .iter()
        .map(|s| {
            let t = s.trim().replace('−', "-");
            num::parse_plain(&t).filter(|_| !t.contains(['e', 'E']) && !t.starts_with('+'))
        })
        .collect();
    let mut idx: Vec<usize> = (0..items.len()).collect();
    if let Some(ns) = nums {
        idx.sort_by(|&a, &b| ns[a].cmp(&ns[b]).then(a.cmp(&b)));
    } else {
        let keys: Vec<_> = items.iter().map(|s| coll_key(s)).collect::<Result<_, _>>()?;
        idx.sort_by(|&a, &b| keys[a].cmp(&keys[b]).then_with(|| items[a].cmp(items[b])));
    }
    if desc {
        idx.reverse();
    }
    Ok(idx.into_iter().map(|i| items[i]).collect())
}

fn occurrences(text: &str, target: &str, kind: Occ) -> Result<usize, NotApplicable> {
    match kind {
        Occ::Word => {
            let t = target.to_lowercase();
            let h = text.to_lowercase();
            if t.is_empty() {
                return Err(refuse("empty target"));
            }
            let mut n = 0;
            let mut from = 0;
            while let Some(p) = h[from..].find(&t) {
                let i = from + p;
                let before = h[..i].chars().next_back();
                let after = h[i + t.len()..].chars().next();
                if !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric) {
                    n += 1;
                }
                from = i + t.len();
            }
            Ok(n)
        }
        Occ::Letter => {
            let t = target.to_lowercase();
            Ok(text.graphemes(true).filter(|g| g.to_lowercase() == t).count())
        }
        Occ::Substring => {
            let non_overlap = text.matches(target).count();
            let mut overlap = 0;
            let mut from = 0;
            while let Some(p) = text[from..].find(target) {
                overlap += 1;
                let i = from + p;
                from = i + target.chars().next().map(char::len_utf8).unwrap_or(1);
            }
            if overlap != non_overlap {
                return Err(refuse("overlapping matches: count with or without overlaps?"));
            }
            Ok(non_overlap)
        }
    }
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
    fn transforms() {
        assert_eq!(ok("Отсортируй слова по алфавиту: яблоко Ёлка банан ель"), "банан Ёлка ель яблоко");
        assert_eq!(ok("sort these words alphabetically: pear, Apple, banana"), "Apple, banana, pear");
        assert_eq!(ok("отсортируй числа: 10 2 33 -1 2.5"), "-1 2 2.5 10 33");
        assert_eq!(ok("отсортируй строки по убыванию:\nб\nа\nв"), "в\nб\nа");
        assert_eq!(ok("удали дубликаты строк:\nx\ny\nx"), "x\ny");
        assert_eq!(ok("переверни строку: привет"), "тевирп");
        assert_eq!(ok("reverse the string 'héllo 👨‍👩‍👧'"), "👨‍👩‍👧 olléh");
        assert_eq!(ok("reverse the word order: one two three"), "three two one");
        assert_eq!(ok("в верхний регистр: straße и ёж"), "STRASSE И ЁЖ");
        assert_eq!(ok("title case: hello wORLD"), "Hello World");
        assert_eq!(ok("сколько символов в строке «Привет, мир»"), "11 символов (с пробелами)");
        assert_eq!(ok("how many characters without spaces: a b c"), "3 characters (without spaces)");
        assert_eq!(ok("сколько слов: Привет, мир — это тест"), "4 слова");
        assert_eq!(ok("сколько раз встречается слово «кот» в тексте: Кот и кот, но не котик"), "2 раза");
        assert_eq!(ok("how many times does the letter 'a' appear in: Anaconda"), "3 times");
        assert_eq!(ok("убери лишние пробелы:   a   b  "), "a b");
        assert_eq!(ok("filter lines containing 'error':\nok\nerror 1\nERROR 2"), "error 1");
        assert_eq!(ok("сколько строк:\na\nb\nc"), "3 строки");
    }

    #[test]
    fn replace_spaces_acronym() {
        assert_eq!(
            ok("Замени слово «кот» на «пёс» в тексте «кот спит, котик играет, кот ест»"),
            "пёс спит, котик играет, пёс ест"
        );
        assert_eq!(
            ok("replace \"http\" with \"https\" in: http://a.kz and http://b.kz"),
            "https://a.kz and https://b.kz"
        );
        assert_eq!(ok("убери все пробелы: 8 701 123 45 67"), "87011234567");
        assert_eq!(ok("remove all spaces from \"a b  c\""), "abc");
        assert_eq!(ok("составь аббревиатуру: Казахский национальный университет"), "КНУ");
        assert_eq!(ok("make an acronym of \"portable network graphics\""), "PNG");
        for s in [
            "замени «a» в тексте «abc»",
            "make an acronym of \"word\"",
            "replace the word \"a b\" with \"c\" in \"a b\"",
        ] {
            assert!(solve(&Input::new(s)).is_err(), "{s}");
        }
    }

    #[test]
    fn refusals() {
        for s in [
            "отсортируй слова: α β γ",
            "how many times does 'aa' appear in: aaaa",
            "отсортируй и переверни: a b",
            "сделай что-нибудь: текст",
            "привет как дела",
        ] {
            assert!(solve(&Input::new(s)).is_err(), "`{s}` must be NotApplicable, got {:?}", solve(&Input::new(s)));
        }
    }
}
