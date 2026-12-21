//! Stage 1 detectors (ARCHITECTURE §6.5): cheap, unambiguous, confidence 1.0.
//!
//! 1. **Algorithmic** — `nano_algo` grammars. Fires only when exactly one deterministic
//!    module answers the whole request (after removing a trailing presentation
//!    instruction such as "Ответь только числом."), i.e. "the Algorithmic Engine will
//!    answer this". This is the R-04 guard: partial matches never fire.
//! 2. **Retrieval** — the request names the knowledge base explicitly ("по документам",
//!    "in my notes", ...) or the client passed `collections`. `search` when the request
//!    asks to *find documents/passages*, otherwise `doc_qa`.
//! 3. **Code** — a fenced block tagged with a programming language.
//!
//! Before all of them: **attachments** — files attached to the request always go to a
//! model with their content in the prompt (`doc_qa` on the NEURAL route).

use nano_algo::executor::present;
use nano_algo::present::split_presentation;
use nano_algo::{Clock, Detection, Input, detect_input};
use nano_core::{NormalizedRequest, TaskClass};

/// The algorithmic detector. `clock` enables relative dates ("завтра").
///
/// Fires when the Algorithmic Engine will answer: either the whole text, or the task left
/// after removing presentation sentences ("Ответь только числом.", "Округли до сотых.")
/// has exactly one module answering it in the requested form.
pub fn algorithmic(req: &NormalizedRequest, clock: Option<&dyn Clock>) -> Option<Detection> {
    let full = Input::with_language(&req.text, req.language).with_clock(clock);
    if let Some((d, _)) = detect_input(&full) {
        return Some(d);
    }
    let (core, pres) = split_presentation(&req.text);
    if pres.is_empty() || core.trim().is_empty() {
        return None;
    }
    let input = Input::with_language(&core, req.language).with_clock(clock);
    let (mut d, answer) = detect_input(&input)?;
    present(answer, &pres).ok()?;
    d.reason = format!("{} (after removing the answer-format instruction)", d.reason);
    Some(d)
}

const KB_CUES: [&str; 40] = [
    "по документам",
    "по моим документам",
    "в документах",
    "в моих документах",
    "в загруженных документах",
    "по загруженным документам",
    "по загруженным файлам",
    "согласно документам",
    "согласно документу",
    "в базе знаний",
    "по базе знаний",
    "из базы знаний",
    "в моих файлах",
    "в загруженных файлах",
    "в моих заметках",
    "по моим заметкам",
    "в наших документах",
    "из документов",
    "поиск по документам",
    "in my documents",
    "in the documents",
    "in our documents",
    "according to the documents",
    "according to the document",
    "according to my notes",
    "based on the documents",
    "based on my documents",
    "based on the uploaded",
    "in the knowledge base",
    "from the knowledge base",
    "using the knowledge base",
    "in my files",
    "in the uploaded files",
    "in the uploaded documents",
    "in my notes",
    "in our docs",
    "from the documents",
    "search the documents",
    "search my documents",
    "search the knowledge base",
];

/// Internal documents named with a possessive or "according to" ("в нашем регламенте",
/// "according to the handbook") also target the knowledge base.
const KB_LEADS: [&str; 14] = [
    "наш",
    "нашем",
    "нашей",
    "наших",
    "нашего",
    "моём",
    "моем",
    "моей",
    "моих",
    "согласно",
    "our",
    "my",
    "according",
    "per",
];
const DOC_NOUNS: [&str; 30] = [
    "документ",
    "регламент",
    "инструкци",
    "положени",
    "политик",
    "справочник",
    "протокол",
    "техзадани",
    "заметк",
    "файл",
    "договор",
    "устав",
    "document",
    "doc",
    "docs",
    "handbook",
    "policy",
    "policies",
    "guide",
    "minutes",
    "spec",
    "runbook",
    "manual",
    "notes",
    "files",
    "contract",
    "wiki",
    "playbook",
    "faq",
    "guidelines",
];

/// Requests that ask for documents/passages themselves (not an answer from them).
const SEARCH_CUES: [&str; 17] = [
    "какие документы",
    "в каких документах",
    "в каком документе",
    "список документов",
    "покажи документ",
    "покажи фрагмент",
    "покажи файл",
    "поиск по документам",
    "which documents",
    "which document",
    "list documents",
    "list the documents",
    "show documents",
    "show passages",
    "show the documents",
    "search the documents",
    "search my documents",
];
/// Weak search phrasing: counts only together with a knowledge-base cue.
const WEAK_SEARCH_CUES: [&str; 3] = ["где упоминается", "where is", "mentioned"];
const SEARCH_VERBS: [&str; 9] = ["найди", "найти", "покажи", "выведи", "перечисли", "find", "show", "list", "search"];
const SEARCH_OBJECTS: [&str; 10] =
    ["документ", "файл", "фрагмент", "заметк", "document", "file", "passage", "note", "snippet", "excerpt"];
/// "найди в документах ответ: ..." asks for an answer (doc_qa), not for documents; "show me
/// how to read a file" / "код, который находит файлы" is programming.
const ANSWER_MARKERS: [&str; 13] = [
    "ответ",
    "answer",
    "объясни",
    "explain",
    "how to",
    "how do",
    "как ",
    "код",
    "code",
    "script",
    "скрипт",
    "функци",
    "function",
];

fn words(k: &str) -> Vec<&str> {
    k.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect()
}

/// A possessive/"according to" lead followed by a document noun within two words.
fn names_internal_doc(k: &str) -> Option<String> {
    let w = words(k);
    for (i, lead) in w.iter().enumerate() {
        if !KB_LEADS.contains(lead) {
            continue;
        }
        for next in w.iter().skip(i + 1).take(3) {
            if DOC_NOUNS.iter().any(|n| next.starts_with(n)) {
                return Some(format!("{lead} … {next}"));
            }
        }
    }
    None
}

/// The request asks to find/show documents themselves: an explicit cue, or a search verb
/// among the first words with a document-store object ("найди заметки про …").
fn is_search(k: &str) -> bool {
    if SEARCH_CUES.iter().any(|c| k.contains(c)) {
        return true;
    }
    let w = words(k);
    let verb = w.iter().take(5).any(|t| SEARCH_VERBS.contains(t));
    verb && w.iter().any(|t| SEARCH_OBJECTS.iter().any(|o| t.starts_with(o)))
        && !ANSWER_MARKERS.iter().any(|m| k.contains(m))
}

/// Inline data (JSON, a code fence) means the request is about that data, not the
/// knowledge base: the retrieval cue does not fire.
fn has_inline_data(text: &str) -> bool {
    text.contains("```") || (text.contains('{') && text.contains('}')) || (text.contains('[') && text.contains("]"))
}

/// Attachment detector: the client attached files to the request (`nano.attachments`).
/// The question is about them even when it does not say so ("о чём это?", "summarize"),
/// so the request goes to a model with the files in its prompt: `doc_qa`, never the
/// Algorithmic Engine or the knowledge base (the API already selected the content).
pub fn attachments(req: &NormalizedRequest) -> Option<(TaskClass, String)> {
    let a = &req.request.attachments;
    if a.is_empty() {
        return None;
    }
    let whole = a.iter().filter(|x| x.whole).count();
    Some((
        TaskClass::DocQa,
        format!(
            "{} attached file(s) ({whole} in full, {} as relevant fragments): a model answers from their content",
            a.len(),
            a.len() - whole
        ),
    ))
}

/// Retrieval detector: `(class, cue)`.
pub fn retrieval(req: &NormalizedRequest) -> Option<(TaskClass, String)> {
    let k = &req.key_text;
    let search = is_search(k);
    let class = if search { TaskClass::Search } else { TaskClass::DocQa };
    if !req.request.collections.is_empty() {
        return Some((class, format!("the request targets collections {:?}", req.request.collections)));
    }
    if has_inline_data(&req.text) {
        return None;
    }
    if let Some(cue) = KB_CUES.iter().find(|c| k.contains(*c)) {
        return Some((class, format!("the request names the knowledge base (`{cue}`)")));
    }
    if let Some(cue) = names_internal_doc(k) {
        return Some((class, format!("the request names an internal document (`{cue}`)")));
    }
    if search && !WEAK_SEARCH_CUES.iter().any(|c| k.contains(c)) {
        return Some((TaskClass::Search, "the request asks for documents from the knowledge base".into()));
    }
    None
}

const CODE_LANGS: [&str; 30] = [
    "python",
    "py",
    "rust",
    "rs",
    "js",
    "javascript",
    "ts",
    "typescript",
    "java",
    "c",
    "cpp",
    "c++",
    "go",
    "golang",
    "sql",
    "bash",
    "sh",
    "shell",
    "ruby",
    "php",
    "kotlin",
    "swift",
    "csharp",
    "cs",
    "html",
    "css",
    "lua",
    "scala",
    "haskell",
    "powershell",
];

/// Code detector: the language tag of the first fenced block, if it names a programming
/// language (JSON/YAML/untagged fences do not count).
pub fn code_fence(text: &str) -> Option<String> {
    let start = text.find("```")?;
    let tag: String =
        text[start + 3..].chars().take_while(|c| !c.is_whitespace()).collect::<String>().to_ascii_lowercase();
    CODE_LANGS.contains(&tag.as_str()).then_some(tag)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nano_core::normalize::normalize;
    use nano_core::{HardwareProfile, Request};

    fn req(text: &str) -> NormalizedRequest {
        normalize(Request::prompt(text), &HardwareProfile::B.limits())
    }

    #[test]
    fn algorithmic_detects_whole_input_and_instruction_suffix() {
        let d = algorithmic(&req("Сколько будет 19 * 13? Ответь только числом."), None).unwrap();
        assert_eq!(d.class, TaskClass::Arith);
        assert_eq!(algorithmic(&req("2+2"), None).unwrap().handler, "arith");
        for s in ["напиши стихотворение про 2+2", "сколько будет 2+2 в двоичной системе", "привет"]
        {
            assert!(algorithmic(&req(s), None).is_none(), "{s}");
        }
    }

    #[test]
    fn retrieval_cues() {
        assert_eq!(retrieval(&req("Что сказано в моих документах про отпуск?")).unwrap().0, TaskClass::DocQa);
        assert_eq!(retrieval(&req("Найди документы в базе знаний про бэкап")).unwrap().0, TaskClass::Search);
        assert!(retrieval(&req("Какой срок отпуска по закону?")).is_none());
        assert_eq!(retrieval(&req("Найди в базе знаний заметки про отпуск")).unwrap().0, TaskClass::Search);
        assert_eq!(
            retrieval(&req("Найди в документах ответ: как часто делаются бэкапы?")).unwrap().0,
            TaskClass::DocQa
        );
        assert_eq!(retrieval(&req("В каких документах есть информация про пароли?")).unwrap().0, TaskClass::Search);
        assert_eq!(retrieval(&req("Что сказано в нашем регламенте про отпуск?")).unwrap().0, TaskClass::DocQa);
        assert_eq!(retrieval(&req("According to the handbook, how many vacation days?")).unwrap().0, TaskClass::DocQa);
        assert!(retrieval(&req("Напиши регламент для отпуска")).is_none());
        assert!(retrieval(&req("Где упоминается Атлантида?")).is_none());
        assert_eq!(retrieval(&req("Найди документы про отпуск")).unwrap().0, TaskClass::Search);
        assert!(retrieval(&req("Найди источник цитаты «быть или не быть»")).is_none());
        assert!(retrieval(&req("Напиши код, который находит все файлы .txt")).is_none());
        assert!(retrieval(&req("Show me how to read a file line by line")).is_none());
        assert!(retrieval(&req("В документах {\"a\":1} какое значение a?")).is_none());
        let mut r = Request::prompt("сколько дней отпуска?");
        r.collections = vec!["hr".into()];
        let n = normalize(r, &HardwareProfile::B.limits());
        assert_eq!(retrieval(&n).unwrap().0, TaskClass::DocQa);
    }

    #[test]
    fn code_fence_language() {
        assert_eq!(code_fence("Почини:\n```python\nprint(1/0)\n```").as_deref(), Some("python"));
        assert!(code_fence("```json\n{\"a\":1}\n```").is_none());
        assert!(code_fence("```\nplain\n```").is_none());
        assert!(code_fence("no fence").is_none());
    }
}
