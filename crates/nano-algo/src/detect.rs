//! Stage 1 detectors for the Router (ARCHITECTURE §6.5).
//!
//! A detector fires only when exactly one module produces an exact answer for the whole
//! input (confidence 1.0). Inputs that a module merely *recognizes* but cannot answer
//! (`sqrt(2)` without a precision, `2/3/2024`) do not fire, so a detection always means
//! "the Algorithmic Engine will answer this".

use crate::common::{AlgoResult, Answer, Clock, Input, Module, NotApplicable, na};
use nano_core::{NormalizedRequest, TaskClass};

#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub class: TaskClass,
    /// Handler for `StepKind::Algorithmic { handler }` (`arith`, `datetime`, ...).
    pub handler: &'static str,
    pub reason: String,
}

/// Detect on a normalized request (no clock: relative dates do not fire).
pub fn detect(req: &NormalizedRequest) -> Option<Detection> {
    detect_input(&Input::with_language(&req.text, req.language)).map(|(d, _)| d)
}

/// Detect with an injected clock (relative dates such as "завтра" can fire).
pub fn detect_with_clock(req: &NormalizedRequest, clock: &dyn Clock) -> Option<Detection> {
    detect_input(&Input::with_language(&req.text, req.language).with_clock(Some(clock))).map(|(d, _)| d)
}

/// Detect on raw text (language detected from the text).
pub fn detect_text(text: &str) -> Option<Detection> {
    detect_input(&Input::new(text)).map(|(d, _)| d)
}

/// Detection together with the answer (saves the executor a second solve).
pub fn detect_input(input: &Input<'_>) -> Option<(Detection, Answer)> {
    let mut hit: Option<(Module, Answer)> = None;
    for m in Module::ALL {
        if let Ok(a) = m.solve(input) {
            if hit.is_some() {
                // Two grammars claim the same input: not unambiguous.
                return None;
            }
            hit = Some((m, a));
        }
    }
    let (m, a) = hit?;
    let preview: String = a.text.chars().take(60).collect();
    let reason = format!("{}: the whole input matches a deterministic grammar (answer: {preview})", m.as_str());
    Some((Detection { class: m.class(), handler: m.as_str(), reason }, a))
}

/// `auto` handler: the detected module's answer, or the most informative refusal.
pub fn solve_auto(input: &Input<'_>) -> AlgoResult {
    let mut answers: Vec<Answer> = Vec::new();
    let mut recognized: Option<NotApplicable> = None;
    for m in Module::ALL {
        match m.solve(input) {
            Ok(a) => answers.push(a),
            Err(e) if e.recognized && recognized.is_none() => {
                recognized = Some(NotApplicable { reason: format!("{m}: {}", e.reason), ..e })
            }
            Err(_) => {}
        }
    }
    match answers.len() {
        1 => Ok(answers.pop().expect("one answer")),
        0 => Err(recognized.unwrap_or_else(|| na("no deterministic module matches this request"))),
        _ => Err(NotApplicable { reason: "several deterministic modules match: ambiguous".into(), recognized: true }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_only_unambiguous() {
        let d = detect_text("2+2").unwrap();
        assert_eq!((d.class, d.handler), (TaskClass::Arith, "arith"));
        assert_eq!(detect_text("какой день недели был 1 марта 2024").unwrap().handler, "datetime");
        assert_eq!(detect_text("5 km to miles").unwrap().handler, "units");
        assert_eq!(detect_text("minify JSON {\"a\": 1}").unwrap().handler, "json");
        assert_eq!(detect_text("переверни строку: abc").unwrap().handler, "text");
        assert_eq!(detect_text("extract emails: a@b.co").unwrap().handler, "extract");
        for s in ["привет", "напиши стихотворение про 2+2", "sqrt(2)", "what day is tomorrow", "2/3/2024", "15 % 4"]
        {
            assert!(detect_text(s).is_none(), "`{s}` must not be detected");
        }
    }
}
