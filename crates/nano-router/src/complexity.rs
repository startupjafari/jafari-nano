//! Complexity estimate in [0, 1] (ARCHITECTURE §6.5: "length, number of steps, code or
//! formulas"). A transparent heuristic, not a trained model: there are no complexity
//! labels yet (Phase 10 adds difficulty strata). Each component is reported so the
//! Router UI can show why a request looks hard.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Complexity {
    /// Weighted sum of the components below, in [0, 1].
    pub score: f32,
    /// ln(1 + tokens) / ln(1 + 1024), tokens ≈ chars / 4.
    pub length: f32,
    /// Explicit step markers (sentences beyond the first, "then", "затем", list items) / 3.
    pub steps: f32,
    /// Numbers in the text / 6.
    pub numbers: f32,
    /// 1 for code (fence or code tokens), 0.5 for formulas (`^`, `=`, `sqrt`, ...), else 0.
    pub code_or_formula: f32,
}

const STEP_MARKERS: [&str; 22] = [
    " затем ",
    " потом ",
    " после этого ",
    " а потом ",
    " в конце ",
    " сначала ",
    " во-первых",
    " во-вторых",
    " далее ",
    " наконец",
    " и ещё ",
    " then ",
    " after that",
    " afterwards",
    " finally",
    " first,",
    " second,",
    " next,",
    " and then ",
    " step ",
    " шаг ",
    " и затем ",
];

const CODE_TOKENS: [&str; 14] = [
    "def ",
    "fn ",
    "function ",
    "class ",
    "#include",
    "import ",
    "select ",
    " from ",
    "return ",
    "=>",
    "println",
    "console.",
    "public static",
    "lambda ",
];

/// Estimate the complexity of a request text.
pub fn estimate(text: &str) -> Complexity {
    let lower = format!(" {} ", text.to_lowercase());
    let tokens = text.chars().count() as f32 / 4.0;
    let length = ((1.0 + tokens).ln() / (1025f32).ln()).clamp(0.0, 1.0);

    let sentences = text.split(['.', '!', '?', '\n']).filter(|s| s.split_whitespace().count() >= 3).count();
    let markers = STEP_MARKERS.iter().filter(|m| lower.contains(*m)).count();
    let list_items = text
        .lines()
        .filter(|l| {
            let t = l.trim_start();
            let digits = t.chars().take_while(char::is_ascii_digit).count();
            (digits > 0 && t[digits..].starts_with(['.', ')'])) || t.starts_with("- ") || t.starts_with("* ")
        })
        .count();
    let steps = ((sentences.saturating_sub(1) + markers + list_items) as f32 / 3.0).clamp(0.0, 1.0);

    let mut numbers = 0usize;
    let mut in_num = false;
    for ch in text.chars() {
        let d = ch.is_ascii_digit();
        if d && !in_num {
            numbers += 1;
        }
        in_num = d || (in_num && (ch == '.' || ch == ','));
    }
    let numbers = (numbers as f32 / 6.0).clamp(0.0, 1.0);

    let code = text.contains("```") || CODE_TOKENS.iter().filter(|t| lower.contains(*t)).count() >= 2;
    let formula = ["^", "sqrt", "√", "∑", "∫", "log(", "sin(", "cos("].iter().any(|t| lower.contains(t))
        || (lower.contains('=') && numbers > 0.0);
    let code_or_formula = if code {
        1.0
    } else if formula {
        0.5
    } else {
        0.0
    };

    let score = (0.4 * length + 0.3 * steps + 0.15 * numbers + 0.15 * code_or_formula).clamp(0.0, 1.0);
    Complexity { score, length, steps, numbers, code_or_formula }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_is_low_and_multi_step_code_is_high() {
        let s = estimate("привет");
        assert!(s.score < 0.15, "{s:?}");
        let hard = estimate(
            "Сначала прочитай код ниже, затем найди ошибку, потом перепиши функцию и объясни.\n```python\ndef f(x):\n    return x/0\n```\n1. Найди баг.\n2. Исправь.\n3. Добавь тест.",
        );
        assert!(hard.score > 0.5, "{hard:?}");
        assert!(hard.code_or_formula == 1.0 && hard.steps == 1.0);
        let arith = estimate("2^10 + 3 = ?");
        assert_eq!(arith.code_or_formula, 0.5);
    }

    #[test]
    fn bounded() {
        let long = "word. ".repeat(10_000);
        let c = estimate(&long);
        assert!((0.0..=1.0).contains(&c.score));
    }
}
