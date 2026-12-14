//! What kind of answer the user asked for (interactive-quality fix, 2026-12-03).
//!
//! Jafari Mix tasks all end with a short-answer instruction ("Ответь только числом."), and
//! the engine was tuned to that: output caps from the benchmark's answer lengths and bare
//! values from the Algorithmic Engine. Live questions are different: "объясни", "покажи
//! вычисления", "ответ дай в формате ...", several numbered questions. This classifier lets
//! the planner keep the benchmark behaviour only where the user really asked for it.
//!
//! - [`AnswerStyle::Short`]: an explicit short-answer instruction (only a number, one word,
//!   no explanation). Short wins over prose markers, so benchmark prompts keep their caps.
//! - [`AnswerStyle::Prose`]: the user wants an explanation, steps, a given format or answers
//!   to several questions. A bare computed value is not a complete answer.
//! - [`AnswerStyle::Default`]: neither; a normal free-form answer.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerStyle {
    Short,
    Prose,
    Default,
}

impl AnswerStyle {
    pub fn as_str(self) -> &'static str {
        match self {
            AnswerStyle::Short => "short",
            AnswerStyle::Prose => "prose",
            AnswerStyle::Default => "default",
        }
    }
}

/// Explicit short-answer instructions (lowercase, `ё` → `е`). "кратко" alone is *not* here:
/// "ответь кратко и структурированно" still wants a full structured answer.
const SHORT: &[&str] = &[
    "только числом",
    "только число",
    "одним числом",
    "одним словом",
    "одно слово",
    "только ответ",
    "только итог",
    "без объяснений",
    "без пояснений",
    "без комментариев",
    "ответь да или нет",
    "только да или нет",
    "«да» или «нет»",
    "ответь только",
    "напиши только",
    "выведи только",
    "верни только",
    "дай только",
    "укажи только",
    "только json",
    "ответь коротко",
    "коротко ответь",
    "ответь одной фразой",
    "одним предложением",
    "в одном предложении",
    "в двух предложениях",
    "в 1–2 предложениях",
    "в 1-2 предложениях",
    "ответь именем",
    "ответь числом",
    "ответь словом",
    "answer only",
    "only the answer",
    "only the number",
    "just the number",
    "only a number",
    "with a number only",
    "only with a number",
    "with just a number",
    "one word",
    "single word",
    "no explanation",
    "without explanation",
    "yes or no only",
    "answer yes or no",
    "in one sentence",
    "in 1–2 sentences",
    "in 1-2 sentences",
    "in two sentences",
    "json only",
    "only json",
    "only the json",
];

/// English "answer/reply/respond/return/output ... only" within one sentence
/// ("Answer with the option letter only.").
fn english_only_instruction(folded: &str) -> bool {
    folded.split(['.', '!', '?', '\n']).any(|sentence| {
        let words: Vec<&str> = sentence.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
        words.contains(&"only")
            && words.iter().any(|w| matches!(*w, "answer" | "reply" | "respond" | "return" | "output" | "give"))
    })
}

/// Prose markers: matched as substrings of the folded text.
const PROSE: &[&str] = &[
    "объясни",
    "поясни",
    "почему",
    "обоснуй",
    "докажи",
    "распиши",
    "по шагам",
    "пошагово",
    "шаг за шагом",
    "покажи вычислени",
    "покажи решени",
    "покажи ход",
    "покажи шаги",
    "покажи расчет",
    "ход решения",
    "с решением",
    "с объяснением",
    "решение:",
    "explain",
    "why",
    "step by step",
    "show your work",
    "show the steps",
    "show the calculation",
    "show your calculation",
    "justify",
];

fn fold(text: &str) -> String {
    text.to_lowercase().replace('ё', "е")
}

/// Is this line a numbered list item (`1.`, `2)`, `3 .`)?
fn is_numbered(line: &str) -> bool {
    let t = line.trim_start();
    let digits = t.chars().take_while(char::is_ascii_digit).count();
    digits > 0 && digits <= 2 && matches!(t[digits..].trim_start().chars().next(), Some('.' | ')'))
}

/// Numbered list items that are questions (contain `?`): "1. Сколько яблок всего?".
/// Numbered *data* (two texts to compare, options) does not count.
pub fn numbered_questions(text: &str) -> usize {
    text.lines().filter(|l| is_numbered(l) && l.contains('?')).count()
}

/// Classify the answer the user asked for (see the module docs).
pub fn answer_style(text: &str) -> AnswerStyle {
    let f = fold(text);
    if SHORT.iter().any(|p| f.contains(p)) || english_only_instruction(&f) {
        return AnswerStyle::Short;
    }
    if PROSE.iter().any(|p| f.contains(p)) || numbered_questions(text) >= 2 || f.matches('?').count() >= 2 {
        return AnswerStyle::Prose;
    }
    AnswerStyle::Default
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_style_prompts_are_short() {
        assert_eq!(answer_style("Сколько будет 19 * 13? Ответь только числом."), AnswerStyle::Short);
        assert_eq!(answer_style("Переведи слово «кот» одним словом."), AnswerStyle::Short);
        assert_eq!(answer_style("What is 2+2? Answer with a number only."), AnswerStyle::Short);
        // Short wins over prose markers.
        assert_eq!(answer_style("Почему 2+2=4? Ответь только числом."), AnswerStyle::Short);
        assert_eq!(answer_style("Переведи на английский. Ответь только переводом."), AnswerStyle::Short);
        assert_eq!(answer_style("Which option fits? Answer with the option letter only."), AnswerStyle::Short);
        assert_eq!(answer_style("Извлеки поля. Только JSON."), AnswerStyle::Short);
        assert_eq!(answer_style("Это спам? Ответь «да» или «нет»."), AnswerStyle::Short);
    }

    #[test]
    fn live_prompts_that_want_prose() {
        assert_eq!(answer_style("Посчитай 15% от 3200 и прибавь 120. Покажи вычисления."), AnswerStyle::Prose);
        assert_eq!(answer_style("У Пети 5 яблок... Сколько? Объясни по шагам."), AnswerStyle::Prose);
        assert_eq!(answer_style("Сколько будет 2+2? Объясни подробно, почему."), AnswerStyle::Prose);
        let apples = "Реши задачу:\n\nУ тебя 3 коробки.\n\n1. Сколько яблок всего?\n2. Сколько останется?\n\
                      3. Объясни решение.\n\nОтвет дай строго в формате:\nВсего: ...";
        assert_eq!(answer_style(apples), AnswerStyle::Prose);
        assert_eq!(answer_style("Конвертируй 72 °F в Цельсий и объясни формулу."), AnswerStyle::Prose);
        assert_eq!(answer_style("Сколько стоит? А сколько с НДС?"), AnswerStyle::Prose);
        assert_eq!(answer_style("Explain the difference between TCP and UDP."), AnswerStyle::Prose);
    }

    #[test]
    fn plain_questions_are_default() {
        assert_eq!(answer_style("Привет"), AnswerStyle::Default);
        assert_eq!(answer_style("Сколько будет 17% от 2450?"), AnswerStyle::Default);
        assert_eq!(answer_style("Как посмотреть логи в docker контейнере pension-api?"), AnswerStyle::Default);
        assert_eq!(answer_style("Ответь кратко и структурированно: что делать?"), AnswerStyle::Default);
        // A value format is not a request for prose.
        assert_eq!(answer_style("Какая дата будет через 10 дней? Ответь в формате ГГГГ-ММ-ДД."), AnswerStyle::Default);
        // Numbered data (texts to compare) is not several questions.
        assert_eq!(answer_style("Насколько похожи тексты:\n1) Кот спит.\n2) Кошка дремлет."), AnswerStyle::Default);
        assert_eq!(answer_style("Only a few people came. What happened?"), AnswerStyle::Default);
    }

    #[test]
    fn numbered_questions_are_counted() {
        assert_eq!(numbered_questions("1. a?\n2) b?\n 3 . c\n10. d?\n2026 год?"), 3);
        assert_eq!(numbered_questions("1) Кот спит.\n2) Кошка дремлет."), 0);
        assert_eq!(numbered_questions("В 2026 году?"), 0);
    }
}
