//! Token counting for memory budgets.
//!
//! Memory has no tokenizer of its own: the engine can plug the model's tokenizer through
//! [`TokenCounter`]. The default [`HeuristicTokenCounter`] is a deliberately pessimistic
//! estimate (it over-counts rather than under-counts, so a context built with it fits):
//! - Latin word: 1.4 tokens (BPE vocabularies of 2026 small models ≈ 1.3 per EN word);
//! - Cyrillic word: 2.3 tokens (RESEARCH §7: 2.19 per RU word for the Qwen3.5 vocabulary);
//! - digits: one token per 2 digits (most vocabularies split numbers into 1–3 digit pieces);
//! - other non-space symbols: one token each;
//! - +4 tokens per message for chat-template overhead (counted by the caller).

pub trait TokenCounter: Send + Sync + std::fmt::Debug {
    fn count(&self, text: &str) -> u32;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct HeuristicTokenCounter;

/// Chat-template overhead per message (role markers, separators).
pub const MESSAGE_OVERHEAD_TOKENS: u32 = 4;

impl TokenCounter for HeuristicTokenCounter {
    fn count(&self, text: &str) -> u32 {
        estimate_tokens(text)
    }
}

/// See the module docs for the rates.
pub fn estimate_tokens(text: &str) -> u32 {
    let (mut tenths, mut word_cyr, mut word_lat, mut digits) = (0u64, false, false, 0u32);
    let flush = |tenths: &mut u64, cyr: &mut bool, lat: &mut bool, digits: &mut u32| {
        if *cyr {
            *tenths += 23;
        } else if *lat {
            *tenths += 14;
        }
        *tenths += (u64::from(*digits)).div_ceil(2) * 10;
        *cyr = false;
        *lat = false;
        *digits = 0;
    };
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            digits += 1;
        } else if ch.is_alphabetic() {
            if ('\u{0400}'..='\u{04FF}').contains(&ch) {
                word_cyr = true;
            } else {
                word_lat = true;
            }
        } else {
            flush(&mut tenths, &mut word_cyr, &mut word_lat, &mut digits);
            if !ch.is_whitespace() {
                tenths += 10;
            }
        }
    }
    flush(&mut tenths, &mut word_cyr, &mut word_lat, &mut digits);
    tenths.div_ceil(10).min(u64::from(u32::MAX)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimates_are_monotone_and_language_aware() {
        assert_eq!(estimate_tokens(""), 0);
        let en = estimate_tokens("the quick brown fox jumps over the lazy dog");
        let ru = estimate_tokens("съешь же ещё этих мягких французских булок да выпей чаю");
        assert!((12..=14).contains(&en), "{en}");
        assert!(ru > en, "{ru} vs {en}");
        assert_eq!(estimate_tokens("12345"), 3);
        assert!(estimate_tokens("a b c d") >= 4);
    }
}
