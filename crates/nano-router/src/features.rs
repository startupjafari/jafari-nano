//! Text features of the Stage 2 classifier (TD-016): hashed character n-grams, word
//! unigrams/bigrams, symbol tokens and a few structural indicators.
//!
//! - Input is the request's `key_text` (NFKC, lowercase, ё→е, collapsed whitespace) plus
//!   the raw text for line structure (newlines are collapsed in `key_text`).
//! - Every digit becomes `0`, so `17*23` and `48*91` share features.
//! - Long inputs are cut to `head_chars` + `tail_chars` (the instruction is usually at
//!   the start or the end; the middle is a document). This bounds the routing cost.
//! - Features are binary (deduplicated) and the vector is L2-normalised by the caller:
//!   every active feature weighs `1/sqrt(n)`.
//!
//! The same code is used for training (`train`) and inference (`classifier`), so the two
//! can never drift apart.

use serde::{Deserialize, Serialize};

/// Feature extraction parameters. Stored in the weights file; a classifier is only valid
/// with the configuration it was trained with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureConfig {
    /// Number of hash buckets (power of two).
    pub dim: u32,
    pub char_min: u8,
    pub char_max: u8,
    pub head_chars: u32,
    pub tail_chars: u32,
    pub word_bigrams: bool,
}

impl Default for FeatureConfig {
    fn default() -> Self {
        FeatureConfig { dim: 1 << 17, char_min: 2, char_max: 4, head_chars: 512, tail_chars: 256, word_bigrams: true }
    }
}

impl FeatureConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.dim.is_power_of_two() || self.dim < 1024 || self.dim > (1 << 22) {
            return Err(format!("dim {} must be a power of two in 1024..=4194304", self.dim));
        }
        if self.char_min == 0 || self.char_min > self.char_max || self.char_max > 8 {
            return Err(format!("char n-gram range {}..={} is invalid", self.char_min, self.char_max));
        }
        if self.head_chars == 0 {
            return Err("head_chars must be > 0".into());
        }
        Ok(())
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv_u32(mut h: u64, v: u32) -> u64 {
    for b in v.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[inline]
fn fnv_str(mut h: u64, s: &str) -> u64 {
    for b in s.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    // Terminator so ("ab","c") and ("a","bc") differ.
    h ^= 0xff;
    h.wrapping_mul(FNV_PRIME)
}

#[inline]
fn ns(tag: u8) -> u64 {
    let mut h = FNV_OFFSET;
    h ^= u64::from(tag);
    h.wrapping_mul(FNV_PRIME)
}

#[inline]
fn bucket(h: u64, dim: u32) -> u32 {
    // Fold the high bits in before masking (FNV's low bits mix poorly).
    let f = h ^ (h >> 29) ^ (h >> 47);
    (f as u32) & (dim - 1)
}

/// Characters the classifier looks at: digits → `0`, head + tail of long texts.
fn view(cfg: &FeatureConfig, key_text: &str) -> Vec<char> {
    let mut chars: Vec<char> = key_text.chars().map(|c| if c.is_ascii_digit() { '0' } else { c }).collect();
    let (head, tail) = (cfg.head_chars as usize, cfg.tail_chars as usize);
    if chars.len() > head + tail {
        let mut v: Vec<char> = chars[..head].to_vec();
        v.push(' ');
        v.push('\u{2026}');
        v.push(' ');
        v.extend_from_slice(&chars[chars.len() - tail..]);
        chars = v;
    }
    chars
}

fn size_bucket(n: usize) -> u32 {
    (usize::BITS - n.leading_zeros()).min(16)
}

/// Extract the active feature buckets of a text into `out` (cleared, sorted, deduplicated).
pub fn featurize(cfg: &FeatureConfig, raw_text: &str, key_text: &str, out: &mut Vec<u32>) {
    out.clear();
    let dim = cfg.dim;
    let chars = view(cfg, key_text);

    // Character n-grams over " text ".
    let mut padded = Vec::with_capacity(chars.len() + 2);
    padded.push(' ');
    padded.extend_from_slice(&chars);
    padded.push(' ');
    let (lo, hi) = (cfg.char_min as usize, cfg.char_max as usize);
    for i in 0..padded.len() {
        let mut h = ns(b'c');
        for (k, &ch) in padded[i..].iter().take(hi).enumerate() {
            h = fnv_u32(h, ch as u32);
            if k + 1 >= lo {
                out.push(bucket(fnv_u32(h, k as u32), dim));
            }
        }
    }

    // Word and symbol tokens.
    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut symbols = 0usize;
    let flush = |cur: &mut String, words: &mut Vec<String>| {
        if !cur.is_empty() {
            let w = if cur.chars().all(|c| c == '0') { "#num".to_string() } else { std::mem::take(cur) };
            cur.clear();
            words.push(w);
        }
    };
    for &ch in &chars {
        if ch.is_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else {
            flush(&mut cur, &mut words);
            if !ch.is_whitespace() {
                symbols += 1;
                let mut buf = [0u8; 4];
                out.push(bucket(fnv_str(ns(b's'), ch.encode_utf8(&mut buf)), dim));
            }
        }
    }
    flush(&mut cur, &mut words);
    for w in &words {
        out.push(bucket(fnv_str(ns(b'w'), w), dim));
    }
    if cfg.word_bigrams {
        for pair in words.windows(2) {
            out.push(bucket(fnv_str(fnv_str(ns(b'b'), &pair[0]), &pair[1]), dim));
        }
    }
    if let Some(first) = words.first() {
        out.push(bucket(fnv_str(ns(b'f'), first), dim));
    }
    if let Some(last) = words.last() {
        out.push(bucket(fnv_str(ns(b'e'), last), dim));
    }

    // Structural indicators (binary, bucketed).
    let numbers = words.iter().filter(|w| *w == "#num").count();
    let lines = raw_text.lines().filter(|l| !l.trim().is_empty()).count();
    let structural = [
        (b'L', size_bucket(key_text.chars().count())),
        (b'W', size_bucket(words.len())),
        (b'N', size_bucket(numbers)),
        (b'S', size_bucket(symbols)),
        (b'R', size_bucket(lines)),
        (b'F', u32::from(raw_text.contains("```"))),
        (b'Q', u32::from(key_text.contains('?'))),
    ];
    for (tag, v) in structural {
        out.push(bucket(fnv_u32(ns(tag), v), dim));
    }

    out.sort_unstable();
    out.dedup();
}

#[cfg(test)]
mod tests {
    use super::*;
    use nano_core::normalize::key_text;

    fn feats(s: &str) -> Vec<u32> {
        let mut v = Vec::new();
        featurize(&FeatureConfig::default(), s, &key_text(s), &mut v);
        v
    }

    #[test]
    fn deterministic_sorted_unique_and_in_range() {
        let a = feats("Сколько будет 17 * 23?");
        assert_eq!(a, feats("Сколько будет 17 * 23?"));
        assert!(a.windows(2).all(|w| w[0] < w[1]));
        assert!(a.iter().all(|&b| b < FeatureConfig::default().dim));
        assert!(!a.is_empty());
    }

    #[test]
    fn digits_are_normalised() {
        assert_eq!(feats("сколько будет 17 * 23"), feats("сколько будет 48 * 91"));
        assert_ne!(feats("сколько будет 17 * 23"), feats("сколько будет 17 + 23"));
    }

    #[test]
    fn long_text_is_bounded() {
        let long = "слово ".repeat(5000);
        let f = feats(&long);
        // Bounded by head+tail, not by the input length.
        assert!(f.len() < 4000, "{}", f.len());
    }

    #[test]
    fn config_validation() {
        assert!(FeatureConfig::default().validate().is_ok());
        assert!(FeatureConfig { dim: 1000, ..Default::default() }.validate().is_err());
        assert!(FeatureConfig { char_min: 5, char_max: 3, ..Default::default() }.validate().is_err());
    }
}
