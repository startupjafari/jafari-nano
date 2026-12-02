//! A deterministic lexical embedder: signed feature hashing of word stems, character
//! trigrams and numbers, L2-normalized.
//!
//! Used as the fallback for memory compression when no model embedder is injected, and as
//! the reproducible baseline for semantic-cache calibration. It measures *lexical* overlap,
//! not meaning: thresholds calibrated with it do not transfer to a model embedder (TD-017).

use crate::text::{TokKind, canon_number, crude_stem, is_stopword, tokenize};
use nano_core::{EmbedKind, Embedder, NanoResult};

#[derive(Debug, Clone)]
pub struct LexicalEmbedder {
    dim: usize,
    id: String,
}

impl Default for LexicalEmbedder {
    fn default() -> Self {
        Self::new(512)
    }
}

impl LexicalEmbedder {
    pub fn new(dim: usize) -> Self {
        let dim = dim.max(16);
        LexicalEmbedder { dim, id: format!("lexical-hash-v1-{dim}") }
    }

    pub fn embed_one(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0f32; self.dim];
        let mut add = |feature: &str, w: f32| {
            let h = fnv1a(feature.as_bytes());
            let idx = (h % self.dim as u64) as usize;
            let sign = if h >> 63 == 0 { 1.0 } else { -1.0 };
            v[idx] += sign * w;
        };
        for t in tokenize(text).tokens {
            match t.kind {
                TokKind::Number => add(&format!("n:{}", canon_number(&t.text)), 1.0),
                TokKind::Date | TokKind::Time => add(&format!("d:{}", t.lower), 1.0),
                TokKind::Word | TokKind::Mixed => {
                    let weight = if is_stopword(&t.lower) { 0.3 } else { 1.0 };
                    add(&format!("w:{}", crude_stem(&t.lower)), weight);
                    let padded: Vec<char> = format!(" {} ", t.lower).chars().collect();
                    for g in padded.windows(3) {
                        let tri: String = g.iter().collect();
                        add(&format!("c:{tri}"), 0.5 * weight);
                    }
                }
            }
        }
        normalize(&mut v);
        v
    }
}

impl Embedder for LexicalEmbedder {
    fn id(&self) -> &str {
        &self.id
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, texts: &[&str], _kind: EmbedKind) -> NanoResult<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.embed_one(t)).collect())
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// L2-normalize in place (zero vectors stay zero).
pub(crate) fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

/// Cosine of two vectors (no normalization assumed). 0 for mismatched or zero vectors.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0f32, 0f32, 0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_lexical() {
        let e = LexicalEmbedder::default();
        let a = e.embed_one("What is the capital of France?");
        assert_eq!(a, e.embed_one("What is the capital of France?"));
        let b = e.embed_one("what is the capital of france");
        let c = e.embed_one("Recipe for borscht with beef");
        assert!(cosine(&a, &b) > 0.95);
        assert!(cosine(&a, &c) < 0.3);
        assert!((cosine(&a, &a) - 1.0).abs() < 1e-5);
        assert_eq!(e.dim(), 512);
        assert_eq!(e.embed(&["x", "y"], EmbedKind::Query).unwrap().len(), 2);
    }
}
