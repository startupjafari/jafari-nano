//! Tokenizer fingerprints.
//!
//! Two models can share weights meaningfully only if row `i` of their embedding means the
//! same token. We hash what defines that mapping — the vocabulary (token ↔ id) and the BPE
//! merges — separately from the added/special tokens, which instruct fine-tunes often
//! change (chat markers) without touching the vocabulary. The hash is over a canonical
//! form (vocab sorted by id), so JSON key order and formatting do not matter.

use nano_core::NanoResult;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

/// `tokenizer.json` above this size is not parsed (the largest real ones are ~30 MiB).
pub const MAX_TOKENIZER_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerSource {
    /// `tokenizer.json` (Hugging Face `tokenizers`).
    TokenizerJson,
    /// Raw bytes of `vocab.json` + `merges.txt` or `tokenizer.model` (no `tokenizer.json`).
    VocabFiles,
    /// No tokenizer files were found.
    Missing,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerFingerprint {
    pub source: TokenizerSource,
    /// `model.type` of `tokenizer.json` (`BPE`, `Unigram`, `WordPiece`).
    pub kind: Option<String>,
    /// sha256 of the canonical vocabulary + merges.
    pub vocab_hash: Option<String>,
    /// sha256 of the added tokens (id, content, special flag).
    pub specials_hash: Option<String>,
    /// Base vocabulary size (without added tokens).
    pub vocab_size: Option<u64>,
    pub added_tokens: u64,
    /// Why the fingerprint is incomplete, if it is.
    pub note: Option<String>,
}

/// How two tokenizers relate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerCompat {
    Identical,
    /// Same vocabulary and merges; the added/special tokens differ (pick a donor).
    SameVocabDifferentSpecials,
    Incompatible,
    /// At least one side could not be fingerprinted.
    Unverifiable,
}

pub fn hex(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 15) as usize] as char);
    }
    s
}

fn small_file(path: &Path) -> NanoResult<Option<Vec<u8>>> {
    match std::fs::metadata(path) {
        Ok(m) if m.is_file() && m.len() <= MAX_TOKENIZER_BYTES => Ok(Some(std::fs::read(path)?)),
        Ok(m) if m.is_file() => Ok(None),
        _ => Ok(None),
    }
}

impl TokenizerFingerprint {
    /// Fingerprint the tokenizer in a model directory. Never fails on a malformed file:
    /// it reports an unverifiable fingerprint with a note instead (the analysis then
    /// warns), because a broken tokenizer should block a merge, not crash the analyzer.
    pub fn from_dir(dir: &Path) -> NanoResult<Self> {
        let tj = dir.join("tokenizer.json");
        if tj.is_file() {
            return Ok(match small_file(&tj)? {
                Some(bytes) => Self::from_tokenizer_json(&bytes),
                None => {
                    Self::unverifiable(TokenizerSource::TokenizerJson, "tokenizer.json is too large to fingerprint")
                }
            });
        }
        let mut h = Sha256::new();
        let mut found = false;
        for name in ["vocab.json", "merges.txt", "tokenizer.model", "vocab.txt"] {
            if let Some(bytes) = small_file(&dir.join(name))? {
                h.update(name.as_bytes());
                h.update((bytes.len() as u64).to_le_bytes());
                h.update(&bytes);
                found = true;
            }
        }
        if !found {
            return Ok(Self::unverifiable(TokenizerSource::Missing, "no tokenizer files"));
        }
        Ok(Self {
            source: TokenizerSource::VocabFiles,
            kind: None,
            vocab_hash: Some(hex(&h.finalize())),
            specials_hash: None,
            vocab_size: None,
            added_tokens: 0,
            note: Some("fingerprint of raw vocabulary files (no tokenizer.json)".into()),
        })
    }

    fn unverifiable(source: TokenizerSource, note: &str) -> Self {
        Self {
            source,
            kind: None,
            vocab_hash: None,
            specials_hash: None,
            vocab_size: None,
            added_tokens: 0,
            note: Some(note.into()),
        }
    }

    pub fn from_tokenizer_json(bytes: &[u8]) -> Self {
        let v: serde_json::Value = match serde_json::from_slice(bytes) {
            Ok(v) => v,
            Err(e) => return Self::unverifiable(TokenizerSource::TokenizerJson, &format!("tokenizer.json: {e}")),
        };
        let model = &v["model"];
        let kind = model["type"].as_str().map(str::to_string);
        let mut h = Sha256::new();
        h.update(kind.as_deref().unwrap_or("?").as_bytes());
        h.update(b"\nvocab\n");
        let vocab_size = match &model["vocab"] {
            serde_json::Value::Object(map) => {
                let mut pairs: Vec<(u64, &str)> =
                    map.iter().map(|(tok, id)| (id.as_u64().unwrap_or(u64::MAX), tok.as_str())).collect();
                pairs.sort_unstable();
                for (id, tok) in &pairs {
                    h.update(format!("{id}\t{tok}\n").as_bytes());
                }
                Some(pairs.len() as u64)
            }
            // Unigram: ordered [token, score] pairs.
            serde_json::Value::Array(items) => {
                for it in items {
                    h.update(it.to_string().as_bytes());
                    h.update(b"\n");
                }
                Some(items.len() as u64)
            }
            _ => None,
        };
        let Some(vocab_size) = vocab_size else {
            return Self::unverifiable(TokenizerSource::TokenizerJson, "tokenizer.json has no model.vocab");
        };
        h.update(b"merges\n");
        if let Some(merges) = model["merges"].as_array() {
            for m in merges {
                // Old format "a b", new format ["a", "b"]: canonicalize to "a b".
                match m {
                    serde_json::Value::String(s) => h.update(s.as_bytes()),
                    serde_json::Value::Array(parts) => {
                        let p: Vec<&str> = parts.iter().filter_map(serde_json::Value::as_str).collect();
                        h.update(p.join(" ").as_bytes());
                    }
                    other => h.update(other.to_string().as_bytes()),
                }
                h.update(b"\n");
            }
        }
        let mut sh = Sha256::new();
        let mut added: Vec<(u64, String, bool)> = v["added_tokens"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|t| {
                        (
                            t["id"].as_u64().unwrap_or(u64::MAX),
                            t["content"].as_str().unwrap_or("").to_string(),
                            t["special"].as_bool().unwrap_or(false),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        added.sort();
        for (id, content, special) in &added {
            sh.update(format!("{id}\t{content}\t{special}\n").as_bytes());
        }
        Self {
            source: TokenizerSource::TokenizerJson,
            kind,
            vocab_hash: Some(hex(&h.finalize())),
            specials_hash: Some(hex(&sh.finalize())),
            vocab_size: Some(vocab_size),
            added_tokens: added.len() as u64,
            note: None,
        }
    }

    pub fn compare(&self, other: &Self) -> TokenizerCompat {
        match (&self.vocab_hash, &other.vocab_hash) {
            (Some(a), Some(b)) if a == b => match (&self.specials_hash, &other.specials_hash) {
                (Some(x), Some(y)) if x != y => TokenizerCompat::SameVocabDifferentSpecials,
                _ => TokenizerCompat::Identical,
            },
            (Some(_), Some(_)) if self.source == other.source => TokenizerCompat::Incompatible,
            // Different sources (tokenizer.json vs raw files) cannot be compared by hash.
            _ => TokenizerCompat::Unverifiable,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: &str = r#"{"added_tokens":[{"id":0,"content":"<s>","special":true}],
        "model":{"type":"BPE","vocab":{"a":1,"b":2,"<s>":0},"merges":["a b"]}}"#;

    #[test]
    fn identical_regardless_of_key_order_and_merge_format() {
        let b = r#"{"model":{"merges":[["a","b"]],"vocab":{"<s>":0,"b":2,"a":1},"type":"BPE"},
            "added_tokens":[{"special":true,"content":"<s>","id":0}]}"#;
        let fa = TokenizerFingerprint::from_tokenizer_json(A.as_bytes());
        let fb = TokenizerFingerprint::from_tokenizer_json(b.as_bytes());
        assert_eq!(fa.vocab_size, Some(3));
        assert_eq!(fa.compare(&fb), TokenizerCompat::Identical);
    }

    #[test]
    fn specials_and_vocab_differences() {
        let fa = TokenizerFingerprint::from_tokenizer_json(A.as_bytes());
        let specials = A.replace(r#""content":"<s>""#, r#""content":"<|im_start|>""#);
        let fs = TokenizerFingerprint::from_tokenizer_json(specials.as_bytes());
        assert_eq!(fa.compare(&fs), TokenizerCompat::SameVocabDifferentSpecials);
        let vocab = A.replace(r#""b":2"#, r#""c":2"#);
        let fv = TokenizerFingerprint::from_tokenizer_json(vocab.as_bytes());
        assert_eq!(fa.compare(&fv), TokenizerCompat::Incompatible);
        let broken = TokenizerFingerprint::from_tokenizer_json(b"{not json");
        assert!(broken.vocab_hash.is_none() && broken.note.is_some());
        assert_eq!(fa.compare(&broken), TokenizerCompat::Unverifiable);
    }

    #[test]
    fn directory_fallbacks() {
        let d = tempfile::tempdir().unwrap();
        let f = TokenizerFingerprint::from_dir(d.path()).unwrap();
        assert_eq!(f.source, TokenizerSource::Missing);
        std::fs::write(d.path().join("vocab.json"), "{}").unwrap();
        let f = TokenizerFingerprint::from_dir(d.path()).unwrap();
        assert_eq!(f.source, TokenizerSource::VocabFiles);
        assert!(f.vocab_hash.is_some());
    }
}
