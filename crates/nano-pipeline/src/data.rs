//! Text data: which tokens of which file are used, identified reproducibly (path, SHA-256,
//! token range) so a report names exactly what calibration and evaluation saw.

use crate::work::sha256_file;
use nano_core::{NanoError, NanoResult};
use nano_runtime::Tokenizer;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Text files larger than this are refused (wikitext-2 train is 11 MB).
const MAX_TEXT_BYTES: u64 = 512 * 1024 * 1024;

/// Tokens `[skip, skip + tokens)` of the tokenized file, tokenized without special tokens.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextSpec {
    pub path: PathBuf,
    pub skip: usize,
    pub tokens: usize,
}

/// What was actually used.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextId {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    pub token_start: usize,
    pub token_end: usize,
}

/// Tokenize the prefix of the file needed for `spec` (≈ 8 bytes per token is generous for
/// English BPE; the whole file is used if that is not enough).
pub fn load(spec: &TextSpec, tok: &Tokenizer) -> NanoResult<(Vec<u32>, TextId)> {
    let len = std::fs::metadata(&spec.path)?.len();
    if len > MAX_TEXT_BYTES {
        return Err(NanoError::ResourceExhausted(format!("{}: {len} bytes", spec.path.display())));
    }
    let text = std::fs::read_to_string(&spec.path)?;
    let need = spec.skip + spec.tokens;
    let mut cut = (need * 8).min(text.len());
    while !text.is_char_boundary(cut) {
        cut += 1;
    }
    let mut ids = tok.encode(&text[..cut], false)?;
    if ids.len() < need {
        ids = tok.encode(&text, false)?;
    }
    if ids.len() < need {
        return Err(NanoError::InvalidInput(format!(
            "{}: {} tokens, need {need} (skip {} + {})",
            spec.path.display(),
            ids.len(),
            spec.skip,
            spec.tokens
        )));
    }
    let out = ids[spec.skip..need].to_vec();
    let id = TextId {
        path: spec.path.display().to_string(),
        sha256: sha256_file(&spec.path)?,
        bytes: len,
        token_start: spec.skip,
        token_end: need,
    };
    Ok((out, id))
}

/// Disjoint windows of `ctx` tokens over `n` tokens (the last may be shorter, ≥ 2).
pub fn windows(n: usize, ctx: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut b = 0;
    while b + 1 < n {
        let e = (b + ctx).min(n);
        out.push((b, e));
        b = e;
    }
    out
}
