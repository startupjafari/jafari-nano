//! Hugging Face `tokenizer.json` through the `tokenizers` crate (pure-Rust regex backend).

use nano_core::{NanoError, NanoResult};
use std::path::Path;

/// `tokenizer.json` files above this size are refused (real ones are ≤ ~20 MB).
const MAX_TOKENIZER_BYTES: u64 = 128 * 1024 * 1024;

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer").field("vocab", &self.vocab_size()).finish()
    }
}

impl Tokenizer {
    /// Load `tokenizer.json` (a file, or a model directory containing one).
    pub fn from_path(path: &Path) -> NanoResult<Self> {
        let file = if path.is_dir() { path.join("tokenizer.json") } else { path.to_path_buf() };
        let len = std::fs::metadata(&file)?.len();
        if len > MAX_TOKENIZER_BYTES {
            return Err(NanoError::ResourceExhausted(format!("{}: {len} bytes", file.display())));
        }
        let bytes = std::fs::read(&file)?;
        Self::from_bytes(&bytes).map_err(|e| NanoError::Integrity(format!("{}: {e}", file.display())))
    }

    pub fn from_bytes(bytes: &[u8]) -> NanoResult<Self> {
        let inner = tokenizers::Tokenizer::from_bytes(bytes).map_err(|e| NanoError::Integrity(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Token ids of `text`. `special = true` lets the post-processor add BOS/EOS markers as
    /// the model's tokenizer config defines them.
    pub fn encode(&self, text: &str, special: bool) -> NanoResult<Vec<u32>> {
        let enc = self.inner.encode(text, special).map_err(|e| NanoError::InvalidInput(format!("tokenize: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> NanoResult<String> {
        self.inner.decode(ids, skip_special).map_err(|e| NanoError::InvalidInput(format!("detokenize: {e}")))
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }
}

/// Turns a growing token sequence into text deltas for streaming. Byte-level BPE can split
/// one character across tokens; a delta is released only when the decoded text no longer
/// ends in a replacement character.
#[derive(Debug, Default)]
pub struct TextStream {
    ids: Vec<u32>,
    emitted: usize,
}

impl TextStream {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a token; returns the new text, if any is complete.
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> NanoResult<Option<String>> {
        self.ids.push(id);
        let text = tok.decode(&self.ids, true)?;
        if text.ends_with('\u{fffd}') || text.len() <= self.emitted || !text.is_char_boundary(self.emitted) {
            return Ok(None);
        }
        let delta = text[self.emitted..].to_string();
        self.emitted = text.len();
        Ok(Some(delta))
    }
}
