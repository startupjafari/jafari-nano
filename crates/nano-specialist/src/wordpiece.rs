//! Minimal BERT WordPiece tokenizer that reads a Hugging Face `tokenizer.json`.
//!
//! Scope: exactly what static (model2vec-format) embedders with a BERT vocabulary need:
//! added tokens (leftmost-longest, matched on raw text) → `BertNormalizer` →
//! `BertPreTokenizer` / `WhitespaceSplit` / `FixedLength` → greedy longest-match-first
//! WordPiece → right truncation. Anything else in the file (Unigram/BPE models, regex
//! pre-tokenizers, other normalizers) is rejected with `NanoError::Unsupported` instead
//! of being tokenized subtly wrong.
//!
//! The behaviour mirrors `tokenizers` 0.22 (`normalizers/bert.rs`,
//! `pre_tokenizers/bert.rs`, `pre_tokenizers/fixed_length.rs`, `models/wordpiece`) and
//! uses the same Unicode category tables (`unicode_categories`), so ids are identical;
//! `tests/parity.rs` checks this against ids produced by the Python `tokenizers`.

use nano_core::{NanoError, NanoResult};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use unicode_categories::UnicodeCategories;
use unicode_normalization::UnicodeNormalization;

/// Upper bound for `tokenizer.json` (the 250k-vocab multilingual one is 11.6 MB).
const MAX_TOKENIZER_JSON_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BertNormalizer {
    clean_text: bool,
    handle_chinese_chars: bool,
    strip_accents: bool,
    lowercase: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreTok {
    /// Split on whitespace (removed) and punctuation (isolated).
    Bert,
    /// Split on whitespace only.
    WhitespaceSplit,
    /// Cut every piece into chunks of `n` chars.
    FixedLength(usize),
}

/// A WordPiece tokenizer loaded from `tokenizer.json`.
#[derive(Debug)]
pub struct WordPieceTokenizer {
    vocab: HashMap<Box<str>, u32>,
    /// Vocab entries with the continuing prefix stripped (`##ab` → `ab`), so the inner
    /// loop never allocates a prefixed string.
    cont_vocab: HashMap<Box<str>, u32>,
    unk_id: u32,
    max_input_chars_per_word: usize,
    normalizer: Option<BertNormalizer>,
    pre_tokenizers: Vec<PreTok>,
    added: HashMap<Box<str>, u32>,
    added_first_chars: HashSet<char>,
    added_max_chars: usize,
    max_length: Option<usize>,
    vocab_size: usize,
}

#[derive(Deserialize)]
struct Probe {
    model: ProbeModel,
}

#[derive(Deserialize)]
struct ProbeModel {
    #[serde(rename = "type")]
    kind: Option<String>,
}

#[derive(Deserialize)]
struct TokenizerJson {
    #[serde(default)]
    added_tokens: Vec<AddedTokenJson>,
    normalizer: Option<serde_json::Value>,
    pre_tokenizer: Option<serde_json::Value>,
    truncation: Option<TruncationJson>,
    model: WordPieceJson,
}

#[derive(Deserialize)]
struct AddedTokenJson {
    id: u32,
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default = "yes")]
    normalized: bool,
}

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
struct TruncationJson {
    max_length: usize,
    #[serde(default)]
    direction: Option<String>,
}

#[derive(Deserialize)]
struct WordPieceJson {
    unk_token: String,
    #[serde(default = "default_prefix")]
    continuing_subword_prefix: String,
    #[serde(default = "default_max_chars")]
    max_input_chars_per_word: usize,
    vocab: HashMap<String, u32>,
}

fn default_prefix() -> String {
    "##".to_string()
}

fn default_max_chars() -> usize {
    100
}

fn unsupported(what: impl Into<String>) -> NanoError {
    NanoError::Unsupported(format!("tokenizer.json: {}", what.into()))
}

impl WordPieceTokenizer {
    /// Load from a `tokenizer.json` file.
    pub fn from_file(path: &Path) -> NanoResult<Self> {
        let len = std::fs::metadata(path)?.len();
        if len > MAX_TOKENIZER_JSON_BYTES {
            return Err(NanoError::InvalidInput(format!("{} is larger than 256 MB", path.display())));
        }
        let raw = std::fs::read(path)?;
        Self::from_json_bytes(&raw)
    }

    /// Load from the bytes of a `tokenizer.json`.
    pub fn from_json_bytes(raw: &[u8]) -> NanoResult<Self> {
        let probe: Probe =
            serde_json::from_slice(raw).map_err(|e| NanoError::InvalidInput(format!("tokenizer.json: {e}")))?;
        match probe.model.kind.as_deref() {
            Some("WordPiece") => {}
            other => return Err(unsupported(format!("model type {other:?}; only WordPiece is implemented"))),
        }
        let tj: TokenizerJson =
            serde_json::from_slice(raw).map_err(|e| NanoError::InvalidInput(format!("tokenizer.json: {e}")))?;

        let normalizer = match &tj.normalizer {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => Some(parse_normalizer(v)?),
        };
        let mut pre_tokenizers = Vec::new();
        if let Some(v) = &tj.pre_tokenizer
            && !v.is_null()
        {
            parse_pre_tokenizer(v, &mut pre_tokenizers)?;
        }
        let max_length = match &tj.truncation {
            None => None,
            Some(t) => {
                if t.direction.as_deref().is_some_and(|d| d != "Right") {
                    return Err(unsupported("only right truncation is implemented"));
                }
                Some(t.max_length)
            }
        };

        let m = tj.model;
        let unk_id = *m.vocab.get(&m.unk_token).ok_or_else(|| unsupported("unk_token is not in the vocabulary"))?;
        let mut vocab_size = m.vocab.values().map(|&id| id as usize + 1).max().unwrap_or(0);
        let mut vocab = HashMap::with_capacity(m.vocab.len());
        let mut cont_vocab = HashMap::new();
        for (tok, id) in m.vocab {
            if !m.continuing_subword_prefix.is_empty()
                && let Some(rest) = tok.strip_prefix(m.continuing_subword_prefix.as_str())
            {
                cont_vocab.insert(rest.into(), id);
            }
            vocab.insert(tok.into_boxed_str(), id);
        }
        vocab.shrink_to_fit();
        cont_vocab.shrink_to_fit();

        let mut added = HashMap::new();
        let mut added_first_chars = HashSet::new();
        let mut added_max_chars = 0;
        for t in tj.added_tokens {
            if t.content.is_empty() {
                continue;
            }
            if t.normalized || t.single_word || t.lstrip || t.rstrip {
                return Err(unsupported(format!(
                    "added token {:?} uses normalized/single_word/lstrip/rstrip, which is not implemented",
                    t.content
                )));
            }
            vocab_size = vocab_size.max(t.id as usize + 1);
            added_max_chars = added_max_chars.max(t.content.chars().count());
            if let Some(c) = t.content.chars().next() {
                added_first_chars.insert(c);
            }
            added.insert(t.content.into_boxed_str(), t.id);
        }

        Ok(WordPieceTokenizer {
            vocab,
            cont_vocab,
            unk_id,
            max_input_chars_per_word: m.max_input_chars_per_word,
            normalizer,
            pre_tokenizers,
            added,
            added_first_chars,
            added_max_chars,
            max_length,
            vocab_size,
        })
    }

    /// Number of ids (largest id + 1, including added tokens).
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn unk_id(&self) -> u32 {
        self.unk_id
    }

    /// Truncation length from the file (`None` = no truncation).
    pub fn max_length(&self) -> Option<usize> {
        self.max_length
    }

    /// Token ids without special tokens (`add_special_tokens = false`), truncated to
    /// `max_length` from the file.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let limit = self.max_length.unwrap_or(usize::MAX);
        let mut out = Vec::new();
        let mut normalized = String::new();
        let mut piece_start = 0;
        let mut iter = text.char_indices().peekable();
        while let Some(&(i, c)) = iter.peek() {
            if out.len() >= limit {
                break;
            }
            if self.added_first_chars.contains(&c)
                && let Some((len, id)) = self.match_added(&text[i..])
            {
                self.encode_plain(&text[piece_start..i], &mut normalized, &mut out, limit);
                if out.len() < limit {
                    out.push(id);
                }
                piece_start = i + len;
                while iter.peek().is_some_and(|&(j, _)| j < piece_start) {
                    iter.next();
                }
                continue;
            }
            iter.next();
        }
        if piece_start < text.len() {
            self.encode_plain(&text[piece_start..], &mut normalized, &mut out, limit);
        }
        out.truncate(limit);
        out
    }

    /// Longest added token that is a prefix of `s`: (byte length, id).
    fn match_added(&self, s: &str) -> Option<(usize, u32)> {
        // ends[n - 1] = byte offset after n chars; only the first `added_max_chars` matter.
        let ends: Vec<usize> = s
            .char_indices()
            .skip(1)
            .map(|(i, _)| i)
            .chain(std::iter::once(s.len()))
            .take(self.added_max_chars)
            .collect();
        (1..=ends.len()).rev().find_map(|n| self.added.get(&s[..ends[n - 1]]).map(|&id| (ends[n - 1], id)))
    }

    fn encode_plain(&self, text: &str, buf: &mut String, out: &mut Vec<u32>, limit: usize) {
        if text.is_empty() {
            return;
        }
        buf.clear();
        match self.normalizer {
            Some(n) => n.normalize_into(text, buf),
            None => buf.push_str(text),
        }
        let mut pieces: Vec<&str> = vec![buf.as_str()];
        for pt in &self.pre_tokenizers {
            let mut next = Vec::with_capacity(pieces.len() * 2);
            for p in pieces {
                pt.split(p, &mut next);
            }
            pieces = next;
        }
        for p in pieces {
            if out.len() >= limit {
                return;
            }
            self.wordpiece(p, out);
        }
    }

    /// Greedy longest-match-first WordPiece over one pre-token.
    fn wordpiece(&self, word: &str, out: &mut Vec<u32>) {
        if word.is_empty() {
            return;
        }
        if word.chars().count() > self.max_input_chars_per_word {
            out.push(self.unk_id);
            return;
        }
        let mark = out.len();
        let mut start = 0;
        while start < word.len() {
            let table = if start == 0 { &self.vocab } else { &self.cont_vocab };
            let mut end = word.len();
            let mut found = None;
            while start < end {
                if let Some(&id) = table.get(&word[start..end]) {
                    found = Some(id);
                    break;
                }
                // Step back one char.
                end -= word[start..end].chars().next_back().map_or(1, char::len_utf8);
            }
            match found {
                Some(id) => {
                    out.push(id);
                    start = end;
                }
                None => {
                    out.truncate(mark);
                    out.push(self.unk_id);
                    return;
                }
            }
        }
    }
}

impl BertNormalizer {
    fn normalize_into(&self, text: &str, out: &mut String) {
        let mut stage = String::with_capacity(text.len() + 8);
        for c in text.chars() {
            let c = if self.clean_text {
                if c == '\0' || c == '\u{fffd}' || is_control(c) {
                    continue;
                }
                if is_bert_whitespace(c) { ' ' } else { c }
            } else {
                c
            };
            if self.handle_chinese_chars && is_chinese_char(c) {
                stage.push(' ');
                stage.push(c);
                stage.push(' ');
            } else {
                stage.push(c);
            }
        }
        let stripped: String;
        let src: &str = if self.strip_accents {
            stripped = stage.nfd().filter(|c| !c.is_mark_nonspacing()).collect();
            &stripped
        } else {
            &stage
        };
        if self.lowercase {
            for c in src.chars() {
                out.extend(c.to_lowercase());
            }
        } else {
            out.push_str(src);
        }
    }
}

impl PreTok {
    fn split<'a>(&self, s: &'a str, out: &mut Vec<&'a str>) {
        match *self {
            PreTok::Bert => {
                for word in s.split(char::is_whitespace).filter(|w| !w.is_empty()) {
                    let mut start = 0;
                    for (i, c) in word.char_indices() {
                        if is_bert_punc(c) {
                            if start < i {
                                out.push(&word[start..i]);
                            }
                            out.push(&word[i..i + c.len_utf8()]);
                            start = i + c.len_utf8();
                        }
                    }
                    if start < word.len() {
                        out.push(&word[start..]);
                    }
                }
            }
            PreTok::WhitespaceSplit => out.extend(s.split(char::is_whitespace).filter(|w| !w.is_empty())),
            PreTok::FixedLength(n) => {
                if s.is_empty() {
                    return;
                }
                let n = n.max(1);
                let mut count = 0;
                let mut start = 0;
                for (i, c) in s.char_indices() {
                    count += 1;
                    if count == n {
                        let end = i + c.len_utf8();
                        out.push(&s[start..end]);
                        start = end;
                        count = 0;
                    }
                }
                if start < s.len() {
                    out.push(&s[start..]);
                }
            }
        }
    }
}

fn parse_normalizer(v: &serde_json::Value) -> NanoResult<BertNormalizer> {
    let kind = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
    if kind != "BertNormalizer" {
        return Err(unsupported(format!("normalizer `{kind}`; only BertNormalizer is implemented")));
    }
    let flag = |name: &str, default: bool| v.get(name).and_then(|x| x.as_bool()).unwrap_or(default);
    let lowercase = flag("lowercase", true);
    // `strip_accents: null` follows `lowercase` (same as the reference implementation).
    let strip_accents = v.get("strip_accents").and_then(|x| x.as_bool()).unwrap_or(lowercase);
    Ok(BertNormalizer {
        clean_text: flag("clean_text", true),
        handle_chinese_chars: flag("handle_chinese_chars", true),
        strip_accents,
        lowercase,
    })
}

fn parse_pre_tokenizer(v: &serde_json::Value, out: &mut Vec<PreTok>) -> NanoResult<()> {
    let kind = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
    match kind {
        "Sequence" => {
            let items = v
                .get("pretokenizers")
                .and_then(|p| p.as_array())
                .ok_or_else(|| unsupported("Sequence pre_tokenizer without `pretokenizers`"))?;
            for item in items {
                parse_pre_tokenizer(item, out)?;
            }
        }
        "BertPreTokenizer" => out.push(PreTok::Bert),
        "WhitespaceSplit" => out.push(PreTok::WhitespaceSplit),
        "FixedLength" => {
            let n = v.get("length").and_then(|l| l.as_u64()).unwrap_or(5) as usize;
            out.push(PreTok::FixedLength(n));
        }
        other => return Err(unsupported(format!("pre_tokenizer `{other}` is not implemented"))),
    }
    Ok(())
}

fn is_bert_whitespace(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r') || c.is_whitespace()
}

fn is_control(c: char) -> bool {
    match c {
        '\t' | '\n' | '\r' => false,
        _ => c.is_other(),
    }
}

fn is_bert_punc(c: char) -> bool {
    c.is_ascii_punctuation() || c.is_punctuation()
}

fn is_chinese_char(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B920..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> WordPieceTokenizer {
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": {"direction": "Right", "max_length": 6, "strategy": "LongestFirst", "stride": 0},
            "added_tokens": [
                {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 9, "content": "一个", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
            ],
            "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": false, "lowercase": true},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "BertPreTokenizer"}, {"type": "FixedLength", "length": 100}]},
            "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100,
                "vocab": {"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3, "!": 4, "un": 5, "##aff": 6, "##able": 7, "привет": 8}}
        });
        WordPieceTokenizer::from_json_bytes(json.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn basic_wordpiece_and_punct() {
        let t = tiny();
        assert_eq!(t.encode("Hello, World!"), vec![2, 1, 3, 4]);
        assert_eq!(t.encode("unaffable"), vec![5, 6, 7]);
        // Unknown continuation → the whole word is [UNK].
        assert_eq!(t.encode("unxyz"), vec![1]);
        assert_eq!(t.encode("ПРИВЕТ"), vec![8]);
        assert_eq!(t.encode(""), Vec::<u32>::new());
    }

    #[test]
    fn added_tokens_match_raw_text_and_truncation() {
        let t = tiny();
        assert_eq!(t.encode("hello一个world"), vec![2, 9, 3]);
        assert_eq!(t.encode("[UNK] hello"), vec![1, 2]);
        assert_eq!(t.encode("hello hello hello hello hello hello hello hello").len(), 6);
    }

    #[test]
    fn control_chars_removed_whitespace_folded() {
        let t = tiny();
        assert_eq!(t.encode("hel\u{200b}lo\u{0007}\u{00a0}world"), vec![2, 3]);
    }

    #[test]
    fn rejects_unsupported_models() {
        let json = r#"{"model": {"type": "Unigram", "vocab": [["a", 0.0]]}}"#;
        assert!(matches!(WordPieceTokenizer::from_json_bytes(json.as_bytes()), Err(NanoError::Unsupported(_))));
        assert!(WordPieceTokenizer::from_json_bytes(b"{not json").is_err());
    }
}
