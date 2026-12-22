//! Static (model2vec-format) embedder: tokenize → look up one row per token → mean →
//! L2-normalize. No neural network runs at query time, which is why it costs tens of
//! microseconds per query on one core (ARCHITECTURE §6.8, TD-005).
//!
//! Model directory layout (as published by model2vec):
//! - `tokenizer.json` — Hugging Face tokenizer (WordPiece is implemented);
//! - `model.safetensors` — `embeddings` [rows, dim] in I8/F16/BF16/F32, optional
//!   `weights` [rows] (per-token weights) and `mapping` [vocab] (token id → row, for
//!   vocabulary-quantized models);
//! - `config.json` — optional `normalize` (default true) and `max_length`.

use crate::safetensors::{DType, SafeTensors, Tensor, bf16_to_f32, f16_to_f32};
use crate::wordpiece::WordPieceTokenizer;
use nano_core::{EmbedKind, Embedder, NanoError, NanoResult};
use serde::Deserialize;
use std::path::{Path, PathBuf};

/// Directory name of the default static embedder (Phase 0 choice, TD-005).
pub const DEFAULT_STATIC_EMBEDDER: &str = "blink-multilingual-64M-int8";

#[derive(Debug)]
enum Table {
    /// Raw bytes reinterpreted as `i8` at use time (`b as i8` is free).
    I8(Vec<u8>),
    F16(Vec<u8>),
    Bf16(Vec<u8>),
    F32(Vec<f32>),
}

/// The static embedder. Cheap to share behind an `Arc`; `embed` takes `&self`.
#[derive(Debug)]
pub struct StaticEmbedder {
    id: String,
    tokenizer: WordPieceTokenizer,
    table: Table,
    rows: usize,
    dim: usize,
    weights: Option<Vec<f32>>,
    mapping: Option<Vec<u32>>,
    normalize: bool,
    max_tokens: usize,
}

#[derive(Deserialize, Default)]
struct ConfigJson {
    normalize: Option<bool>,
    max_length: Option<usize>,
}

fn invalid(msg: impl Into<String>) -> NanoError {
    NanoError::Integrity(format!("static embedder: {}", msg.into()))
}

impl StaticEmbedder {
    /// Load a model2vec-format directory.
    pub fn load(dir: &Path) -> NanoResult<Self> {
        if !dir.is_dir() {
            return Err(NanoError::NotFound { kind: "embedder", id: dir.display().to_string() });
        }
        let cfg: ConfigJson = match std::fs::read(dir.join("config.json")) {
            Ok(raw) => serde_json::from_slice(&raw).map_err(|e| invalid(format!("config.json: {e}")))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => ConfigJson::default(),
            Err(e) => return Err(e.into()),
        };
        let tokenizer = WordPieceTokenizer::from_file(&dir.join("tokenizer.json"))?;
        let mut st = SafeTensors::open(&dir.join("model.safetensors"))?;
        let emb = st.read("embeddings")?.ok_or_else(|| invalid("model.safetensors has no `embeddings` tensor"))?;
        let [rows, dim] = emb.shape[..] else {
            return Err(invalid(format!("`embeddings` must be 2-D, got {:?}", emb.shape)));
        };
        if rows == 0 || dim == 0 {
            return Err(invalid("empty embedding table"));
        }
        let table = match emb.dtype {
            DType::I8 => Table::I8(emb.data),
            DType::F16 => Table::F16(emb.data),
            DType::BF16 => Table::Bf16(emb.data),
            DType::F32 => Table::F32(le_f32(&emb.data)),
            other => return Err(invalid(format!("unsupported embedding dtype {other:?}"))),
        };
        let weights = match st.read("weights")? {
            None => None,
            Some(t) => Some(float_vector(&t, "weights")?),
        };
        let mapping = match st.read("mapping")? {
            None => None,
            Some(t) => Some(index_vector(&t, rows)?),
        };
        if let Some(w) = &weights {
            let expected = mapping.as_ref().map_or(tokenizer.vocab_size(), Vec::len);
            if w.len() < expected.min(rows) {
                return Err(invalid("`weights` is shorter than the vocabulary"));
            }
        }
        let max_tokens = cfg.max_length.or(tokenizer.max_length()).unwrap_or(512).max(1);
        let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "static".into());
        Ok(StaticEmbedder {
            id: format!("static:{name}"),
            tokenizer,
            table,
            rows,
            dim,
            weights,
            mapping,
            normalize: cfg.normalize.unwrap_or(true),
            max_tokens,
        })
    }

    /// Find the model directory: explicit path → `<data_dir>/models/embedders/<default>`
    /// → `~/.cache/jafari-nano/embedders/<default>` (where Phase 0 put it).
    pub fn resolve_dir(explicit: Option<&Path>, data_dir: Option<&Path>) -> Option<PathBuf> {
        if let Some(p) = explicit {
            return Some(p.to_path_buf());
        }
        let mut candidates = Vec::new();
        if let Some(d) = data_dir {
            candidates.push(d.join("models").join("embedders").join(DEFAULT_STATIC_EMBEDDER));
        }
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            candidates.push(PathBuf::from(home).join(".cache/jafari-nano/embedders").join(DEFAULT_STATIC_EMBEDDER));
        }
        candidates.into_iter().find(|p| p.join("model.safetensors").is_file())
    }

    pub fn tokenizer(&self) -> &WordPieceTokenizer {
        &self.tokenizer
    }

    /// Bytes held by the embedding table (the dominant part of RSS).
    pub fn table_bytes(&self) -> usize {
        match &self.table {
            Table::I8(v) | Table::F16(v) | Table::Bf16(v) => v.len(),
            Table::F32(v) => v.len() * 4,
        }
    }

    /// Token ids that will be pooled for `text` (unknown tokens dropped, like model2vec).
    pub fn token_ids(&self, text: &str) -> Vec<u32> {
        let unk = self.tokenizer.unk_id();
        let mut ids = self.tokenizer.encode(text);
        ids.retain(|&id| id != unk);
        ids.truncate(self.max_tokens);
        ids
    }

    /// Embed one text. Empty or all-unknown input gives the zero vector.
    pub fn embed_one(&self, text: &str) -> Vec<f32> {
        let ids = self.token_ids(text);
        let mut out = vec![0f32; self.dim];
        let rows: Vec<usize> = ids
            .iter()
            .filter_map(|&id| match &self.mapping {
                Some(m) => m.get(id as usize).map(|&r| r as usize),
                None => Some(id as usize),
            })
            .filter(|&r| r < self.rows)
            .collect();
        if rows.is_empty() {
            return out;
        }
        let dim = self.dim;
        match (&self.table, &self.weights) {
            (Table::I8(t), None) => {
                // Integer accumulation: exact and auto-vectorized.
                let mut acc = vec![0i32; dim];
                for &r in &rows {
                    for (a, &b) in acc.iter_mut().zip(&t[r * dim..(r + 1) * dim]) {
                        *a += b as i8 as i32;
                    }
                }
                for (o, a) in out.iter_mut().zip(acc) {
                    *o = a as f32;
                }
            }
            _ => {
                for &r in &rows {
                    let w = self.weights.as_ref().and_then(|w| w.get(r).copied()).unwrap_or(1.0);
                    self.add_row(r, w, &mut out);
                }
            }
        }
        let n = rows.len() as f32;
        out.iter_mut().for_each(|x| *x /= n);
        if self.normalize {
            l2_normalize(&mut out);
        }
        out
    }

    /// One L2-normalized vector per known token of `text`, in order (the rows `embed_one`
    /// pools). Used where single words matter (zero-shot labels, polarity).
    pub fn token_vectors(&self, text: &str) -> Vec<Vec<f32>> {
        self.token_ids(text)
            .iter()
            .filter_map(|&id| match &self.mapping {
                Some(m) => m.get(id as usize).map(|&r| r as usize),
                None => Some(id as usize),
            })
            .filter(|&r| r < self.rows)
            .map(|r| {
                let mut v = vec![0f32; self.dim];
                self.add_row(r, 1.0, &mut v);
                l2_normalize(&mut v);
                v
            })
            .collect()
    }

    fn add_row(&self, r: usize, w: f32, out: &mut [f32]) {
        let dim = self.dim;
        match &self.table {
            Table::I8(t) => {
                for (o, &b) in out.iter_mut().zip(&t[r * dim..(r + 1) * dim]) {
                    *o += w * (b as i8 as f32);
                }
            }
            Table::F16(t) => {
                for (o, c) in out.iter_mut().zip(t[r * dim * 2..(r + 1) * dim * 2].as_chunks::<2>().0) {
                    *o += w * f16_to_f32(u16::from_le_bytes(*c));
                }
            }
            Table::Bf16(t) => {
                for (o, c) in out.iter_mut().zip(t[r * dim * 2..(r + 1) * dim * 2].as_chunks::<2>().0) {
                    *o += w * bf16_to_f32(u16::from_le_bytes(*c));
                }
            }
            Table::F32(t) => {
                for (o, &x) in out.iter_mut().zip(&t[r * dim..(r + 1) * dim]) {
                    *o += w * x;
                }
            }
        }
    }
}

impl Embedder for StaticEmbedder {
    fn id(&self) -> &str {
        &self.id
    }

    fn dim(&self) -> usize {
        self.dim
    }

    /// Static models use no query/passage prefixes, so `kind` is ignored.
    fn embed(&self, texts: &[&str], _kind: EmbedKind) -> NanoResult<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.embed_one(t)).collect())
    }
}

/// In-place L2 normalization (no-op for the zero vector).
pub fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
}

fn le_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn float_vector(t: &Tensor, name: &str) -> NanoResult<Vec<f32>> {
    if t.shape.len() != 1 {
        return Err(invalid(format!("`{name}` must be 1-D")));
    }
    Ok(match t.dtype {
        DType::F32 => le_f32(&t.data),
        DType::F16 => t.data.as_chunks::<2>().0.iter().map(|c| f16_to_f32(u16::from_le_bytes(*c))).collect(),
        DType::BF16 => t.data.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c))).collect(),
        other => return Err(invalid(format!("`{name}` has unsupported dtype {other:?}"))),
    })
}

fn index_vector(t: &Tensor, rows: usize) -> NanoResult<Vec<u32>> {
    if t.shape.len() != 1 {
        return Err(invalid("`mapping` must be 1-D"));
    }
    let v: Vec<u64> = match t.dtype {
        DType::I32 => t.data.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c) as u64).collect(),
        DType::I64 => t.data.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c) as u64).collect(),
        other => return Err(invalid(format!("`mapping` has unsupported dtype {other:?}"))),
    };
    v.into_iter()
        .map(|r| if (r as usize) < rows { Ok(r as u32) } else { Err(invalid("`mapping` points outside the table")) })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes a tiny model2vec-format directory.
    fn write_model(dir: &Path, table: &[i8], dim: usize, extra: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let tok = serde_json::json!({
            "added_tokens": [{"id": 0, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": false, "lowercase": true},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100,
                "vocab": {"[UNK]": 0, "cat": 1, "dog": 2, "кот": 3}}
        });
        std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
        let rows = table.len() / dim;
        let mut header = serde_json::Map::new();
        header.insert(
            "embeddings".into(),
            serde_json::json!({"dtype": "I8", "shape": [rows, dim], "data_offsets": [0, table.len()]}),
        );
        let mut data: Vec<u8> = table.iter().map(|&x| x as u8).collect();
        for (name, dtype, shape, bytes) in extra {
            let start = data.len();
            data.extend_from_slice(bytes);
            header.insert(
                (*name).into(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let h = serde_json::Value::Object(header).to_string();
        let mut file = (h.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(h.as_bytes());
        file.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
    }

    #[test]
    fn mean_pool_and_normalize() {
        let dir = tempfile::tempdir().unwrap();
        write_model(dir.path(), &[0, 0, 10, 0, 0, 10, 5, 5], 2, &[]);
        let e = StaticEmbedder::load(dir.path()).unwrap();
        assert_eq!(e.dim(), 2);
        assert!(e.id().starts_with("static:"));
        let v = e.embed_one("cat");
        assert!((v[0] - 1.0).abs() < 1e-6 && v[1].abs() < 1e-6);
        let v = e.embed_one("Cat dog");
        let s = std::f32::consts::FRAC_1_SQRT_2;
        assert!((v[0] - s).abs() < 1e-6 && (v[1] - s).abs() < 1e-6);
        // Unknown tokens are dropped; all-unknown → zero vector.
        assert_eq!(e.embed_one("zebra cat"), e.embed_one("cat"));
        assert_eq!(e.embed_one("zebra"), vec![0.0, 0.0]);
        assert_eq!(e.embed_one(""), vec![0.0, 0.0]);
        let batch = e.embed(&["кот", "dog"], EmbedKind::Query).unwrap();
        assert_eq!(batch.len(), 2);
    }

    #[test]
    fn weights_and_mapping() {
        let dir = tempfile::tempdir().unwrap();
        // Two table rows; tokens 1 and 3 map to row 0, token 2 to row 1.
        let mapping: Vec<u8> = [0i64, 0, 1, 0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let weights: Vec<u8> = [1.0f32, 3.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        write_model(
            dir.path(),
            &[10, 0, 0, 10],
            2,
            &[("mapping", "I64", vec![4], mapping), ("weights", "F32", vec![2], weights)],
        );
        let e = StaticEmbedder::load(dir.path()).unwrap();
        let v = e.embed_one("cat dog");
        // (1*[10,0] + 3*[0,10]) / 2 → normalized [1, 3] / sqrt(10).
        assert!((v[1] / v[0] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn missing_dir_is_not_found() {
        assert!(matches!(StaticEmbedder::load(Path::new("/nonexistent/x")), Err(NanoError::NotFound { .. })));
    }
}
