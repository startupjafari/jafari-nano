//! Pure-Rust GGUF metadata reader (header, key/value metadata and tensor infos only).
//!
//! The weights themselves are never read here: llama-server parses the full file in its
//! own process (ARCHITECTURE §10). This reader only feeds the Model Registry and the
//! footprint estimate, so it is strict and bounded:
//!
//! - every length is checked against the bytes left in the file *before* anything is
//!   allocated or skipped;
//! - strings and arrays have hard caps, big arrays (vocabularies, merges) are skipped and
//!   only their length is kept;
//! - nested arrays, unknown value types and impossible counts are rejected;
//! - malformed input yields `InvalidInput` (not a GGUF file), `Unsupported` (unknown
//!   version/endianness) or `Integrity` (truncated or inconsistent), never a panic.

use nano_core::{NanoError, NanoResult};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

/// `GGUF` in little-endian byte order.
const MAGIC: [u8; 4] = *b"GGUF";
/// Real files have tens of keys; anything above this is malformed or hostile.
const MAX_KV: u64 = 65_536;
/// Upper bound on tensors; also checked against the bytes left in the file.
const MAX_TENSORS: u64 = 1 << 20;
/// GGUF keys are at most 65535 bytes by spec.
const MAX_KEY_LEN: u64 = 65_535;
/// Strings longer than this are skipped (their length is still validated).
const MAX_STORED_STRING: u64 = 1 << 20;
/// Arrays longer than this are skipped; only their length is kept.
const MAX_STORED_ARRAY: u64 = 4096;
/// Total bytes of metadata kept in memory.
const MAX_STORED_TOTAL: usize = 16 << 20;
/// ggml supports at most 4 dimensions.
const MAX_DIMS: u32 = 4;

/// A metadata value. Big arrays are not materialized.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    /// A string that exceeded the storage cap (its byte length).
    LongStr(u64),
    Array(Vec<GgufValue>),
    /// An array that exceeded the storage cap: element type id and length.
    LongArray {
        elem_type: u32,
        len: u64,
    },
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufValue::U64(v) => Some(v),
            GgufValue::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            GgufValue::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// Number of elements for arrays (stored or skipped).
    pub fn array_len(&self) -> Option<u64> {
        match self {
            GgufValue::Array(v) => Some(v.len() as u64),
            GgufValue::LongArray { len, .. } => Some(*len),
            _ => None,
        }
    }

    /// A scalar or a per-layer array of unsigned integers.
    fn as_u64_list(&self) -> Option<Vec<u64>> {
        match self {
            GgufValue::Array(v) => v.iter().map(GgufValue::as_u64).collect(),
            other => other.as_u64().map(|x| vec![x]),
        }
    }
}

/// Raw result of parsing: header counts, metadata and the parameter count.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufFile {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata: BTreeMap<String, GgufValue>,
    /// Sum of element counts over all tensors (= parameter count).
    pub parameters: u64,
    /// Bytes from the start of the file to the end of the tensor infos.
    pub header_bytes: u64,
}

/// Everything the registry and the estimator need, extracted from [`GgufFile`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GgufSummary {
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub size_label: Option<String>,
    pub license: Option<String>,
    pub license_name: Option<String>,
    pub license_link: Option<String>,
    pub context_length: Option<u32>,
    pub block_count: Option<u32>,
    pub embedding_length: Option<u64>,
    pub head_count: Option<u64>,
    /// Per-layer KV head counts when the file stores an array (hybrid models).
    pub head_count_kv: Vec<u64>,
    pub key_length: Option<u64>,
    pub value_length: Option<u64>,
    /// Hybrid attention/recurrent models: one attention layer every N layers.
    pub full_attention_interval: Option<u64>,
    pub file_type: Option<u32>,
    pub quantization: Option<String>,
    pub tokenizer_model: Option<String>,
    pub vocab_size: Option<u64>,
    pub has_chat_template: bool,
    /// Non-zero pooling type marks an embedding model.
    pub pooling_type: Option<u64>,
    pub causal_attention: Option<bool>,
    pub parameters: u64,
    /// f16 KV cache bytes per token of context, when the metadata allows computing it.
    pub kv_bytes_per_token: Option<u64>,
}

impl GgufSummary {
    pub fn has_tokenizer(&self) -> bool {
        self.tokenizer_model.is_some() && self.vocab_size.unwrap_or(0) > 0
    }

    /// Embedding model: pooling configured or non-causal attention.
    pub fn is_embedding_model(&self) -> bool {
        self.pooling_type.is_some_and(|p| p != 0) || self.causal_attention == Some(false)
    }
}

/// Parse the metadata of a GGUF file on disk.
pub fn read_file(path: &Path) -> NanoResult<GgufFile> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    parse(BufReader::with_capacity(256 * 1024, file), len)
}

/// Parse GGUF metadata from an in-memory buffer.
pub fn parse_bytes(bytes: &[u8]) -> NanoResult<GgufFile> {
    parse(bytes, bytes.len() as u64)
}

/// Parse GGUF metadata from a reader whose total length is `total_len` bytes.
pub fn parse<R: Read>(reader: R, total_len: u64) -> NanoResult<GgufFile> {
    let mut r = Bounded { inner: reader, pos: 0, len: total_len, stored: 0 };
    let mut magic = [0u8; 4];
    r.read_exact_bytes(&mut magic).map_err(|_| NanoError::InvalidInput("not a GGUF file (too short)".into()))?;
    if magic != MAGIC {
        return Err(NanoError::InvalidInput("not a GGUF file (bad magic)".into()));
    }
    let version = r.u32()?;
    match version {
        2 | 3 => {}
        1 => return Err(NanoError::Unsupported("GGUF v1 is not supported".into())),
        v if v.swap_bytes() == 2 || v.swap_bytes() == 3 => {
            return Err(NanoError::Unsupported("big-endian GGUF is not supported".into()));
        }
        v => return Err(NanoError::Unsupported(format!("GGUF version {v} is not supported"))),
    }
    let tensor_count = r.u64()?;
    let kv_count = r.u64()?;
    if kv_count > MAX_KV {
        return Err(NanoError::Integrity(format!("GGUF declares {kv_count} metadata keys (max {MAX_KV})")));
    }
    // Each tensor info takes at least 8 (name len) + 4 (n_dims) + 4 (type) + 8 (offset) bytes.
    if tensor_count > MAX_TENSORS || tensor_count.saturating_mul(24) > r.remaining() {
        return Err(NanoError::Integrity(format!("GGUF declares an impossible tensor count {tensor_count}")));
    }
    // Each KV takes at least 8 (key len) + 4 (type) + 1 (value) bytes.
    if kv_count.saturating_mul(13) > r.remaining() {
        return Err(NanoError::Integrity(format!("GGUF declares an impossible key count {kv_count}")));
    }

    let mut metadata = BTreeMap::new();
    for _ in 0..kv_count {
        let key = r.string(MAX_KEY_LEN, true)?.ok_or_else(|| NanoError::Integrity("GGUF key too long".into()))?;
        let ty = r.u32()?;
        let value = r.value(ty, 0)?;
        metadata.insert(key, value);
    }

    let mut parameters: u64 = 0;
    for _ in 0..tensor_count {
        // Tensor names are short (≤ 64 by llama.cpp convention); skip without storing.
        r.string(MAX_KEY_LEN, false)?;
        let n_dims = r.u32()?;
        if n_dims == 0 || n_dims > MAX_DIMS {
            return Err(NanoError::Integrity(format!("tensor with {n_dims} dimensions")));
        }
        let mut elems: u64 = 1;
        for _ in 0..n_dims {
            let d = r.u64()?;
            elems =
                elems.checked_mul(d).ok_or_else(|| NanoError::Integrity("tensor element count overflows".into()))?;
        }
        let _ggml_type = r.u32()?;
        let _offset = r.u64()?;
        parameters = parameters.saturating_add(elems);
    }

    Ok(GgufFile { version, tensor_count, metadata, parameters, header_bytes: r.pos })
}

impl GgufFile {
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    fn str_of(&self, key: &str) -> Option<String> {
        self.get(key).and_then(GgufValue::as_str).map(str::to_string)
    }

    fn u64_of(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(GgufValue::as_u64)
    }

    /// Extract the fields Nano uses. Missing keys stay `None`.
    pub fn summary(&self) -> GgufSummary {
        let arch = self.str_of("general.architecture");
        let a = |suffix: &str| arch.as_ref().map(|a| format!("{a}.{suffix}")).unwrap_or_default();
        let head_count = self.get(&a("attention.head_count")).and_then(GgufValue::as_u64_list);
        let head_count_kv = self.get(&a("attention.head_count_kv")).and_then(GgufValue::as_u64_list);
        let block_count = self.u64_of(&a("block_count")).and_then(|v| u32::try_from(v).ok());
        let file_type = self.u64_of("general.file_type").and_then(|v| u32::try_from(v).ok());
        let mut s = GgufSummary {
            name: self.str_of("general.name"),
            size_label: self.str_of("general.size_label"),
            license: self.str_of("general.license"),
            license_name: self.str_of("general.license.name"),
            license_link: self.str_of("general.license.link"),
            context_length: self.u64_of(&a("context_length")).and_then(|v| u32::try_from(v).ok()),
            block_count,
            embedding_length: self.u64_of(&a("embedding_length")),
            head_count: head_count.as_ref().and_then(|v| v.iter().copied().max()),
            head_count_kv: head_count_kv.clone().unwrap_or_default(),
            key_length: self.u64_of(&a("attention.key_length")),
            value_length: self.u64_of(&a("attention.value_length")),
            full_attention_interval: self.u64_of(&a("full_attention_interval")),
            file_type,
            quantization: file_type.map(quantization_name),
            tokenizer_model: self.str_of("tokenizer.ggml.model"),
            vocab_size: self.get("tokenizer.ggml.tokens").and_then(GgufValue::array_len),
            has_chat_template: self.get("tokenizer.chat_template").is_some(),
            pooling_type: self.u64_of(&a("pooling_type")),
            causal_attention: self.get(&a("attention.causal")).and_then(GgufValue::as_bool),
            parameters: self.parameters,
            kv_bytes_per_token: None,
            architecture: arch.clone(),
        };
        s.kv_bytes_per_token = kv_bytes_per_token(&s, head_count.as_deref(), head_count_kv.as_deref());
        s
    }
}

/// f16 KV bytes per token: Σ over attention layers of `n_head_kv · (key_len + value_len) · 2`.
///
/// Handles per-layer arrays (zeros mark recurrent/conv layers, e.g. LFM2) and hybrid
/// models that declare `full_attention_interval` (e.g. Qwen3.5). Recurrent state is a
/// fixed-size buffer and is accounted in the compute part of the footprint instead.
fn kv_bytes_per_token(s: &GgufSummary, heads: Option<&[u64]>, kv_heads: Option<&[u64]>) -> Option<u64> {
    let n_layers = u64::from(s.block_count?);
    if n_layers == 0 {
        return None;
    }
    let head_max = s.head_count.filter(|&h| h > 0)?;
    let default_head_dim = s.embedding_length.map(|e| e / head_max);
    let k = s.key_length.or(default_head_dim)?;
    let v = s.value_length.or(Some(k))?;
    let per_head = (k + v).checked_mul(2)?;
    let kv = kv_heads.or(heads)?;
    if kv.len() as u64 == n_layers && n_layers > 1 {
        // Per-layer values.
        kv.iter().try_fold(0u64, |acc, &h| acc.checked_add(h.checked_mul(per_head)?))
    } else {
        let h = *kv.first()?;
        let attn_layers = match s.full_attention_interval {
            Some(i) if i > 1 => n_layers.div_ceil(i),
            _ => n_layers,
        };
        attn_layers.checked_mul(h)?.checked_mul(per_head)
    }
}

/// llama.cpp `llama_ftype` → conventional quantization name.
pub fn quantization_name(file_type: u32) -> String {
    let name = match file_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4_MOE",
        other => return format!("FTYPE_{other}"),
    };
    name.to_string()
}

/// Reader that knows how many bytes are left and refuses to go past the end.
struct Bounded<R> {
    inner: R,
    pos: u64,
    len: u64,
    /// Bytes of metadata stored so far (caps memory use on hostile files).
    stored: usize,
}

impl<R: Read> Bounded<R> {
    fn remaining(&self) -> u64 {
        self.len.saturating_sub(self.pos)
    }

    fn truncated(&self) -> NanoError {
        NanoError::Integrity(format!("truncated GGUF at byte {}", self.pos))
    }

    fn need(&self, n: u64) -> NanoResult<()> {
        if n > self.remaining() { Err(self.truncated()) } else { Ok(()) }
    }

    fn read_exact_bytes(&mut self, buf: &mut [u8]) -> NanoResult<()> {
        self.need(buf.len() as u64)?;
        self.inner.read_exact(buf).map_err(|_| self.truncated())?;
        self.pos += buf.len() as u64;
        Ok(())
    }

    fn skip(&mut self, mut n: u64) -> NanoResult<()> {
        self.need(n)?;
        let mut scratch = [0u8; 8192];
        while n > 0 {
            let step = n.min(scratch.len() as u64) as usize;
            self.inner.read_exact(&mut scratch[..step]).map_err(|_| self.truncated())?;
            self.pos += step as u64;
            n -= step as u64;
        }
        Ok(())
    }

    fn u8(&mut self) -> NanoResult<u8> {
        let mut b = [0u8; 1];
        self.read_exact_bytes(&mut b)?;
        Ok(b[0])
    }

    fn u16(&mut self) -> NanoResult<u16> {
        let mut b = [0u8; 2];
        self.read_exact_bytes(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn u32(&mut self) -> NanoResult<u32> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> NanoResult<u64> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// Read a GGUF string. Returns `None` when it is longer than `store_cap` or `store`
    /// is false (the bytes are skipped). Errors when it does not fit in the file.
    fn string(&mut self, store_cap: u64, store: bool) -> NanoResult<Option<String>> {
        let n = self.u64()?;
        self.need(n)?;
        if !store || n > store_cap || self.stored.saturating_add(n as usize) > MAX_STORED_TOTAL {
            self.skip(n)?;
            return Ok(None);
        }
        let mut buf = vec![0u8; n as usize];
        self.read_exact_bytes(&mut buf)?;
        self.stored += buf.len();
        Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
    }

    fn value(&mut self, ty: u32, depth: u8) -> NanoResult<GgufValue> {
        Ok(match ty {
            0 => GgufValue::U64(u64::from(self.u8()?)),
            1 => GgufValue::I64(i64::from(self.u8()? as i8)),
            2 => GgufValue::U64(u64::from(self.u16()?)),
            3 => GgufValue::I64(i64::from(self.u16()? as i16)),
            4 => GgufValue::U64(u64::from(self.u32()?)),
            5 => GgufValue::I64(i64::from(self.u32()? as i32)),
            6 => GgufValue::F64(f64::from(f32::from_bits(self.u32()?))),
            7 => match self.u8()? {
                0 => GgufValue::Bool(false),
                1 => GgufValue::Bool(true),
                b => return Err(NanoError::Integrity(format!("invalid bool byte {b} at {}", self.pos - 1))),
            },
            8 => {
                let at = self.pos;
                match self.string(MAX_STORED_STRING, true)? {
                    Some(s) => GgufValue::Str(s),
                    None => GgufValue::LongStr(self.pos - at - 8),
                }
            }
            9 => {
                if depth > 0 {
                    return Err(NanoError::Integrity("nested GGUF arrays are not supported".into()));
                }
                let elem_type = self.u32()?;
                let len = self.u64()?;
                let min_size = match elem_type {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    8 | 10..=12 => 8,
                    9 => return Err(NanoError::Integrity("nested GGUF arrays are not supported".into())),
                    t => return Err(NanoError::Integrity(format!("unknown GGUF array element type {t}"))),
                };
                if len.saturating_mul(min_size) > self.remaining() {
                    return Err(NanoError::Integrity(format!("GGUF array of {len} elements does not fit in the file")));
                }
                if len > MAX_STORED_ARRAY {
                    for _ in 0..len {
                        self.skip_value(elem_type)?;
                    }
                    GgufValue::LongArray { elem_type, len }
                } else {
                    let mut out = Vec::with_capacity(len as usize);
                    for _ in 0..len {
                        out.push(self.value(elem_type, depth + 1)?);
                    }
                    GgufValue::Array(out)
                }
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.u64()? as i64),
            12 => GgufValue::F64(f64::from_bits(self.u64()?)),
            t => return Err(NanoError::Integrity(format!("unknown GGUF value type {t} at byte {}", self.pos - 4))),
        })
    }

    fn skip_value(&mut self, ty: u32) -> NanoResult<()> {
        match ty {
            0 | 1 | 7 => self.skip(1),
            2 | 3 => self.skip(2),
            4..=6 => self.skip(4),
            10..=12 => self.skip(8),
            8 => {
                let n = self.u64()?;
                self.skip(n)
            }
            t => Err(NanoError::Integrity(format!("unknown GGUF value type {t}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{GgufBuilder as Builder, Rng, llama_like_gguf as llama_like};

    #[test]
    fn parses_synthetic_llama() {
        let f = parse_bytes(&llama_like()).unwrap();
        assert_eq!(f.version, 3);
        assert_eq!(f.tensor_count, 2);
        assert_eq!(f.parameters, 128 * 5000 + 128 * 128);
        let s = f.summary();
        assert_eq!(s.architecture.as_deref(), Some("llama"));
        assert_eq!(s.name.as_deref(), Some("Tiny Llama"));
        assert_eq!(s.license.as_deref(), Some("apache-2.0"));
        assert_eq!(s.quantization.as_deref(), Some("Q4_K_M"));
        assert_eq!(s.context_length, Some(8192));
        assert_eq!(s.block_count, Some(4));
        assert_eq!(s.vocab_size, Some(5000));
        assert!(s.has_tokenizer());
        assert!(s.has_chat_template);
        assert!(!s.is_embedding_model());
        // 4 layers · 2 kv heads · (16 + 16) · 2 bytes.
        assert_eq!(s.kv_bytes_per_token, Some(4 * 2 * 32 * 2));
    }

    #[test]
    fn per_layer_kv_heads_and_hybrid_interval() {
        let lfm = Builder::default()
            .str("general.architecture", "lfm2")
            .u32("lfm2.block_count", 4)
            .u32("lfm2.embedding_length", 64)
            .u32("lfm2.attention.head_count", 4)
            .u32_array("lfm2.attention.head_count_kv", &[0, 2, 0, 2])
            .build();
        let s = parse_bytes(&lfm).unwrap().summary();
        assert_eq!(s.kv_bytes_per_token, Some(2 * 2 * (16 + 16) * 2));

        let hybrid = Builder::default()
            .str("general.architecture", "qwen35")
            .u32("qwen35.block_count", 8)
            .u32("qwen35.embedding_length", 64)
            .u32("qwen35.attention.head_count", 4)
            .u32("qwen35.attention.head_count_kv", 1)
            .u32("qwen35.attention.key_length", 32)
            .u32("qwen35.attention.value_length", 32)
            .u32("qwen35.full_attention_interval", 4)
            .build();
        let s = parse_bytes(&hybrid).unwrap().summary();
        assert_eq!(s.kv_bytes_per_token, Some(2 * (32 + 32) * 2));
    }

    #[test]
    fn embedding_model_detection() {
        let bert = Builder::default()
            .str("general.architecture", "bert")
            .u32("bert.pooling_type", 1)
            .bool("bert.attention.causal", false)
            .build();
        assert!(parse_bytes(&bert).unwrap().summary().is_embedding_model());
    }

    #[test]
    fn rejects_bad_magic_version_and_truncation() {
        assert!(matches!(parse_bytes(b"GGU"), Err(NanoError::InvalidInput(_))));
        assert!(matches!(parse_bytes(b"NOPE\x03\0\0\0"), Err(NanoError::InvalidInput(_))));
        let mut v1 = llama_like();
        v1[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(parse_bytes(&v1), Err(NanoError::Unsupported(_))));
        let mut be = llama_like();
        be[4..8].copy_from_slice(&3u32.to_be_bytes());
        assert!(matches!(parse_bytes(&be), Err(NanoError::Unsupported(_))));
        let full = llama_like();
        for cut in [8, 20, 30, 60, 200, full.len() - 40] {
            assert!(matches!(parse_bytes(&full[..cut]), Err(NanoError::Integrity(_))), "cut at {cut}");
        }
    }

    #[test]
    fn rejects_hostile_lengths_without_allocating() {
        // Key length of u64::MAX.
        let mut b = Vec::new();
        b.extend(MAGIC);
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(u64::MAX.to_le_bytes());
        b.extend([0u8; 16]);
        assert!(matches!(parse_bytes(&b), Err(NanoError::Integrity(_))));

        // Huge KV count.
        let mut b = Vec::new();
        b.extend(MAGIC);
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(u64::MAX.to_le_bytes());
        assert!(matches!(parse_bytes(&b), Err(NanoError::Integrity(_))));

        // Array claiming 2^60 elements.
        let mut b = Vec::new();
        b.extend(MAGIC);
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.push(b'a');
        b.extend(9u32.to_le_bytes());
        b.extend(4u32.to_le_bytes());
        b.extend((1u64 << 60).to_le_bytes());
        b.extend([0u8; 64]);
        assert!(matches!(parse_bytes(&b), Err(NanoError::Integrity(_))));

        // Nested array.
        let mut b = Vec::new();
        b.extend(MAGIC);
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.push(b'a');
        b.extend(9u32.to_le_bytes());
        b.extend(9u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend([0u8; 64]);
        assert!(matches!(parse_bytes(&b), Err(NanoError::Integrity(_))));
    }

    #[test]
    fn tensor_dims_are_checked() {
        let mut b = Builder::default().str("general.architecture", "llama").tensor("x", &[u64::MAX, 4]).build();
        assert!(matches!(parse_bytes(&b), Err(NanoError::Integrity(_))));
        b = Builder::default().tensor("x", &[1, 1, 1, 1, 1]).build();
        assert!(matches!(parse_bytes(&b), Err(NanoError::Integrity(_))));
    }

    #[test]
    fn randomized_mutations_never_panic() {
        let base = llama_like();
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for _ in 0..20_000 {
            let mut data = base.clone();
            let flips = 1 + rng.next_u64() % 8;
            for _ in 0..flips {
                let i = (rng.next_u64() as usize) % data.len();
                data[i] = rng.next_u64() as u8;
            }
            if rng.next_u64().is_multiple_of(4) {
                let cut = (rng.next_u64() as usize) % data.len();
                data.truncate(cut);
            }
            // Must return (Ok or Err) without panicking or allocating unboundedly.
            let _ = parse_bytes(&data).map(|f| f.summary());
        }
        // Pure random garbage with a valid magic.
        for _ in 0..5_000 {
            let len = 4 + (rng.next_u64() % 512) as usize;
            let mut data: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
            data[..4].copy_from_slice(&MAGIC);
            data[4..8.min(len)].copy_from_slice(&3u32.to_le_bytes()[..(8.min(len) - 4)]);
            let _ = parse_bytes(&data);
        }
    }
}
