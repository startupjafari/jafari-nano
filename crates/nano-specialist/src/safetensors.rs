//! Minimal safetensors reader: 8-byte little-endian header length, JSON header, raw
//! tensor bytes. Reads only the tensors asked for, with every offset and size checked,
//! so a corrupt or hostile file yields an error, never a panic or a huge allocation.
//!
//! The file is read into memory (no `mmap`): the workspace forbids `unsafe`, and
//! `memmap2::Mmap::map` is `unsafe`. Trade-off: the whole table is resident from load
//! time (64 MB for a 250k × 256 int8 table) instead of being paged in lazily.

use nano_core::{NanoError, NanoResult};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const MAX_HEADER_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    I8,
    U8,
    F16,
    BF16,
    F32,
    I32,
    I64,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::I8 | DType::U8 => 1,
            DType::F16 | DType::BF16 => 2,
            DType::F32 | DType::I32 => 4,
            DType::I64 => 8,
        }
    }

    fn parse(s: &str) -> Option<DType> {
        Some(match s {
            "I8" => DType::I8,
            "U8" => DType::U8,
            "F16" => DType::F16,
            "BF16" => DType::BF16,
            "F32" => DType::F32,
            "I32" => DType::I32,
            "I64" => DType::I64,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// Absolute byte range in the file.
    pub start: u64,
    pub end: u64,
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

#[derive(Deserialize)]
struct RawInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// An opened safetensors file with a parsed, validated header.
#[derive(Debug)]
pub struct SafeTensors {
    file: File,
    pub tensors: HashMap<String, TensorInfo>,
}

fn bad(msg: impl Into<String>) -> NanoError {
    NanoError::Integrity(format!("safetensors: {}", msg.into()))
}

impl SafeTensors {
    pub fn open(path: &Path) -> NanoResult<Self> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf).map_err(|_| bad("file shorter than 8 bytes"))?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len > MAX_HEADER_BYTES || 8 + header_len > file_len {
            return Err(bad(format!("header length {header_len} is out of range")));
        }
        let mut header = vec![0u8; header_len as usize];
        file.read_exact(&mut header)?;
        let raw: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&header).map_err(|e| bad(format!("header is not JSON: {e}")))?;
        let data_start = 8 + header_len;
        let mut tensors = HashMap::new();
        for (name, value) in raw {
            if name == "__metadata__" {
                continue;
            }
            let info: RawInfo = serde_json::from_value(value).map_err(|e| bad(format!("tensor `{name}`: {e}")))?;
            let dtype = DType::parse(&info.dtype).ok_or_else(|| bad(format!("unsupported dtype {}", info.dtype)))?;
            let [s, e] = info.data_offsets;
            let elems = info.shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
            let bytes = elems.and_then(|n| n.checked_mul(dtype.size())).ok_or_else(|| bad("shape overflows"))?;
            let (start, end) = (data_start.checked_add(s), data_start.checked_add(e));
            let (Some(start), Some(end)) = (start, end) else { return Err(bad("offset overflows")) };
            if e < s || end > file_len || (e - s) != bytes as u64 {
                return Err(bad(format!("tensor `{name}` has inconsistent offsets/shape")));
            }
            tensors.insert(name, TensorInfo { dtype, shape: info.shape, start, end });
        }
        Ok(SafeTensors { file, tensors })
    }

    /// Read one tensor into memory. `Ok(None)` when it does not exist.
    pub fn read(&mut self, name: &str) -> NanoResult<Option<Tensor>> {
        let Some(info) = self.tensors.get(name).cloned() else { return Ok(None) };
        let len = usize::try_from(info.end - info.start).map_err(|_| bad("tensor too large"))?;
        let mut data = vec![0u8; len];
        self.file.seek(SeekFrom::Start(info.start))?;
        self.file.read_exact(&mut data)?;
        Ok(Some(Tensor { dtype: info.dtype, shape: info.shape, data }))
    }
}

/// IEEE half → f32 (no `half` crate needed for one conversion).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = match (exp, mant) {
        (0, 0) => sign,
        (0, m) => {
            // Subnormal: normalize.
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        (0x1f, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// bfloat16 → f32.
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_conversions() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
    }

    #[test]
    fn rejects_corrupt_headers() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.safetensors");
        std::fs::write(&p, [1u8, 2, 3]).unwrap();
        assert!(SafeTensors::open(&p).is_err());
        let mut bytes = (u64::MAX).to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        std::fs::write(&p, &bytes).unwrap();
        assert!(SafeTensors::open(&p).is_err());
        // Shape says 4 bytes, offsets say 8.
        let header = br#"{"embeddings":{"dtype":"I8","shape":[2,2],"data_offsets":[0,8]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 8]);
        std::fs::write(&p, &bytes).unwrap();
        assert!(SafeTensors::open(&p).is_err());
    }
}
