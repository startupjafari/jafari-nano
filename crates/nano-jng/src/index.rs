//! The index: a compact UTF-8 JSON document stored right before the footer of the last
//! volume. It lists every section, shared dictionary and tensor with the location of its
//! bytes. JSON keeps the index self-describing and forward compatible (readers ignore
//! fields they do not know); bulk data never goes into it.

use crate::format::{FOOTER_LEN, SectionKind, check_file_name};
use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Index documents above this size are refused (a 100k-tensor MoE model needs ~30 MiB).
pub const MAX_INDEX_BYTES: u64 = 256 * 1024 * 1024;
pub const MAX_TENSORS: usize = 1_000_000;
pub const MAX_SECTIONS: usize = 65_536;
pub const MAX_SHARED: usize = 1_000_000;
pub const MAX_NAME_BYTES: usize = 4096;
pub const MAX_DIMS: usize = 16;
/// Nested corrections (`Encoded::correction`) deeper than this are refused.
pub const MAX_CORRECTION_DEPTH: usize = 8;
/// A tensor may not reconstruct to more than 2^32 values (16 GiB of f32): bounds the
/// decoder's allocation no matter how small the stored payload is.
pub const MAX_NUMEL: u64 = 1 << 32;

/// Where the bytes of one blob live: `len` bytes split into extents, each
/// `[volume, offset, len]`, in strictly increasing `(volume, offset)` order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Blob {
    pub len: u64,
    /// CRC-32C (Castagnoli) of the concatenated bytes.
    pub crc32c: u32,
    pub at: Vec<Extent>,
}

/// `[volume, offset, len]`, serialized as a 3-element array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Extent(pub u32, pub u64, pub u64);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectionEntry {
    pub kind: SectionKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// A reader that does not know `kind` must refuse the set if this is true.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub required: bool,
    pub blob: Blob,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SharedEntry {
    pub id: String,
    pub kind: String,
    #[serde(default)]
    pub params: serde_json::Value,
    pub blob: Blob,
}

/// [`nano_genome::Encoded`] without its payload, plus the payload location.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodedEntry {
    pub codec: String,
    #[serde(default)]
    pub params: serde_json::Value,
    pub shape: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_refs: Vec<String>,
    pub blob: Blob,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correction: Option<Box<EncodedEntry>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    /// dtype of the tensor in the source model (`"BF16"`, …), if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_dtype: Option<String>,
    pub enc: EncodedEntry,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Index {
    /// Always `"jng-index"`.
    pub format: String,
    /// Tool that wrote the set (`nano-jng 0.1.0`).
    #[serde(default)]
    pub writer: String,
    /// Lengths of volumes `0 .. count-1`, footers included. The last volume's length
    /// follows from the footer (`index_offset + index_len + 128`).
    #[serde(default)]
    pub volumes: Vec<u64>,
    #[serde(default)]
    pub sections: Vec<SectionEntry>,
    #[serde(default)]
    pub shared: Vec<SharedEntry>,
    #[serde(default)]
    pub tensors: Vec<TensorEntry>,
}

pub const INDEX_FORMAT: &str = "jng-index";

/// Per-volume bounds the index is validated against.
#[derive(Debug, Clone, Copy)]
pub struct VolumeBounds {
    /// First byte after the header.
    pub data_start: u64,
    /// First byte that is not data (footer for volumes 0..n-1, index for the last one).
    pub data_end: u64,
}

impl Index {
    /// Check every count, name, shape and location against hard limits and the real
    /// volume sizes, so later reads never allocate or seek on unchecked numbers.
    pub fn validate(&self, bounds: &[VolumeBounds]) -> NanoResult<()> {
        let bad = |m: String| Err(NanoError::Integrity(format!("index: {m}")));
        if self.format != INDEX_FORMAT {
            return bad(format!("format {:?} is not {INDEX_FORMAT:?}", self.format));
        }
        if self.volumes.len() + 1 != bounds.len() {
            return bad(format!("{} volume lengths for {} volumes", self.volumes.len(), bounds.len()));
        }
        if self.tensors.len() > MAX_TENSORS || self.sections.len() > MAX_SECTIONS || self.shared.len() > MAX_SHARED {
            return bad("too many entries".into());
        }
        let mut seen = HashSet::new();
        for s in &self.sections {
            if let Some(n) = &s.name {
                check_file_name(n)?;
            }
            if !s.kind.is_known() && s.required {
                return Err(NanoError::Unsupported(format!(
                    "section kind {} is required but unknown to this build",
                    s.kind.0
                )));
            }
            if !seen.insert((s.kind, s.name.clone())) {
                return bad(format!("duplicate section {}/{:?}", s.kind.name(), s.name));
            }
            check_blob(&s.blob, bounds, &format!("section {}", s.kind.name()))?;
        }
        let mut ids = HashSet::new();
        for s in &self.shared {
            check_name(&s.id, "shared id")?;
            if !ids.insert(s.id.as_str()) {
                return bad(format!("duplicate shared id {}", s.id));
            }
            check_blob(&s.blob, bounds, &format!("shared {}", s.id))?;
        }
        let mut names = HashSet::new();
        for t in &self.tensors {
            check_name(&t.name, "tensor name")?;
            if !names.insert(t.name.as_str()) {
                return bad(format!("duplicate tensor {}", t.name));
            }
            if let Some(d) = &t.source_dtype {
                nano_tensor::DType::from_safetensors(d)
                    .map_err(|_| NanoError::Integrity(format!("tensor {}: source dtype {d:?}", t.name)))?;
            }
            check_encoded(&t.enc, bounds, &t.name, 0, None, &ids)?;
        }
        Ok(())
    }
}

fn check_name(n: &str, what: &str) -> NanoResult<()> {
    if n.is_empty() || n.len() > MAX_NAME_BYTES {
        return Err(NanoError::Integrity(format!("index: {what} of {} bytes", n.len())));
    }
    Ok(())
}

/// Numel of a shape, refusing overflow and the [`MAX_NUMEL`] cap.
pub fn checked_numel(shape: &[u64], what: &str) -> NanoResult<u64> {
    if shape.len() > MAX_DIMS {
        return Err(NanoError::Integrity(format!("{what}: {} dimensions", shape.len())));
    }
    shape
        .iter()
        .try_fold(1u64, |a, &d| a.checked_mul(d))
        .filter(|&n| n <= MAX_NUMEL)
        .ok_or_else(|| NanoError::Integrity(format!("{what}: shape {shape:?} is too large")))
}

fn check_encoded(
    e: &EncodedEntry,
    bounds: &[VolumeBounds],
    name: &str,
    depth: usize,
    parent_numel: Option<u64>,
    shared_ids: &HashSet<&str>,
) -> NanoResult<()> {
    if depth > MAX_CORRECTION_DEPTH {
        return Err(NanoError::Integrity(format!(
            "tensor {name}: corrections nested deeper than {MAX_CORRECTION_DEPTH}"
        )));
    }
    if e.codec.is_empty() || e.codec.len() > 64 {
        return Err(NanoError::Integrity(format!("tensor {name}: codec name of {} bytes", e.codec.len())));
    }
    let n = checked_numel(&e.shape, &format!("tensor {name}"))?;
    if parent_numel.is_some_and(|p| p != n) {
        return Err(NanoError::Integrity(format!("tensor {name}: correction shape {:?} differs", e.shape)));
    }
    if let Some(r) = e.shared_refs.iter().find(|r| !shared_ids.contains(r.as_str())) {
        return Err(NanoError::Integrity(format!("tensor {name}: shared dictionary {r} is missing")));
    }
    check_blob(&e.blob, bounds, &format!("tensor {name}"))?;
    if let Some(c) = &e.correction {
        check_encoded(c, bounds, name, depth + 1, Some(n), shared_ids)?;
    }
    Ok(())
}

fn check_blob(b: &Blob, bounds: &[VolumeBounds], what: &str) -> NanoResult<()> {
    let bad = |m: String| Err(NanoError::Integrity(format!("{what}: {m}")));
    if b.at.len() > bounds.len() {
        return bad(format!("{} extents for {} volumes", b.at.len(), bounds.len()));
    }
    let mut sum = 0u64;
    let mut prev: Option<(u32, u64)> = None;
    for &Extent(vol, off, len) in &b.at {
        let Some(v) = bounds.get(vol as usize) else {
            return bad(format!("extent in volume {vol} which does not exist"));
        };
        let end = off.checked_add(len);
        if len == 0 || off < v.data_start || end.is_none_or(|e| e > v.data_end) {
            return bad(format!("extent {off}+{len} outside volume {vol} data {}..{}", v.data_start, v.data_end));
        }
        if prev.is_some_and(|p| p >= (vol, off)) {
            return bad("extents are not in increasing order".into());
        }
        prev = Some((vol, off));
        sum = sum.checked_add(len).ok_or_else(|| NanoError::Integrity(format!("{what}: length overflow")))?;
    }
    if sum != b.len {
        return bad(format!("extents hold {sum} bytes, blob declares {}", b.len));
    }
    Ok(())
}

/// Smallest possible volume: header + footer.
pub fn min_volume_len(header_len: u64) -> u64 {
    header_len + FOOTER_LEN
}
