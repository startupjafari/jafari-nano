//! Native execution of VQ-family tensors (`vq`, `pq`, `rvq`, `aq`) from `.jng` models
//! (ТЗ-3 §20, research hypothesis 4).
//!
//! Instead of decoding a VQ tensor to bf16 at load time, its codes, codebooks and scales are
//! converted **bit-exactly** into the kernels' VQ layout ([`nano_kernels::vq`]): indices
//! keep their `k` bits (one byte + high-bit planes for `k > 8`), codewords and scales are
//! the f32 values of the stored f16 numbers, and a matrix expands to exactly the values
//! `nano_genome::decode` produces (tested). The product runs through per-block lookup
//! tables, so the weights stay compressed in RAM.
//!
//! Not executed natively (decoded as before, the plan says why): corrections chained to the
//! tensor, `k > 12` bits per index, group scales whose width is not a multiple of `d`.
//!
//! **Shared codebooks** (one codebook set referenced by several tensors) are converted once
//! per `.jng` set and shared by every matrix through an `Arc`; the plan counts them once as
//! a resident pseudo-tensor `shared:<id>`.

use nano_core::{NanoError, NanoResult};
use nano_genome::vq::{ScaleMode, VqMatrix, is_vq_codec};
use nano_genome::{Encoded, SharedStore};
use nano_jng::TensorMeta;
use nano_kernels::vq::{VQ_MAX_BITS, VQ_MAX_DIM, VQ_MAX_STAGES};
use nano_kernels::{Format, Matrix, VqBooks, VqFormat, VqScale};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// The kernel format of a VQ-family tensor from its metadata, or why it is decoded instead.
pub fn vq_native_format(meta: &TensorMeta) -> Result<Format, String> {
    format_of(&meta.codec, &meta.params, &meta.shape, meta.corrections)
}

fn format_of(codec: &str, p: &serde_json::Value, shape: &[u64], corrections: usize) -> Result<Format, String> {
    if !is_vq_codec(codec) {
        return Err(format!("codec {codec} is not a VQ codec"));
    }
    if corrections > 0 {
        return Err("has an additive correction".into());
    }
    if shape.len() != 2 {
        return Err("not a matrix".into());
    }
    let get = |k: &str| p.get(k).and_then(serde_json::Value::as_u64).ok_or_else(|| format!("missing parameter {k}"));
    let (d, k, m, sp) = (get("d")?, get("k")?, get("m")?, get("p")?);
    if d == 0 || d > VQ_MAX_DIM as u64 {
        return Err(format!("d = {d} (kernel: 1..={VQ_MAX_DIM})"));
    }
    if k == 0 || k > u64::from(VQ_MAX_BITS) {
        return Err(format!("{k}-bit indices (kernel: 1..={VQ_MAX_BITS})"));
    }
    if m == 0 || m > VQ_MAX_STAGES as u64 {
        return Err(format!("{m} stages (kernel: 1..={VQ_MAX_STAGES})"));
    }
    let subspaces = u16::try_from(sp).map_err(|_| format!("{sp} sub-spaces"))?;
    let scale = match p.get("scale").and_then(serde_json::Value::as_str) {
        Some("none") => VqScale::None,
        Some("row") => VqScale::Row,
        Some("group") => VqScale::Group(u32::try_from(get("group")?).map_err(|_| "group too large".to_string())?),
        other => return Err(format!("scale {other:?}")),
    };
    let f = VqFormat {
        dim: d as u8,
        bits: k as u8,
        stages: m as u8,
        subspaces,
        scale,
        shared_books: p.get("shared").is_some(),
    };
    Format::Vq(f).check_cols(usize::try_from(shape[1]).unwrap_or(usize::MAX)).map_err(|e| e.to_string())?;
    Ok(Format::Vq(f))
}

/// Convert a VQ-family encoding to a native matrix bit-exactly (the VQ counterpart of
/// [`crate::jng::repack`]); `None` when the kernel cannot execute this encoding.
pub fn vq_native(enc: &Encoded, shared: &SharedStore) -> NanoResult<Option<Matrix>> {
    let corrections = usize::from(enc.correction.is_some());
    match format_of(&enc.codec, &enc.params, &enc.shape, corrections) {
        Ok(Format::Vq(f)) => vq_matrix(enc, f, shared, &BookCache::default()).map(Some),
        _ => Ok(None),
    }
}

/// Id of the shared codebook a VQ tensor references, if any.
pub fn shared_book_id(meta: &TensorMeta) -> Option<&str> {
    meta.params.get("shared").and_then(serde_json::Value::as_str)
}

/// Bytes of a converted codebook set of format `f` (what a shared set costs once).
pub fn book_bytes(f: VqFormat) -> u64 {
    f.book_bytes() as u64
}

/// Transient bytes while converting a `rows × cols` tensor of format `f`: the unpacked
/// `u32` codes and the f32 codebooks of the parsed encoding.
pub fn conversion_bytes(f: VqFormat, rows: u64, cols: u64) -> u64 {
    let nb = cols.div_ceil(u64::from(f.dim));
    4 * rows * nb * u64::from(f.stages) + 2 * book_bytes(f)
}

/// Shared codebooks already converted, by id: each set is converted once per model.
#[derive(Debug, Default)]
pub(crate) struct BookCache(Mutex<HashMap<String, Arc<VqBooks>>>);

fn scale_of(s: ScaleMode) -> Option<VqScale> {
    Some(match s {
        ScaleMode::None => VqScale::None,
        ScaleMode::Row => VqScale::Row,
        ScaleMode::Group(g) => VqScale::Group(u32::try_from(g).ok()?),
    })
}

/// Convert a VQ-family encoding to a native matrix of the planned format `fmt`. The encoding
/// is fully validated by `nano_genome` (payload size, code range, finite values) and must
/// agree with the plan; any disagreement is an `Integrity` error.
pub(crate) fn vq_matrix(enc: &Encoded, fmt: VqFormat, shared: &SharedStore, cache: &BookCache) -> NanoResult<Matrix> {
    let v = VqMatrix::parse(enc, shared)?;
    let planned = (usize::from(fmt.dim), u32::from(fmt.bits), usize::from(fmt.stages), usize::from(fmt.subspaces));
    if (v.dim(), v.bits(), v.stages(), v.subspaces()) != planned || scale_of(v.scale_mode()) != Some(fmt.scale) {
        return Err(NanoError::Integrity(format!("{}: encoding disagrees with its metadata", enc.codec)));
    }
    let convert = || VqBooks::from_row_major(v.dim(), v.bits(), v.stages(), v.subspaces(), v.books());
    let books = match enc.params.get("shared").and_then(serde_json::Value::as_str) {
        Some(id) => {
            let mut g = cache.0.lock().unwrap_or_else(|e| e.into_inner());
            match g.get(id) {
                Some(b) => b.clone(),
                None => {
                    let b = convert()?;
                    g.insert(id.to_string(), b.clone());
                    b
                }
            }
        }
        None => convert()?,
    };
    Matrix::from_vq_parts(v.rows(), v.cols(), fmt, books, v.scales(), v.codes())
        .map_err(|e| NanoError::Integrity(format!("{}: {e}", enc.codec)))
}
