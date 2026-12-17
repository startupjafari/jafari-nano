//! `sparse`: a few weights (or corrections) stored exactly, the rest zero.
//!
//! Used two ways (ТЗ-3 §11.5):
//! - as the **correction** of any base codec — `lowrank::Residual { base, correction:
//!   Sparse }` stores the `k` largest reconstruction errors, so decode = base + sparse;
//! - as the sparse half of a **dense-and-sparse** split ([`DenseSparse`], SqueezeLLM-style):
//!   outliers are taken out *before* the dense codec sees the tensor, so they no longer
//!   stretch its quantisation range, and are restored exactly afterwards.
//!
//! Layout: flat indices `i = row · cols + col`, ascending; gaps between consecutive indices
//! are Golomb–Rice coded with the parameter that minimises the exact bit count, then the
//! values follow as f16. Rice coding costs ≈ `log2(mean gap) + 1.5` bits per index — at
//! 0.5 % density about 9.5 bits instead of 16 (LEB128 deltas) or 22+ (raw u32 indices).

use crate::linalg::{rows_cols, try_zeroed};
use crate::{EncodeCtx, Encoded, SharedStore, TensorCodec, TensorView, decode as decode_any, param_u64};
use nano_core::{NanoError, NanoResult};
use nano_tensor::{f16_to_f32, f32_to_f16};

pub const CODEC: &str = "sparse";

/// How many entries to keep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Budget {
    /// A fraction of all elements.
    Fraction(f64),
    /// An exact count.
    Count(usize),
    /// As many as fit in `EncodeCtx::target_bits` bits per weight (true size, params included).
    TargetBits,
}

/// Which entries are "largest".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Score {
    /// `w²`.
    Magnitude,
    /// `w² · importance[col]` — the entry's contribution to the output error proxy
    /// (`metrics::ErrorStats::output_rel`); falls back to `Magnitude` without calibration.
    Importance,
}

/// Top-k sparse codec.
#[derive(Debug, Clone, Copy)]
pub struct Sparse {
    pub budget: Budget,
    pub score: Score,
}

impl Sparse {
    pub fn target_bits() -> Self {
        Self { budget: Budget::TargetBits, score: Score::Importance }
    }
}

impl TensorCodec for Sparse {
    fn id(&self) -> String {
        let b = match self.budget {
            Budget::Fraction(f) => format!("f{f}"),
            Budget::Count(k) => format!("k{k}"),
            Budget::TargetBits => "bits".into(),
        };
        let s = match self.score {
            Score::Magnitude => "mag",
            Score::Importance => "imp",
        };
        format!("sparse-{b}-{s}")
    }

    fn encode(&self, t: &TensorView<'_>, ctx: &EncodeCtx<'_>) -> NanoResult<Encoded> {
        let order = ranked(t, ctx, self.score);
        let k = match self.budget {
            Budget::Fraction(f) => ((t.data.len() as f64) * f.clamp(0.0, 1.0)).round() as usize,
            Budget::Count(k) => k,
            Budget::TargetBits => return fit_to_bits(t, &order, f64::from(ctx.target_bits), |idx| t.data[idx]),
        };
        let k = k.min(order.len());
        encode_entries(t.shape, &entries(&order[..k], |i| t.data[i]))
    }
}

/// Indices of `t` sorted by descending score (ties: lower index first, so it is deterministic).
/// Zero entries are left out — storing them would cost bits and change nothing.
fn ranked(t: &TensorView<'_>, ctx: &EncodeCtx<'_>, score: Score) -> Vec<usize> {
    let imp = match score {
        Score::Importance => ctx.calibration.importance.filter(|i| i.len() == t.cols && t.cols > 0),
        Score::Magnitude => None,
    };
    let s = |i: usize| {
        let w = f64::from(t.data[i]);
        w * w * imp.map_or(1.0, |imp| f64::from(imp[i % t.cols]).max(0.0))
    };
    let mut idx: Vec<usize> = (0..t.data.len()).filter(|&i| t.data[i] != 0.0).collect();
    idx.sort_by(|&a, &b| s(b).total_cmp(&s(a)).then(a.cmp(&b)));
    idx
}

fn entries(sel: &[usize], value: impl Fn(usize) -> f32) -> Vec<(u64, f32)> {
    let mut e: Vec<(u64, f32)> = sel.iter().map(|&i| (i as u64, value(i))).collect();
    e.sort_by_key(|&(i, _)| i);
    e
}

/// Largest prefix of `order` whose encoding fits `bits_per_weight` (exact stored size).
fn fit_to_bits(
    t: &TensorView<'_>,
    order: &[usize],
    bits_per_weight: f64,
    value: impl Fn(usize) -> f32 + Copy,
) -> NanoResult<Encoded> {
    let budget_bytes = (bits_per_weight.max(0.0) * t.data.len() as f64 / 8.0).floor() as u64;
    let fits = |k: usize| -> NanoResult<Option<Encoded>> {
        let e = encode_entries(t.shape, &entries(&order[..k], value))?;
        Ok((e.stored_bytes() <= budget_bytes).then_some(e))
    };
    // Each entry costs ≥ 16 bits of value, which bounds the search.
    let mut hi = order.len().min((budget_bytes / 2) as usize);
    let mut lo = 0usize;
    let mut best = encode_entries(t.shape, &[])?;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        match fits(mid)? {
            Some(e) => {
                best = e;
                lo = mid;
            }
            None => hi = mid - 1,
        }
    }
    Ok(best)
}

/// Encode explicit `(flat index, value)` entries, ascending and unique.
pub fn encode_entries(shape: &[u64], entries: &[(u64, f32)]) -> NanoResult<Encoded> {
    let numel = nano_tensor::numel(shape);
    let mut gaps = Vec::with_capacity(entries.len());
    let mut prev: Option<u64> = None;
    for &(i, _) in entries {
        if i >= numel || prev.is_some_and(|p| i <= p) {
            return Err(NanoError::InvalidInput(format!("sparse: index {i} out of order or ≥ {numel}")));
        }
        gaps.push(prev.map_or(i, |p| i - p - 1));
        prev = Some(i);
    }
    let p = best_rice_param(&gaps);
    let mut w = BitWriter::default();
    for &g in &gaps {
        w.rice(g, p);
    }
    let mut payload = w.finish();
    let index_bytes = payload.len();
    for &(_, v) in entries {
        payload.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    Ok(Encoded {
        codec: CODEC.into(),
        params: serde_json::json!({ "k": entries.len(), "rice": p, "index_bytes": index_bytes }),
        payload,
        shape: shape.to_vec(),
        shared_refs: Vec::new(),
        correction: None,
    })
}

fn best_rice_param(gaps: &[u64]) -> u32 {
    (0..=40u32).min_by_key(|&p| gaps.iter().map(|&g| (g >> p) + 1 + u64::from(p)).sum::<u64>()).unwrap_or(0)
}

/// Decoded `(flat index, value)` entries of a `sparse` tensor.
pub fn decode_entries(e: &Encoded) -> NanoResult<Vec<(u64, f32)>> {
    let numel = e.numel();
    if numel > crate::linalg::MAX_DECODE_NUMEL {
        return Err(NanoError::Integrity(format!("sparse: shape {:?} exceeds the decode limit", e.shape)));
    }
    let k = param_u64(e, "k")?;
    let p = param_u64(e, "rice")?;
    let index_bytes = param_u64(e, "index_bytes")?;
    if p > 40 || k > numel {
        return Err(NanoError::Integrity(format!("sparse: k={k}, rice={p} for {numel} elements")));
    }
    let value_bytes = k.checked_mul(2).ok_or_else(|| NanoError::Integrity("sparse: k overflows".into()))?;
    if index_bytes.checked_add(value_bytes) != Some(e.payload.len() as u64) {
        return Err(NanoError::Integrity(format!(
            "sparse: payload is {} bytes, expected {index_bytes} + {value_bytes}",
            e.payload.len()
        )));
    }
    let (idx_part, val_part) = e.payload.split_at(index_bytes as usize);
    let mut r = BitReader::new(idx_part);
    // k ≤ payload/2 here, so this allocation is bounded by the input size.
    let mut out = Vec::with_capacity(k as usize);
    let mut next = 0u64;
    for c in val_part.as_chunks::<2>().0 {
        let g = r.rice(p as u32, numel)?;
        let i = next
            .checked_add(g)
            .filter(|&i| i < numel)
            .ok_or_else(|| NanoError::Integrity(format!("sparse: index past the end of a {numel}-element tensor")))?;
        out.push((i, f16_to_f32(u16::from_le_bytes(*c))));
        next = i + 1;
    }
    Ok(out)
}

pub fn decode(e: &Encoded) -> NanoResult<Vec<f32>> {
    let (rows, cols) = rows_cols(&e.shape)?;
    let mut out = try_zeroed((rows * cols) as u64, "sparse")?;
    for (i, v) in decode_entries(e)? {
        out[i as usize] = v;
    }
    Ok(out)
}

/// Dense-and-sparse split (SqueezeLLM, Kim et al. 2023): the top outliers (by [`Score`]) are
/// removed (set to zero) before `dense` encodes the tensor; the sparse correction stores
/// `w − ŵ_dense` at exactly those positions, so they come back to f16 precision.
/// `sparse_bits` of the per-weight budget go to the outliers, the rest to `dense`.
pub struct DenseSparse {
    pub dense: Box<dyn TensorCodec>,
    pub sparse_bits: f32,
    pub score: Score,
}

impl std::fmt::Debug for DenseSparse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DenseSparse").field("dense", &self.dense.id()).field("sparse_bits", &self.sparse_bits).finish()
    }
}

impl TensorCodec for DenseSparse {
    fn id(&self) -> String {
        format!("ds[{}+sparse{}]", self.dense.id(), self.sparse_bits)
    }

    fn encode(&self, t: &TensorView<'_>, ctx: &EncodeCtx<'_>) -> NanoResult<Encoded> {
        let order = ranked(t, ctx, self.score);
        // How many outliers fit: decided on the final values' *positions* only (the size of
        // the sparse part does not depend on the values), so it can be fixed up front.
        let probe = fit_to_bits(t, &order, f64::from(self.sparse_bits), |_| 0.0)?;
        let k = param_u64(&probe, "k")? as usize;
        let outliers = &order[..k];
        let mut cleaned = t.data.to_vec();
        for &i in outliers {
            cleaned[i] = 0.0;
        }
        let view = TensorView { data: &cleaned, ..*t };
        let dense_ctx = EncodeCtx { target_bits: (ctx.target_bits - self.sparse_bits).max(0.0), ..*ctx };
        let mut enc = self.dense.encode(&view, &dense_ctx)?;
        let empty = SharedStore::default();
        let dense_hat = decode_any(&enc, ctx.shared.unwrap_or(&empty))?;
        let fix = encode_entries(t.shape, &entries(outliers, |i| t.data[i] - dense_hat[i]))?;
        crate::lowrank::append_correction(&mut enc, fix);
        Ok(enc)
    }
}

/// LSB-first bit writer.
#[derive(Debug, Default)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    /// Append the low `bits` (≤ 32) bits of `v`.
    pub(crate) fn put(&mut self, v: u64, bits: u32) {
        debug_assert!(bits <= 32);
        if bits == 0 {
            return;
        }
        self.acc |= (v & ((1u64 << bits) - 1)) << self.n;
        self.n += bits;
        while self.n >= 8 {
            self.bytes.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }

    fn rice(&mut self, g: u64, p: u32) {
        let mut q = g >> p;
        while q >= 32 {
            self.put(u64::from(u32::MAX), 32);
            q -= 32;
        }
        self.put((1u64 << q) - 1, q as u32);
        self.put(0, 1);
        // p ≤ 40: split so each `put` stays ≤ 32 bits.
        let low = g & ((1u64 << p) - 1);
        if p > 32 {
            self.put(low, 32);
            self.put(low >> 32, p - 32);
        } else {
            self.put(low, p);
        }
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.bytes.push(self.acc as u8);
        }
        self.bytes
    }
}

/// LSB-first bit reader; reading past the end is an integrity error.
#[derive(Debug)]
pub(crate) struct BitReader<'a> {
    bytes: &'a [u8],
    pos: u64,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn bit(&mut self) -> NanoResult<u64> {
        let byte = self
            .bytes
            .get((self.pos / 8) as usize)
            .ok_or_else(|| NanoError::Integrity("bit stream ends early".into()))?;
        let b = u64::from((byte >> (self.pos % 8)) & 1);
        self.pos += 1;
        Ok(b)
    }

    /// Read `bits` (≤ 40) bits, LSB first.
    pub(crate) fn get(&mut self, bits: u32) -> NanoResult<u64> {
        let mut v = 0u64;
        for k in 0..bits {
            v |= self.bit()? << k;
        }
        Ok(v)
    }

    /// One Rice-coded value; a quotient implying a value ≥ `limit` is refused.
    fn rice(&mut self, p: u32, limit: u64) -> NanoResult<u64> {
        let mut q = 0u64;
        while self.bit()? == 1 {
            q += 1;
            if (q << p) >= limit {
                return Err(NanoError::Integrity("sparse: index gap exceeds the tensor".into()));
            }
        }
        Ok((q << p) | self.get(p)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::Raw;
    use crate::{Calibration, metrics};
    use nano_tensor::DType;

    #[test]
    fn index_coding_round_trips() {
        let shape = [50u64, 40];
        let idx = [0u64, 1, 2, 7, 100, 101, 1999, 555, 1200];
        let mut e: Vec<(u64, f32)> = idx.iter().map(|&i| (i, i as f32 * 0.5 - 3.0)).collect();
        e.sort_by_key(|x| x.0);
        let enc = encode_entries(&shape, &e).unwrap();
        assert_eq!(decode_entries(&enc).unwrap(), e);
        let dense = decode_any(&enc, &SharedStore::default()).unwrap();
        assert_eq!(dense[1999], 1999.0 * 0.5 - 3.0);
        assert_eq!(dense.iter().filter(|&&v| v != 0.0).count(), e.len());
        // Empty and full-density edge cases.
        assert!(decode_entries(&encode_entries(&shape, &[]).unwrap()).unwrap().is_empty());
        let all: Vec<(u64, f32)> = (0..2000).map(|i| (i, 1.0)).collect();
        assert_eq!(decode_entries(&encode_entries(&shape, &all).unwrap()).unwrap().len(), 2000);
        assert!(encode_entries(&shape, &[(5, 1.0), (5, 2.0)]).is_err());
        assert!(encode_entries(&shape, &[(2000, 1.0)]).is_err());
    }

    #[test]
    fn corrupt_payload_is_an_integrity_error() {
        let shape = [10u64, 10];
        let mut enc = encode_entries(&shape, &[(3, 1.0), (90, 2.0)]).unwrap();
        enc.payload.truncate(enc.payload.len() - 1);
        assert!(matches!(decode(&enc), Err(NanoError::Integrity(_))));
        let mut enc = encode_entries(&shape, &[(3, 1.0), (90, 2.0)]).unwrap();
        enc.params["k"] = serde_json::json!(1_000_000);
        assert!(matches!(decode(&enc), Err(NanoError::Integrity(_))));
        // A stream of ones (huge unary quotient) must not run past the tensor.
        let mut enc = encode_entries(&shape, &[(3, 1.0)]).unwrap();
        enc.payload[0] = 0xff;
        assert!(matches!(decode(&enc), Err(NanoError::Integrity(_))));
    }

    #[test]
    fn top_k_by_magnitude_and_by_importance() {
        let shape = [2u64, 3];
        let data = [0.1f32, -5.0, 0.2, 3.0, 0.0, -0.3];
        let t = TensorView::new("w", &shape, &data).unwrap();
        let s = Sparse { budget: Budget::Count(2), score: Score::Magnitude };
        let got = decode(&s.encode(&t, &EncodeCtx::default()).unwrap()).unwrap();
        assert_eq!(got, vec![0.0, -5.0, 0.0, 3.0, 0.0, 0.0]);
        // Column 1 unimportant, column 2 very important: -0.3 and 0.2 win over -5.
        let imp = [1.0f32, 0.0, 1000.0];
        let ctx =
            EncodeCtx { calibration: Calibration { importance: Some(&imp), hessian: None }, ..Default::default() };
        let s = Sparse { budget: Budget::Count(2), score: Score::Importance };
        let got = decode(&s.encode(&t, &ctx).unwrap()).unwrap();
        assert_eq!(got, vec![0.0, 0.0, half_round(0.2), 0.0, 0.0, half_round(-0.3)]);
    }

    fn half_round(x: f32) -> f32 {
        f16_to_f32(f32_to_f16(x))
    }

    #[test]
    fn target_bits_budget_is_respected() {
        let shape = [64u64, 64];
        let mut rng = crate::linalg::Rng::new(1);
        let data: Vec<f32> = (0..4096).map(|_| rng.normal() as f32).collect();
        let t = TensorView::new("w", &shape, &data).unwrap();
        for bits in [0.1f32, 0.5, 1.0] {
            let ctx = EncodeCtx { target_bits: bits, ..Default::default() };
            let e = Sparse::target_bits().encode(&t, &ctx).unwrap();
            assert!(e.bits_per_weight() <= f64::from(bits), "{} > {bits}", e.bits_per_weight());
            let k = param_u64(&e, "k").unwrap();
            assert!(k > 0);
        }
    }

    #[test]
    fn dense_sparse_restores_outliers() {
        let shape = [4u64, 8];
        let mut data = vec![0.01f32; 32];
        data[5] = 40.0;
        data[17] = -25.0;
        let t = TensorView::new("w", &shape, &data).unwrap();
        // bf16 dense keeps 0.01 to ~3 digits; the outliers come back through the correction.
        let ds =
            DenseSparse { dense: Box::new(Raw { dtype: DType::BF16 }), sparse_bits: 16.0, score: Score::Magnitude };
        let e = ds.encode(&t, &EncodeCtx { target_bits: 40.0, ..Default::default() }).unwrap();
        let back = decode_any(&e, &SharedStore::default()).unwrap();
        assert_eq!(back[5], 40.0);
        assert_eq!(back[17], -25.0);
        assert!(metrics::compare(&data, &back, 8, None).rel_fro < 1e-3);
    }
}
