//! `spectral`: block transform along the **input** dimension, coefficient truncation and
//! scalar quantisation (ТЗ-3 §11.2 Spectral Storage).
//!
//! Each row is cut into blocks of `block` columns; each block is transformed (orthonormal
//! DCT-II, normalised Walsh–Hadamard, or identity); only `keep` coefficient *positions* are
//! stored — the positions with the highest mean energy over the whole tensor, chosen from
//! the data and recorded in the params, so the codec captures energy compaction wherever it
//! is, not only at "low frequencies"; the kept coefficients of each (row, block) are
//! quantised to `bits` with an asymmetric min/step pair stored as f16.
//!
//! With `Transform::Identity` and `keep == block` this is exactly group-wise asymmetric
//! round-to-nearest (`Spectral::rtn`) — the reference the transform is measured against at
//! *equal true size*, and the small quantiser the G3 experiments compose with (the
//! production scalar codecs are G1's `scalar` module).
//!
//! Why a codec whose expected answer is "no gain": images are smooth, trained weight rows
//! mostly are not, and the honest way to know is to measure ([`compaction`]).

use crate::linalg::{rows_cols, try_zeroed};
use crate::sparse::{BitReader, BitWriter};
use crate::{EncodeCtx, Encoded, TensorCodec, TensorView, param_u64};
use nano_core::{NanoError, NanoResult};
use nano_tensor::{f16_to_f32, f32_to_f16};
use serde_json::{Value, json};

pub const CODEC: &str = "spectral";

/// Largest block (the DCT is applied as an O(block²) matrix product).
pub const MAX_BLOCK: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transform {
    Identity,
    /// Orthonormal DCT-II (inverse: DCT-III).
    Dct,
    /// Normalised Walsh–Hadamard (self-inverse); needs power-of-two blocks dividing `cols`.
    Wht,
}

impl Transform {
    fn name(self) -> &'static str {
        match self {
            Transform::Identity => "id",
            Transform::Dct => "dct",
            Transform::Wht => "wht",
        }
    }

    fn from_name(s: &str) -> NanoResult<Self> {
        match s {
            "id" => Ok(Transform::Identity),
            "dct" => Ok(Transform::Dct),
            "wht" => Ok(Transform::Wht),
            other => Err(NanoError::Integrity(format!("spectral: unknown transform {other:?}"))),
        }
    }
}

/// Block-transform codec.
#[derive(Debug, Clone, Copy)]
pub struct Spectral {
    pub transform: Transform,
    pub block: usize,
    /// Coefficient positions kept per block (`== block` keeps everything).
    pub keep: usize,
    /// Bits per kept coefficient, 1..=8.
    pub bits: u8,
}

impl Spectral {
    /// Group-wise asymmetric RTN: `bits` per weight + 32 bits (f16 min, f16 step) per group.
    pub fn rtn(bits: u8, group: usize) -> Self {
        Self { transform: Transform::Identity, block: group, keep: group, bits }
    }

    fn validate(&self, cols: usize) -> NanoResult<()> {
        if !(1..=8).contains(&self.bits) || self.block == 0 || self.block > MAX_BLOCK || self.keep > self.block {
            return Err(NanoError::InvalidInput(format!("spectral: invalid config {self:?}")));
        }
        if self.transform == Transform::Wht && (!self.block.is_power_of_two() || !cols.is_multiple_of(self.block)) {
            return Err(NanoError::Unsupported(format!(
                "spectral-wht: block {} does not tile {cols} columns",
                self.block
            )));
        }
        Ok(())
    }
}

impl TensorCodec for Spectral {
    fn id(&self) -> String {
        if self.transform == Transform::Identity && self.keep == self.block {
            return format!("rtn-b{}-g{}", self.bits, self.block);
        }
        format!("{}-b{}-k{}of{}", self.transform.name(), self.bits, self.keep, self.block)
    }

    fn encode(&self, t: &TensorView<'_>, _ctx: &EncodeCtx<'_>) -> NanoResult<Encoded> {
        self.validate(t.cols)?;
        let (rows, cols, block) = (t.rows, t.cols, self.block);
        let mut coef = t.data.to_vec();
        let tf = Transformer::new(self.transform, block, cols);
        for r in 0..rows {
            tf.forward(&mut coef[r * cols..(r + 1) * cols]);
        }
        let positions = if self.keep == block {
            None
        } else {
            let energy = position_energy(&coef, rows, cols, block);
            let mut order: Vec<usize> = (0..block).collect();
            order.sort_by(|&a, &b| energy[b].total_cmp(&energy[a]).then(a.cmp(&b)));
            let mut pos = order[..self.keep].to_vec();
            pos.sort_unstable();
            Some(pos)
        };
        let nb = cols.div_ceil(block);
        let levels = (1u32 << self.bits) - 1;
        let mut scales = Vec::with_capacity(rows * nb * 4);
        let mut w = BitWriter::default();
        let mut buf = Vec::with_capacity(block);
        for r in 0..rows {
            let row = &coef[r * cols..(r + 1) * cols];
            for b in 0..nb {
                let blk = &row[b * block..((b + 1) * block).min(cols)];
                buf.clear();
                match &positions {
                    None => buf.extend_from_slice(blk),
                    Some(p) => buf.extend(p.iter().filter(|&&p| p < blk.len()).map(|&p| blk[p])),
                }
                let (min, step) = quant_params(&buf, levels);
                scales.extend_from_slice(&f32_to_f16(min).to_le_bytes());
                scales.extend_from_slice(&f32_to_f16(step).to_le_bytes());
                let (min, step) = (f16_to_f32(f32_to_f16(min)), f16_to_f32(f32_to_f16(step)));
                for &x in &buf {
                    let q = if step > 0.0 { ((x - min) / step).round().clamp(0.0, levels as f32) as u64 } else { 0 };
                    w.put(q, u32::from(self.bits));
                }
            }
        }
        let mut payload = scales;
        payload.extend(w.finish());
        let mut params = json!({ "t": self.transform.name(), "block": block, "bits": self.bits, "keep": self.keep });
        if let Some(p) = positions {
            params["pos"] = json!(p);
        }
        Ok(Encoded {
            codec: CODEC.into(),
            params,
            payload,
            shape: t.shape.to_vec(),
            shared_refs: Vec::new(),
            correction: None,
        })
    }
}

/// `(min, step)` for `levels + 1` uniform levels covering `[min, max]`, f16-representable.
fn quant_params(x: &[f32], levels: u32) -> (f32, f32) {
    let (lo, hi) = x.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    if x.is_empty() || !lo.is_finite() || !hi.is_finite() {
        return (0.0, 0.0);
    }
    let min = f16_to_f32(f32_to_f16(lo.clamp(-65504.0, 65504.0)));
    let step = ((hi - min) / levels as f32).clamp(0.0, 65504.0);
    (min, step)
}

/// Mean energy of every position inside a block, over all rows and blocks.
fn position_energy(coef: &[f32], rows: usize, cols: usize, block: usize) -> Vec<f64> {
    let mut e = vec![0f64; block];
    for r in 0..rows {
        for (j, &c) in coef[r * cols..(r + 1) * cols].iter().enumerate() {
            e[j % block] += f64::from(c) * f64::from(c);
        }
    }
    e
}

pub fn decode(e: &Encoded) -> NanoResult<Vec<f32>> {
    let (rows, cols) = rows_cols(&e.shape)?;
    let transform = Transform::from_name(e.params.get("t").and_then(Value::as_str).unwrap_or(""))?;
    let (block, bits, keep) = (param_u64(e, "block")?, param_u64(e, "bits")?, param_u64(e, "keep")?);
    if block == 0 || block > MAX_BLOCK as u64 || !(1..=8).contains(&bits) || keep > block {
        return Err(NanoError::Integrity(format!("spectral: block {block}, bits {bits}, keep {keep}")));
    }
    let cfg = Spectral { transform, block: block as usize, keep: keep as usize, bits: bits as u8 };
    cfg.validate(cols).map_err(|err| NanoError::Integrity(err.to_string()))?;
    let block = cfg.block;
    let positions: Option<Vec<usize>> = if cfg.keep == block {
        None
    } else {
        let p: Vec<usize> = serde_json::from_value(e.params.get("pos").cloned().unwrap_or(Value::Null))
            .map_err(|_| NanoError::Integrity("spectral: missing positions".into()))?;
        if p.len() != cfg.keep || p.windows(2).any(|w| w[0] >= w[1]) || p.last().is_some_and(|&l| l >= block) {
            return Err(NanoError::Integrity("spectral: invalid positions".into()));
        }
        Some(p)
    };
    let nb = cols.div_ceil(block);
    let kept_in = |len: usize| positions.as_ref().map_or(len, |p| p.iter().filter(|&&p| p < len).count());
    let tail = cols - (nb - 1) * block;
    let per_row = (nb - 1) * kept_in(block) + kept_in(tail);
    let total_bits = (rows as u64) * per_row as u64 * bits;
    let scale_bytes = rows as u64 * nb as u64 * 4;
    if e.payload.len() as u64 != scale_bytes + total_bits.div_ceil(8) {
        return Err(NanoError::Integrity(format!(
            "spectral: payload {} bytes, expected {}",
            e.payload.len(),
            scale_bytes + total_bits.div_ceil(8)
        )));
    }
    let (scales, packed) = e.payload.split_at(scale_bytes as usize);
    let mut rd = BitReader::new(packed);
    let mut out = try_zeroed((rows * cols) as u64, "spectral")?;
    let tf = Transformer::new(transform, block, cols);
    let mut s = scales.as_chunks::<2>().0.iter().map(|c| f16_to_f32(u16::from_le_bytes(*c)));
    for r in 0..rows {
        let row = &mut out[r * cols..(r + 1) * cols];
        for b in 0..nb {
            let (min, step) = (s.next().unwrap_or(0.0), s.next().unwrap_or(0.0));
            let blk = &mut row[b * block..((b + 1) * block).min(cols)];
            let len = blk.len();
            let mut put = |p: usize, rd: &mut BitReader<'_>| -> NanoResult<()> {
                blk[p] = min + rd.get(bits as u32)? as f32 * step;
                Ok(())
            };
            match &positions {
                None => (0..len).try_for_each(|p| put(p, &mut rd))?,
                Some(ps) => ps.iter().filter(|&&p| p < len).try_for_each(|&p| put(p, &mut rd))?,
            }
        }
        tf.inverse(row);
    }
    Ok(out)
}

/// Precomputed transform for one row length.
struct Transformer {
    kind: Transform,
    block: usize,
    /// DCT matrices for the full block and the tail block (if any), `N × N` row-major.
    dct_full: Vec<f64>,
    dct_tail: Vec<f64>,
    tail: usize,
}

impl Transformer {
    fn new(kind: Transform, block: usize, cols: usize) -> Self {
        let tail = cols % block;
        let (dct_full, dct_tail) = if kind == Transform::Dct {
            (dct_matrix(block.min(cols)), if tail > 0 { dct_matrix(tail) } else { Vec::new() })
        } else {
            (Vec::new(), Vec::new())
        };
        Self { kind, block, dct_full, dct_tail, tail }
    }

    fn mat(&self, len: usize) -> &[f64] {
        if len == self.block { &self.dct_full } else { &self.dct_tail }
    }

    fn forward(&self, row: &mut [f32]) {
        self.apply(row, false);
    }

    fn inverse(&self, row: &mut [f32]) {
        self.apply(row, true);
    }

    fn apply(&self, row: &mut [f32], inverse: bool) {
        let mut tmp = vec![0f64; self.block];
        for blk in row.chunks_mut(self.block) {
            let n = blk.len();
            match self.kind {
                Transform::Identity => {}
                Transform::Wht => {
                    let x = &mut tmp[..n];
                    x.iter_mut().zip(blk.iter()).for_each(|(t, &v)| *t = f64::from(v));
                    fwht(x);
                    let s = 1.0 / (n as f64).sqrt();
                    blk.iter_mut().zip(x.iter()).for_each(|(o, &v)| *o = (v * s) as f32);
                }
                Transform::Dct => {
                    debug_assert!(n == self.block || n == self.tail);
                    let c = self.mat(n);
                    let x: Vec<f64> = blk.iter().map(|&v| f64::from(v)).collect();
                    for k in 0..n {
                        tmp[k] = if inverse {
                            (0..n).map(|j| c[j * n + k] * x[j]).sum()
                        } else {
                            crate::linalg::dot(&c[k * n..(k + 1) * n], &x)
                        };
                    }
                    blk.iter_mut().zip(&tmp[..n]).for_each(|(o, &v)| *o = v as f32);
                }
            }
        }
    }
}

/// Orthonormal DCT-II matrix `C[k][j] = s_k cos(π (j + ½) k / N)`.
fn dct_matrix(n: usize) -> Vec<f64> {
    let mut c = vec![0f64; n * n];
    for k in 0..n {
        let s = if k == 0 { (1.0 / n as f64).sqrt() } else { (2.0 / n as f64).sqrt() };
        for j in 0..n {
            c[k * n + j] = s * (std::f64::consts::PI * (j as f64 + 0.5) * k as f64 / n as f64).cos();
        }
    }
    c
}

/// Unnormalised in-place fast Walsh–Hadamard transform (length must be a power of two).
fn fwht(x: &mut [f64]) {
    let mut h = 1;
    while h < x.len() {
        for i in (0..x.len()).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (x[j], x[j + h]);
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }
}

/// Energy compaction of a tensor in a transform domain — the measured answer to "are
/// trained weights spectrally compressible?".
#[derive(Debug, Clone, serde::Serialize)]
pub struct Compaction {
    pub transform: &'static str,
    pub block: usize,
    /// `(fraction of positions kept, fraction of ‖W‖² they hold)` for the best positions.
    pub best_positions: Vec<(f64, f64)>,
    /// `(fraction of coefficients, fraction of ‖W‖²)` for the largest coefficients overall.
    pub top_coefficients: Vec<(f64, f64)>,
}

/// Measure [`Compaction`] for `fracs` (each in `(0, 1]`).
pub fn compaction(t: &TensorView<'_>, transform: Transform, block: usize, fracs: &[f64]) -> NanoResult<Compaction> {
    Spectral { transform, block, keep: block, bits: 8 }.validate(t.cols)?;
    let (rows, cols) = (t.rows, t.cols);
    let mut coef = t.data.to_vec();
    let tf = Transformer::new(transform, block, cols);
    for r in 0..rows {
        tf.forward(&mut coef[r * cols..(r + 1) * cols]);
    }
    let pe = position_energy(&coef, rows, cols, block);
    let total: f64 = pe.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    let mut sorted_pe = pe.clone();
    sorted_pe.sort_by(|a, b| b.total_cmp(a));
    let mut sq: Vec<f64> = coef.iter().map(|&c| f64::from(c) * f64::from(c)).collect();
    sq.sort_unstable_by(|a, b| b.total_cmp(a));
    let prefix = |v: &[f64], f: f64| {
        let k = ((v.len() as f64) * f).ceil().clamp(1.0, v.len() as f64) as usize;
        v[..k].iter().sum::<f64>() / total
    };
    Ok(Compaction {
        transform: transform.name(),
        block,
        best_positions: fracs.iter().map(|&f| (f, prefix(&sorted_pe, f))).collect(),
        top_coefficients: fracs.iter().map(|&f| (f, prefix(&sq, f))).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::Rng;
    use crate::metrics::compare;
    use crate::{SharedStore, decode as decode_any};

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        (0..n).map(|_| rng.normal() as f32).collect()
    }

    #[test]
    fn transforms_are_orthonormal_and_invert() {
        for (kind, cols, block) in [(Transform::Dct, 100, 32), (Transform::Dct, 64, 64), (Transform::Wht, 64, 16)] {
            let x = noise(cols, 3);
            let mut y = x.clone();
            let tf = Transformer::new(kind, block, cols);
            tf.forward(&mut y);
            let ex: f64 = x.iter().map(|&v| f64::from(v).powi(2)).sum();
            let ey: f64 = y.iter().map(|&v| f64::from(v).powi(2)).sum();
            assert!((ex - ey).abs() < 1e-4 * ex, "{kind:?} keeps energy");
            tf.inverse(&mut y);
            for (a, b) in x.iter().zip(&y) {
                assert!((a - b).abs() < 1e-5, "{kind:?} inverse");
            }
        }
    }

    #[test]
    fn rtn_matches_expected_rate_and_error() {
        let shape = [16u64, 128];
        let w = noise(16 * 128, 5);
        let t = TensorView::new("w", &shape, &w).unwrap();
        let ctx = EncodeCtx::default();
        let mut last = f64::INFINITY;
        for bits in 1..=8u8 {
            let e = Spectral::rtn(bits, 64).encode(&t, &ctx).unwrap();
            assert_eq!(e.payload.len(), 16 * 2 * 4 + 16 * 128 * bits as usize / 8);
            let back = decode_any(&e, &SharedStore::default()).unwrap();
            let err = compare(&w, &back, 128, None).rel_fro;
            assert!(err < last, "error falls with bits");
            last = err;
        }
        assert!(last < 0.01);
    }

    #[test]
    fn dct_captures_smooth_rows_and_tail_blocks_decode() {
        // Smooth rows (low-frequency cosines): DCT keeping 8 of 64 positions is near-exact,
        // identity keeping 8 of 64 is not.
        let (rows, cols) = (8, 200);
        let w: Vec<f32> = (0..rows * cols)
            .map(|p| {
                let (r, c) = ((p / cols) as f32, (p % cols) as f32);
                (0.05 * c + r).sin() + 0.5 * (0.02 * c).cos()
            })
            .collect();
        let shape = [rows as u64, cols as u64];
        let t = TensorView::new("w", &shape, &w).unwrap();
        let ctx = EncodeCtx::default();
        let dct = Spectral { transform: Transform::Dct, block: 64, keep: 8, bits: 8 };
        let ide = Spectral { transform: Transform::Identity, block: 64, keep: 8, bits: 8 };
        let ed = dct.encode(&t, &ctx).unwrap();
        let ei = ide.encode(&t, &ctx).unwrap();
        // The 8-column tail block keeps only the chosen positions below 8, which differ.
        assert!(ed.payload.len().abs_diff(ei.payload.len()) * 20 < ei.payload.len(), "≈ same true size");
        let shared = SharedStore::default();
        let err_d = compare(&w, &decode_any(&ed, &shared).unwrap(), cols, None).rel_fro;
        let err_i = compare(&w, &decode_any(&ei, &shared).unwrap(), cols, None).rel_fro;
        assert!(err_d < 0.1 && err_i > 0.5, "dct {err_d} identity {err_i}");
        let c = compaction(&t, Transform::Dct, 64, &[0.125]).unwrap();
        assert!(c.best_positions[0].1 > 0.95);
        let nshape = [64u64, 192];
        let nz = noise(64 * 192, 1);
        let c = compaction(&TensorView::new("n", &nshape, &nz).unwrap(), Transform::Dct, 64, &[0.125]).unwrap();
        assert!(c.best_positions[0].1 < 0.25, "white noise does not compact");
    }

    #[test]
    fn wht_needs_tiling_and_corrupt_input_is_rejected() {
        let shape = [2u64, 48];
        let w = noise(96, 2);
        let t = TensorView::new("w", &shape, &w).unwrap();
        let wht = Spectral { transform: Transform::Wht, block: 32, keep: 32, bits: 4 };
        assert!(matches!(wht.encode(&t, &EncodeCtx::default()), Err(NanoError::Unsupported(_))));
        let wht = Spectral { transform: Transform::Wht, block: 16, keep: 12, bits: 4 };
        let mut e = wht.encode(&t, &EncodeCtx::default()).unwrap();
        assert!(decode(&e).is_ok());
        e.payload.pop();
        assert!(matches!(decode(&e), Err(NanoError::Integrity(_))));
        let mut e = wht.encode(&t, &EncodeCtx::default()).unwrap();
        e.params["pos"] = json!([0, 0, 1]);
        assert!(matches!(decode(&e), Err(NanoError::Integrity(_))));
    }
}
