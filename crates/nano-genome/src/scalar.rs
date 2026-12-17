//! `rtn`: group-wise scalar quantization (round-to-nearest), 1–8 bits.
//!
//! A row of `W` (`[out, in]`) is cut into groups of `group` consecutive **input** columns
//! (the last group may be shorter); every group has an f16 scale `s` and, in asymmetric
//! mode, an integer zero point `z ∈ [0, 2^b − 1]` stored with `b` bits. A weight is the
//! code `q ∈ [0, 2^b − 1]` mapped back as `ŵ = s · (q − z)`.
//!
//! - **Symmetric** (`sym`, `b ≥ 2`): `z = 2^(b−1)` is implied (not stored); the scale is
//!   *signed*, `s = w_m / −2^(b−1)` where `w_m` is the group element of largest magnitude,
//!   so `w_m` is reproduced exactly by `q = 0` and all `2^b` levels are used (the
//!   llama.cpp `Q4_0` construction). `b = 1` symmetric is sign quantization: `z = ½`,
//!   `ŵ = ±s/2` with `s/2` = the (importance-weighted) mean `|w|`, which is the L2-optimal
//!   magnitude for a fixed sign pattern.
//! - **Asymmetric**: the range `[min(w,0), max(w,0)]` (it always contains 0, as in GPTQ)
//!   is split into `2^b − 1` steps; `z = round(−min/s)`.
//! - **Clipping search** (`search = n > 0`): for each group try `n` shrink ratios
//!   `r_i = 1 − 0.5·i/n` of the min-max range and keep the one with the smallest
//!   `Σ_j imp_j (w_j − ŵ_j)²`, where `imp_j = E[x_j²]` from calibration (or 1 without it).
//!   This is the clipping search of AWQ (`auto_clip`, n_grid = 20, max_shrink = 0.5)
//!   weighted by the activation second moment. It is **not** AWQ's per-channel scaling
//!   (that folds scales into the previous layer, i.e. changes the model graph) and **not**
//!   HQQ's half-quadratic zero-point optimizer — it is the "AWQ/HQQ-flavoured" baseline
//!   of PLATFORM_PLAN §6, honestly named.
//! - **Entropy stage** (`ans`): the code stream is rANS-coded (order 0, see
//!   [`crate::entropy`]) instead of bit-packed; kept only when it is smaller.
//!
//! Scales are rounded to f16 **before** the codes are chosen, so the encoder quantizes
//! against exactly the grid the decoder will use.
//!
//! Payload: `scales (u16 LE, rows·groups) | zeros (b-bit packed, asymmetric only) | codes`
//! where codes are `b`-bit packed in row-major order, or an rANS stream when `ans` is set.

use crate::bitpack::{pack, packed_len, unpack};
use crate::{EncodeCtx, Encoded, TensorCodec, TensorView, entropy};
use nano_core::{NanoError, NanoResult};
use nano_tensor::{f16_to_f32, f32_to_f16};

pub const CODEC: &str = "rtn";

/// Hard cap on decoded elements (bounds allocations from hostile shapes): 2^32 values =
/// 16 GiB of f32, the same order as `nano_tensor::safetensors::MAX_READ_BYTES`.
pub const MAX_ELEMS: u64 = 1 << 32;

/// Scalar quantizer configuration (shared by `rtn`, `hadamard-rtn` and GPTQ).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtnConfig {
    /// Bits per code, `1..=8`.
    pub bits: u8,
    /// Columns per group; `0` = one group per row.
    pub group: usize,
    pub sym: bool,
    /// Clipping-search grid size; `0` = plain min-max.
    pub search: u32,
    /// rANS-code the code stream.
    pub entropy: bool,
}

impl RtnConfig {
    pub fn new(bits: u8, group: usize, sym: bool) -> Self {
        Self { bits, group, sym, search: 0, entropy: false }
    }

    pub fn with_search(mut self, n: u32) -> Self {
        self.search = n;
        self
    }

    pub fn with_entropy(mut self, on: bool) -> Self {
        self.entropy = on;
        self
    }

    /// Config id fragment: `b4-g128-asym[-s20][-ans]`.
    pub fn tag(&self) -> String {
        let g = if self.group == 0 { "row".to_string() } else { self.group.to_string() };
        let mut s = format!("b{}-g{g}-{}", self.bits, if self.sym { "sym" } else { "asym" });
        if self.search > 0 {
            s.push_str(&format!("-s{}", self.search));
        }
        if self.entropy {
            s.push_str("-ans");
        }
        s
    }

    pub fn validate(&self) -> NanoResult<()> {
        if !(1..=8).contains(&self.bits) {
            return Err(NanoError::InvalidInput(format!("rtn: {} bits (1..=8)", self.bits)));
        }
        Ok(())
    }

    /// Effective group size for a row of `cols` values.
    pub fn group_len(&self, cols: usize) -> usize {
        if self.group == 0 || self.group > cols { cols.max(1) } else { self.group }
    }

    pub fn qmax(&self) -> u32 {
        (1u32 << self.bits) - 1
    }

    /// Implied zero point of the symmetric grid.
    fn sym_zero(&self) -> f32 {
        if self.bits == 1 { 0.5 } else { (1u32 << (self.bits - 1)) as f32 }
    }
}

/// Scale and zero point of one group, as the decoder will see them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroupParams {
    /// f16 bits of the scale.
    pub scale_f16: u16,
    /// Integer zero point (asymmetric); unused for symmetric groups.
    pub zero_code: u8,
    scale: f32,
    zero: f32,
    inv: f32,
}

impl GroupParams {
    fn new(cfg: &RtnConfig, scale: f32, zero_code: u8) -> NanoResult<Self> {
        if !scale.is_finite() {
            return Err(NanoError::InvalidInput("rtn: non-finite weights".into()));
        }
        let scale_f16 = f32_to_f16(scale);
        let s = f16_to_f32(scale_f16);
        if !s.is_finite() {
            return Err(NanoError::InvalidInput(format!("rtn: scale {scale} does not fit f16")));
        }
        Ok(Self::from_stored(cfg, scale_f16, zero_code))
    }

    fn from_stored(cfg: &RtnConfig, scale_f16: u16, zero_code: u8) -> Self {
        let scale = f16_to_f32(scale_f16);
        let zero = if cfg.sym { cfg.sym_zero() } else { f32::from(zero_code) };
        let inv = if scale != 0.0 && scale.is_finite() { 1.0 / scale } else { 0.0 };
        Self { scale_f16, zero_code, scale, zero, inv }
    }

    /// Code of `w` on this grid.
    #[inline]
    pub fn code(&self, w: f32, qmax: u32) -> u8 {
        (w * self.inv + self.zero).round().clamp(0.0, qmax as f32) as u8
    }

    /// Value of code `q`.
    #[inline]
    pub fn value(&self, q: u8) -> f32 {
        self.scale * (f32::from(q) - self.zero)
    }
}

/// Choose the grid of one group (`imp`: per-element importance, same length as `w`).
pub fn group_params(cfg: &RtnConfig, w: &[f32], imp: Option<&[f32]>) -> NanoResult<GroupParams> {
    if w.iter().any(|v| !v.is_finite()) {
        return Err(NanoError::InvalidInput("rtn: non-finite weights".into()));
    }
    let candidate = |ratio: f32| -> NanoResult<GroupParams> {
        if cfg.sym && cfg.bits == 1 {
            // Weighted mean magnitude; the ratio only matters for the search loop.
            let (mut num, mut den) = (0f64, 0f64);
            for (j, &v) in w.iter().enumerate() {
                let s = imp.map_or(1.0, |i| f64::from(i[j]));
                num += s * f64::from(v.abs());
                den += s;
            }
            let m = if den > 0.0 { num / den } else { 0.0 };
            return GroupParams::new(cfg, (2.0 * m) as f32 * ratio, 0);
        }
        if cfg.sym {
            let wm = w.iter().copied().fold(0f32, |a, v| if v.abs() > a.abs() { v } else { a });
            return GroupParams::new(cfg, wm * ratio / -cfg.sym_zero(), 0);
        }
        let lo = w.iter().copied().fold(0f32, f32::min) * ratio;
        let hi = w.iter().copied().fold(0f32, f32::max) * ratio;
        let s = (hi - lo) / cfg.qmax() as f32;
        let probe = GroupParams::new(cfg, s, 0)?;
        let z = if probe.scale > 0.0 { (-lo / probe.scale).round().clamp(0.0, cfg.qmax() as f32) as u8 } else { 0 };
        GroupParams::new(cfg, s, z)
    };
    if cfg.search == 0 {
        return candidate(1.0);
    }
    let qmax = cfg.qmax();
    let mut best: Option<(f64, GroupParams)> = None;
    for i in 0..cfg.search {
        let ratio = 1.0 - 0.5 * i as f32 / cfg.search as f32;
        let gp = candidate(ratio)?;
        let mut err = 0f64;
        for (j, &v) in w.iter().enumerate() {
            let d = f64::from(v - gp.value(gp.code(v, qmax)));
            err += imp.map_or(1.0, |i| f64::from(i[j])) * d * d;
        }
        if best.as_ref().is_none_or(|(e, _)| err < *e) {
            best = Some((err, gp));
        }
    }
    Ok(best.map(|(_, g)| g).expect("search > 0 yields a candidate"))
}

/// A quantized `[rows, cols]` matrix in the `rtn` layout.
#[derive(Debug, Clone)]
pub struct QMatrix {
    pub cfg: RtnConfig,
    pub rows: usize,
    pub cols: usize,
    /// `rows × groups` group parameters, row-major.
    pub groups: Vec<GroupParams>,
    /// `rows × cols` codes, row-major.
    pub codes: Vec<u8>,
}

impl QMatrix {
    pub fn groups_per_row(&self) -> usize {
        self.cols.div_ceil(self.cfg.group_len(self.cols))
    }

    /// Reconstruct the f32 matrix.
    pub fn dequantize(&self) -> Vec<f32> {
        let gl = self.cfg.group_len(self.cols);
        let gpr = self.groups_per_row();
        let mut out = vec![0f32; self.rows * self.cols];
        par_rows(&mut out, self.cols, |r, row| {
            for (c, o) in row.iter_mut().enumerate() {
                let gp = &self.groups[r * gpr + c / gl];
                *o = gp.value(self.codes[r * self.cols + c]);
            }
        });
        out
    }

    /// Serialize to `(params, payload)`; `alg` records how the codes were chosen.
    pub fn to_parts(&self, alg: &str) -> (serde_json::Value, Vec<u8>) {
        let cfg = &self.cfg;
        let mut payload = Vec::with_capacity(self.groups.len() * 2 + self.codes.len());
        for g in &self.groups {
            payload.extend_from_slice(&g.scale_f16.to_le_bytes());
        }
        if !cfg.sym {
            let zeros: Vec<u8> = self.groups.iter().map(|g| g.zero_code).collect();
            payload.extend_from_slice(&pack(&zeros, cfg.bits));
        }
        let packed = pack(&self.codes, cfg.bits);
        let mut ans = false;
        if cfg.entropy {
            let coded = entropy::encode(&self.codes);
            if coded.len() < packed.len() {
                payload.extend_from_slice(&coded);
                ans = true;
            }
        }
        if !ans {
            payload.extend_from_slice(&packed);
        }
        let params = serde_json::json!({
            "alg": alg,
            "ans": ans,
            "bits": cfg.bits,
            "group": cfg.group_len(self.cols),
            "sym": cfg.sym,
        });
        (params, payload)
    }

    /// Parse the `rtn` layout of a `[rows, cols]` matrix.
    pub fn from_parts(params: &serde_json::Value, payload: &[u8], rows: usize, cols: usize) -> NanoResult<Self> {
        let get_u = |k: &str| {
            params.get(k).and_then(serde_json::Value::as_u64).ok_or_else(|| bad(&format!("missing param {k}")))
        };
        let get_b = |k: &str| {
            params.get(k).and_then(serde_json::Value::as_bool).ok_or_else(|| bad(&format!("missing param {k}")))
        };
        let bits = get_u("bits")?;
        if !(1..=8).contains(&bits) {
            return Err(bad("bits out of range"));
        }
        let group = usize::try_from(get_u("group")?).map_err(|_| bad("group too large"))?;
        if group == 0 || (cols > 0 && group > cols) {
            return Err(bad("group out of range"));
        }
        let (sym, ans) = (get_b("sym")?, get_b("ans")?);
        let cfg = RtnConfig { bits: bits as u8, group, sym, search: 0, entropy: ans };
        let n = rows.checked_mul(cols).filter(|&n| n as u64 <= MAX_ELEMS).ok_or_else(|| bad("too many elements"))?;
        let gpr = cols.div_ceil(group);
        let ng = rows.checked_mul(gpr).ok_or_else(|| bad("too many groups"))?;
        let scale_bytes = ng.checked_mul(2).ok_or_else(|| bad("too many groups"))?;
        let zero_bytes = if sym { 0 } else { packed_len(ng, cfg.bits).ok_or_else(|| bad("too many groups"))? };
        let head = scale_bytes
            .checked_add(zero_bytes)
            .filter(|&h| h <= payload.len())
            .ok_or_else(|| bad("payload too short"))?;
        let zeros = if sym { vec![0u8; ng] } else { unpack(&payload[scale_bytes..head], cfg.bits, ng)? };
        let groups: Vec<GroupParams> = payload[..scale_bytes]
            .as_chunks::<2>()
            .0
            .iter()
            .zip(&zeros)
            .map(|(b, &z)| GroupParams::from_stored(&cfg, u16::from_le_bytes(*b), z))
            .collect();
        let body = &payload[head..];
        let codes = if ans { entropy::decode(body, n)? } else { unpack(body, cfg.bits, n)? };
        if codes.len() != n {
            return Err(bad("code count does not match the shape"));
        }
        let qmax = cfg.qmax() as u8;
        if codes.iter().any(|&c| c > qmax) || (!sym && zeros.iter().any(|&z| z > qmax)) {
            return Err(bad("code out of range"));
        }
        Ok(Self { cfg, rows, cols, groups, codes })
    }
}

fn bad(msg: &str) -> NanoError {
    NanoError::Integrity(format!("rtn: {msg}"))
}

/// Run `f(row_index, row)` over the rows of a row-major `[rows, cols]` buffer on up to
/// four threads. Each row is processed by exactly one call, so results are deterministic.
pub(crate) fn par_rows<T: Send>(buf: &mut [T], cols: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if cols == 0 || buf.is_empty() {
        return;
    }
    let rows = buf.len() / cols;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 4).min(rows.max(1));
    if threads <= 1 || buf.len() < 1 << 14 {
        buf.chunks_mut(cols).enumerate().for_each(|(r, row)| f(r, row));
        return;
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|sc| {
        for (t, block) in buf.chunks_mut(per * cols).enumerate() {
            let f = &f;
            sc.spawn(move || {
                for (i, row) in block.chunks_mut(cols).enumerate() {
                    f(t * per + i, row);
                }
            });
        }
    });
}

/// `(0..n).map(f).collect()` on up to four threads, results in index order.
pub(crate) fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 4).min(n.max(1));
    if threads <= 1 || n < 8 {
        return (0..n).map(f).collect();
    }
    let per = n.div_ceil(threads);
    std::thread::scope(|sc| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let f = &f;
                sc.spawn(move || (t * per..((t + 1) * per).min(n)).map(f).collect::<Vec<T>>())
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("worker thread panicked")).collect()
    })
}

/// Quantize a `[rows, cols]` matrix with round-to-nearest. `imp` (length `cols`) weights
/// the clipping search; it is ignored when `cfg.search == 0`.
pub fn quantize(cfg: &RtnConfig, data: &[f32], rows: usize, cols: usize, imp: Option<&[f32]>) -> NanoResult<QMatrix> {
    cfg.validate()?;
    if rows.checked_mul(cols) != Some(data.len()) {
        return Err(NanoError::InvalidInput(format!("rtn: {} values for [{rows}, {cols}]", data.len())));
    }
    let imp = imp.filter(|i| i.len() == cols && cfg.search > 0);
    let gl = cfg.group_len(cols);
    let gpr = cols.div_ceil(gl);
    let qmax = cfg.qmax();
    let per_row = par_map(rows, |r| -> NanoResult<(Vec<u8>, Vec<GroupParams>)> {
        let w = &data[r * cols..(r + 1) * cols];
        let mut codes = vec![0u8; cols];
        let mut groups = Vec::with_capacity(gpr);
        for g in 0..gpr {
            let (a, b) = (g * gl, ((g + 1) * gl).min(cols));
            let gp = group_params(cfg, &w[a..b], imp.map(|i| &i[a..b]))?;
            for c in a..b {
                codes[c] = gp.code(w[c], qmax);
            }
            groups.push(gp);
        }
        Ok((codes, groups))
    });
    let mut codes = Vec::with_capacity(data.len());
    let mut groups = Vec::with_capacity(rows * gpr);
    for row in per_row {
        let (c, g) = row?;
        codes.extend_from_slice(&c);
        groups.extend_from_slice(&g);
    }
    Ok(QMatrix { cfg: *cfg, rows, cols, groups, codes })
}

/// `[rows, cols]` of a logical shape, with the element cap.
pub fn matrix_dims(shape: &[u64]) -> NanoResult<(usize, usize)> {
    let (r, c) = match shape.len() {
        0 => (1, 1),
        1 => (1, shape[0]),
        _ => {
            (shape[0], shape[1..].iter().try_fold(1u64, |a, &d| a.checked_mul(d)).ok_or_else(|| bad("shape overflow"))?)
        }
    };
    if r.checked_mul(c).is_none_or(|n| n > MAX_ELEMS) {
        return Err(bad("shape exceeds the element limit"));
    }
    Ok((r as usize, c as usize))
}

/// Round-to-nearest codec (see the module docs).
#[derive(Debug, Clone, Copy)]
pub struct Rtn {
    pub cfg: RtnConfig,
}

impl TensorCodec for Rtn {
    fn id(&self) -> String {
        format!("rtn-{}", self.cfg.tag())
    }

    fn encode(&self, t: &TensorView<'_>, ctx: &EncodeCtx<'_>) -> NanoResult<Encoded> {
        let q = quantize(&self.cfg, t.data, t.rows, t.cols, ctx.calibration.importance)?;
        let alg = if self.cfg.search > 0 { "rtn-search" } else { "rtn" };
        let (params, payload) = q.to_parts(alg);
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

/// Decoder of the `rtn` codec.
pub fn decode(e: &Encoded) -> NanoResult<Vec<f32>> {
    let (rows, cols) = matrix_dims(&e.shape)?;
    Ok(QMatrix::from_parts(&e.params, &e.payload, rows, cols)?.dequantize())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{SharedStore, decode as decode_any, metrics::compare};

    pub(crate) fn gauss_matrix(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut rng = crate::rotate::SplitMix64::new(seed);
        (0..rows * cols)
            .map(|_| {
                // Sum of uniforms: cheap, deterministic, roughly Gaussian.
                let s: f64 = (0..4).map(|_| rng.next_f64() * 2.0 - 1.0).sum();
                (s * 0.02) as f32
            })
            .collect()
    }

    fn enc(cfg: RtnConfig, data: &[f32], shape: &[u64]) -> Encoded {
        let t = TensorView::new("w", shape, data).unwrap();
        Rtn { cfg }.encode(&t, &EncodeCtx::default()).unwrap()
    }

    #[test]
    fn roundtrip_every_width_both_modes() {
        let (rows, cols) = (16, 200); // 200 is not a multiple of the group: a short last group.
        let shape = [rows as u64, cols as u64];
        let w = gauss_matrix(rows, cols, 1);
        let mut prev_err = f64::INFINITY;
        for bits in 1..=8u8 {
            for sym in [true, false] {
                let cfg = RtnConfig::new(bits, 64, sym);
                let e = enc(cfg, &w, &shape);
                let back = decode_any(&e, &SharedStore::default()).unwrap();
                let q = QMatrix::from_parts(&e.params, &e.payload, rows, cols).unwrap();
                // Decoder sees exactly what the encoder chose.
                let direct = quantize(&cfg, &w, rows, cols, None).unwrap();
                assert_eq!(q.codes, direct.codes);
                assert_eq!(back, direct.dequantize());
                // Size: codes + f16 scales (+ zero points) + params, nothing hidden.
                let groups = rows * 4;
                let want = (rows * cols * bits as usize).div_ceil(8)
                    + groups * 2
                    + if sym { 0 } else { (groups * bits as usize).div_ceil(8) };
                assert_eq!(e.payload.len(), want, "b{bits} sym={sym}");
                let s = compare(&w, &back, cols, None);
                if sym && bits >= 2 {
                    assert!(s.rel_fro < prev_err, "more bits, less error ({bits}: {})", s.rel_fro);
                    prev_err = s.rel_fro;
                }
                if bits == 8 {
                    assert!(s.sqnr_db > 40.0, "8-bit SQNR {}", s.sqnr_db);
                }
            }
        }
    }

    #[test]
    fn symmetric_grid_hits_the_extreme_and_zero() {
        let w = [0.0f32, -0.7, 0.35, 0.1];
        let cfg = RtnConfig::new(4, 0, true);
        let q = quantize(&cfg, &w, 1, 4, None).unwrap();
        let back = q.dequantize();
        assert_eq!(back[0], 0.0);
        assert!((back[1] + 0.7).abs() < 1e-3, "{back:?}");
    }

    #[test]
    fn asymmetric_constant_and_zero_groups() {
        for w in [[0.0f32; 8], [0.25; 8], [-3.0; 8]] {
            for sym in [true, false] {
                let q = quantize(&RtnConfig::new(3, 4, sym), &w, 1, 8, None).unwrap();
                let back = q.dequantize();
                for (a, b) in w.iter().zip(&back) {
                    assert!((a - b).abs() <= a.abs() * 2e-3, "{w:?} sym={sym} → {back:?}");
                }
            }
        }
    }

    #[test]
    fn clipping_search_never_increases_weighted_error() {
        let (rows, cols) = (32, 128);
        let mut w = gauss_matrix(rows, cols, 5);
        w[3] = 0.5; // An outlier stretches the min-max range of its group.
        let imp: Vec<f32> = (0..cols).map(|j| 1.0 + (j % 7) as f32).collect();
        for bits in [2u8, 3, 4] {
            let plain = quantize(&RtnConfig::new(bits, 32, false), &w, rows, cols, Some(&imp)).unwrap();
            let searched =
                quantize(&RtnConfig::new(bits, 32, false).with_search(20), &w, rows, cols, Some(&imp)).unwrap();
            let e0 = compare(&w, &plain.dequantize(), cols, Some(&imp)).output_rel.unwrap();
            let e1 = compare(&w, &searched.dequantize(), cols, Some(&imp)).output_rel.unwrap();
            assert!(e1 <= e0 + 1e-12, "b{bits}: {e1} > {e0}");
        }
    }

    #[test]
    fn entropy_stage_roundtrips_and_reports_its_flag() {
        let (rows, cols) = (64, 256);
        let w = gauss_matrix(rows, cols, 2);
        let e = enc(RtnConfig::new(8, 128, true).with_entropy(true), &w, &[rows as u64, cols as u64]);
        let plain = enc(RtnConfig::new(8, 128, true), &w, &[rows as u64, cols as u64]);
        assert_eq!(e.params["ans"], true, "8-bit codes of Gaussian weights are compressible");
        assert!(e.payload.len() < plain.payload.len());
        let a = decode_any(&e, &SharedStore::default()).unwrap();
        let b = decode_any(&plain, &SharedStore::default()).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn rejects_bad_inputs_and_corrupt_payloads() {
        let w = [1.0f32, f32::NAN];
        let t = TensorView::new("w", &[2], &w).unwrap();
        assert!(Rtn { cfg: RtnConfig::new(4, 0, true) }.encode(&t, &EncodeCtx::default()).is_err());
        assert!(quantize(&RtnConfig::new(9, 0, true), &[1.0], 1, 1, None).is_err());
        assert!(quantize(&RtnConfig::new(4, 0, true), &[1e30], 1, 1, None).is_err(), "scale overflows f16");
        let good = enc(RtnConfig::new(4, 8, false), &gauss_matrix(4, 16, 3), &[4, 16]);
        let mut e = good.clone();
        e.payload.pop();
        assert!(decode_any(&e, &SharedStore::default()).is_err());
        let mut e = good.clone();
        e.params["bits"] = 0.into();
        assert!(decode_any(&e, &SharedStore::default()).is_err());
        let mut e = good.clone();
        e.shape = vec![1 << 40, 1 << 40];
        assert!(decode_any(&e, &SharedStore::default()).is_err());
        let mut e = good;
        e.params["group"] = 1000.into();
        assert!(decode_any(&e, &SharedStore::default()).is_err());
    }
}
