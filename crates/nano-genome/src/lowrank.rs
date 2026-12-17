//! `lowrank`: `W ≈ L · R` with `L = U √Σ` (`rows × r`) and `R = √Σ Vᵀ` (`r × cols`) from a
//! randomized truncated SVD ([`crate::linalg::randomized_svd`]), plus the [`Residual`]
//! combinator that makes low-rank parts *compose* with any other codec (ТЗ-3 §11.5–11.6):
//!
//! - `Residual { base: LowRank, correction: <quantiser> }` — low-rank + quantised residual;
//! - `Residual { base: <quantiser>, correction: LowRank }` — quantised + low-rank correction
//!   (LoRC, Yao et al. 2023);
//! - `Residual { base: <quantiser>, correction: Sparse }` — dense + sparse error correction.
//!
//! Both factors carry `√Σ` so they have the same dynamic range — that keeps f16 storage safe
//! and makes them friendlier to a downstream quantiser ([`FactorStore::Codec`]).

use crate::linalg::{randomized_svd, rows_cols, try_zeroed};
use crate::{EncodeCtx, Encoded, SharedStore, TensorCodec, TensorView, decode as decode_any, param_u64};
use nano_core::{NanoError, NanoResult};
use nano_tensor::{DType, from_f32_slice, to_f32_vec};
use serde_json::{Value, json};

pub const CODEC: &str = "lowrank";

/// Nesting limit for factor descriptors (a factor stored by a codec whose output has a
/// correction stored by …). Real chains are 1–2 deep; the limit only stops hostile input.
const MAX_DEPTH: usize = 8;

/// How the rank is chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RankRule {
    Fixed(usize),
    /// The largest rank whose **true** stored size fits `EncodeCtx::target_bits`.
    TargetBits,
    /// The smallest rank capturing this fraction of `‖W‖²_F` (searched up to `max_rank`).
    Energy(f64),
}

/// How the two factors are stored.
pub enum FactorStore {
    F16,
    BF16,
    /// Each factor is encoded by `codec` with `target_bits = bits` (e.g. 8-bit RTN halves
    /// the factor cost, so the same budget buys twice the rank).
    Codec {
        codec: Box<dyn TensorCodec>,
        bits: f32,
    },
}

impl std::fmt::Debug for FactorStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.id())
    }
}

impl FactorStore {
    fn id(&self) -> String {
        match self {
            FactorStore::F16 => "f16".into(),
            FactorStore::BF16 => "bf16".into(),
            FactorStore::Codec { codec, .. } => codec.id(),
        }
    }

    fn elem_bits(&self) -> f64 {
        match self {
            FactorStore::F16 | FactorStore::BF16 => 16.0,
            FactorStore::Codec { bits, .. } => f64::from(*bits).max(0.5),
        }
    }
}

/// Truncated-SVD codec.
#[derive(Debug)]
pub struct LowRank {
    pub rank: RankRule,
    pub store: FactorStore,
    /// Extra sketch columns (HMT recommend 5–10).
    pub oversample: usize,
    /// Subspace iterations; 2 is plenty for the slowly decaying spectra of trained weights.
    pub power_iters: usize,
    /// Upper bound on the rank (defaults to `min(rows, cols)`).
    pub max_rank: Option<usize>,
}

impl LowRank {
    pub fn new(rank: RankRule, store: FactorStore) -> Self {
        Self { rank, store, oversample: 8, power_iters: 2, max_rank: None }
    }
}

impl TensorCodec for LowRank {
    fn id(&self) -> String {
        let r = match self.rank {
            RankRule::Fixed(r) => format!("r{r}"),
            RankRule::TargetBits => "rbits".into(),
            RankRule::Energy(e) => format!("e{e}"),
        };
        format!("lowrank-{r}-{}", self.store.id())
    }

    fn encode(&self, t: &TensorView<'_>, ctx: &EncodeCtx<'_>) -> NanoResult<Encoded> {
        let (m, n) = (t.rows, t.cols);
        let cap = self.max_rank.unwrap_or(usize::MAX).min(m.min(n));
        let budget_bytes = (f64::from(ctx.target_bits).max(0.0) * (m * n) as f64 / 8.0).floor() as u64;
        // First guess of the rank; the exact fit is done below on the real encoding.
        let want = match self.rank {
            RankRule::Fixed(r) => r.min(cap),
            RankRule::TargetBits => {
                let per_rank = self.store.elem_bits() * (m + n) as f64 / 8.0;
                (((budget_bytes as f64 - 64.0) / per_rank).floor().max(0.0) as usize).min(cap)
            }
            RankRule::Energy(_) => cap,
        };
        if want == 0 {
            return self.build(t, &empty_svd(m, n), 0, ctx);
        }
        let svd = randomized_svd(t.data, m, n, want, self.oversample, self.power_iters, ctx.seed)?;
        let mut r = match self.rank {
            RankRule::Energy(e) => {
                let total: f64 = t.data.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
                let mut acc = 0.0;
                let mut r = svd.rank();
                for (k, s) in svd.s.iter().enumerate() {
                    acc += s * s;
                    if acc >= e * total {
                        r = k + 1;
                        break;
                    }
                }
                r
            }
            _ => want,
        };
        let mut enc = self.build(t, &svd, r, ctx)?;
        if self.rank == RankRule::TargetBits {
            while r > 0 && enc.stored_bytes() > budget_bytes {
                let over = (enc.stored_bytes() - budget_bytes) as f64;
                let step = (over / (self.store.elem_bits() * (m + n) as f64 / 8.0)).ceil().max(1.0) as usize;
                r = r.saturating_sub(step);
                enc = self.build(t, &svd, r, ctx)?;
            }
        }
        Ok(enc)
    }
}

fn empty_svd(rows: usize, cols: usize) -> crate::linalg::Svd {
    crate::linalg::Svd { rows, cols, u: Vec::new(), s: Vec::new(), vt: Vec::new() }
}

impl LowRank {
    /// Encode the leading `r` triplets of `svd` as `L`, `R`.
    fn build(
        &self,
        t: &TensorView<'_>,
        svd: &crate::linalg::Svd,
        r: usize,
        ctx: &EncodeCtx<'_>,
    ) -> NanoResult<Encoded> {
        let (m, n) = (t.rows, t.cols);
        let r = r.min(svd.rank());
        let mut l = vec![0f32; m * r];
        let mut rt = vec![0f32; r * n];
        for k in 0..r {
            let sq = svd.s[k].sqrt();
            for i in 0..m {
                l[i * r + k] = (svd.u[k * m + i] * sq) as f32;
            }
            for j in 0..n {
                rt[k * n + j] = (svd.vt[k * n + j] * sq) as f32;
            }
        }
        let mut params = json!({ "rows": m, "cols": n, "rank": r });
        let (payload, shared_refs) = match (&self.store, r) {
            (FactorStore::Codec { codec, bits }, 1..) => {
                let fctx = EncodeCtx { target_bits: *bits, ..*ctx };
                let (ls, rs) = ([m as u64, r as u64], [r as u64, n as u64]);
                let le = codec.encode(&TensorView::new("lowrank.l", &ls, &l)?, &fctx)?;
                let re = codec.encode(&TensorView::new("lowrank.r", &rs, &rt)?, &fctx)?;
                let mut payload = Vec::new();
                let mut refs = Vec::new();
                params["l"] = pack_child(&le, &mut payload, &mut refs);
                params["r"] = pack_child(&re, &mut payload, &mut refs);
                (payload, refs)
            }
            (store, _) => {
                let dt = if matches!(store, FactorStore::BF16) { DType::BF16 } else { DType::F16 };
                params["dtype"] = json!(dt.safetensors_name());
                let mut payload = from_f32_slice(dt, &l)?;
                payload.extend(from_f32_slice(dt, &rt)?);
                (payload, Vec::new())
            }
        };
        Ok(Encoded { codec: CODEC.into(), params, payload, shape: t.shape.to_vec(), shared_refs, correction: None })
    }
}

pub fn decode(e: &Encoded, shared: &SharedStore) -> NanoResult<Vec<f32>> {
    let (m, n) = rows_cols(&e.shape)?;
    let (pm, pn, r) = (param_u64(e, "rows")?, param_u64(e, "cols")?, param_u64(e, "rank")?);
    if (pm, pn) != (m as u64, n as u64) || r > m.min(n) as u64 {
        return Err(NanoError::Integrity(format!("lowrank: {pm}×{pn} rank {r} for shape {:?}", e.shape)));
    }
    let r = r as usize;
    let (l, rt) = if let Some(dt) = e.params.get("dtype").and_then(Value::as_str) {
        let dt = DType::from_safetensors(dt)?;
        let need = (m + n) * r * dt.size();
        if e.payload.len() != need || !matches!(dt, DType::F16 | DType::BF16 | DType::F32) {
            return Err(NanoError::Integrity(format!("lowrank: {} payload bytes, expected {need}", e.payload.len())));
        }
        let split = m * r * dt.size();
        (to_f32_vec(dt, &e.payload[..split])?, to_f32_vec(dt, &e.payload[split..])?)
    } else {
        let mut off = 0usize;
        let le = unpack_child(e.params.get("l"), &e.payload, &mut off, 0)?;
        let re = unpack_child(e.params.get("r"), &e.payload, &mut off, 0)?;
        if off != e.payload.len() || le.shape != [m as u64, r as u64] || re.shape != [r as u64, n as u64] {
            return Err(NanoError::Integrity("lowrank: factor descriptors do not match".into()));
        }
        (decode_any(&le, shared)?, decode_any(&re, shared)?)
    };
    let mut out = try_zeroed((m * n) as u64, "lowrank")?;
    let mut acc = vec![0f64; n];
    for i in 0..m {
        acc.iter_mut().for_each(|x| *x = 0.0);
        for k in 0..r {
            let c = f64::from(l[i * r + k]);
            if c != 0.0 {
                acc.iter_mut().zip(&rt[k * n..(k + 1) * n]).for_each(|(a, &b)| *a += c * f64::from(b));
            }
        }
        out[i * n..(i + 1) * n].iter_mut().zip(&acc).for_each(|(o, &a)| *o = a as f32);
    }
    Ok(out)
}

/// Serialise a nested `Encoded` (its payload — and its corrections' payloads, pre-order —
/// appended to `payload`) into a JSON descriptor that lives in the parent's params, so its
/// bytes are counted by the parent's `stored_bytes`.
pub(crate) fn pack_child(e: &Encoded, payload: &mut Vec<u8>, refs: &mut Vec<String>) -> Value {
    payload.extend_from_slice(&e.payload);
    for r in &e.shared_refs {
        if !refs.contains(r) {
            refs.push(r.clone());
        }
    }
    let corr = e.correction.as_ref().map_or(Value::Null, |c| pack_child(c, payload, refs));
    json!({ "codec": e.codec, "params": e.params, "shape": e.shape, "refs": e.shared_refs, "len": e.payload.len(), "corr": corr })
}

pub(crate) fn unpack_child(v: Option<&Value>, payload: &[u8], off: &mut usize, depth: usize) -> NanoResult<Encoded> {
    let bad = |what: &str| NanoError::Integrity(format!("lowrank: bad factor descriptor ({what})"));
    if depth > MAX_DEPTH {
        return Err(bad("too deep"));
    }
    let v = v.ok_or_else(|| bad("missing"))?;
    let codec = v.get("codec").and_then(Value::as_str).ok_or_else(|| bad("codec"))?.to_string();
    let params = v.get("params").cloned().ok_or_else(|| bad("params"))?;
    let shape: Vec<u64> =
        serde_json::from_value(v.get("shape").cloned().unwrap_or(Value::Null)).map_err(|_| bad("shape"))?;
    let shared_refs: Vec<String> =
        serde_json::from_value(v.get("refs").cloned().unwrap_or(Value::Array(Vec::new()))).map_err(|_| bad("refs"))?;
    let len = v.get("len").and_then(Value::as_u64).ok_or_else(|| bad("len"))?;
    let end = (*off as u64).checked_add(len).filter(|&e| e <= payload.len() as u64).ok_or_else(|| bad("length"))?;
    let bytes = payload[*off..end as usize].to_vec();
    *off = end as usize;
    let correction = match v.get("corr") {
        None | Some(Value::Null) => None,
        Some(c) => Some(Box::new(unpack_child(Some(c), payload, off, depth + 1)?)),
    };
    Ok(Encoded { codec, params, payload: bytes, shape, shared_refs, correction })
}

/// Attach `c` at the end of `e`'s correction chain (decode adds every link).
pub fn append_correction(e: &mut Encoded, c: Encoded) {
    let mut cur = e;
    while cur.correction.is_some() {
        cur = cur.correction.as_mut().map(Box::as_mut).expect("checked is_some");
    }
    cur.correction = Some(Box::new(c));
}

/// `decode = base + correction(W − base)`: encode with `base`, decode it, and encode the
/// residual with `correction` as [`Encoded::correction`]. Works with **any** pair of codecs
/// that `crate::decode` can read (the base must be decodable to compute the residual).
pub struct Residual {
    pub base: Box<dyn TensorCodec>,
    pub correction: Box<dyn TensorCodec>,
    /// Bits per weight offered to the base; the correction gets what is left of
    /// `EncodeCtx::target_bits` after the base's **true** size.
    pub base_bits: f32,
}

impl std::fmt::Debug for Residual {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.id())
    }
}

impl TensorCodec for Residual {
    fn id(&self) -> String {
        format!("res[{}+{}]", self.base.id(), self.correction.id())
    }

    fn encode(&self, t: &TensorView<'_>, ctx: &EncodeCtx<'_>) -> NanoResult<Encoded> {
        let mut enc = self.base.encode(t, &EncodeCtx { target_bits: self.base_bits, ..*ctx })?;
        let empty = SharedStore::default();
        let base_hat = decode_any(&enc, ctx.shared.unwrap_or(&empty))?;
        let resid: Vec<f32> = t.data.iter().zip(&base_hat).map(|(w, b)| w - b).collect();
        let left = (f64::from(ctx.target_bits) - enc.bits_per_weight()).max(0.0) as f32;
        let name = format!("{}.residual", t.name);
        let view = TensorView { name: &name, data: &resid, ..*t };
        let corr = self.correction.encode(&view, &EncodeCtx { target_bits: left, ..*ctx })?;
        append_correction(&mut enc, corr);
        Ok(enc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::Rng;
    use crate::metrics::compare;
    use crate::raw::Raw;
    use crate::sparse::{Budget, Score, Sparse};

    fn low_rank_plus_noise(m: usize, n: usize, r: usize, noise: f64, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        let x: Vec<f64> = (0..m * r).map(|_| rng.normal()).collect();
        let y: Vec<f64> = (0..r * n).map(|_| rng.normal()).collect();
        (0..m * n)
            .map(|p| {
                let (i, j) = (p / n, p % n);
                ((0..r).map(|k| x[i * r + k] * y[k * n + j]).sum::<f64>() + noise * rng.normal()) as f32
            })
            .collect()
    }

    #[test]
    fn fixed_rank_reconstructs_known_low_rank_matrix() {
        let (m, n) = (48, 32);
        let w = low_rank_plus_noise(m, n, 4, 0.0, 1);
        let shape = [m as u64, n as u64];
        let t = TensorView::new("w", &shape, &w).unwrap();
        let e = LowRank::new(RankRule::Fixed(4), FactorStore::F16).encode(&t, &EncodeCtx::default()).unwrap();
        let back = decode_any(&e, &SharedStore::default()).unwrap();
        // f16 factors: ~1e-3 relative, not exact.
        assert!(compare(&w, &back, n, None).rel_fro < 2e-3);
        assert_eq!(e.payload.len(), 2 * 4 * (m + n));
        let e = LowRank::new(RankRule::Energy(0.999_999), FactorStore::F16).encode(&t, &EncodeCtx::default()).unwrap();
        assert_eq!(param_u64(&e, "rank").unwrap(), 4, "energy rule finds the true rank");
    }

    #[test]
    fn target_bits_rank_fits_the_budget() {
        let (m, n) = (64, 96);
        let w = low_rank_plus_noise(m, n, 10, 0.1, 2);
        let shape = [m as u64, n as u64];
        let t = TensorView::new("w", &shape, &w).unwrap();
        for bits in [0.5f32, 2.0, 4.0] {
            let e = LowRank::new(RankRule::TargetBits, FactorStore::F16)
                .encode(&t, &EncodeCtx { target_bits: bits, ..Default::default() })
                .unwrap();
            assert!(e.bits_per_weight() <= f64::from(bits), "{} > {bits}", e.bits_per_weight());
            // …and is not wastefully small: one more rank would not fit.
            let r = param_u64(&e, "rank").unwrap() as f64;
            assert!(e.bits_per_weight() + 16.0 * (m + n) as f64 / (m * n) as f64 > f64::from(bits) || r >= 64.0);
        }
    }

    #[test]
    fn factors_through_another_codec_round_trip() {
        let (m, n) = (40, 30);
        let w = low_rank_plus_noise(m, n, 3, 0.0, 3);
        let shape = [m as u64, n as u64];
        let t = TensorView::new("w", &shape, &w).unwrap();
        let lr = LowRank::new(
            RankRule::Fixed(3),
            FactorStore::Codec { codec: Box::new(Raw { dtype: DType::F32 }), bits: 32.0 },
        );
        let e = lr.encode(&t, &EncodeCtx::default()).unwrap();
        let back = decode_any(&e, &SharedStore::default()).unwrap();
        assert!(compare(&w, &back, n, None).rel_fro < 1e-5);
        // Corrupt descriptor length → integrity error, not a panic.
        let mut bad = e.clone();
        bad.params["l"]["len"] = json!(1u64 << 40);
        assert!(matches!(decode_any(&bad, &SharedStore::default()), Err(NanoError::Integrity(_))));
    }

    #[test]
    fn residual_decodes_to_base_plus_correction() {
        let (m, n) = (32, 24);
        let w = low_rank_plus_noise(m, n, 3, 0.3, 4);
        let shape = [m as u64, n as u64];
        let t = TensorView::new("w", &shape, &w).unwrap();
        let ctx = EncodeCtx { target_bits: 64.0, ..Default::default() };
        let res = Residual {
            base: Box::new(LowRank::new(RankRule::Fixed(3), FactorStore::F16)),
            correction: Box::new(Sparse { budget: Budget::Count(50), score: Score::Magnitude }),
            base_bits: 8.0,
        };
        let e = res.encode(&t, &ctx).unwrap();
        let shared = SharedStore::default();
        let mut base_only = e.clone();
        base_only.correction = None;
        let b = decode_any(&base_only, &shared).unwrap();
        let c = decode_any(e.correction.as_ref().unwrap(), &shared).unwrap();
        let full = decode_any(&e, &shared).unwrap();
        for i in 0..w.len() {
            assert_eq!(full[i], b[i] + c[i]);
        }
        assert!(compare(&w, &full, n, None).rel_fro < compare(&w, &b, n, None).rel_fro);
        assert_eq!(e.stored_bytes(), base_only.stored_bytes() + e.correction.as_ref().unwrap().stored_bytes());
        // Nesting appends to the chain: lowrank + sparse + raw-f32 residual is exact (to f32).
        let nested = Residual { base: Box::new(res), correction: Box::new(Raw { dtype: DType::F32 }), base_bits: 64.0 };
        let e2 = nested.encode(&t, &ctx).unwrap();
        assert!(e2.correction.as_ref().unwrap().correction.is_some());
        assert!(compare(&w, &decode_any(&e2, &shared).unwrap(), n, None).rel_fro < 1e-6);
    }
}
