//! Vector quantization codecs (ТЗ-3 §11.3 Neural Vector Storage): `vq`, `pq`, `rvq`, `aq`.
//!
//! A weight matrix `[rows, cols]` is cut into `d`-dimensional sub-vectors **along the input
//! dimension** (row `r`, block `b` covers columns `b·d … b·d+d−1`). Every sub-vector is
//! replaced by a `k`-bit index into a codebook of `2^k` codewords (or, for `rvq`/`aq`, by `M`
//! indices whose codewords are summed). Index cost is `M·k/d` bits per weight; scales and
//! codebooks are counted on top of that — the payload holds them, so
//! [`Encoded::bits_per_weight`] is the true size.
//!
//! Why these choices:
//! - **Pre-normalization** ([`ScaleMode`]): rows of an LLM weight matrix differ in norm by an
//!   order of magnitude; one codebook cannot serve all of them without per-row (or per-group)
//!   scales. Scales are the RMS of the row/group, stored as f16 and applied after the gather.
//! - **Weighted k-means**: each coordinate's distortion weight is `importance[col] · scale²`,
//!   so training minimizes the error of the original weights as seen by the layer output
//!   (`Σ_j E[x_j²] ΔW_ij²`, the diagonal-Hessian proxy of TD-047) rather than the normalized
//!   error. Without calibration the importance is 1 and the objective is plain MSE.
//! - **Families** share one stored layout and one decoder — a vector is `Σ_m C[p][m][i_m]`:
//!   `vq` (`P = M = 1`), `pq` (`P` sub-spaces = contiguous column ranges, each with its own
//!   codebook), `rvq` and `aq` (`M` summed codewords; they differ only in how codebooks and
//!   codes are found, see [`multi`]).
//! - **Shared codebooks**: a codebook trained on all tensors of one role (e.g. every
//!   `mlp.down_proj`) is stored once in [`SharedStore`]; tensors reference it through
//!   [`Encoded::shared_refs`] and their own payload holds only scales and indices.
//! - **Padding**: when `cols % d ≠ 0` the last block is padded with zeros of weight 0; the
//!   padded indices are stored (and therefore counted in the size) and discarded on decode.
//!
//! Payload layout: `scales (f16) | own codebooks (f16, P·M·2^k·d; absent when shared) |
//! indices (k-bit packed, LSB first, order row → block → stage)`.
//!
//! Training runs on a seeded random sample of at most [`VqConfig::max_train`] sub-vectors
//! (per sub-space); the final assignment always covers every sub-vector. Everything is
//! deterministic for a given seed, independent of the thread count.

mod kmeans;
mod lut;
mod multi;
mod util;

pub use lut::lut_matvec;

use crate::{Calibration, EncodeCtx, Encoded, SharedBlob, SharedStore, TensorCodec, TensorView};
use kmeans::{KmeansCfg, Vectors, kmeans, nearest};
use multi::{MAX_D, MAX_M, Search, encode_all, train_aq, train_rvq};
use nano_core::{NanoError, NanoResult};
use util::{Rng, pack_codes, par_items, push_f16, read_f16, round_f16, sample_indices, unpack_codes};

pub const CODEC_VQ: &str = "vq";
pub const CODEC_PQ: &str = "pq";
pub const CODEC_RVQ: &str = "rvq";
pub const CODEC_AQ: &str = "aq";
/// [`SharedBlob::kind`] of a shared codebook.
pub const SHARED_KIND: &str = "vq-codebook";

/// `true` for the codec names [`decode`] handles.
pub fn is_vq_codec(name: &str) -> bool {
    matches!(name, CODEC_VQ | CODEC_PQ | CODEC_RVQ | CODEC_AQ)
}

/// Upper bound on `k` (bits per index, `2^k` codewords).
pub const MAX_BITS: u32 = 16;

/// Which vector quantizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// One codebook for the whole tensor.
    Vq,
    /// `subspaces` contiguous column ranges, each with its own codebook.
    Pq { subspaces: usize },
    /// `stages` codebooks trained and searched greedily on the residual.
    Rvq { stages: usize },
    /// `codebooks` jointly trained additive codebooks, encoded by beam search of width `beam`.
    Aq { codebooks: usize, beam: usize },
}

impl Family {
    pub fn codec(&self) -> &'static str {
        match self {
            Family::Vq => CODEC_VQ,
            Family::Pq { .. } => CODEC_PQ,
            Family::Rvq { .. } => CODEC_RVQ,
            Family::Aq { .. } => CODEC_AQ,
        }
    }

    /// Codewords summed per vector (`M`).
    pub fn stages(&self) -> usize {
        match *self {
            Family::Vq | Family::Pq { .. } => 1,
            Family::Rvq { stages } => stages,
            Family::Aq { codebooks, .. } => codebooks,
        }
    }

    /// Column sub-spaces with separate codebooks (`P`).
    pub fn subspaces(&self) -> usize {
        match *self {
            Family::Pq { subspaces } => subspaces,
            _ => 1,
        }
    }
}

/// Pre-normalization before quantization. Scales are the RMS of the row / group, as f16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleMode {
    /// Quantize raw values (one codebook must cover every row's magnitude).
    None,
    /// One scale per row (2 bytes per row).
    Row,
    /// One scale per `g` consecutive columns of a row. Keep `g` a multiple of `d` if the
    /// tensor is to be used with [`lut_matvec`].
    Group(usize),
}

/// Configuration of a vector-quantization codec.
#[derive(Debug, Clone, PartialEq)]
pub struct VqConfig {
    pub family: Family,
    /// Sub-vector dimension `d` (1–16; 2–8 is the useful range).
    pub dim: usize,
    /// Bits per index `k`; the codebook has `2^k` codewords.
    pub bits: u32,
    pub scale: ScaleMode,
    /// Lloyd iterations per k-means.
    pub max_iters: usize,
    /// Early stop when an iteration improves the distortion by less than this fraction.
    pub tol: f64,
    /// Training sample cap (sub-vectors per codebook). Training cost is ∝ `max_train · 2^k · d`.
    pub max_train: usize,
    /// AQ: alternating codebook-update / re-encode rounds after the RVQ initialization.
    pub aq_iters: usize,
    /// Use the codebook stored under this id in [`EncodeCtx::shared`] instead of training one.
    pub shared: Option<String>,
}

impl VqConfig {
    /// Defaults: per-row scales, 25 Lloyd iterations, tolerance 1e-4, 64 Ki training vectors.
    pub fn new(family: Family, dim: usize, bits: u32) -> Self {
        Self {
            family,
            dim,
            bits,
            scale: ScaleMode::Row,
            max_iters: 25,
            tol: 1e-4,
            max_train: 1 << 16,
            aq_iters: 4,
            shared: None,
        }
    }

    pub fn with_scale(mut self, scale: ScaleMode) -> Self {
        self.scale = scale;
        self
    }

    pub fn with_shared(mut self, id: impl Into<String>) -> Self {
        self.shared = Some(id.into());
        self
    }

    /// Index bits per weight, `M·k/d` (before padding, scales and codebooks).
    pub fn index_bits_per_weight(&self) -> f64 {
        (self.family.stages() as f64 * f64::from(self.bits)) / self.dim as f64
    }

    fn validate(&self) -> NanoResult<()> {
        let bad = |m: String| Err(NanoError::InvalidInput(format!("vq config: {m}")));
        if !(1..=MAX_D).contains(&self.dim) {
            return bad(format!("dim {} not in 1..={MAX_D}", self.dim));
        }
        if !(1..=MAX_BITS).contains(&self.bits) {
            return bad(format!("bits {} not in 1..={MAX_BITS}", self.bits));
        }
        if !(1..=MAX_M).contains(&self.family.stages()) {
            return bad(format!("stages {} not in 1..={MAX_M}", self.family.stages()));
        }
        if self.family.subspaces() == 0 || self.family.subspaces() > u16::MAX as usize {
            return bad("subspaces must be ≥ 1".into());
        }
        if let Family::Aq { beam, .. } = self.family
            && beam == 0
        {
            return bad("beam must be ≥ 1".into());
        }
        if self.scale == ScaleMode::Group(0) {
            return bad("group size must be ≥ 1".into());
        }
        if self.max_train == 0 {
            return bad("max_train must be ≥ 1".into());
        }
        Ok(())
    }

    fn kc(&self) -> usize {
        1usize << self.bits
    }

    fn kmeans_cfg(&self) -> KmeansCfg {
        KmeansCfg { max_iters: self.max_iters, tol: self.tol }
    }
}

/// A configured VQ-family codec.
#[derive(Debug, Clone)]
pub struct VqCodec {
    pub cfg: VqConfig,
}

impl VqCodec {
    pub fn new(cfg: VqConfig) -> Self {
        Self { cfg }
    }
}

fn scale_tag(s: ScaleMode) -> String {
    match s {
        ScaleMode::None => "noscale".into(),
        ScaleMode::Row => "row".into(),
        ScaleMode::Group(g) => format!("g{g}"),
    }
}

impl TensorCodec for VqCodec {
    fn id(&self) -> String {
        let c = &self.cfg;
        let fam = match c.family {
            Family::Vq => "vq".to_string(),
            Family::Pq { subspaces } => format!("pq{subspaces}"),
            Family::Rvq { stages } => format!("rvq{stages}"),
            Family::Aq { codebooks, beam } => format!("aq{codebooks}-b{beam}"),
        };
        let mut id = format!("{fam}-d{}-k{}-{}", c.dim, c.bits, scale_tag(c.scale));
        if let Some(s) = &c.shared {
            id.push_str("-shared:");
            id.push_str(s);
        }
        id
    }

    fn encode(&self, t: &TensorView<'_>, ctx: &EncodeCtx<'_>) -> NanoResult<Encoded> {
        let cfg = &self.cfg;
        cfg.validate()?;
        let prep = prepare(t, &ctx.calibration, cfg)?;
        let (books, own) = match &cfg.shared {
            Some(id) => {
                let blob = ctx.shared.and_then(|s| s.blobs.get(id)).ok_or_else(|| {
                    NanoError::InvalidInput(format!("vq: shared codebook {id:?} is not in the store"))
                })?;
                (
                    shared_books(
                        blob,
                        cfg.family.codec(),
                        cfg.dim,
                        cfg.bits,
                        cfg.family.stages(),
                        cfg.family.subspaces(),
                    )?,
                    false,
                )
            }
            None => {
                let sub = prep.vector_subspaces(cfg.family.subspaces());
                (train_books(&prep.x, &prep.w, sub.as_deref(), cfg, ctx.seed)?, true)
            }
        };
        let codes = encode_codes(&prep, &books, cfg);
        let mut payload = Vec::new();
        push_f16(&mut payload, &prep.scales);
        if own {
            push_f16(&mut payload, &books);
        }
        pack_codes(&codes, cfg.bits, &mut payload);
        let mut params = serde_json::json!({
            "d": cfg.dim,
            "k": cfg.bits,
            "m": cfg.family.stages(),
            "p": cfg.family.subspaces(),
            "rows": prep.rows,
            "cols": prep.cols,
            "scale": match cfg.scale { ScaleMode::None => "none", ScaleMode::Row => "row", ScaleMode::Group(_) => "group" },
        });
        if let ScaleMode::Group(g) = cfg.scale {
            params["group"] = g.into();
        }
        let mut shared_refs = Vec::new();
        if let Some(id) = &cfg.shared {
            params["shared"] = id.clone().into();
            shared_refs.push(id.clone());
        }
        Ok(Encoded {
            codec: cfg.family.codec().into(),
            params,
            payload,
            shape: t.shape.to_vec(),
            shared_refs,
            correction: None,
        })
    }
}

/// A tensor cut into normalized, weighted sub-vectors.
struct Prepared {
    rows: usize,
    cols: usize,
    /// Blocks per row, `ceil(cols / d)`.
    nb: usize,
    d: usize,
    /// f16-rounded scales (empty for [`ScaleMode::None`]).
    scales: Vec<f32>,
    x: Vec<f32>,
    w: Vec<f32>,
}

impl Prepared {
    /// Sub-space tag per vector (`None` when there is a single sub-space).
    fn vector_subspaces(&self, p: usize) -> Option<Vec<u16>> {
        (p > 1).then(|| (0..self.rows * self.nb).map(|i| subspace_of(i % self.nb, self.nb, p) as u16).collect())
    }
}

/// Sub-space of block `b` out of `nb` for `p` sub-spaces: equal contiguous column ranges.
fn subspace_of(b: usize, nb: usize, p: usize) -> usize {
    b * p / nb
}

fn groups_per_row(scale: ScaleMode, cols: usize) -> usize {
    match scale {
        ScaleMode::None => 0,
        ScaleMode::Row => 1,
        ScaleMode::Group(g) => cols.div_ceil(g),
    }
}

fn group_width(scale: ScaleMode, cols: usize) -> usize {
    match scale {
        ScaleMode::Group(g) => g,
        _ => cols.max(1),
    }
}

fn prepare(t: &TensorView<'_>, cal: &Calibration<'_>, cfg: &VqConfig) -> NanoResult<Prepared> {
    let (rows, cols, d) = (t.rows, t.cols, cfg.dim);
    if rows == 0 || cols == 0 {
        return Err(NanoError::InvalidInput(format!("{}: empty tensor", t.name)));
    }
    if t.data.iter().any(|v| !v.is_finite()) {
        return Err(NanoError::InvalidInput(format!("{}: non-finite weight", t.name)));
    }
    let imp = match cal.importance {
        Some(imp) if imp.len() != cols => {
            return Err(NanoError::InvalidInput(format!(
                "{}: importance has {} values, cols {cols}",
                t.name,
                imp.len()
            )));
        }
        Some(imp) if imp.iter().any(|v| !v.is_finite() || *v < 0.0) => {
            return Err(NanoError::InvalidInput(format!("{}: importance must be finite and ≥ 0", t.name)));
        }
        other => other,
    };
    let nb = cols.div_ceil(d);
    if cfg.family.subspaces() > nb {
        return Err(NanoError::InvalidInput(format!(
            "{}: {} sub-spaces > {nb} blocks",
            t.name,
            cfg.family.subspaces()
        )));
    }
    let ng = groups_per_row(cfg.scale, cols);
    let gw = group_width(cfg.scale, cols);
    let mut scales = Vec::with_capacity(rows * ng);
    for r in 0..rows {
        let row = t.row(r);
        for g in 0..ng {
            let seg = &row[g * gw..((g + 1) * gw).min(cols)];
            let ms = seg.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / seg.len() as f64;
            let s = round_f16(ms.sqrt() as f32);
            // A zero (or f16-underflowing) group stays unscaled; its values are ~0 anyway.
            scales.push(if s > 0.0 && s.is_finite() { s } else { 1.0 });
        }
    }
    let n = rows * nb;
    let mut x = vec![0f32; n * d];
    let mut w = vec![0f32; n * d];
    for r in 0..rows {
        let row = t.row(r);
        let base = r * nb * d;
        for (j, &v) in row.iter().enumerate() {
            let s = if ng == 0 { 1.0 } else { scales[r * ng + j / gw] };
            x[base + j] = v / s;
            w[base + j] = imp.map_or(1.0, |imp| imp[j]) * s * s;
        }
    }
    Ok(Prepared { rows, cols, nb, d, scales, x, w })
}

/// Train `P·M` codebooks (`P × M × K × d`, f16-rounded) from weighted vectors `x`/`w`.
fn train_books(x: &[f32], w: &[f32], sub: Option<&[u16]>, cfg: &VqConfig, seed: u64) -> NanoResult<Vec<f32>> {
    let d = cfg.dim;
    let kc = cfg.kc();
    let mm = cfg.family.stages();
    let p = cfg.family.subspaces();
    let n = x.len() / d;
    let mut books = Vec::with_capacity(p * mm * kc * d);
    for sp in 0..p {
        let members: Vec<usize> = match sub {
            Some(s) => (0..n).filter(|&i| s[i] as usize == sp).collect(),
            None => (0..n).collect(),
        };
        if members.is_empty() {
            return Err(NanoError::InvalidInput(format!("vq: sub-space {sp} has no vectors")));
        }
        let mut rng = Rng::derive(seed, 0x5350, sp as u64);
        let pick = sample_indices(members.len(), cfg.max_train, &mut rng);
        let mut sx = Vec::with_capacity(pick.len() * d);
        let mut sw = Vec::with_capacity(pick.len() * d);
        for &k in &pick {
            let i = members[k];
            sx.extend_from_slice(&x[i * d..(i + 1) * d]);
            sw.extend_from_slice(&w[i * d..(i + 1) * d]);
        }
        let v = Vectors { d, x: &sx, w: &sw };
        let sub_seed = seed ^ (sp as u64).wrapping_mul(0x9e37_79b9);
        let b = match cfg.family {
            Family::Vq | Family::Pq { .. } => {
                let (mut cb, _) = kmeans(v, kc, cfg.kmeans_cfg(), &mut rng);
                cb.iter_mut().for_each(|c| *c = round_f16(*c));
                cb
            }
            Family::Rvq { stages } => train_rvq(v, stages, kc, cfg.kmeans_cfg(), sub_seed),
            Family::Aq { codebooks, beam } => {
                train_aq(v, codebooks, kc, beam, cfg.aq_iters, cfg.kmeans_cfg(), sub_seed)
            }
        };
        books.extend_from_slice(&b);
    }
    Ok(books)
}

/// Codes for every vector (`n × M`) against fixed (f16-rounded) books.
fn encode_codes(prep: &Prepared, books: &[f32], cfg: &VqConfig) -> Vec<u32> {
    let d = prep.d;
    let kc = cfg.kc();
    let n = prep.rows * prep.nb;
    let v = Vectors { d, x: &prep.x, w: &prep.w };
    match cfg.family {
        Family::Vq | Family::Pq { .. } => {
            let p = cfg.family.subspaces();
            let nb = prep.nb;
            let mut codes = vec![0u32; n];
            par_items(&mut codes, 1, |first, chunk| {
                for (k, c) in chunk.iter_mut().enumerate() {
                    let i = first + k;
                    let sp = subspace_of(i % nb, nb, p);
                    let (x, w) = v.get(i);
                    *c = nearest(x, w, &books[sp * kc * d..(sp + 1) * kc * d]).0;
                }
            });
            codes
        }
        Family::Rvq { stages } => {
            let mut codes = vec![0u32; n * stages];
            encode_all(v, books, stages, kc, Search::Greedy, false, &mut codes);
            codes
        }
        Family::Aq { codebooks, beam } => {
            let mut codes = vec![0u32; n * codebooks];
            encode_all(v, books, codebooks, kc, Search::Beam(beam), false, &mut codes);
            codes
        }
    }
}

/// Validate a shared blob against the expected geometry and return its codebooks.
fn shared_books(blob: &SharedBlob, codec: &str, d: usize, k: u32, m: usize, p: usize) -> NanoResult<Vec<f32>> {
    let get = |key: &str| blob.params.get(key).and_then(serde_json::Value::as_u64);
    let fam = blob.params.get("family").and_then(serde_json::Value::as_str);
    if blob.kind != SHARED_KIND
        || fam != Some(codec)
        || get("d") != Some(d as u64)
        || get("k") != Some(u64::from(k))
        || get("m") != Some(m as u64)
        || get("p") != Some(p as u64)
    {
        return Err(NanoError::Integrity(format!(
            "shared codebook ({}, {}) does not match {codec} d={d} k={k} m={m} p={p}",
            blob.kind, blob.params
        )));
    }
    let len = p * m * (1usize << k) * d;
    if blob.data.len() != len * 2 {
        return Err(NanoError::Integrity(format!(
            "shared codebook has {} bytes, expected {}",
            blob.data.len(),
            len * 2
        )));
    }
    let books = read_f16(&blob.data);
    if books.iter().any(|v| !v.is_finite()) {
        return Err(NanoError::Integrity("shared codebook has non-finite values".into()));
    }
    Ok(books)
}

// ---------------------------------------------------------------------------------------
// Shared codebooks
// ---------------------------------------------------------------------------------------

/// Accumulates a training sample from many tensors (one at a time, so a whole role across
/// layers never has to be in memory) and trains one codebook set for all of them.
#[derive(Debug)]
pub struct SharedTrainer {
    cfg: VqConfig,
    seed: u64,
    per_tensor: usize,
    tensors: usize,
    x: Vec<f32>,
    w: Vec<f32>,
    sub: Vec<u16>,
}

impl SharedTrainer {
    /// `expected_tensors` splits [`VqConfig::max_train`] evenly between the tensors.
    pub fn new(cfg: VqConfig, seed: u64, expected_tensors: usize) -> NanoResult<Self> {
        cfg.validate()?;
        let per_tensor = (cfg.max_train / expected_tensors.max(1)).max(1);
        Ok(Self { cfg, seed, per_tensor, tensors: 0, x: Vec::new(), w: Vec::new(), sub: Vec::new() })
    }

    /// Add a random sample of `t`'s normalized sub-vectors.
    pub fn add(&mut self, t: &TensorView<'_>, cal: &Calibration<'_>) -> NanoResult<()> {
        let prep = prepare(t, cal, &self.cfg)?;
        let d = self.cfg.dim;
        let n = prep.rows * prep.nb;
        let p = self.cfg.family.subspaces();
        let mut rng = Rng::derive(self.seed, 0x5348, self.tensors as u64);
        // Sample per sub-space so every sub-space gets its share.
        let per_sub = (self.per_tensor / p).max(1);
        for sp in 0..p {
            let members: Vec<usize> = (0..n).filter(|&i| subspace_of(i % prep.nb, prep.nb, p) == sp).collect();
            for k in sample_indices(members.len(), per_sub, &mut rng) {
                let i = members[k];
                self.x.extend_from_slice(&prep.x[i * d..(i + 1) * d]);
                self.w.extend_from_slice(&prep.w[i * d..(i + 1) * d]);
                self.sub.push(sp as u16);
            }
        }
        self.tensors += 1;
        Ok(())
    }

    /// Train and package the codebooks as a [`SharedBlob`] of kind [`SHARED_KIND`].
    pub fn finish(self) -> NanoResult<SharedBlob> {
        if self.tensors == 0 {
            return Err(NanoError::InvalidInput("shared codebook: no tensors added".into()));
        }
        let mut cfg = self.cfg.clone();
        // The sample is already capped per tensor; train on all of it.
        cfg.max_train = self.sub.len().max(1);
        let p = cfg.family.subspaces();
        let books = train_books(&self.x, &self.w, (p > 1).then_some(&self.sub[..]), &cfg, self.seed)?;
        let mut data = Vec::with_capacity(books.len() * 2);
        push_f16(&mut data, &books);
        Ok(SharedBlob {
            kind: SHARED_KIND.into(),
            params: serde_json::json!({
                "family": cfg.family.codec(),
                "d": cfg.dim,
                "k": cfg.bits,
                "m": cfg.family.stages(),
                "p": p,
                "tensors": self.tensors,
            }),
            data,
        })
    }
}

/// Train one codebook set on several tensors of the same role (see [`SharedTrainer`]).
pub fn train_shared(tensors: &[TensorView<'_>], cfg: &VqConfig, seed: u64) -> NanoResult<SharedBlob> {
    let mut cfg = cfg.clone();
    cfg.shared = None;
    let mut tr = SharedTrainer::new(cfg, seed, tensors.len())?;
    for t in tensors {
        tr.add(t, &Calibration::default())?;
    }
    tr.finish()
}

/// Bytes a shared blob adds to the model, counted the same way as [`SharedStore::total_bytes`].
pub fn shared_blob_bytes(blob: &SharedBlob) -> u64 {
    blob.data.len() as u64 + blob.params.to_string().len() as u64
}

// ---------------------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------------------

/// A validated, unpacked VQ-family tensor: what a runtime keeps in memory to decode it or to
/// multiply by it without expanding the weights ([`VqMatrix::lut_matvec`]).
#[derive(Debug, Clone)]
pub struct VqMatrix {
    pub(crate) d: usize,
    pub(crate) kc: usize,
    pub(crate) m: usize,
    pub(crate) p: usize,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) nb: usize,
    pub(crate) scale: ScaleMode,
    pub(crate) scales: Vec<f32>,
    /// `P × M × K × d`.
    pub(crate) books: Vec<f32>,
    /// `rows × nb × M`.
    pub(crate) codes: Vec<u32>,
}

impl VqMatrix {
    /// Validate and unpack an encoded tensor (`Integrity` error on any inconsistency).
    pub fn parse(e: &Encoded, shared: &SharedStore) -> NanoResult<Self> {
        parse(e, shared)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub(crate) fn subspace(&self, b: usize) -> usize {
        subspace_of(b, self.nb, self.p)
    }

    pub(crate) fn codeword(&self, sp: usize, m: usize, c: u32) -> &[f32] {
        let at = ((sp * self.m + m) * self.kc + c as usize) * self.d;
        &self.books[at..at + self.d]
    }

    /// Sub-vector dimension `d`.
    pub fn dim(&self) -> usize {
        self.d
    }

    /// Bits per index `k`.
    pub fn bits(&self) -> u32 {
        self.kc.trailing_zeros()
    }

    /// Codewords summed per vector `M`.
    pub fn stages(&self) -> usize {
        self.m
    }

    /// Column sub-spaces `P`.
    pub fn subspaces(&self) -> usize {
        self.p
    }

    pub fn scale_mode(&self) -> ScaleMode {
        self.scale
    }

    /// Scales, row-major `rows × groups` (empty for [`ScaleMode::None`]); f32 values of the
    /// stored f16.
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// Codebooks, `P × M × 2^k × d`; f32 values of the stored f16.
    pub fn books(&self) -> &[f32] {
        &self.books
    }

    /// Codes, row-major `rows × blocks × M`.
    pub fn codes(&self) -> &[u32] {
        &self.codes
    }

    /// Scale of element `(r, col)`.
    pub(crate) fn scale_at(&self, r: usize, col: usize) -> f32 {
        let ng = groups_per_row(self.scale, self.cols);
        if ng == 0 { 1.0 } else { self.scales[r * ng + col / group_width(self.scale, self.cols)] }
    }
}

fn parse(e: &Encoded, shared: &SharedStore) -> NanoResult<VqMatrix> {
    let bad = |m: String| NanoError::Integrity(format!("{}: {m}", e.codec));
    if !is_vq_codec(&e.codec) {
        return Err(bad("not a VQ codec".into()));
    }
    let p64 = |k: &str| crate::param_u64(e, k);
    let (d, k, m, p) = (p64("d")?, p64("k")?, p64("m")?, p64("p")?);
    let (rows, cols) = (p64("rows")?, p64("cols")?);
    if !(1..=MAX_D as u64).contains(&d) || !(1..=u64::from(MAX_BITS)).contains(&k) || !(1..=MAX_M as u64).contains(&m) {
        return Err(bad(format!("d={d} k={k} m={m} out of range")));
    }
    if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(e.numel()) {
        return Err(bad(format!("{rows}×{cols} does not match shape {:?}", e.shape)));
    }
    let (d, k, m) = (d as usize, k as u32, m as usize);
    let rows = usize::try_from(rows).map_err(|_| bad("rows too large".into()))?;
    let cols = usize::try_from(cols).map_err(|_| bad("cols too large".into()))?;
    let nb = cols.div_ceil(d);
    if p == 0 || p > nb as u64 {
        return Err(bad(format!("p={p} with {nb} blocks")));
    }
    let p = p as usize;
    let fam_ok = match e.codec.as_str() {
        CODEC_VQ => m == 1 && p == 1,
        CODEC_PQ => m == 1,
        _ => p == 1,
    };
    if !fam_ok {
        return Err(bad(format!("m={m} p={p} invalid for this codec")));
    }
    let scale = match e.params.get("scale").and_then(serde_json::Value::as_str) {
        Some("none") => ScaleMode::None,
        Some("row") => ScaleMode::Row,
        Some("group") => match p64("group")? {
            0 => return Err(bad("group 0".into())),
            g => ScaleMode::Group(usize::try_from(g).map_err(|_| bad("group too large".into()))?),
        },
        other => return Err(bad(format!("scale {other:?}"))),
    };
    let kc = 1usize << k;
    let n_scales = rows.checked_mul(groups_per_row(scale, cols)).ok_or_else(|| bad("overflow".into()))?;
    let book_len = p * m * kc * d;
    let shared_id = e.params.get("shared").and_then(serde_json::Value::as_str);
    let own_book = if shared_id.is_some() { 0 } else { book_len };
    let n_codes = rows.checked_mul(nb).and_then(|v| v.checked_mul(m)).ok_or_else(|| bad("overflow".into()))?;
    let code_bytes = n_codes.checked_mul(k as usize).ok_or_else(|| bad("overflow".into()))?.div_ceil(8);
    let expect = n_scales
        .checked_mul(2)
        .and_then(|v| v.checked_add(own_book * 2))
        .and_then(|v| v.checked_add(code_bytes))
        .ok_or_else(|| bad("overflow".into()))?;
    if e.payload.len() != expect {
        return Err(bad(format!("payload {} bytes, expected {expect}", e.payload.len())));
    }
    let scales = read_f16(&e.payload[..n_scales * 2]);
    if scales.iter().any(|s| !s.is_finite()) {
        return Err(bad("non-finite scale".into()));
    }
    let mut at = n_scales * 2;
    let books = match shared_id {
        Some(id) => {
            if !e.shared_refs.iter().any(|r| r == id) {
                return Err(bad(format!("shared codebook {id:?} missing from shared_refs")));
            }
            let blob = shared.blobs.get(id).ok_or_else(|| bad(format!("shared codebook {id:?} not in the store")))?;
            shared_books(blob, &e.codec, d, k, m, p)?
        }
        None => {
            let b = read_f16(&e.payload[at..at + book_len * 2]);
            at += book_len * 2;
            if b.iter().any(|v| !v.is_finite()) {
                return Err(bad("non-finite codeword".into()));
            }
            b
        }
    };
    let codes = unpack_codes(&e.payload[at..], k, n_codes);
    Ok(VqMatrix { d, kc, m, p, rows, cols, nb, scale, scales, books, codes })
}

/// Decode any of `vq`, `pq`, `rvq`, `aq` to row-major f32.
pub fn decode(e: &Encoded, shared: &SharedStore) -> NanoResult<Vec<f32>> {
    Ok(parse(e, shared)?.decode())
}

impl VqMatrix {
    /// Expand to row-major f32 (codebook gather, then scales). Multithreaded by rows.
    pub fn decode(&self) -> Vec<f32> {
        let ps = self;
        let mut out = vec![0f32; ps.rows * ps.cols];
        let (d, nb, m, cols) = (ps.d, ps.nb, ps.m, ps.cols);
        par_items(&mut out, cols, |r0, chunk| {
            for (dr, row) in chunk.chunks_mut(cols).enumerate() {
                let r = r0 + dr;
                for b in 0..nb {
                    let sp = ps.subspace(b);
                    let cs = &ps.codes[(r * nb + b) * m..(r * nb + b + 1) * m];
                    let lo = b * d;
                    let hi = (lo + d).min(cols);
                    for (mi, &c) in cs.iter().enumerate() {
                        let cw = ps.codeword(sp, mi, c);
                        for (o, &v) in row[lo..hi].iter_mut().zip(cw) {
                            *o += v;
                        }
                    }
                }
                if ps.scale != ScaleMode::None {
                    for (col, o) in row.iter_mut().enumerate() {
                        *o *= ps.scale_at(r, col);
                    }
                }
            }
        });
        out
    }
}

#[cfg(test)]
mod tests;
