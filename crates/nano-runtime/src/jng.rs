//! Running a `.jng` model (ТЗ-3 §19–20).
//!
//! A `.jng` set is a [`TensorSource`] (via [`nano_jng::JngReader`]), so any model in it can be
//! decoded to f32 and loaded like a safetensors checkpoint. Two things are added here:
//!
//! 1. **Exact repack.** Tensors whose stored codes the CPU kernels can execute as they are —
//!    `rtn`, symmetric, 4 or 8 bits, group 32/64/128 dividing the input width, no
//!    correction — are converted to the kernels' int4/int8 layouts *without re-quantizing*:
//!    `q8`: `w = s · (q − 128)` is `d = s`, `q' = q − 128` (an `i8`); `q4`: `w = s · (q − 8)`
//!    is `d = s`, `m = −8 s` (exact in f16; checked per group, otherwise the tensor is
//!    decoded). The repacked matrix dequantizes to exactly the values the codec decoder
//!    produces (tested), stays compressed in RAM and runs on the fused kernels.
//!    Every other `rtn` grid — asymmetric, 2/3/5/6/7-bit, GPTQ codes (act-order GPTQ uses
//!    static groups and stores the plain `rtn` layout), groups that are any multiple of 8 —
//!    and **`hadamard-rtn`** (RTN or GPTQ codes of `W Rᵀ` in a randomized Hadamard basis)
//!    are repacked into the `qa` layout of `nano_kernels::qa`: the codes at their own bit
//!    width, f16 scales, integer zero points, so `w = s · (q − z)` exactly as the decoder;
//!    a rotated matrix keeps `W Rᵀ` and the runtime multiplies `R x` (FWHT of the
//!    activation, shared by q/k/v and by gate/up, which read the same input with the same
//!    seed) instead of rotating the weights back. Asymmetric 4-bit `rtn` does not go to
//!    `q4gN`: its offset `−s·z` is generally not an f16 number, the int4 kernel keeps it in
//!    f16, `qa` keeps `z` as an integer.
//!
//!    VQ-family tensors (`vq`/`pq`/`rvq`/`aq`, `k ≤ 12` bits per index) are likewise kept
//!    compressed and executed natively through lookup tables ([`crate::jng_vq`]), unless
//!    [`JngRunOptions::native_vq`] is off.
//! 2. **Everything else is decoded** (sparse corrections, lossless, 1-bit grids, …) and
//!    stored in the decoded format chosen by [`JngRunOptions::decoded`] — by default bf16 for
//!    tensors whose source dtype was bf16.
//!
//! [`JngRunReport`] says, per tensor, which representation is used at run time and how many
//! bytes it takes in RAM — the file size and the run-time size are different numbers
//! (ТЗ-3 §20) and are reported separately.
//!
//! **Untrusted files.** A `.jng` file may come from anywhere, and several codecs expand a
//! few bytes into a large tensor, so the payload size bounds nothing. [`open`] therefore
//! (1) derives every tensor's shape from `config.json` and refuses a file whose tensor
//! metadata disagrees, (2) decodes each tensor with `nano_genome::decode_bounded` limited
//! to that expected size and refuses any encoding whose own shape differs, (3) refuses to
//! load when the planned peak memory exceeds [`JngRunOptions::max_memory_bytes`] (by
//! default the memory available now), and (4) checks [`JngRunOptions::cancel`] between
//! tensors.

use crate::config::ModelConfig;
use crate::model::Model;
use crate::tokenizer::Tokenizer;
use crate::weights::{LoadOptions, NativeWeights, WeightMode};
use nano_core::{NanoError, NanoResult};
use nano_genome::Encoded;
use nano_genome::scalar::QMatrix;
use nano_jng::{JngReader, SectionKind, TensorMeta};
use nano_kernels::{Format, Matrix, QaMatrix, Rotation};
use nano_tensor::{DType, HfConfig, TensorInfo, TensorSource};
use serde::Serialize;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Options for [`open`].
#[derive(Debug, Clone)]
pub struct JngRunOptions {
    /// Repack kernel-executable codecs (otherwise every tensor is decoded).
    pub native: bool,
    /// With `native`: execute VQ-family tensors through the lookup-table kernel instead of
    /// decoding them (default `true`; `false` reproduces the decode-to-bf16 behaviour).
    pub native_vq: bool,
    /// Format of decoded tensors: `Auto` = bf16 when the source tensor was bf16, else f32.
    pub decoded: WeightMode,
    pub threads: usize,
    pub isa: Option<nano_kernels::Isa>,
    pub layer_budget_bytes: Option<u64>,
    /// Residency policy and prefetch window under the layer budget (see [`crate::vtm`]).
    pub layer_policy: crate::vtm::LayerPolicy,
    pub prefetch_layers: usize,
    /// Refuse to load when the planned peak weight memory (see [`JngRunReport::peak_bytes`])
    /// is above this. `None`: the memory available now ([`available_memory_bytes`]); when
    /// that is unknown (not Linux) only the per-tensor shape checks apply.
    pub max_memory_bytes: Option<u64>,
    /// Cooperative cancellation: set it to `true` from another thread and loading stops
    /// with `NanoError::Cancelled` before the next tensor.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for JngRunOptions {
    fn default() -> Self {
        Self {
            native: true,
            native_vq: true,
            decoded: WeightMode::Auto,
            threads: 0,
            isa: None,
            layer_budget_bytes: None,
            layer_policy: crate::vtm::LayerPolicy::PinnedStream,
            prefetch_layers: 1,
            max_memory_bytes: None,
            cancel: None,
        }
    }
}

/// `MemAvailable` from `/proc/meminfo`, bytes (`None` elsewhere or when unreadable).
pub fn available_memory_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
}

fn check_cancel(cancel: &Option<Arc<AtomicBool>>) -> NanoResult<()> {
    match cancel {
        Some(c) if c.load(Ordering::Relaxed) => Err(NanoError::Cancelled),
        _ => Ok(()),
    }
}

/// Every tensor the runtime may read, with the shape `cfg` implies (biases and the untied
/// head are optional in a file; tensors not listed here are never read).
pub fn expected_shapes(cfg: &ModelConfig) -> HashMap<String, Vec<u64>> {
    let (h, v) = (cfg.hidden as u64, cfg.vocab as u64);
    let mut m = HashMap::new();
    m.insert("model.embed_tokens.weight".to_string(), vec![v, h]);
    m.insert("lm_head.weight".to_string(), vec![v, h]);
    m.insert("model.norm.weight".to_string(), vec![h]);
    let (q, kv, ff) = (cfg.q_dim() as u64, cfg.kv_dim() as u64, cfg.intermediate as u64);
    for i in 0..cfg.layers {
        let p = format!("model.layers.{i}.");
        for (suffix, out, inp) in [
            ("self_attn.q_proj", q, h),
            ("self_attn.k_proj", kv, h),
            ("self_attn.v_proj", kv, h),
            ("self_attn.o_proj", h, q),
            ("mlp.gate_proj", ff, h),
            ("mlp.up_proj", ff, h),
            ("mlp.down_proj", h, ff),
        ] {
            m.insert(format!("{p}{suffix}.weight"), vec![out, inp]);
            m.insert(format!("{p}{suffix}.bias"), vec![out]);
        }
        m.insert(format!("{p}input_layernorm.weight"), vec![h]);
        m.insert(format!("{p}post_attention_layernorm.weight"), vec![h]);
        m.insert(format!("{p}self_attn.q_norm.weight"), vec![cfg.head_dim as u64]);
        m.insert(format!("{p}self_attn.k_norm.weight"), vec![cfg.head_dim as u64]);
    }
    m
}

/// How one tensor is held at run time.
#[derive(Debug, Clone, Serialize)]
pub struct TensorPlan {
    pub name: String,
    pub codec: String,
    /// Bits per weight in the file (this tensor's stored bytes, without shared books).
    pub file_bits: f64,
    /// Run-time format (`q4g64`, `q8g64`, `qa3g128`, `qa4g128-had` (codes in a rotated basis),
    /// `bf16`, `f32`, or `f32-vector` for norms/biases).
    pub runtime: String,
    /// `true` when the codes were repacked without decoding.
    pub native: bool,
    /// Why a matrix was decoded instead of repacked.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decoded_because: Option<String>,
    /// Bytes this tensor occupies in RAM at run time.
    pub runtime_bytes: u64,
}

/// What [`open`] loaded and how.
#[derive(Debug, Clone, Serialize)]
pub struct JngRunReport {
    pub file_bytes: u64,
    /// TD-048: all file bytes × 8 / logical parameters.
    pub file_effective_bits: f64,
    pub tensors: Vec<TensorPlan>,
    pub native_tensors: usize,
    pub decoded_tensors: usize,
    /// Planned weight bytes in RAM (all matrices in their run-time formats + vectors).
    pub runtime_weight_bytes: u64,
    /// Planned peak weight memory while loading: the weights that stay in RAM (all of
    /// them, or with a layer budget the resident tensors + the budget) plus the largest
    /// transient buffer of one tensor: f32 for a decode, one byte per code for a repack. Compared with [`JngRunOptions::max_memory_bytes`].
    pub peak_bytes: u64,
    pub open_seconds: f64,
}

/// Why `meta` cannot be repacked into a kernel format, or the format it maps to.
pub fn native_format(meta: &TensorMeta) -> Result<Format, String> {
    let rotated = meta.codec == nano_genome::rotate::CODEC;
    if meta.codec != nano_genome::scalar::CODEC && !rotated {
        return Err(format!("codec {} has no kernel layout", meta.codec));
    }
    if meta.corrections > 0 {
        return Err("has an additive correction".into());
    }
    if meta.shape.len() != 2 {
        return Err("not a matrix".into());
    }
    let cols = meta.shape[1] as usize;
    let p = &meta.params;
    let bits = p.get("bits").and_then(serde_json::Value::as_u64);
    let group = p.get("group").and_then(serde_json::Value::as_u64).unwrap_or(0) as usize;
    let sym = p.get("sym").and_then(serde_json::Value::as_bool).unwrap_or(false);
    if !rotated && sym {
        let format = match bits {
            Some(4) => Some(Format::Q4 { group }),
            Some(8) => Some(Format::Q8 { group }),
            _ => None,
        };
        if let Some(f) = format.filter(|f| f.check_cols(cols).is_ok()) {
            return Ok(f);
        }
    }
    let bits = match bits {
        Some(b @ 2..=8) => b as u8,
        other => return Err(format!("{other:?} bits (kernels: 2..=8)")),
    };
    let rot = if rotated {
        let want = nano_genome::rotate::rotated_width(cols);
        let got = p.get("p").and_then(serde_json::Value::as_u64);
        if got != Some(want as u64) {
            return Err(format!("rotated width {got:?}, expected {want}"));
        }
        Some(want)
    } else {
        None
    };
    let format = Format::Qa { bits, group, rot };
    format.check_cols(cols).map_err(|e| e.to_string())?;
    Ok(format)
}

/// Rotations shared between the matrices of one model: q/k/v and gate/up read the same
/// activation and (one seed per file) use the same `R`, so they share one instance and the
/// runtime computes `R x` once for them.
#[derive(Debug, Default)]
pub struct Rotations {
    cache: Mutex<HashMap<(usize, u64), Arc<Rotation>>>,
}

impl Rotations {
    /// `R` for `cols` inputs and `seed`, bit-identical to `nano_genome::rotate::Rotation`.
    pub fn get(&self, cols: usize, seed: u64) -> NanoResult<Arc<Rotation>> {
        let mut g = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = g.get(&(cols, seed)) {
            return Ok(r.clone());
        }
        let gr = nano_genome::rotate::Rotation::new(cols, seed);
        let (pow2, m, signs, q) = gr.parts();
        let r = Arc::new(Rotation::from_parts(cols, pow2, m, signs.to_vec(), q.to_vec())?);
        g.insert((cols, seed), r.clone());
        Ok(r)
    }
}

/// Repack a tensor into a kernel layout bit-exactly; `None` if its codec or layout has no
/// exact kernel form (it is then decoded). See the module docs.
pub fn repack(enc: &Encoded) -> NanoResult<Option<Matrix>> {
    repack_with(enc, &Rotations::default())
}

/// [`repack`] with a shared rotation cache.
pub fn repack_with(enc: &Encoded, rots: &Rotations) -> NanoResult<Option<Matrix>> {
    if enc.correction.is_some() || enc.shape.len() != 2 {
        return Ok(None);
    }
    let (rows, cols) = (enc.shape[0] as usize, enc.shape[1] as usize);
    if enc.codec == nano_genome::rotate::CODEC {
        let seed = enc
            .params
            .get("seed")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| NanoError::Integrity("hadamard-rtn: missing seed".into()))?;
        let p = nano_genome::rotate::rotated_width(cols);
        if enc.params.get("p").and_then(serde_json::Value::as_u64) != Some(p as u64) {
            return Err(NanoError::Integrity(format!("hadamard-rtn: rotated width, expected {p}")));
        }
        let q = QMatrix::from_parts(&enc.params, &enc.payload, rows, p)?;
        if qa_layout(&q).is_none() {
            return Ok(None);
        }
        return repack_qa(&q, cols, Some(rots.get(cols, seed)?));
    }
    if enc.codec != nano_genome::scalar::CODEC {
        return Ok(None);
    }
    let q = QMatrix::from_parts(&enc.params, &enc.payload, rows, cols)?;
    if let Some(m) = repack_q4q8(&q)? {
        return Ok(Some(m));
    }
    repack_qa(&q, cols, None)
}

/// `(bits, group)` of a grid the `qa` kernels execute, or `None`.
fn qa_layout(q: &QMatrix) -> Option<(u8, usize)> {
    let group = q.cfg.group_len(q.cols);
    nano_kernels::qa::check_layout(q.cols, q.cols, q.cfg.bits, group).ok().map(|_| (q.cfg.bits, group))
}

/// `rtn` codes (`q.cols` = stored width) as a `qa` matrix with `cols` logical inputs.
fn repack_qa(q: &QMatrix, cols: usize, rot: Option<Arc<Rotation>>) -> NanoResult<Option<Matrix>> {
    let Some((bits, group)) = qa_layout(q) else { return Ok(None) };
    let scales: Vec<u16> = q.groups.iter().map(|g| g.scale_f16).collect();
    // The decoder's zero point: implied 2^(b−1) for symmetric grids (b ≥ 2), stored otherwise.
    let zeros: Vec<u8> = q.groups.iter().map(|g| if q.cfg.sym { 1u8 << (bits - 1) } else { g.zero_code }).collect();
    let m = QaMatrix::from_codes(q.rows, cols, bits, group, &q.codes, scales, zeros, rot)?;
    Ok(Some(Matrix::from_qa(m)))
}

/// Symmetric 4/8-bit `rtn` with a kernel group → `q4gN` / `q8gN`, or `None`.
fn repack_q4q8(q: &QMatrix) -> NanoResult<Option<Matrix>> {
    let (rows, cols) = (q.rows, q.cols);
    let group = q.cfg.group_len(cols);
    if !q.cfg.sym || q.groups.len() != rows * (cols / group.max(1)) || !cols.is_multiple_of(group) {
        return Ok(None);
    }
    match q.cfg.bits {
        8 => {
            let format = Format::Q8 { group };
            if format.check_cols(cols).is_err() {
                return Ok(None);
            }
            let qs: Vec<i8> = q.codes.iter().map(|&c| (i16::from(c) - 128) as i8).collect();
            let scales: Vec<u16> = q.groups.iter().map(|g| g.scale_f16).collect();
            Matrix::from_q8_parts(rows, cols, group, qs, scales).map(Some)
        }
        4 => {
            let format = Format::Q4 { group };
            if format.check_cols(cols).is_err() {
                return Ok(None);
            }
            let mut scales = Vec::with_capacity(q.groups.len());
            let mut mins = Vec::with_capacity(q.groups.len());
            for g in &q.groups {
                let s = half::f16::from_bits(g.scale_f16).to_f32();
                let m = half::f16::from_f32(-8.0 * s);
                if m.to_f32() != -8.0 * s {
                    return Ok(None);
                }
                scales.push(g.scale_f16);
                mins.push(m.to_bits());
            }
            Matrix::from_q4_parts(rows, cols, group, &q.codes, scales, mins).map(Some)
        }
        _ => Ok(None),
    }
}

/// A `.jng` set as a [`TensorSource`] that decodes each tensor once: the reader decodes the
/// whole tensor for every row range, and the runtime reads matrices in row blocks.
pub struct JngSource {
    reader: Arc<JngReader>,
    last: Mutex<Option<(String, Arc<Vec<f32>>)>>,
    /// Shapes the decoder may produce (`None`: any shape up to the crate-wide bound —
    /// only for trusted files).
    expected: Option<HashMap<String, Vec<u64>>>,
    cancel: Option<Arc<AtomicBool>>,
}

impl std::fmt::Debug for JngSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JngSource").field("tensors", &self.reader.tensor_count()).finish_non_exhaustive()
    }
}

impl JngSource {
    /// A source for a trusted file (shapes bounded only by the crate-wide decode limit).
    pub fn new(reader: Arc<JngReader>) -> Self {
        Self { reader, last: Mutex::new(None), expected: None, cancel: None }
    }

    /// A source for an untrusted file: only tensors in `expected` can be decoded, and only
    /// with exactly that shape (checked before anything is allocated).
    pub fn bounded(
        reader: Arc<JngReader>,
        expected: HashMap<String, Vec<u64>>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Self {
        Self { reader, last: Mutex::new(None), expected: Some(expected), cancel }
    }

    /// Read `name`'s encoding and check it against the expected shape.
    fn encoded(&self, name: &str) -> NanoResult<(Encoded, u64)> {
        check_cancel(&self.cancel)?;
        let enc = self.reader.read_encoded(name)?;
        let limit = match &self.expected {
            None => nano_genome::linalg::MAX_DECODE_NUMEL,
            Some(map) => {
                let want =
                    map.get(name).ok_or_else(|| NanoError::Integrity(format!("{name}: not a tensor of this model")))?;
                if enc.shape != *want {
                    return Err(NanoError::Integrity(format!(
                        "{name}: encoded shape {:?}, expected {want:?}",
                        enc.shape
                    )));
                }
                nano_tensor::numel(want)
            }
        };
        nano_genome::check_bounded(&enc, limit)?;
        Ok((enc, limit))
    }

    fn decoded(&self, name: &str) -> NanoResult<Arc<Vec<f32>>> {
        let mut g = self.last.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((n, v)) = g.as_ref()
            && n == name
        {
            return Ok(v.clone());
        }
        *g = None; // release the previous tensor before decoding the next one
        let (enc, limit) = self.encoded(name)?;
        let shared = if all_refs_empty(&enc) {
            Arc::new(nano_genome::SharedStore::default())
        } else {
            self.reader.shared_store()?
        };
        let v = Arc::new(nano_genome::decode_bounded(&enc, &shared, limit)?);
        *g = Some((name.to_string(), v.clone()));
        Ok(v)
    }
}

impl TensorSource for JngSource {
    fn tensor_infos(&self) -> Vec<TensorInfo> {
        self.reader.tensor_infos()
    }

    fn info(&self, name: &str) -> NanoResult<TensorInfo> {
        self.reader.info(name)
    }

    fn read_f32(&self, name: &str) -> NanoResult<Vec<f32>> {
        Ok(self.decoded(name)?.as_ref().clone())
    }

    fn read_rows_f32(&self, name: &str, row_start: u64, rows: u64) -> NanoResult<Vec<f32>> {
        let meta = self.reader.tensor(name)?;
        if meta.codec == nano_genome::raw::CODEC && meta.corrections == 0 {
            check_cancel(&self.cancel)?;
            if let Some(want) = self.expected.as_ref().map(|m| m.get(name))
                && want != Some(&meta.shape)
            {
                return Err(NanoError::Integrity(format!("{name}: shape {:?}, expected {want:?}", meta.shape)));
            }
            return self.reader.read_rows_f32(name, row_start, rows);
        }
        let cols = match meta.shape.len() {
            0 => 1,
            1 => meta.shape[0],
            _ => nano_tensor::numel(&meta.shape[1..]),
        };
        let all = self.decoded(name)?;
        let (a, b) = (row_start * cols, (row_start + rows) * cols);
        if b > all.len() as u64 {
            return Err(NanoError::InvalidInput(format!("rows {row_start}+{rows} out of range in {name}")));
        }
        Ok(all[a as usize..b as usize].to_vec())
    }
}

/// `true` if neither `e` nor any correction in its chain references a shared dictionary.
fn all_refs_empty(e: &Encoded) -> bool {
    e.shared_refs.is_empty() && e.correction.as_deref().is_none_or(all_refs_empty)
}

/// [`NativeWeights`] over a `.jng` set: repacks the tensors listed in `plans`.
#[derive(Debug)]
struct Repacker {
    reader: Arc<JngReader>,
    plans: HashMap<String, Format>,
    cancel: Option<Arc<AtomicBool>>,
    rotations: Rotations,
    /// Shared VQ codebooks, converted once.
    vq_books: crate::jng_vq::BookCache,
}

impl NativeWeights for Repacker {
    fn matrix(&self, name: &str, rows: usize, cols: usize) -> NanoResult<Option<Matrix>> {
        if !self.plans.contains_key(name) {
            return Ok(None);
        }
        check_cancel(&self.cancel)?;
        let enc = self.reader.read_encoded(name)?;
        if enc.shape != [rows as u64, cols as u64] {
            return Err(NanoError::Integrity(format!("{name}: shape {:?}", enc.shape)));
        }
        if let Some(Format::Vq(f)) = self.plans.get(name) {
            nano_genome::check_bounded(&enc, (rows * cols) as u64)?;
            let shared = if all_refs_empty(&enc) {
                Arc::new(nano_genome::SharedStore::default())
            } else {
                self.reader.shared_store()?
            };
            return crate::jng_vq::vq_matrix(&enc, *f, &shared, &self.vq_books).map(Some);
        }
        repack_with(&enc, &self.rotations)
    }

    fn planned_format(&self, name: &str) -> Option<Format> {
        self.plans.get(name).copied()
    }
}

/// `config.json` of a `.jng` set.
pub fn config_of(reader: &JngReader) -> NanoResult<ModelConfig> {
    let bytes = reader
        .read_section(SectionKind::ARCHITECTURE, Some("config.json"))?
        .ok_or_else(|| NanoError::Integrity("the .jng set has no config.json section".into()))?;
    let text = String::from_utf8(bytes).map_err(|_| NanoError::Integrity("config.json is not UTF-8".into()))?;
    ModelConfig::from_hf(&HfConfig::from_json(&text)?)
}

/// `tokenizer.json` of a `.jng` set, if stored.
pub fn tokenizer_of(reader: &JngReader) -> NanoResult<Option<Tokenizer>> {
    match reader.read_section(SectionKind::TOKENIZER, Some("tokenizer.json"))? {
        Some(b) => Tokenizer::from_bytes(&b).map(Some),
        None => Ok(None),
    }
}

/// The run-time plan of a `.jng` set: per tensor, the representation [`open`] would use and
/// the bytes it would take in RAM, plus the planned peak — from the index and
/// `config.json` only (no tensor data is read). Refuses files whose tensor shapes disagree
/// with `config.json`, like [`open`]; does **not** apply the memory limit.
pub fn plan(path: &Path, opts: &JngRunOptions) -> NanoResult<JngRunReport> {
    let started = Instant::now();
    let reader = JngReader::open(path)?;
    let mut report = plan_reader(&reader, opts)?.1;
    report.open_seconds = started.elapsed().as_secs_f64();
    Ok(report)
}

/// [`plan`] over an open reader; also returns the kernel format of every repacked matrix.
pub fn plan_reader(reader: &JngReader, opts: &JngRunOptions) -> NanoResult<(HashMap<String, Format>, JngRunReport)> {
    let cfg = config_of(reader)?;
    let expected = expected_shapes(&cfg);
    let mut plans = HashMap::new();
    let mut tensors = Vec::new();
    // The largest f32 buffer one decode needs (decoded tensors are converted after it).
    let mut largest_decode = 0u64;
    let mut resident = 0u64; // embeddings, head, final norm: in RAM even with a layer budget
    let mut shared_books: HashMap<String, u64> = HashMap::new(); // VQ codebook sets, counted once
    for meta in reader.tensors() {
        check_cancel(&opts.cancel)?;
        let Some(want) = expected.get(&meta.name) else {
            // Never read by the runtime; its metadata is not trusted for any size either.
            tensors.push(TensorPlan {
                name: meta.name.clone(),
                codec: meta.codec.clone(),
                file_bits: meta.effective_bits,
                runtime: "unused (not part of the model graph)".into(),
                native: false,
                decoded_because: None,
                runtime_bytes: 0,
            });
            continue;
        };
        if meta.shape != *want {
            return Err(NanoError::Integrity(format!(
                "{}: shape {:?} in the file, config.json implies {want:?}",
                meta.name, meta.shape
            )));
        }
        let is_matrix = meta.shape.len() == 2;
        let tied_copy = cfg.tie_embeddings && meta.name == "lm_head.weight";
        let (runtime, native, because, bytes) = if !is_matrix {
            ("f32-vector".to_string(), false, None, 4 * nano_tensor::numel(&meta.shape))
        } else {
            let (rows, cols) = (meta.shape[0] as usize, meta.shape[1] as usize);
            let planned = |meta: &TensorMeta| {
                if nano_genome::vq::is_vq_codec(&meta.codec) {
                    if opts.native_vq {
                        crate::jng_vq::vq_native_format(meta)
                    } else {
                        Err("native VQ execution disabled".to_string())
                    }
                } else {
                    native_format(meta)
                }
            };
            match opts.native.then(|| planned(&meta)) {
                Some(Ok(f)) => {
                    if !tied_copy {
                        plans.insert(meta.name.clone(), f);
                        if let Format::Vq(vf) = f {
                            // The unpacked codes of the encoding live next to the matrix while
                            // it is converted.
                            let t = crate::jng_vq::conversion_bytes(vf, rows as u64, cols as u64);
                            largest_decode = largest_decode.max(t);
                            if let Some(id) = crate::jng_vq::shared_book_id(&meta) {
                                shared_books.insert(id.to_string(), crate::jng_vq::book_bytes(vf));
                            }
                        }
                    }
                    (f.name(), true, None, f.bytes(rows, cols) as u64)
                }
                other => {
                    let because = match other {
                        Some(Err(e)) => e,
                        _ => "native repack disabled".into(),
                    };
                    let f = match opts.decoded {
                        WeightMode::Auto if meta.source_dtype == Some(DType::BF16) => Format::Bf16,
                        WeightMode::Auto => Format::F32,
                        WeightMode::Uniform(f) => f,
                    };
                    (f.name(), false, Some(because), f.bytes(rows, cols) as u64)
                }
            }
        };
        let skipped = tied_copy; // HF semantics: a tied head is the embedding table
        if !skipped {
            if native {
                // A repack holds the codes one per byte next to the packed result.
                largest_decode = largest_decode.max(2 * nano_tensor::numel(&meta.shape));
            } else {
                largest_decode = largest_decode.max(4 * nano_tensor::numel(&meta.shape));
            }
            if !meta.name.starts_with("model.layers.") {
                resident = resident.saturating_add(bytes);
            }
        }
        tensors.push(TensorPlan {
            name: meta.name.clone(),
            codec: meta.codec.clone(),
            file_bits: meta.effective_bits,
            runtime: if skipped { "unused (tied to embeddings)".into() } else { runtime },
            native: native && !skipped,
            decoded_because: if skipped { None } else { because },
            runtime_bytes: if skipped { 0 } else { bytes },
        });
    }
    let mut ids: Vec<(String, u64)> = shared_books.into_iter().collect();
    ids.sort();
    for (id, bytes) in ids {
        resident = resident.saturating_add(bytes);
        tensors.push(TensorPlan {
            name: format!("shared:{id}"),
            codec: nano_genome::vq::SHARED_KIND.into(),
            file_bits: 0.0,
            runtime: "f32-vq-codebook".into(),
            native: false,
            decoded_because: None,
            runtime_bytes: bytes,
        });
    }
    let report_tensors = tensors;
    let native_tensors = report_tensors.iter().filter(|t| t.native).count();
    let decoded_tensors = report_tensors
        .iter()
        .filter(|t| !t.native && t.runtime_bytes > 0 && t.runtime != "f32-vector" && !t.name.starts_with("shared:"))
        .count();
    let runtime_weight_bytes: u64 = report_tensors.iter().map(|t| t.runtime_bytes).fold(0, u64::saturating_add);
    let kept = match opts.layer_budget_bytes {
        Some(b) => runtime_weight_bytes.min(resident.saturating_add(b)),
        None => runtime_weight_bytes,
    };
    let peak_bytes = kept.saturating_add(largest_decode);
    Ok((
        plans,
        JngRunReport {
            file_bytes: reader.total_bytes(),
            file_effective_bits: reader.effective_bits_per_param(),
            tensors: report_tensors,
            native_tensors,
            decoded_tensors,
            runtime_weight_bytes,
            peak_bytes,
            open_seconds: 0.0,
        },
    ))
}

/// Open a `.jng` set for inference.
pub fn open(path: &Path, opts: &JngRunOptions) -> NanoResult<(Model, JngRunReport)> {
    open_reader(Arc::new(JngReader::open(path)?), opts)
}

/// [`open`] over an already open reader.
pub fn open_reader(reader: Arc<JngReader>, opts: &JngRunOptions) -> NanoResult<(Model, JngRunReport)> {
    let started = Instant::now();
    let cfg = config_of(&reader)?;
    let expected = expected_shapes(&cfg);
    let (plans, mut report) = plan_reader(&reader, opts)?;
    if let Some(limit) = opts.max_memory_bytes.or_else(available_memory_bytes)
        && report.peak_bytes > limit
    {
        return Err(NanoError::ResourceExhausted(format!(
            "loading needs ≈{} MiB of weight memory (config.json shapes), the limit is {} MiB",
            report.peak_bytes >> 20,
            limit >> 20
        )));
    }
    let source: Arc<dyn TensorSource> = Arc::new(JngSource::bounded(reader.clone(), expected, opts.cancel.clone()));
    let native: Arc<dyn NativeWeights> = Arc::new(Repacker {
        reader: reader.clone(),
        plans,
        cancel: opts.cancel.clone(),
        rotations: Rotations::default(),
        vq_books: Default::default(),
    });
    let load = LoadOptions {
        weights: opts.decoded,
        embeddings: Some(opts.decoded),
        layer_budget_bytes: opts.layer_budget_bytes,
        layer_policy: opts.layer_policy,
        prefetch_layers: opts.prefetch_layers,
        threads: opts.threads,
        isa: opts.isa,
        native: Some(native),
    };
    let model = Model::load(cfg, source, &load)?;
    report.open_seconds = started.elapsed().as_secs_f64();
    Ok((model, report))
}
