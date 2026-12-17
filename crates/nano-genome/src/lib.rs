//! # nano-genome — Jafari Neural Genome codecs
//!
//! A *codec* turns one weight tensor into a compact [`Encoded`] representation and back.
//! Codecs are research instruments first: every one reports its **true** stored size
//! (payload + parameters + its share of any shared dictionary), and its reconstruction
//! error is measured by [`metrics`], never assumed (docs/PLATFORM_PLAN.md §6).
//!
//! Conventions (shared by every module — do not change without the coordinator):
//! - a tensor is viewed as a row-major matrix `[rows, cols]`; for a HF `Linear` weight
//!   that is `[out_features, in_features]` and the layer computes `y = W x`;
//! - *importance* is per **input column** `j`: `E[x_j^2]` over calibration activations
//!   (the diagonal of the layer Hessian `H = XᵀX / n`); a full Hessian, when given, is
//!   `cols × cols`, row-major;
//! - `Encoded::codec` names the decoder; `Encoded::params` holds everything except bulk
//!   data, which lives in `payload`; [`decode`] dispatches on the name, so an `.jng` file
//!   is self-describing;
//! - lossy codecs must be deterministic for a given [`EncodeCtx::seed`].
//!
//! Module ownership (TD-047): `raw`, `metrics` and this file — coordinator; other modules
//! are owned by the agent named in docs/PLATFORM_PLAN.md §5.

pub mod adaptive;
pub mod allocate;
pub mod bitpack;
pub mod entropy;
pub mod gptq;
pub mod linalg;
pub mod lossless;
pub mod lowrank;
pub mod metrics;
pub mod raw;
pub mod rotate;
pub mod scalar;
pub mod sparse;
pub mod spectral;
pub mod vq;

use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A borrowed f32 tensor viewed as `[rows, cols]`.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub name: &'a str,
    /// Original (logical) shape; `rows × cols` must equal its element count.
    pub shape: &'a [u64],
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [f32],
}

impl<'a> TensorView<'a> {
    /// View `data` with the `[shape[0], rest]` convention (1-D → one row).
    pub fn new(name: &'a str, shape: &'a [u64], data: &'a [f32]) -> NanoResult<Self> {
        let (rows, cols) = match shape.len() {
            0 => (1, 1),
            1 => (1, shape[0] as usize),
            _ => (shape[0] as usize, shape[1..].iter().product::<u64>() as usize),
        };
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(NanoError::InvalidInput(format!("{name}: {} values for shape {shape:?}", data.len())));
        }
        Ok(Self { name, shape, rows, cols, data })
    }

    pub fn row(&self, r: usize) -> &'a [f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
}

/// Calibration signal for activation-aware codecs.
#[derive(Debug, Clone, Copy, Default)]
pub struct Calibration<'a> {
    /// Per-input-column `E[x_j^2]`, length `cols`.
    pub importance: Option<&'a [f32]>,
    /// Full `cols × cols` Hessian `XᵀX / n`, row-major.
    pub hessian: Option<&'a [f32]>,
}

/// Inputs to one encode call.
#[derive(Debug, Clone, Copy)]
pub struct EncodeCtx<'a> {
    /// Bit budget per weight the caller asks for, including scales and side data.
    /// Codecs with fixed rates ignore it; `Encoded::bits_per_weight` reports the truth.
    pub target_bits: f32,
    pub seed: u64,
    pub calibration: Calibration<'a>,
    /// Shared dictionaries already built for this model (vector codebooks, bases).
    pub shared: Option<&'a SharedStore>,
}

impl Default for EncodeCtx<'_> {
    fn default() -> Self {
        Self { target_bits: 4.0, seed: 0x4a4e47, calibration: Calibration::default(), shared: None }
    }
}

/// Dictionaries shared by several tensors. Their bytes are counted **once** in the model
/// size; [`Encoded::shared_refs`] says which ones a tensor needs to decode.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SharedStore {
    pub blobs: BTreeMap<String, SharedBlob>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SharedBlob {
    pub kind: String,
    pub params: serde_json::Value,
    pub data: Vec<u8>,
}

impl SharedStore {
    pub fn total_bytes(&self) -> u64 {
        self.blobs.values().map(|b| b.data.len() as u64 + b.params.to_string().len() as u64).sum()
    }
}

/// One encoded tensor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Encoded {
    /// Decoder name, e.g. `raw`, `rtn`, `hadamard-rtn`, `vq`, `lowrank`, `lossless-bf16`.
    pub codec: String,
    /// Small, codec-specific parameters (bits, group size, rank, …).
    pub params: serde_json::Value,
    /// Bulk data.
    #[serde(skip)]
    pub payload: Vec<u8>,
    /// Logical shape of the reconstructed tensor.
    pub shape: Vec<u64>,
    /// Ids in [`SharedStore`] this tensor needs.
    #[serde(default)]
    pub shared_refs: Vec<String>,
    /// Optional additive correction applied after decoding (Neural Error Correction).
    #[serde(default)]
    pub correction: Option<Box<Encoded>>,
}

impl Encoded {
    pub fn numel(&self) -> u64 {
        nano_tensor::numel(&self.shape)
    }

    /// Bytes this tensor occupies on its own: payload + serialized params + corrections.
    /// Shared dictionaries are excluded here and accounted once per model.
    pub fn stored_bytes(&self) -> u64 {
        let own = self.payload.len() as u64 + self.params.to_string().len() as u64 + self.codec.len() as u64;
        own + self.correction.as_ref().map_or(0, |c| c.stored_bytes())
    }

    /// Effective bits per weight of this tensor (without shared dictionaries).
    pub fn bits_per_weight(&self) -> f64 {
        let n = self.numel().max(1);
        self.stored_bytes() as f64 * 8.0 / n as f64
    }
}

/// A configured codec (e.g. 4-bit round-to-nearest with groups of 128).
pub trait TensorCodec: Send + Sync {
    /// Stable, human-readable configuration id (`rtn-b4-g128`).
    fn id(&self) -> String;
    /// `true` if `decode(encode(x)) == x` bit for bit (for the source dtype).
    fn lossless(&self) -> bool {
        false
    }
    fn encode(&self, t: &TensorView<'_>, ctx: &EncodeCtx<'_>) -> NanoResult<Encoded>;
}

/// Decoder entry point with the crate-wide bound ([`linalg::MAX_DECODE_NUMEL`]).
///
/// Several codecs expand a tiny payload into a large tensor (low-rank of rank 0, spectral
/// with nothing kept, VQ with a shared book): the payload size does not bound the output.
/// Callers that decode untrusted files should use [`decode_bounded`] with the size they
/// expect (from the model configuration) instead.
pub fn decode(e: &Encoded, shared: &SharedStore) -> NanoResult<Vec<f32>> {
    decode_bounded(e, shared, linalg::MAX_DECODE_NUMEL)
}

/// Decode `e` only if its logical size — and the size of every correction in its chain —
/// is at most `max_numel` elements; the check happens before anything is allocated.
/// Corrections must have exactly the tensor's shape. Child encodings inside a codec
/// (low-rank factors) are bounded by the codec against the parent shape.
pub fn decode_bounded(e: &Encoded, shared: &SharedStore, max_numel: u64) -> NanoResult<Vec<f32>> {
    check_bounded(e, max_numel)?;
    decode_unchecked(e, shared)
}

/// The pre-allocation checks of [`decode_bounded`]: shape overflow, `max_numel`, and the
/// correction chain (same shape, bounded depth).
pub fn check_bounded(e: &Encoded, max_numel: u64) -> NanoResult<()> {
    const MAX_CORRECTIONS: usize = 8;
    let numel = checked_numel(&e.shape)?;
    if numel > max_numel.min(linalg::MAX_DECODE_NUMEL) {
        return Err(NanoError::Integrity(format!(
            "{}: shape {:?} ({numel} elements) exceeds the decode limit of {max_numel}",
            e.codec, e.shape
        )));
    }
    let (mut c, mut depth) = (e.correction.as_deref(), 0);
    while let Some(x) = c {
        depth += 1;
        if depth > MAX_CORRECTIONS || x.shape != e.shape {
            return Err(NanoError::Integrity(format!("{}: correction {depth} has shape {:?}", e.codec, x.shape)));
        }
        c = x.correction.as_deref();
    }
    Ok(())
}

fn checked_numel(shape: &[u64]) -> NanoResult<u64> {
    shape
        .iter()
        .try_fold(1u64, |a, &d| a.checked_mul(d))
        .ok_or_else(|| NanoError::Integrity(format!("shape {shape:?} overflows")))
}

fn decode_unchecked(e: &Encoded, shared: &SharedStore) -> NanoResult<Vec<f32>> {
    let mut out = match e.codec.as_str() {
        raw::CODEC => raw::decode(e)?,
        scalar::CODEC => scalar::decode(e)?,
        rotate::CODEC => rotate::decode(e)?,
        lossless::CODEC_BF16 | lossless::CODEC_F16 => lossless::decode(e)?,
        lowrank::CODEC => lowrank::decode(e, shared)?,
        sparse::CODEC => sparse::decode(e)?,
        spectral::CODEC => spectral::decode(e)?,
        vq::CODEC_VQ | vq::CODEC_PQ | vq::CODEC_RVQ | vq::CODEC_AQ => vq::decode(e, shared)?,
        other => return Err(NanoError::Unsupported(format!("JNG codec {other:?}"))),
    };
    if let Some(c) = &e.correction {
        let delta = decode_unchecked(c, shared)?; // shape checked by `check_bounded`
        if delta.len() != out.len() {
            return Err(NanoError::Integrity(format!("correction has {} values, tensor {}", delta.len(), out.len())));
        }
        out.iter_mut().zip(delta).for_each(|(o, d)| *o += d);
    }
    if out.len() as u64 != e.numel() {
        return Err(NanoError::Integrity(format!("{} decoded {} values for shape {:?}", e.codec, out.len(), e.shape)));
    }
    Ok(out)
}

/// Read a little-endian `u32` param, or fail with an integrity error naming it.
pub fn param_u64(e: &Encoded, key: &str) -> NanoResult<u64> {
    e.params
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| NanoError::Integrity(format!("{}: missing param {key}", e.codec)))
}
