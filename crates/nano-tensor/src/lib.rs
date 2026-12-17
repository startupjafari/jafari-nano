//! # nano-tensor
//!
//! Shared tensor foundation of the Jafari Nano platform (TD-047). Every crate that touches
//! model weights — the codecs of Jafari Neural Genome (`nano-genome`), the `.jng` container,
//! Model Fusion, the Jafari Neural Runtime — reads and writes tensors through this crate.
//!
//! - [`DType`] and lossless/rounding conversions between f32, f16 and bf16;
//! - [`safetensors`]: a bounded reader (single file, directory or sharded
//!   `model.safetensors.index.json`) with positioned reads — a tensor or a row range of a
//!   tensor is read on demand, never the whole model — and a streaming writer;
//! - [`hf_config`]: the architecture-relevant subset of a Hugging Face `config.json`;
//! - [`TensorSource`]: the read-side contract other formats (`.jng`, GGUF) implement.
//!
//! This crate is **coordinator-owned** like `nano-core`: change its public API only by
//! agreement (docs/PLATFORM_PLAN.md §4).

pub mod dtype;
pub mod hf_config;
pub mod io;
pub mod safetensors;

pub use dtype::{DType, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, from_f32_slice, to_f32_vec};
pub use hf_config::{HfConfig, MoeConfig};
pub use safetensors::{SafetensorsModel, SafetensorsWriter, TensorInfo};

use nano_core::NanoResult;

/// Read-side contract for any container of named tensors.
///
/// Implementations must bound every allocation by the tensor's declared size and return
/// `NanoError::Integrity` for a corrupt file instead of panicking.
pub trait TensorSource: Send + Sync {
    /// All tensors, in a stable order (file order for safetensors).
    fn tensor_infos(&self) -> Vec<TensorInfo>;
    /// Metadata of one tensor.
    fn info(&self, name: &str) -> NanoResult<TensorInfo>;
    /// The whole tensor converted to f32 (row-major, the tensor's logical shape).
    fn read_f32(&self, name: &str) -> NanoResult<Vec<f32>>;
    /// Rows `[row_start, row_start + rows)` of a tensor viewed as `[shape[0], rest]`,
    /// converted to f32. Lets callers stream tensors larger than RAM row block by block.
    fn read_rows_f32(&self, name: &str, row_start: u64, rows: u64) -> NanoResult<Vec<f32>>;
    /// Rows of a `BF16` tensor as raw bf16 bit patterns, without the f32 round trip (the
    /// runtime keeps bf16 weights as bf16), or `Ok(None)` when the source cannot provide
    /// them — the default; callers then use [`Self::read_rows_f32`].
    fn read_rows_bf16(&self, _name: &str, _row_start: u64, _rows: u64) -> NanoResult<Option<Vec<u16>>> {
        Ok(None)
    }
}

/// Number of elements of a shape (1 for a scalar). Saturates instead of overflowing.
pub fn numel(shape: &[u64]) -> u64 {
    shape.iter().fold(1u64, |a, &d| a.saturating_mul(d))
}
