//! `raw`: store values verbatim as f32, f16 or bf16. The reference point for every other
//! codec and the representation for small, sensitive tensors (norms, biases).

use crate::{EncodeCtx, Encoded, TensorCodec, TensorView};
use nano_core::{NanoError, NanoResult};
use nano_tensor::{DType, from_f32_slice, to_f32_vec};

pub const CODEC: &str = "raw";

#[derive(Debug, Clone, Copy)]
pub struct Raw {
    pub dtype: DType,
}

impl TensorCodec for Raw {
    fn id(&self) -> String {
        format!("raw-{}", self.dtype.safetensors_name().to_ascii_lowercase())
    }

    /// Lossless for tensors whose source dtype is `self.dtype` (or narrower).
    fn lossless(&self) -> bool {
        true
    }

    fn encode(&self, t: &TensorView<'_>, _ctx: &EncodeCtx<'_>) -> NanoResult<Encoded> {
        Ok(Encoded {
            codec: CODEC.into(),
            params: serde_json::json!({ "dtype": self.dtype.safetensors_name() }),
            payload: from_f32_slice(self.dtype, t.data)?,
            shape: t.shape.to_vec(),
            shared_refs: Vec::new(),
            correction: None,
        })
    }
}

pub fn decode(e: &Encoded) -> NanoResult<Vec<f32>> {
    let name = e
        .params
        .get("dtype")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| NanoError::Integrity("raw: missing dtype".into()))?;
    to_f32_vec(DType::from_safetensors(name)?, &e.payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SharedStore, decode as decode_any};

    #[test]
    fn raw_bf16_roundtrip_and_size() {
        let data = [1.0f32, -2.5, 0.125, 3.0];
        let shape = [2u64, 2];
        let t = TensorView::new("w", &shape, &data).unwrap();
        let e = Raw { dtype: DType::BF16 }.encode(&t, &EncodeCtx::default()).unwrap();
        assert_eq!(e.payload.len(), 8);
        assert_eq!(decode_any(&e, &SharedStore::default()).unwrap(), data);
        assert!(e.bits_per_weight() > 16.0, "params are counted in the size");
    }

    #[test]
    fn correction_is_added() {
        let shape = [3u64];
        let base = TensorView::new("w", &shape, &[1.0, 2.0, 3.0]).unwrap();
        let fix = TensorView::new("w.fix", &shape, &[0.5, 0.0, -1.0]).unwrap();
        let mut e = Raw { dtype: DType::F32 }.encode(&base, &EncodeCtx::default()).unwrap();
        e.correction = Some(Box::new(Raw { dtype: DType::F32 }.encode(&fix, &EncodeCtx::default()).unwrap()));
        assert_eq!(decode_any(&e, &SharedStore::default()).unwrap(), vec![1.5, 2.0, 2.0]);
    }
}
