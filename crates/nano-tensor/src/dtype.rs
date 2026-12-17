//! Element types and conversions.

use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};

/// Element type of a stored tensor (safetensors names, plus the codes `.jng` reuses).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
}

impl DType {
    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            DType::F64 | DType::I64 => 8,
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::BF16 | DType::I16 => 2,
            DType::I8 | DType::U8 | DType::Bool => 1,
        }
    }

    /// Parse a safetensors dtype string (`"BF16"`, `"F32"`, …).
    pub fn from_safetensors(s: &str) -> NanoResult<DType> {
        Ok(match s {
            "F64" => DType::F64,
            "F32" => DType::F32,
            "F16" => DType::F16,
            "BF16" => DType::BF16,
            "I64" => DType::I64,
            "I32" => DType::I32,
            "I16" => DType::I16,
            "I8" => DType::I8,
            "U8" => DType::U8,
            "BOOL" => DType::Bool,
            other => return Err(NanoError::Unsupported(format!("safetensors dtype {other}"))),
        })
    }

    /// The safetensors spelling of this dtype.
    pub fn safetensors_name(self) -> &'static str {
        match self {
            DType::F64 => "F64",
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::BF16 => "BF16",
            DType::I64 => "I64",
            DType::I32 => "I32",
            DType::I16 => "I16",
            DType::I8 => "I8",
            DType::U8 => "U8",
            DType::Bool => "BOOL",
        }
    }

    /// Floating-point element type (weights that codecs may transform).
    pub fn is_float(self) -> bool {
        matches!(self, DType::F64 | DType::F32 | DType::F16 | DType::BF16)
    }
}

/// bf16 bits → f32 (exact).
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// f32 → bf16 bits, round to nearest even (NaN stays NaN).
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}

/// f16 bits → f32 (exact).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

/// f32 → f16 bits, round to nearest even.
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}

/// Convert little-endian raw bytes of `dtype` to f32. Integer and bool tensors are
/// converted by value (they are not weights, but callers may want to inspect them).
pub fn to_f32_vec(dtype: DType, bytes: &[u8]) -> NanoResult<Vec<f32>> {
    let n = dtype.size();
    if !bytes.len().is_multiple_of(n) {
        return Err(NanoError::Integrity(format!(
            "{} bytes are not a whole number of {dtype:?} elements",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / n);
    match dtype {
        DType::F32 => out.extend(bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c))),
        DType::BF16 => out.extend(bytes.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c)))),
        DType::F16 => out.extend(bytes.as_chunks::<2>().0.iter().map(|c| f16_to_f32(u16::from_le_bytes(*c)))),
        DType::F64 => out.extend(bytes.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c) as f32)),
        DType::I64 => out.extend(bytes.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c) as f32)),
        DType::I32 => out.extend(bytes.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c) as f32)),
        DType::I16 => out.extend(bytes.as_chunks::<2>().0.iter().map(|c| f32::from(i16::from_le_bytes(*c)))),
        DType::I8 => out.extend(bytes.iter().map(|&b| f32::from(b as i8))),
        DType::U8 | DType::Bool => out.extend(bytes.iter().map(|&b| f32::from(b))),
    }
    Ok(out)
}

/// Encode f32 values as little-endian bytes of a float `dtype` (rounding to nearest even).
pub fn from_f32_slice(dtype: DType, values: &[f32]) -> NanoResult<Vec<u8>> {
    let mut out = Vec::with_capacity(values.len() * dtype.size());
    match dtype {
        DType::F32 => values.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
        DType::BF16 => values.iter().for_each(|&v| out.extend_from_slice(&f32_to_bf16(v).to_le_bytes())),
        DType::F16 => values.iter().for_each(|&v| out.extend_from_slice(&f32_to_f16(v).to_le_bytes())),
        DType::F64 => values.iter().for_each(|&v| out.extend_from_slice(&f64::from(v).to_le_bytes())),
        other => return Err(NanoError::Unsupported(format!("encoding f32 values as {other:?}"))),
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip_is_exact_for_bf16_values() {
        for bits in [0u16, 0x3f80, 0xbf80, 0x7f7f, 0x0001, 0x8000, 0x4049] {
            assert_eq!(f32_to_bf16(bf16_to_f32(bits)), bits);
        }
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        // 1 + 2^-8 lies exactly between two bf16 values; ties go to the even mantissa (1.0).
        assert_eq!(f32_to_bf16(1.0 + 2f32.powi(-8)), 0x3f80);
        assert_eq!(f32_to_bf16(1.0 + 3.0 * 2f32.powi(-8)), 0x3f82);
    }

    #[test]
    fn conversions_cover_all_float_types() {
        let v = [1.5f32, -2.25, 0.0];
        for dt in [DType::F32, DType::F16, DType::BF16, DType::F64] {
            let bytes = from_f32_slice(dt, &v).unwrap();
            assert_eq!(to_f32_vec(dt, &bytes).unwrap(), v);
        }
    }

    #[test]
    fn ragged_bytes_are_an_integrity_error() {
        assert!(to_f32_vec(DType::F32, &[0, 0, 0]).is_err());
    }
}
