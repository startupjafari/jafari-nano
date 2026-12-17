//! `lossless-bf16` / `lossless-f16`: bit-exact reversible compression of half-precision
//! weights.
//!
//! Trained weights occupy a narrow band of magnitudes, so their **exponent** field is
//! very skewed (≈ 2.5–3 bits of entropy out of 8 for bf16), while sign and mantissa are
//! close to uniform. Each value is split into fields that are stored as separate streams;
//! every stream is rANS-coded ([`crate::entropy`]) when that is smaller than tight bit
//! packing, otherwise packed (a 1-byte mode flag says which). This is the idea of
//! DFloat11 / ZipNN (exponent entropy coding), with rANS instead of Huffman.
//!
//! | dtype | fields (bits)                                   |
//! |-------|-------------------------------------------------|
//! | bf16  | exponent (8) · sign+mantissa (1+7)              |
//! | f16   | exponent (5) · sign+mantissa high (1+2) · mantissa low (8) |
//!
//! Payload: the field streams in that order, each `u8 mode | varint len | bytes`.
//! Decoding is exact for **every** 16-bit pattern, including NaN payloads, signalling
//! NaNs, ±0, subnormals and ±inf: the bit-level API ([`encode_bits`] / [`decode_bits`])
//! never goes through floating-point arithmetic. The [`TensorCodec`] path takes f32 and
//! refuses values that are not exactly representable in the target dtype.

use crate::bitpack::{get_len, pack, put_varint, unpack};
use crate::scalar::matrix_dims;
use crate::{EncodeCtx, Encoded, TensorCodec, TensorView, entropy};
use nano_core::{NanoError, NanoResult};
use nano_tensor::{bf16_to_f32, f16_to_f32, f32_to_f16};

pub const CODEC_BF16: &str = "lossless-bf16";
pub const CODEC_F16: &str = "lossless-f16";

/// Source half-precision format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Half {
    Bf16,
    F16,
}

impl Half {
    pub fn codec(self) -> &'static str {
        match self {
            Half::Bf16 => CODEC_BF16,
            Half::F16 => CODEC_F16,
        }
    }

    /// Field widths in storage order.
    fn fields(self) -> &'static [u8] {
        match self {
            Half::Bf16 => &[8, 8],
            Half::F16 => &[5, 3, 8],
        }
    }

    fn split(self, b: u16, out: &mut [u8; 3]) {
        match self {
            Half::Bf16 => {
                out[0] = ((b >> 7) & 0xff) as u8;
                out[1] = (((b >> 15) << 7) | (b & 0x7f)) as u8;
            }
            Half::F16 => {
                out[0] = ((b >> 10) & 0x1f) as u8;
                out[1] = (((b >> 15) << 2) | ((b >> 8) & 3)) as u8;
                out[2] = (b & 0xff) as u8;
            }
        }
    }

    fn join(self, f: [u8; 3]) -> u16 {
        let [a, b, c] = f.map(u16::from);
        match self {
            Half::Bf16 => ((b >> 7) << 15) | (a << 7) | (b & 0x7f),
            Half::F16 => ((b >> 2) << 15) | (a << 10) | ((b & 3) << 8) | c,
        }
    }

    fn from_codec(name: &str) -> Option<Self> {
        match name {
            CODEC_BF16 => Some(Half::Bf16),
            CODEC_F16 => Some(Half::F16),
            _ => None,
        }
    }
}

const MODE_PACKED: u8 = 0;
const MODE_RANS: u8 = 1;

fn put_field(out: &mut Vec<u8>, symbols: &[u8], bits: u8) {
    let packed = pack(symbols, bits);
    let coded = entropy::encode(symbols);
    let (mode, body) = if coded.len() < packed.len() { (MODE_RANS, coded) } else { (MODE_PACKED, packed) };
    out.push(mode);
    put_varint(out, body.len() as u64);
    out.extend_from_slice(&body);
}

fn get_field(buf: &[u8], pos: &mut usize, bits: u8, n: usize) -> NanoResult<Vec<u8>> {
    let mode = *buf.get(*pos).ok_or_else(|| bad("missing field"))?;
    *pos += 1;
    let len = get_len(buf, pos, buf.len())?;
    let body = buf.get(*pos..*pos + len).ok_or_else(|| bad("field longer than the payload"))?;
    *pos += len;
    let syms = match mode {
        MODE_PACKED => unpack(body, bits, n)?,
        MODE_RANS => entropy::decode(body, n)?,
        _ => return Err(bad("unknown field mode")),
    };
    if syms.len() != n || syms.iter().any(|&s| u32::from(s) >> bits != 0) {
        return Err(bad("field does not match the shape"));
    }
    Ok(syms)
}

fn bad(msg: &str) -> NanoError {
    NanoError::Integrity(format!("lossless: {msg}"))
}

/// Encode raw 16-bit patterns (bit-exact for every pattern).
pub fn encode_bits(bits: &[u16], kind: Half, shape: &[u64]) -> NanoResult<Encoded> {
    if nano_tensor::numel(shape) != bits.len() as u64 {
        return Err(NanoError::InvalidInput(format!("lossless: {} values for shape {shape:?}", bits.len())));
    }
    let widths = kind.fields();
    let mut streams: Vec<Vec<u8>> = widths.iter().map(|_| Vec::with_capacity(bits.len())).collect();
    let mut f = [0u8; 3];
    for &b in bits {
        kind.split(b, &mut f);
        for (k, s) in streams.iter_mut().enumerate() {
            s.push(f[k]);
        }
    }
    let mut payload = Vec::new();
    for (s, &w) in streams.iter().zip(widths) {
        put_field(&mut payload, s, w);
    }
    Ok(Encoded {
        codec: kind.codec().into(),
        params: serde_json::json!({}),
        payload,
        shape: shape.to_vec(),
        shared_refs: Vec::new(),
        correction: None,
    })
}

/// Decode to the exact 16-bit patterns.
pub fn decode_bits(e: &Encoded) -> NanoResult<Vec<u16>> {
    let kind = Half::from_codec(&e.codec).ok_or_else(|| bad("not a lossless tensor"))?;
    let (rows, cols) = matrix_dims(&e.shape)?;
    let n = rows * cols;
    let mut pos = 0;
    let mut fields = Vec::with_capacity(3);
    for &w in kind.fields() {
        fields.push(get_field(&e.payload, &mut pos, w, n)?);
    }
    if pos != e.payload.len() {
        return Err(bad("trailing bytes"));
    }
    // Specialized joins: this loop runs once per weight of the model.
    Ok(match kind {
        Half::Bf16 => fields[0].iter().zip(&fields[1]).map(|(&a, &b)| kind.join([a, b, 0])).collect(),
        Half::F16 => {
            fields[0].iter().zip(&fields[1]).zip(&fields[2]).map(|((&a, &b), &c)| kind.join([a, b, c])).collect()
        }
    })
}

/// Decoder of both lossless codecs (to f32; exact, as every bf16/f16 value is an f32).
pub fn decode(e: &Encoded) -> NanoResult<Vec<f32>> {
    let kind = Half::from_codec(&e.codec).ok_or_else(|| bad("not a lossless tensor"))?;
    let bits = decode_bits(e)?;
    Ok(match kind {
        Half::Bf16 => bits.into_iter().map(bf16_to_f32).collect(),
        Half::F16 => bits.into_iter().map(f16_to_f32).collect(),
    })
}

/// Reversible codec for tensors whose values are exact bf16 / f16 numbers.
#[derive(Debug, Clone, Copy)]
pub struct Lossless {
    pub kind: Half,
}

impl TensorCodec for Lossless {
    fn id(&self) -> String {
        self.kind.codec().into()
    }

    fn lossless(&self) -> bool {
        true
    }

    fn encode(&self, t: &TensorView<'_>, _ctx: &EncodeCtx<'_>) -> NanoResult<Encoded> {
        let not_exact = || NanoError::InvalidInput(format!("{}: values are not exact {:?}", t.name, self.kind));
        let bits: Vec<u16> = match self.kind {
            Half::Bf16 => t
                .data
                .iter()
                .map(|v| {
                    let b = v.to_bits();
                    if b & 0xffff == 0 { Ok((b >> 16) as u16) } else { Err(not_exact()) }
                })
                .collect::<NanoResult<_>>()?,
            Half::F16 => t
                .data
                .iter()
                .map(|v| {
                    let h = f32_to_f16(*v);
                    if f16_to_f32(h).to_bits() == v.to_bits() { Ok(h) } else { Err(not_exact()) }
                })
                .collect::<NanoResult<_>>()?,
        };
        encode_bits(&bits, self.kind, t.shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rotate::SplitMix64;
    use crate::{SharedStore, decode as decode_any};

    fn specials() -> Vec<u16> {
        vec![
            0x0000, 0x8000, // ±0
            0x0001, 0x8001, 0x007f, 0x03ff, // subnormals (bf16 and f16 patterns)
            0x7f80, 0xff80, 0x7c00, 0xfc00, // ±inf (bf16, f16)
            0x7fc0, 0x7f81, 0xffff, 0x7fa5, // bf16 quiet/signalling NaNs with payloads
            0x7e00, 0x7c01, 0xfd55, // f16 NaNs with payloads
            0x3f80, 0x3c00, 0x7f7f, 0x7bff, // 1.0 and the largest finite values
        ]
    }

    #[test]
    fn every_bit_pattern_roundtrips() {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        for kind in [Half::Bf16, Half::F16] {
            let e = encode_bits(&all, kind, &[256, 256]).unwrap();
            assert_eq!(decode_bits(&e).unwrap(), all, "{kind:?}");
            let e = encode_bits(&specials(), kind, &[specials().len() as u64]).unwrap();
            assert_eq!(decode_bits(&e).unwrap(), specials());
            let empty = encode_bits(&[], kind, &[0]).unwrap();
            assert!(decode_bits(&empty).unwrap().is_empty());
        }
    }

    #[test]
    fn weight_like_values_compress_and_roundtrip_through_f32() {
        let mut rng = SplitMix64::new(11);
        let vals: Vec<f32> = (0..50_000)
            .map(|_| {
                let s: f64 = (0..4).map(|_| rng.next_f64() - 0.5).sum();
                (s * 0.05) as f32
            })
            .collect();
        for kind in [Half::Bf16, Half::F16] {
            let exact: Vec<f32> = match kind {
                Half::Bf16 => vals.iter().map(|&v| bf16_to_f32(nano_tensor::f32_to_bf16(v))).collect(),
                Half::F16 => vals.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect(),
            };
            let shape = [exact.len() as u64];
            let t = TensorView::new("w", &shape, &exact).unwrap();
            let codec = Lossless { kind };
            assert!(codec.lossless());
            let e = codec.encode(&t, &EncodeCtx::default()).unwrap();
            let back = decode_any(&e, &SharedStore::default()).unwrap();
            assert!(back.iter().zip(&exact).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(e.bits_per_weight() < 14.0, "{kind:?}: {} bits", e.bits_per_weight());
        }
        // Not representable → refused, never silently rounded.
        let shape = [1u64];
        let t = TensorView::new("w", &shape, &[0.1f32]).unwrap();
        assert!(Lossless { kind: Half::Bf16 }.encode(&t, &EncodeCtx::default()).is_err());
        assert!(Lossless { kind: Half::F16 }.encode(&t, &EncodeCtx::default()).is_err());
    }

    #[test]
    fn nan_payloads_survive_the_f32_path_for_bf16() {
        let pats = specials();
        let vals: Vec<f32> = pats.iter().map(|&b| bf16_to_f32(b)).collect();
        let shape = [vals.len() as u64];
        let t = TensorView::new("w", &shape, &vals).unwrap();
        let e = Lossless { kind: Half::Bf16 }.encode(&t, &EncodeCtx::default()).unwrap();
        let back = decode_any(&e, &SharedStore::default()).unwrap();
        let bits: Vec<u16> = back.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        assert_eq!(bits, pats);
    }

    #[test]
    fn corrupt_payloads_are_errors() {
        let mut rng = SplitMix64::new(5);
        let data: Vec<u16> = (0..4000).map(|_| 0x3c00 | (rng.next_u64() as u16 & 0x03ff)).collect();
        let e = encode_bits(&data, Half::Bf16, &[4000]).unwrap();
        let mut c = e.clone();
        c.payload.pop();
        assert!(decode_bits(&c).is_err());
        let mut c = e.clone();
        c.payload[0] = 7;
        assert!(decode_bits(&c).is_err());
        let mut c = e.clone();
        c.shape = vec![4001];
        assert!(decode_bits(&c).is_err());
        for i in 0..e.payload.len().min(400) {
            let mut c = e.clone();
            c.payload[i] ^= 0xa5;
            let _ = decode_bits(&c); // must not panic
        }
    }
}
