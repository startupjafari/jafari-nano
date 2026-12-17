//! R-01 regression: a tiny hostile payload must not make a decoder allocate a huge tensor.

use nano_core::NanoError;
use nano_genome::{Encoded, SharedStore, check_bounded, decode, decode_bounded, lowrank};
use serde_json::json;

/// A rank-0 low-rank tensor: zero payload bytes, `rows × cols` zeros when decoded.
fn rank_zero(rows: u64, cols: u64) -> Encoded {
    Encoded {
        codec: lowrank::CODEC.to_string(),
        params: json!({"rows": rows, "cols": cols, "rank": 0, "dtype": "F16"}),
        payload: Vec::new(),
        shape: vec![rows, cols],
        shared_refs: Vec::new(),
        correction: None,
    }
}

#[test]
fn small_rank_zero_tensor_decodes() {
    let e = rank_zero(4, 8);
    assert_eq!(decode_bounded(&e, &SharedStore::default(), 32).unwrap(), vec![0.0; 32]);
    assert_eq!(decode(&e, &SharedStore::default()).unwrap().len(), 32);
}

#[test]
fn hostile_shape_is_refused_before_allocation() {
    // 2³² elements = 16 GiB of f32 from an empty payload; must fail without allocating.
    let e = rank_zero(1 << 16, 1 << 16);
    let err = decode_bounded(&e, &SharedStore::default(), 1 << 20).unwrap_err();
    assert!(matches!(err, NanoError::Integrity(_)), "{err:?}");
    assert!(check_bounded(&e, 1 << 20).is_err());
    assert!(check_bounded(&e, 1 << 32).is_ok()); // only the caller's limit stops it
    // Overflowing shapes are integrity errors, not panics.
    let mut o = rank_zero(4, 8);
    o.shape = vec![u64::MAX, 2];
    assert!(matches!(decode(&o, &SharedStore::default()), Err(NanoError::Integrity(_))));
}

#[test]
fn correction_must_match_the_tensor_shape() {
    let mut e = rank_zero(4, 8);
    e.correction = Some(Box::new(rank_zero(1 << 16, 1 << 16)));
    let err = decode_bounded(&e, &SharedStore::default(), 1 << 30).unwrap_err();
    assert!(matches!(err, NanoError::Integrity(_)), "{err:?}");
    // A same-shaped correction is fine.
    e.correction = Some(Box::new(rank_zero(4, 8)));
    assert_eq!(decode_bounded(&e, &SharedStore::default(), 32).unwrap().len(), 32);
}
