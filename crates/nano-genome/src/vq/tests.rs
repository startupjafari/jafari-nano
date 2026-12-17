use super::util::Rng;
use super::*;
use crate::metrics::compare;
use crate::{EncodeCtx, decode as decode_any};

fn gauss(rng: &mut Rng) -> f32 {
    let u = rng.next_f64().max(1e-12);
    let v = rng.next_f64();
    ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
}

/// Gaussian matrix whose row norms span ~30× (like real LLM layers).
fn matrix(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..rows * cols).map(|i| gauss(&mut rng) * 0.01 * (1.0 + 30.0 * ((i / cols) % 7) as f32 / 6.0)).collect()
}

fn small(cfg: VqConfig) -> VqConfig {
    VqConfig { max_iters: 12, ..cfg }
}

fn roundtrip(cfg: VqConfig, rows: usize, cols: usize, ctx: &EncodeCtx<'_>) -> (Encoded, Vec<f32>, Vec<f32>) {
    let data = matrix(rows, cols, 7);
    let shape = [rows as u64, cols as u64];
    let t = TensorView::new("w", &shape, &data).unwrap();
    let e = VqCodec::new(cfg).encode(&t, ctx).unwrap();
    let store = ctx.shared.cloned().unwrap_or_default();
    let out = decode_any(&e, &store).unwrap();
    assert_eq!(out.len(), rows * cols);
    (e, data, out)
}

fn families() -> Vec<VqConfig> {
    vec![
        VqConfig::new(Family::Vq, 4, 6),
        VqConfig::new(Family::Pq { subspaces: 3 }, 2, 5),
        VqConfig::new(Family::Rvq { stages: 3 }, 4, 4),
        VqConfig::new(Family::Aq { codebooks: 2, beam: 4 }, 4, 5),
    ]
}

#[test]
fn round_trip_shapes_every_family_and_scale() {
    for cfg in families() {
        for scale in [ScaleMode::None, ScaleMode::Row, ScaleMode::Group(8)] {
            // 30 columns: not divisible by 4 → one padded block per row.
            let (e, w, w_hat) = roundtrip(small(cfg.clone().with_scale(scale)), 24, 30, &EncodeCtx::default());
            let s = compare(&w, &w_hat, 30, None);
            assert!(s.rel_fro < 0.8, "{} {scale:?}: rel_fro {}", e.codec, s.rel_fro);
            assert_eq!(e.shape, vec![24, 30]);
        }
    }
}

#[test]
fn deterministic_for_seed() {
    for cfg in families() {
        let a = roundtrip(small(cfg.clone()), 32, 16, &EncodeCtx::default()).0;
        let b = roundtrip(small(cfg.clone()), 32, 16, &EncodeCtx::default()).0;
        assert_eq!(a.payload, b.payload, "{}", a.codec);
        let ctx = EncodeCtx { seed: 99, ..EncodeCtx::default() };
        let c = roundtrip(small(cfg), 32, 16, &ctx).0;
        assert_ne!(a.payload, c.payload, "{}: seed must matter", a.codec);
    }
}

#[test]
fn size_accounting_and_padding() {
    // 10 rows × 7 cols, d = 4 → 2 blocks per row (1 padded column), k = 3.
    let cfg = VqConfig::new(Family::Vq, 4, 3);
    let (e, _, _) = roundtrip(cfg, 10, 7, &EncodeCtx::default());
    let scales = 10 * 2;
    let book = 8 * 4 * 2;
    let codes = (10 * 2 * 3usize).div_ceil(8);
    assert_eq!(e.payload.len(), scales + book + codes);
    assert!(e.bits_per_weight() > 3.0 / 4.0, "padding and side data are counted");

    let cfg = VqConfig::new(Family::Rvq { stages: 2 }, 4, 3).with_scale(ScaleMode::Group(4));
    let (e, _, _) = roundtrip(cfg, 10, 7, &EncodeCtx::default());
    assert_eq!(e.payload.len(), 10 * 2 * 2 + 2 * 8 * 4 * 2 + (10 * 2 * 2 * 3usize).div_ceil(8));
}

#[test]
fn more_stages_and_row_scales_help() {
    let rel = |cfg: VqConfig| {
        let (_, w, w_hat) = roundtrip(small(cfg), 64, 64, &EncodeCtx::default());
        compare(&w, &w_hat, 64, None).rel_fro
    };
    let r1 = rel(VqConfig::new(Family::Rvq { stages: 1 }, 4, 6));
    let r3 = rel(VqConfig::new(Family::Rvq { stages: 3 }, 4, 6));
    assert!(r3 < r1 * 0.6, "rvq3 {r3} vs rvq1 {r1}");
    let none = rel(VqConfig::new(Family::Vq, 2, 4).with_scale(ScaleMode::None));
    let row = rel(VqConfig::new(Family::Vq, 2, 4).with_scale(ScaleMode::Row));
    assert!(row < none, "row scales {row} vs none {none}");
}

#[test]
fn importance_weighting_reduces_output_error() {
    let (rows, cols) = (64, 32);
    let data = matrix(rows, cols, 3);
    let shape = [rows as u64, cols as u64];
    let t = TensorView::new("w", &shape, &data).unwrap();
    // First 4 columns carry almost all activation energy.
    let imp: Vec<f32> = (0..cols).map(|j| if j < 4 { 100.0 } else { 0.01 }).collect();
    let cfg = small(VqConfig::new(Family::Vq, 4, 4));
    let plain = VqCodec::new(cfg.clone()).encode(&t, &EncodeCtx::default()).unwrap();
    let ctx = EncodeCtx { calibration: Calibration { importance: Some(&imp), hessian: None }, ..EncodeCtx::default() };
    let weighted = VqCodec::new(cfg).encode(&t, &ctx).unwrap();
    let store = SharedStore::default();
    let e_plain = compare(&data, &decode_any(&plain, &store).unwrap(), cols, Some(&imp)).output_rel.unwrap();
    let e_w = compare(&data, &decode_any(&weighted, &store).unwrap(), cols, Some(&imp)).output_rel.unwrap();
    assert!(e_w < e_plain * 0.8, "weighted {e_w} vs plain {e_plain}");
}

#[test]
fn shared_codebook_is_counted_once() {
    let shape = [32u64, 24];
    let mats: Vec<Vec<f32>> = (0..3).map(|s| matrix(32, 24, 100 + s)).collect();
    let views: Vec<TensorView<'_>> = mats.iter().map(|m| TensorView::new("w", &shape, m).unwrap()).collect();
    for cfg in families() {
        let cfg = small(cfg);
        let blob = train_shared(&views, &cfg, 5).unwrap();
        let mut store = SharedStore::default();
        store.blobs.insert("role".into(), blob.clone());
        let ctx = EncodeCtx { shared: Some(&store), ..EncodeCtx::default() };
        let shared_codec = VqCodec::new(cfg.clone().with_shared("role"));
        let own_codec = VqCodec::new(cfg.clone());
        let mut own_total = 0;
        let mut shared_total = 0;
        for (v, m) in views.iter().zip(&mats) {
            let es = shared_codec.encode(v, &ctx).unwrap();
            let eo = own_codec.encode(v, &EncodeCtx::default()).unwrap();
            assert_eq!(es.shared_refs, vec!["role".to_string()]);
            // The shared payload lacks exactly the codebook bytes.
            assert_eq!(eo.payload.len() - es.payload.len(), blob.data.len(), "{}", es.codec);
            let w_hat = decode_any(&es, &store).unwrap();
            assert!(compare(m, &w_hat, 24, None).rel_fro < 0.8);
            // Decoding without the store is an integrity error, not a panic.
            assert!(matches!(decode_any(&es, &SharedStore::default()), Err(NanoError::Integrity(_))));
            own_total += eo.stored_bytes();
            shared_total += es.stored_bytes();
        }
        assert_eq!(store.total_bytes(), shared_blob_bytes(&blob));
        // Three own codebooks vs one shared.
        assert!(shared_total + store.total_bytes() < own_total, "{}", cfg.family.codec());
    }
}

#[test]
fn shared_geometry_mismatch_is_rejected() {
    let shape = [16u64, 16];
    let m = matrix(16, 16, 1);
    let v = TensorView::new("w", &shape, &m).unwrap();
    let blob = train_shared(&[v], &small(VqConfig::new(Family::Vq, 4, 4)), 1).unwrap();
    let mut store = SharedStore::default();
    store.blobs.insert("x".into(), blob);
    let ctx = EncodeCtx { shared: Some(&store), ..EncodeCtx::default() };
    let r = VqCodec::new(VqConfig::new(Family::Vq, 4, 5).with_shared("x")).encode(&v, &ctx);
    assert!(matches!(r, Err(NanoError::Integrity(_))));
    let r = VqCodec::new(VqConfig::new(Family::Vq, 4, 4).with_shared("missing")).encode(&v, &ctx);
    assert!(matches!(r, Err(NanoError::InvalidInput(_))));
}

#[test]
fn corrupt_input_is_an_integrity_error() {
    let (e, _, _) = roundtrip(VqConfig::new(Family::Vq, 4, 4), 8, 8, &EncodeCtx::default());
    let store = SharedStore::default();
    let mut t = e.clone();
    t.payload.pop();
    assert!(matches!(decode_any(&t, &store), Err(NanoError::Integrity(_))));
    let mut t = e.clone();
    t.params["k"] = 40.into();
    assert!(matches!(decode_any(&t, &store), Err(NanoError::Integrity(_))));
    let mut t = e.clone();
    t.params["rows"] = 9.into();
    assert!(matches!(decode_any(&t, &store), Err(NanoError::Integrity(_))));
    let mut t = e.clone();
    t.params["m"] = 2.into();
    assert!(matches!(decode_any(&t, &store), Err(NanoError::Integrity(_))));
    let mut t = e;
    // A NaN scale (f16 0x7e00) is rejected.
    t.payload[0] = 0x00;
    t.payload[1] = 0x7e;
    assert!(matches!(decode_any(&t, &store), Err(NanoError::Integrity(_))));
}

#[test]
fn bad_config_and_input_are_rejected() {
    let shape = [4u64, 4];
    let m = matrix(4, 4, 1);
    let v = TensorView::new("w", &shape, &m).unwrap();
    for cfg in [
        VqConfig::new(Family::Vq, 0, 4),
        VqConfig::new(Family::Vq, 4, 17),
        VqConfig::new(Family::Rvq { stages: 9 }, 4, 4),
        VqConfig::new(Family::Pq { subspaces: 3 }, 4, 4),
        VqConfig::new(Family::Aq { codebooks: 2, beam: 0 }, 4, 4),
    ] {
        assert!(VqCodec::new(cfg).encode(&v, &EncodeCtx::default()).is_err());
    }
    let imp = [1.0f32; 3];
    let ctx = EncodeCtx { calibration: Calibration { importance: Some(&imp), hessian: None }, ..EncodeCtx::default() };
    assert!(VqCodec::new(VqConfig::new(Family::Vq, 2, 2)).encode(&v, &ctx).is_err());
}

#[test]
fn lut_matvec_matches_dense() {
    let (rows, cols) = (20, 30);
    let mut rng = Rng::new(4);
    let x: Vec<f32> = (0..cols).map(|_| gauss(&mut rng)).collect();
    let cases = [
        VqConfig::new(Family::Vq, 4, 5),
        VqConfig::new(Family::Pq { subspaces: 2 }, 3, 4).with_scale(ScaleMode::Group(6)),
        VqConfig::new(Family::Rvq { stages: 2 }, 4, 4).with_scale(ScaleMode::Group(8)),
        VqConfig::new(Family::Aq { codebooks: 2, beam: 2 }, 2, 4).with_scale(ScaleMode::None),
    ];
    for cfg in cases {
        let (e, _, w_hat) = roundtrip(small(cfg), rows, cols, &EncodeCtx::default());
        let y = lut_matvec(&e, &SharedStore::default(), &x).unwrap();
        // The bounded-memory per-block path must agree with the whole-table path.
        let y_block = VqMatrix::parse(&e, &SharedStore::default()).unwrap().lut_matvec_with(&x, 0).unwrap();
        for (a, b) in y.iter().zip(&y_block) {
            assert!((a - b).abs() <= 1e-5 * (1.0 + a.abs()), "{}: {a} vs {b}", e.codec);
        }
        for r in 0..rows {
            let dense: f64 = (0..cols).map(|j| f64::from(w_hat[r * cols + j]) * f64::from(x[j])).sum();
            let tol = 1e-4 * (1.0 + dense.abs());
            assert!((f64::from(y[r]) - dense).abs() < tol, "{} row {r}: {} vs {dense}", e.codec, y[r]);
        }
    }
    let (e, _, _) =
        roundtrip(VqConfig::new(Family::Vq, 4, 3).with_scale(ScaleMode::Group(6)), 4, 12, &EncodeCtx::default());
    assert!(matches!(lut_matvec(&e, &SharedStore::default(), &[0.0; 12]), Err(NanoError::Unsupported(_))));
    assert!(lut_matvec(&e, &SharedStore::default(), &[0.0; 11]).is_err());
}
