//! Container behaviour: round trip, multi-volume, forward compatibility, corruption,
//! hostile inputs, concurrent reads.

use nano_core::NanoError;
use nano_genome::raw::Raw;
use nano_genome::{EncodeCtx, Encoded, SharedBlob, SharedStore, TensorCodec, TensorView};
use nano_jng::format::{FOOTER_LEN, Footer, HEADER_LEN, Header, REQ_SPANNED_BLOBS, volume_path};
use nano_jng::{JngOptions, JngReader, JngWriter, SectionKind};
use nano_tensor::{DType, TensorSource};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn values(n: usize, seed: u32) -> Vec<f32> {
    (0..n).map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) % 2001) as f32 / 1000.0 - 1.0).collect()
}

fn encode(dtype: DType, shape: &[u64], data: &[f32]) -> Encoded {
    let t = TensorView::new("t", shape, data).unwrap();
    Raw { dtype }.encode(&t, &EncodeCtx::default()).unwrap()
}

/// `(name, shape, dtype)` of the sample tensors.
fn sample_tensors() -> Vec<(String, Vec<u64>, DType)> {
    vec![
        ("embed.weight".into(), vec![64, 32], DType::BF16),
        ("layer.0.q.weight".into(), vec![32, 32], DType::F32),
        ("layer.0.norm".into(), vec![32], DType::F16),
        ("big.weight".into(), vec![96, 40], DType::BF16),
        ("scalar".into(), vec![], DType::F32),
    ]
}

fn sample_encoded() -> Vec<(String, Encoded)> {
    sample_tensors()
        .into_iter()
        .enumerate()
        .map(|(i, (name, shape, dtype))| {
            let n = nano_tensor::numel(&shape) as usize;
            let mut e = encode(dtype, &shape, &values(n, i as u32));
            if name == "layer.0.q.weight" {
                // Two levels of nested correction.
                let mut c1 = encode(DType::F32, &shape, &values(n, 100));
                c1.correction = Some(Box::new(encode(DType::BF16, &shape, &values(n, 200))));
                e.correction = Some(Box::new(c1));
            }
            (name, e)
        })
        .collect()
}

fn write_sample(path: &Path, options: JngOptions) -> nano_jng::JngSummary {
    let mut w = JngWriter::create(path, options).unwrap();
    w.add_json_section(SectionKind::MODEL_MANIFEST, &serde_json::json!({"name": "sample"})).unwrap();
    w.add_named_section(SectionKind::ARCHITECTURE, "config.json", br#"{"hidden_size":32}"#).unwrap();
    w.add_named_section(SectionKind::TOKENIZER, "tokenizer.json", &vec![b'x'; 3000]).unwrap();
    w.add_named_section(SectionKind::LICENSE_TEXT, "LICENSE", b"Apache License 2.0 ...").unwrap();
    let mut shared = SharedStore::default();
    shared.blobs.insert(
        "codebook.0".into(),
        SharedBlob { kind: "codebook".into(), params: serde_json::json!({"k": 4}), data: vec![7u8; 100] },
    );
    w.add_shared(&shared).unwrap();
    for (name, e) in sample_encoded() {
        w.add_tensor_typed(&name, &e, Some(DType::BF16)).unwrap();
    }
    w.add_json_section(SectionKind::RUNTIME_CONFIG, &serde_json::json!({"threads": 4})).unwrap();
    w.finish().unwrap()
}

fn same_encoded(a: &Encoded, b: &Encoded) {
    assert_eq!(a.codec, b.codec);
    assert_eq!(a.params, b.params);
    assert_eq!(a.payload, b.payload);
    assert_eq!(a.shape, b.shape);
    assert_eq!(a.shared_refs, b.shared_refs);
    match (&a.correction, &b.correction) {
        (Some(x), Some(y)) => same_encoded(x, y),
        (None, None) => {}
        _ => panic!("correction presence differs"),
    }
}

fn check_contents(r: &JngReader) {
    let expected = sample_encoded();
    assert_eq!(r.tensor_count(), expected.len());
    let names: Vec<String> = r.tensors().into_iter().map(|t| t.name).collect();
    assert_eq!(names, expected.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>());
    for (name, e) in &expected {
        same_encoded(&r.read_encoded(name).unwrap(), e);
        let decoded = r.read_f32(name).unwrap();
        assert_eq!(decoded, nano_genome::decode(e, &SharedStore::default()).unwrap());
        let meta = r.tensor(name).unwrap();
        assert_eq!(meta.stored_bytes, e.stored_bytes(), "{name}");
        assert!((meta.effective_bits - e.bits_per_weight()).abs() < 1e-9);
    }
    assert_eq!(r.tensor("layer.0.q.weight").unwrap().corrections, 2);
    let tok = r.read_section(SectionKind::TOKENIZER, Some("tokenizer.json")).unwrap().unwrap();
    assert_eq!(tok, vec![b'x'; 3000]);
    assert_eq!(
        r.read_section_json(SectionKind::RUNTIME_CONFIG, None).unwrap().unwrap(),
        serde_json::json!({"threads": 4})
    );
    assert!(r.read_section(SectionKind::BENCHMARK_RESULTS, None).unwrap().is_none());
    assert_eq!(r.shared_store().unwrap().blobs["codebook.0"].data, vec![7u8; 100]);
    // Rows: raw fast path and the decode-and-slice path (tensor with corrections).
    let full = r.read_f32("big.weight").unwrap();
    assert_eq!(r.read_rows_f32("big.weight", 10, 5).unwrap(), full[400..600]);
    let q = r.read_f32("layer.0.q.weight").unwrap();
    assert_eq!(r.read_rows_f32("layer.0.q.weight", 31, 1).unwrap(), q[31 * 32..]);
    assert!(r.read_rows_f32("big.weight", 95, 2).is_err());
    let report = r.verify().unwrap();
    assert!(report.is_ok(), "{report:?}");
    assert_eq!(report.blobs_checked, 5 + 1 + 5 + 2);
}

#[test]
fn single_file_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("m.jng");
    let s = write_sample(&p, JngOptions { set_uuid: Some([5; 16]), ..Default::default() });
    assert_eq!(s.volumes, vec![p.clone()]);
    assert_eq!(s.total_bytes, std::fs::metadata(&p).unwrap().len());
    assert_eq!(s.tensor_count, 5);
    let params: u64 = sample_tensors().iter().map(|t| nano_tensor::numel(&t.1)).sum();
    assert_eq!(s.logical_params, params);
    assert!((s.effective_bits_per_param - s.total_bytes as f64 * 8.0 / params as f64).abs() < 1e-9);
    assert_eq!(s.section_bytes["tokenizer"], 3000);
    assert_eq!(s.shared_bytes, 100);
    assert_eq!(s.required_features, 0);
    // Every byte is attributed somewhere.
    let parts = s.section_bytes.values().sum::<u64>() + s.tensor_payload_bytes + s.shared_bytes + s.index_bytes;
    assert_eq!(parts + s.framing_bytes, s.total_bytes);

    let r = JngReader::open(&p).unwrap();
    assert_eq!(r.set_uuid(), "05".repeat(16));
    assert_eq!(r.set_digest(), s.set_digest);
    assert_eq!(r.version(), (1, 0));
    assert_eq!(r.total_bytes(), s.total_bytes);
    assert_eq!(r.logical_params(), params);
    check_contents(&r);
    // TensorSource view.
    let infos = r.tensor_infos();
    assert_eq!(infos[0].dtype, DType::BF16);
    assert_eq!(infos[0].byte_len, 64 * 32 * 2);
    assert_eq!(infos[0].offset % 64, 0, "payloads are 64-byte aligned");
}

#[test]
fn payloads_are_aligned() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("m.jng");
    write_sample(&p, JngOptions { max_volume_bytes: Some(4096), ..Default::default() });
    let r = JngReader::open(&p).unwrap();
    for t in r.tensor_infos() {
        assert_eq!(t.offset % 64, 0, "{}", t.name);
    }
}

#[test]
fn multi_volume_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("m.jng");
    let max = 4096u64;
    let s = write_sample(&p, JngOptions { max_volume_bytes: Some(max), ..Default::default() });
    assert!(s.volumes.len() > 3, "{:?}", s.volume_bytes);
    // The 7680-byte tensor is larger than a volume: it is spanned.
    assert_eq!(s.required_features & REQ_SPANNED_BLOBS, REQ_SPANNED_BLOBS);
    for (i, v) in s.volumes.iter().enumerate() {
        assert_eq!(v, &volume_path(&p, i as u32));
        let len = std::fs::metadata(v).unwrap().len();
        assert_eq!(len, s.volume_bytes[i]);
        assert!(len <= max, "volume {i}: {len}");
    }
    assert_eq!(s.total_bytes, s.volume_bytes.iter().sum::<u64>());
    let r = JngReader::open(&p).unwrap();
    assert_eq!(r.volume_paths().len(), s.volumes.len());
    check_contents(&r);
}

#[test]
fn multi_volume_set_checks() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("m.jng");
    let s = write_sample(&p, JngOptions { max_volume_bytes: Some(4096), ..Default::default() });
    let n = s.volumes.len();
    // A volume from another set with the same name layout.
    let other = dir.path().join("o.jng");
    write_sample(&other, JngOptions { max_volume_bytes: Some(4096), ..Default::default() });
    let v2 = volume_path(&p, 2);
    let backup = std::fs::read(&v2).unwrap();
    std::fs::copy(volume_path(&other, 2), &v2).unwrap();
    assert!(matches!(JngReader::open(&p), Err(NanoError::Integrity(m)) if m.contains("another")));
    // Two volumes swapped.
    std::fs::write(&v2, &backup).unwrap();
    let v1 = volume_path(&p, 1);
    let b1 = std::fs::read(&v1).unwrap();
    std::fs::write(&v1, &backup).unwrap();
    std::fs::write(&v2, &b1).unwrap();
    assert!(matches!(JngReader::open(&p), Err(NanoError::Integrity(_))));
    std::fs::write(&v1, &b1).unwrap();
    std::fs::write(&v2, &backup).unwrap();
    JngReader::open(&p).unwrap();
    // The last volume is missing.
    let last = volume_path(&p, n as u32 - 1);
    std::fs::rename(&last, dir.path().join("moved")).unwrap();
    assert!(matches!(JngReader::open(&p), Err(NanoError::Integrity(m)) if m.contains("missing")));
    std::fs::rename(dir.path().join("moved"), &last).unwrap();
    // A middle volume truncated: its footer is gone.
    let len = std::fs::metadata(&v1).unwrap().len();
    std::fs::OpenOptions::new().write(true).open(&v1).unwrap().set_len(len - 10).unwrap();
    assert!(matches!(JngReader::open(&p), Err(NanoError::Integrity(_))));
}

#[test]
fn unknown_optional_section_is_skipped_and_required_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("m.jng");
    let mut w = JngWriter::create(&p, JngOptions::default()).unwrap();
    w.add_section_ext(SectionKind(9000), Some("future.bin"), false, b"from the future").unwrap();
    w.add_tensor("w", &encode(DType::F32, &[2], &[1.0, 2.0])).unwrap();
    w.finish().unwrap();
    let r = JngReader::open(&p).unwrap();
    let s = &r.sections()[0];
    assert!(!s.known);
    assert_eq!(s.kind_name, "unknown_9000");
    assert_eq!(r.read_f32("w").unwrap(), vec![1.0, 2.0]);
    assert!(r.verify().unwrap().is_ok());

    let mut w = JngWriter::create(&p, JngOptions::default()).unwrap();
    w.add_section_ext(SectionKind(9001), None, true, b"must understand").unwrap();
    w.finish().unwrap();
    assert!(matches!(JngReader::open(&p), Err(NanoError::Unsupported(_))));
}

/// Rewrite the header of `path` with `edit` applied (CRC recomputed).
fn patch_header(path: &Path, edit: impl Fn(&mut Header)) {
    let mut b = std::fs::read(path).unwrap();
    let mut h = Header::decode(b[..64].try_into().unwrap(), "t").unwrap();
    edit(&mut h);
    b[..64].copy_from_slice(&h.encode());
    std::fs::write(path, b).unwrap();
}

/// Rewrite the footer of `path` with `edit` applied (CRC recomputed).
fn patch_footer(path: &Path, edit: impl Fn(&mut Footer)) {
    let mut b = std::fs::read(path).unwrap();
    let at = b.len() - FOOTER_LEN as usize;
    let mut f = Footer::decode(b[at..].try_into().unwrap(), "t").unwrap();
    edit(&mut f);
    b[at..].copy_from_slice(&f.encode());
    std::fs::write(path, b).unwrap();
}

fn small_set(dir: &Path) -> PathBuf {
    let p = dir.join("s.jng");
    let mut w = JngWriter::create(&p, JngOptions::default()).unwrap();
    w.add_named_section(SectionKind::ARCHITECTURE, "config.json", b"{}").unwrap();
    w.add_tensor("a", &encode(DType::F32, &[4, 4], &values(16, 1))).unwrap();
    w.add_tensor("b", &encode(DType::BF16, &[8], &values(8, 2))).unwrap();
    w.finish().unwrap();
    p
}

#[test]
fn feature_bits_and_versions() {
    let dir = tempfile::tempdir().unwrap();
    let p = small_set(dir.path());
    let orig = std::fs::read(&p).unwrap();
    // Unknown optional bits are ignored.
    patch_header(&p, |h| h.optional_features |= 1 << 33);
    patch_footer(&p, |f| f.optional_features |= 1 << 40);
    JngReader::open(&p).unwrap();
    // Unknown required bits are refused, in the header or in the footer.
    std::fs::write(&p, &orig).unwrap();
    patch_header(&p, |h| h.required_features |= 1 << 7);
    assert!(matches!(JngReader::open(&p), Err(NanoError::Unsupported(m)) if m.contains("0x80")));
    std::fs::write(&p, &orig).unwrap();
    patch_footer(&p, |f| f.required_features |= 1 << 63);
    assert!(matches!(JngReader::open(&p), Err(NanoError::Unsupported(_))));
    // A newer minor version opens; a newer major version does not.
    std::fs::write(&p, &orig).unwrap();
    patch_header(&p, |h| h.version_minor = 7);
    patch_footer(&p, |f| f.version_minor = 7);
    assert_eq!(JngReader::open(&p).unwrap().version(), (1, 7));
    std::fs::write(&p, &orig).unwrap();
    patch_footer(&p, |f| f.version_major = 2);
    assert!(matches!(JngReader::open(&p), Err(NanoError::Unsupported(_))));
}

#[test]
fn flipped_payload_byte_names_the_tensor() {
    let dir = tempfile::tempdir().unwrap();
    let p = small_set(dir.path());
    let r = JngReader::open(&p).unwrap();
    let off = r.info("b").unwrap().offset as usize;
    drop(r);
    let mut bytes = std::fs::read(&p).unwrap();
    bytes[off + 3] ^= 0x10;
    std::fs::write(&p, &bytes).unwrap();
    // Opening reads only the index, so it still succeeds; the damaged tensor does not.
    let r = JngReader::open(&p).unwrap();
    r.read_f32("a").unwrap();
    assert!(matches!(r.read_f32("b"), Err(NanoError::Integrity(m)) if m.contains("tensor b")));
    let report = r.verify().unwrap();
    let items: Vec<&str> = report.damaged.iter().map(|d| d.item.as_str()).collect();
    assert_eq!(items, ["tensor b", "set digest"]);
    assert!(!report.digest_ok);
    assert!(matches!(report.into_result(), Err(NanoError::Integrity(m)) if m.contains("tensor b")));
}

#[test]
fn damaged_correction_and_section_are_named() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("m.jng");
    write_sample(&p, JngOptions::default());
    let mut bytes = std::fs::read(&p).unwrap();
    // Find the second correction of layer.0.q.weight via the index (read before damage).
    let r = JngReader::open(&p).unwrap();
    let enc = r.read_encoded("layer.0.q.weight").unwrap();
    let needle = &enc.correction.as_ref().unwrap().correction.as_ref().unwrap().payload;
    let at = bytes.windows(needle.len()).position(|w| w == needle.as_slice()).unwrap();
    let tok = bytes.windows(3000).position(|w| w.iter().all(|&b| b == b'x')).unwrap();
    drop(r);
    bytes[at] ^= 1;
    bytes[tok + 1500] = b'y';
    std::fs::write(&p, &bytes).unwrap();
    let r = JngReader::open(&p).unwrap();
    let items: Vec<String> = r.verify().unwrap().damaged.into_iter().map(|d| d.item).collect();
    assert_eq!(items, ["section tokenizer/tokenizer.json", "tensor layer.0.q.weight correction 2", "set digest"]);
    assert!(r.read_encoded("layer.0.q.weight").is_err());
    assert!(r.read_section(SectionKind::TOKENIZER, Some("tokenizer.json")).is_err());
}

#[test]
fn padding_damage_is_caught_by_the_set_digest() {
    let dir = tempfile::tempdir().unwrap();
    let p = small_set(dir.path());
    let mut bytes = std::fs::read(&p).unwrap();
    // The 2-byte config.json section sits at 64; bytes 66..128 are alignment padding that
    // belongs to no blob, so only the whole-set digest can notice damage there.
    assert_eq!(&bytes[64..66], b"{}");
    assert!(bytes[66..128].iter().all(|&b| b == 0));
    bytes[100] = 0xee;
    std::fs::write(&p, &bytes).unwrap();
    let r = JngReader::open(&p).unwrap();
    let report = r.verify().unwrap();
    assert!(!report.digest_ok);
    assert_eq!(report.damaged.len(), 1);
    assert_eq!(report.damaged[0].item, "set digest");
    // The header's reserved bytes are covered by the header CRC.
    let mut bytes = std::fs::read(&p).unwrap();
    bytes[55] ^= 1;
    std::fs::write(&p, &bytes).unwrap();
    assert!(matches!(JngReader::open(&p), Err(NanoError::Integrity(_))));
}

#[test]
fn every_truncation_is_an_integrity_error() {
    let dir = tempfile::tempdir().unwrap();
    let p = small_set(dir.path());
    let full = std::fs::read(&p).unwrap();
    let t = dir.path().join("t.jng");
    for len in 0..full.len() {
        std::fs::write(&t, &full[..len]).unwrap();
        match JngReader::open(&t) {
            Err(NanoError::Integrity(_)) => {}
            other => panic!("truncated to {len}: {other:?}"),
        }
    }
    // Trailing garbage: the footer is no longer at the end.
    let mut longer = full.clone();
    longer.extend_from_slice(&[0u8; 7]);
    std::fs::write(&t, &longer).unwrap();
    assert!(matches!(JngReader::open(&t), Err(NanoError::Integrity(_))));
}

#[test]
fn every_single_byte_flip_is_detected() {
    let dir = tempfile::tempdir().unwrap();
    let p = small_set(dir.path());
    let full = std::fs::read(&p).unwrap();
    let t = dir.path().join("t.jng");
    for i in 0..full.len() {
        let mut b = full.clone();
        b[i] ^= 0x01;
        std::fs::write(&t, &b).unwrap();
        // Either open refuses, or verify reports damage: never a panic, never silence.
        let detected = match JngReader::open(&t) {
            Err(NanoError::Integrity(_)) => true,
            Err(e) => panic!("byte {i}: unexpected error {e}"),
            Ok(r) => !r.verify().unwrap().is_ok(),
        };
        assert!(detected, "flip of byte {i} went unnoticed");
    }
}

/// Replace the index of a single-volume set with `index` (index and footer CRCs fixed).
fn replace_index(path: &Path, edit: impl Fn(&mut serde_json::Value)) {
    let bytes = std::fs::read(path).unwrap();
    let at = bytes.len() - FOOTER_LEN as usize;
    let f = Footer::decode(bytes[at..].try_into().unwrap(), "t").unwrap();
    let mut index: serde_json::Value =
        serde_json::from_slice(&bytes[f.index_offset as usize..(f.index_offset + f.index_len) as usize]).unwrap();
    edit(&mut index);
    let new = serde_json::to_vec(&index).unwrap();
    let mut out = bytes[..f.index_offset as usize].to_vec();
    out.extend_from_slice(&new);
    let f2 = Footer { index_len: new.len() as u64, index_crc32c: crc32c::crc32c(&new), ..f };
    out.extend_from_slice(&f2.encode());
    std::fs::write(path, out).unwrap();
}

#[test]
fn hostile_footer_lengths_are_refused_without_allocation() {
    let dir = tempfile::tempdir().unwrap();
    let p = small_set(dir.path());
    let orig = std::fs::read(&p).unwrap();
    for edit in [
        (|f: &mut Footer| f.index_len = u64::MAX) as fn(&mut Footer),
        |f| f.index_len = 1 << 40,
        |f| f.index_offset = u64::MAX - 3,
        |f| f.index_offset = u64::MAX - f.index_len - 10,
        |f| f.index_offset = 3,
        |f| f.volume_count = 0,
        |f| f.volume_count = 1_000_000,
        |f| f.volume_count = 2,
        |f| f.index_volume = 5,
        |f| f.set_uuid = [0; 16],
        |f| f.index_crc32c ^= 1,
    ] {
        std::fs::write(&p, &orig).unwrap();
        patch_footer(&p, edit);
        assert!(matches!(JngReader::open(&p), Err(NanoError::Integrity(_))), "{:?}", JngReader::open(&p));
    }
}

#[test]
fn hostile_index_entries_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let p = small_set(dir.path());
    let orig = std::fs::read(&p).unwrap();
    type Edit = fn(&mut serde_json::Value);
    let edits: Vec<(&str, Edit)> = vec![
        ("extent past data", |i| i["tensors"][0]["enc"]["blob"]["at"][0][2] = 1u64.into()),
        ("huge extent", |i| i["tensors"][0]["enc"]["blob"]["at"][0][2] = u64::MAX.into()),
        ("missing volume", |i| i["tensors"][0]["enc"]["blob"]["at"][0][0] = 3.into()),
        ("into header", |i| i["tensors"][0]["enc"]["blob"]["at"][0][1] = 0.into()),
        ("len mismatch", |i| i["tensors"][0]["enc"]["blob"]["len"] = (1u64 << 40).into()),
        ("huge shape", |i| i["tensors"][0]["enc"]["shape"] = serde_json::json!([1u64 << 40, 1u64 << 40])),
        ("too many dims", |i| i["tensors"][0]["enc"]["shape"] = serde_json::json!(vec![1; 17])),
        ("duplicate name", |i| i["tensors"][1]["name"] = "a".into()),
        ("empty name", |i| i["tensors"][1]["name"] = "".into()),
        ("bad dtype", |i| i["tensors"][1]["source_dtype"] = "Q4".into()),
        ("path traversal", |i| i["sections"][0]["name"] = "../../etc/passwd".into()),
        ("missing shared", |i| i["tensors"][0]["enc"]["shared_refs"] = serde_json::json!(["nope"])),
        ("wrong format", |i| i["format"] = "zip".into()),
        ("volume list", |i| i["volumes"] = serde_json::json!([10])),
        ("not an object", |i| *i = serde_json::json!([1, 2, 3])),
        ("correction shape", |i| {
            let c = i["tensors"][1]["enc"].clone();
            let mut c2 = c.clone();
            c2["shape"] = serde_json::json!([3]);
            i["tensors"][0]["enc"]["correction"] = c2;
        }),
        ("deep corrections", |i| {
            let base = i["tensors"][1]["enc"].clone();
            let mut e = base.clone();
            for _ in 0..12 {
                let mut outer = base.clone();
                outer["correction"] = e;
                e = outer;
            }
            i["tensors"][1]["enc"] = e;
        }),
        ("reversed extents", |i| {
            let at = i["tensors"][0]["enc"]["blob"]["at"][0].clone();
            let (v, o, l) = (at[0].as_u64().unwrap(), at[1].as_u64().unwrap(), at[2].as_u64().unwrap());
            i["tensors"][0]["enc"]["blob"]["at"] = serde_json::json!([[v, o + 32, l - 32], [v, o, 32]]);
        }),
    ];
    for (what, edit) in edits {
        std::fs::write(&p, &orig).unwrap();
        replace_index(&p, edit);
        assert!(matches!(JngReader::open(&p), Err(NanoError::Integrity(_))), "{what}: {:?}", JngReader::open(&p));
    }
    // Sanity: an unmodified index passes through `replace_index` and opens.
    std::fs::write(&p, &orig).unwrap();
    replace_index(&p, |_| {});
    JngReader::open(&p).unwrap();
}

#[test]
fn not_a_jng_file() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("x.jng");
    std::fs::write(&p, vec![0u8; 4096]).unwrap();
    assert!(matches!(JngReader::open(&p), Err(NanoError::Integrity(m)) if m.contains("magic")));
    assert!(matches!(JngReader::open(&dir.path().join("absent.jng")), Err(NanoError::Io(_))));
}

#[test]
fn writer_rejects_bad_input() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("w.jng");
    assert!(JngWriter::create(&p, JngOptions { max_volume_bytes: Some(100), ..Default::default() }).is_err());
    let mut w = JngWriter::create(&p, JngOptions::default()).unwrap();
    let e = encode(DType::F32, &[2], &[1.0, 2.0]);
    w.add_tensor("w", &e).unwrap();
    assert!(w.add_tensor("w", &e).is_err(), "duplicate");
    assert!(w.add_tensor("", &e).is_err());
    let mut bad = e.clone();
    bad.correction = Some(Box::new(encode(DType::F32, &[3], &[1.0, 2.0, 3.0])));
    assert!(w.add_tensor("c", &bad).is_err(), "correction of another size");
    let mut needs = e.clone();
    needs.shared_refs = vec!["cb".into()];
    assert!(w.add_tensor("s", &needs).is_err(), "shared dictionary not added");
    assert!(w.add_named_section(SectionKind::TOKENIZER, "../t.json", b"{}").is_err());
    assert!(w.add_section(SectionKind::RUNTIME_CONFIG, b"not json").is_err());
    w.add_named_section(SectionKind::TOKENIZER, "t.json", b"{}").unwrap();
    assert!(w.add_named_section(SectionKind::TOKENIZER, "t.json", b"{}").is_err(), "duplicate section");
    w.finish().unwrap();
    // An empty set is valid.
    let w = JngWriter::create(&p, JngOptions::default()).unwrap();
    let s = w.finish().unwrap();
    assert_eq!(s.total_bytes, std::fs::metadata(&p).unwrap().len());
    let r = JngReader::open(&p).unwrap();
    assert_eq!(r.tensor_count(), 0);
    assert!(r.verify().unwrap().is_ok());
}

#[test]
fn concurrent_reads_share_one_reader() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("m.jng");
    write_sample(&p, JngOptions { max_volume_bytes: Some(4096), ..Default::default() });
    let r = Arc::new(JngReader::open(&p).unwrap());
    let expected: Vec<(String, Vec<f32>)> = sample_encoded()
        .into_iter()
        .map(|(n, e)| (n, nano_genome::decode(&e, &SharedStore::default()).unwrap()))
        .collect();
    let expected = Arc::new(expected);
    let handles: Vec<_> = (0..8)
        .map(|t| {
            let r = Arc::clone(&r);
            let expected = Arc::clone(&expected);
            std::thread::spawn(move || {
                for k in 0..50 {
                    let (name, want) = &expected[(t + k) % expected.len()];
                    assert_eq!(&r.read_f32(name).unwrap(), want);
                    if k % 10 == 0 {
                        r.shared_store().unwrap();
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn header_len_constant_matches_layout() {
    assert_eq!(HEADER_LEN, 64);
    assert_eq!(FOOTER_LEN, 128);
}

#[test]
fn every_byte_flip_in_a_multi_volume_set_is_detected() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("m.jng");
    let s = write_sample(&p, JngOptions { max_volume_bytes: Some(4096), ..Default::default() });
    for v in &s.volumes {
        let orig = std::fs::read(v).unwrap();
        for i in (0..orig.len()).step_by(5) {
            let mut b = orig.clone();
            b[i] ^= 0x80;
            std::fs::write(v, &b).unwrap();
            let detected = match JngReader::open(&p) {
                Err(NanoError::Integrity(_)) => true,
                Err(e) => panic!("{} byte {i}: unexpected error {e}", v.display()),
                Ok(r) => !r.verify().unwrap().is_ok(),
            };
            assert!(detected, "{} byte {i}", v.display());
        }
        std::fs::write(v, &orig).unwrap();
    }
    assert!(JngReader::open(&p).unwrap().verify().unwrap().is_ok());
}
