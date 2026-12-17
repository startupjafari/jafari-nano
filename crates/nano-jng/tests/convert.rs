//! safetensors ⇄ .jng converters: a synthetic model always, SmolLM2-135M when present.

use nano_genome::TensorCodec;
use nano_genome::raw::Raw;
use nano_jng::{
    ConvertOptions, JngOptions, JngReader, OutputDType, SectionKind, export_model_files, jng_to_safetensors,
    safetensors_to_jng,
};
use nano_tensor::{DType, SafetensorsModel, SafetensorsWriter, TensorInfo, TensorSource};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

fn bf16_policy(_: &TensorInfo) -> Box<dyn TensorCodec> {
    Box::new(Raw { dtype: DType::BF16 })
}

/// A small HF-style model directory: bf16 + f32 + i64 tensors and the usual side files.
fn synthetic_model(dir: &Path) {
    let tensors = vec![
        ("model.embed_tokens.weight".to_string(), DType::BF16, vec![16, 8]),
        ("model.layers.0.self_attn.q_proj.weight".to_string(), DType::BF16, vec![8, 8]),
        ("model.norm.weight".to_string(), DType::F32, vec![8]),
        ("position_ids".to_string(), DType::I64, vec![4]),
    ];
    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), "pt".to_string());
    let mut w = SafetensorsWriter::create(&dir.join("model.safetensors"), &tensors, &meta).unwrap();
    // bf16 bit patterns including NaN with a payload, -0.0, subnormals and infinities.
    let mut emb: Vec<u8> = Vec::new();
    for i in 0..128u16 {
        let bits = match i {
            0 => 0x7fc1,
            1 => 0x8000,
            2 => 0x0001,
            3 => 0x7f80,
            4 => 0xff80,
            _ => i.wrapping_mul(0x9e37) ^ 0x3c00,
        };
        emb.extend_from_slice(&bits.to_le_bytes());
    }
    w.write_bytes("model.embed_tokens.weight", &emb).unwrap();
    w.write_f32("model.layers.0.self_attn.q_proj.weight", &(0..64).map(|i| i as f32 * 0.03 - 1.0).collect::<Vec<_>>())
        .unwrap();
    w.write_f32("model.norm.weight", &[1.0, 0.5, 0.25, 2.0, 1e-30, -3.5, 0.1, 7.0]).unwrap();
    let ids: Vec<u8> = [0i64, 1, 2, -9_000_000_000].iter().flat_map(|v| v.to_le_bytes()).collect();
    w.write_bytes("position_ids", &ids).unwrap();
    w.finish().unwrap();
    std::fs::write(dir.join("config.json"), br#"{"architectures":["LlamaForCausalLM"],"model_type":"llama"}"#).unwrap();
    std::fs::write(dir.join("tokenizer.json"), br#"{"model":{"type":"BPE"}}"#).unwrap();
    std::fs::write(dir.join("merges.txt"), b"a b\n").unwrap();
    std::fs::write(dir.join("LICENSE"), b"Apache License\nVersion 2.0\n").unwrap();
    std::fs::write(dir.join("README.md"), b"---\nlicense: apache-2.0\n---\n# Tiny\n").unwrap();
}

#[test]
fn synthetic_bf16_roundtrip_is_bit_exact() {
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path().join("tiny");
    std::fs::create_dir(&model_dir).unwrap();
    synthetic_model(&model_dir);
    let src = SafetensorsModel::open(&model_dir).unwrap();
    let out = dir.path().join("tiny.jng");
    let summary =
        safetensors_to_jng(&src, &bf16_policy, &out, &ConvertOptions { hash_sources: true, ..Default::default() })
            .unwrap();
    assert_eq!(summary.tensor_count, 4);
    assert_eq!(summary.logical_params, 128 + 64 + 8 + 4);

    let r = JngReader::open(&out).unwrap();
    assert!(r.verify().unwrap().is_ok());
    let names: Vec<(SectionKind, Option<String>)> = r.sections().into_iter().map(|s| (s.kind, s.name)).collect();
    for want in [
        (SectionKind::ARCHITECTURE, Some("config.json".to_string())),
        (SectionKind::TOKENIZER, Some("tokenizer.json".to_string())),
        (SectionKind::TOKENIZER, Some("merges.txt".to_string())),
        (SectionKind::LICENSE_TEXT, Some("LICENSE".to_string())),
        (SectionKind::MODEL_CARD, Some("README.md".to_string())),
        (SectionKind::LICENSE_MANIFEST, None),
        (SectionKind::SOURCE_REFERENCES, None),
        (SectionKind::PRECISION_MAP, None),
        (SectionKind::MODEL_MANIFEST, None),
    ] {
        assert!(names.contains(&want), "{want:?} missing from {names:?}");
    }
    let lic = r.read_section_json(SectionKind::LICENSE_MANIFEST, None).unwrap().unwrap();
    assert_eq!(lic["license"], "apache-2.0");
    let refs = r.read_section_json(SectionKind::SOURCE_REFERENCES, None).unwrap().unwrap();
    assert_eq!(refs["files"][0]["sha256"].as_str().unwrap().len(), 64);
    let manifest = r.read_section_json(SectionKind::MODEL_MANIFEST, None).unwrap().unwrap();
    assert_eq!(manifest["architectures"][0], "LlamaForCausalLM");

    // The norm (F32 in the source) was rounded to bf16 by the policy; everything else is
    // bf16 or integer and must come back bit for bit.
    let back = dir.path().join("back.safetensors");
    jng_to_safetensors(&r, &back, OutputDType::Source).unwrap();
    let b = SafetensorsModel::open(&back).unwrap();
    for name in ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "position_ids"] {
        assert_eq!(b.read_bytes(name).unwrap(), src.read_bytes(name).unwrap(), "{name}");
        assert_eq!(b.get(name).unwrap().dtype, src.get(name).unwrap().dtype);
    }
    assert_eq!(b.get("model.norm.weight").unwrap().dtype, DType::F32);
    assert_eq!(b.metadata().get("format").map(String::as_str), Some("pt"));

    // F32 output: values equal to the decoded ones; integers keep their dtype.
    let back32 = dir.path().join("back32.safetensors");
    jng_to_safetensors(&r, &back32, OutputDType::F32).unwrap();
    let b32 = SafetensorsModel::open(&back32).unwrap();
    let q = "model.layers.0.self_attn.q_proj.weight";
    assert_eq!(b32.read_f32(q).unwrap(), src.read_f32(q).unwrap());
    assert_eq!(b32.get("position_ids").unwrap().dtype, DType::I64);

    let exported = export_model_files(&r, &dir.path().join("export")).unwrap();
    assert_eq!(exported.len(), 5);
    for f in ["config.json", "tokenizer.json", "merges.txt", "LICENSE", "README.md"] {
        assert_eq!(
            std::fs::read(dir.path().join("export").join(f)).unwrap(),
            std::fs::read(model_dir.join(f)).unwrap()
        );
    }
}

#[test]
fn jng_is_a_tensor_source() {
    let dir = tempfile::tempdir().unwrap();
    synthetic_model(dir.path());
    let src = SafetensorsModel::open(&dir.path().join("model.safetensors")).unwrap();
    let out = dir.path().join("m.jng");
    let policy = |_: &TensorInfo| -> Box<dyn TensorCodec> { Box::new(Raw { dtype: DType::F32 }) };
    safetensors_to_jng(
        &src,
        &policy,
        &out,
        &ConvertOptions {
            jng: JngOptions { max_volume_bytes: Some(2048), ..Default::default() },
            ..Default::default()
        },
    )
    .unwrap();
    let r = JngReader::open(&out).unwrap();
    assert!(r.volume_paths().len() > 1);
    let source: &dyn TensorSource = &r;
    for info in src.tensors() {
        let got = source.info(&info.name).unwrap();
        assert_eq!(got.shape, info.shape);
        assert_eq!(got.dtype, info.dtype);
        let a = source.read_f32(&info.name).unwrap();
        let b = src.read_f32(&info.name).unwrap();
        assert_eq!(a.len(), b.len());
        // NaN != NaN: compare bit patterns.
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "{}", info.name);
    }
    assert_eq!(source.read_rows_f32("model.embed_tokens.weight", 3, 2).unwrap().len(), 16);
}

/// SmolLM2-135M (bf16) → .jng (raw bf16) → safetensors must be bit-exact. Skipped when the
/// model is not on this machine. Run: `cargo test -p nano-jng --test convert -- --ignored --nocapture`.
#[test]
#[ignore = "needs ~/.cache/jafari-nano/research-models/SmolLM2-135M (≈270 MB); run with --ignored"]
fn smollm2_bf16_roundtrip_is_bit_exact() {
    let Some(home) = std::env::var_os("HOME") else { return };
    let model_dir = Path::new(&home).join(".cache/jafari-nano/research-models/SmolLM2-135M");
    if !model_dir.join("model.safetensors").is_file() {
        eprintln!("SmolLM2-135M not found at {}: skipped", model_dir.display());
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let src = SafetensorsModel::open(&model_dir).unwrap();
    let src_bytes: u64 = src.files().iter().map(|p| std::fs::metadata(p).unwrap().len()).sum();

    let out = dir.path().join("smollm2.jng");
    let t = Instant::now();
    let s = safetensors_to_jng(&src, &bf16_policy, &out, &ConvertOptions::default()).unwrap();
    let to_jng = t.elapsed();

    let t = Instant::now();
    let r = JngReader::open(&out).unwrap();
    let open = t.elapsed();
    let t = Instant::now();
    let report = r.verify().unwrap();
    let verify = t.elapsed();
    assert!(report.is_ok(), "{report:?}");

    let back = dir.path().join("back.safetensors");
    let t = Instant::now();
    jng_to_safetensors(&r, &back, OutputDType::Bf16).unwrap();
    let to_st = t.elapsed();
    let b = SafetensorsModel::open(&back).unwrap();
    assert_eq!(b.tensors().len(), src.tensors().len());
    for info in src.tensors() {
        assert_eq!(b.read_bytes(&info.name).unwrap(), src.read_bytes(&info.name).unwrap(), "{}", info.name);
    }

    // Multi-volume variant of the same model (64 MiB volumes).
    let mv = dir.path().join("mv.jng");
    let opts = ConvertOptions {
        jng: JngOptions { max_volume_bytes: Some(64 << 20), ..Default::default() },
        ..Default::default()
    };
    let smv = safetensors_to_jng(&src, &bf16_policy, &mv, &opts).unwrap();
    let rmv = JngReader::open(&mv).unwrap();
    assert!(rmv.verify().unwrap().is_ok());
    for info in src.tensors().iter().take(5) {
        assert_eq!(rmv.read_encoded(&info.name).unwrap().payload, src.read_bytes(&info.name).unwrap());
    }

    println!("SmolLM2-135M: {} tensors, {} logical params", s.tensor_count, s.logical_params);
    println!("source safetensors bytes: {src_bytes}");
    println!(
        ".jng total {} B (tensors {} B, sections {:?}, index {} B, framing {} B), {:.4} bits/param",
        s.total_bytes,
        s.tensor_payload_bytes,
        s.section_bytes,
        s.index_bytes,
        s.framing_bytes,
        s.effective_bits_per_param
    );
    println!(
        "multi-volume: {} volumes {:?}, total {} B, required features {:#x}",
        smv.volumes.len(),
        smv.volume_bytes,
        smv.total_bytes,
        smv.required_features
    );
    println!(
        "times: safetensors→jng {to_jng:.2?}, open {open:.2?}, verify {verify:.2?} ({} B), jng→safetensors {to_st:.2?}",
        report.bytes_read
    );
}

/// Throughput of the two checksums on 256 MiB (justifies CRC-32C per blob + one SHA-256
/// per set). Run: `cargo test -p nano-jng --test convert -- --ignored --nocapture checksum`.
#[test]
#[ignore = "measurement, not a check; run with --ignored"]
fn checksum_throughput() {
    use sha2::{Digest, Sha256};
    let buf: Vec<u8> = (0..256u32 << 20).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    let mib = buf.len() as f64 / (1 << 20) as f64;
    let t = Instant::now();
    let crc = crc32c::crc32c(&buf);
    let crc_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let sha = Sha256::digest(&buf);
    let sha_s = t.elapsed().as_secs_f64();
    println!("crc32c {:.0} MiB/s ({crc:08x}); sha256 {:.0} MiB/s ({:02x})", mib / crc_s, mib / sha_s, sha[0]);
}
