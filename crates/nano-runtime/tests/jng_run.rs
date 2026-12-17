//! Running `.jng` models: exact repack of kernel-executable codecs, decoding of the rest,
//! and the run-time report.

use nano_genome::lossless::{Half, Lossless};
use nano_genome::rotate::HadamardRtn;
use nano_genome::scalar::{Rtn, RtnConfig};
use nano_genome::{EncodeCtx, SharedStore, TensorCodec, TensorView};
use nano_jng::{JngOptions, JngReader, JngWriter, SectionKind};
use nano_kernels::Format;
use nano_runtime::jng::{JngRunOptions, open, repack};
use nano_runtime::{WeightMode, jng};
use nano_tensor::DType;

const CONFIG: &str = r#"{"architectures":["LlamaForCausalLM"],"hidden_size":64,"intermediate_size":128,
"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":97,"rope_theta":10000.0,
"rms_norm_eps":1e-5,"tie_word_embeddings":false,"max_position_embeddings":128,"hidden_act":"silu","eos_token_id":0}"#;

fn rand_vec(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let u = ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
            // Round through bf16 so the lossless codec accepts the values.
            half::bf16::from_f32(u * scale).to_f32()
        })
        .collect()
}

fn bf<'a>(v: impl Iterator<Item = f32> + 'a) -> Vec<f32> {
    v.map(|x| half::bf16::from_f32(x).to_f32()).collect()
}

/// Which codec each tensor gets: covers every repack rule (sym 4/8 → native; asym,
/// rotated and lossless → decoded).
fn codec_for(name: &str) -> Box<dyn TensorCodec> {
    let rtn = |bits, group, sym| Box::new(Rtn { cfg: RtnConfig::new(bits, group, sym) }) as Box<dyn TensorCodec>;
    if name.contains("q_proj") || name.contains("k_proj") {
        rtn(4, 32, true)
    } else if name.contains("v_proj") || name.contains("embed_tokens") {
        rtn(8, 32, true)
    } else if name.contains("o_proj") {
        rtn(4, 32, false)
    } else if name.contains("gate_proj") {
        Box::new(HadamardRtn { cfg: RtnConfig::new(4, 32, true) })
    } else if name.contains("up_proj") {
        rtn(4, 64, true)
    } else if name.contains("lm_head") {
        rtn(8, 64, true)
    } else {
        Box::new(Lossless { kind: Half::Bf16 })
    }
}

fn write_model(path: &std::path::Path) {
    let (h, f, v, l) = (64usize, 128usize, 97usize, 2usize);
    let mut seed = 42u64;
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
        ("model.embed_tokens.weight".into(), vec![v as u64, h as u64], rand_vec(&mut seed, v * h, 0.5)),
        ("lm_head.weight".into(), vec![v as u64, h as u64], rand_vec(&mut seed, v * h, 0.2)),
        ("model.norm.weight".into(), vec![h as u64], bf(rand_vec(&mut seed, h, 0.1).iter().map(|x| 1.0 + x))),
    ];
    for i in 0..l {
        let p = format!("model.layers.{i}.");
        for (n, r, c) in [
            ("self_attn.q_proj", h, h),
            ("self_attn.k_proj", 32, h),
            ("self_attn.v_proj", 32, h),
            ("self_attn.o_proj", h, h),
            ("mlp.gate_proj", f, h),
            ("mlp.up_proj", f, h),
            ("mlp.down_proj", h, f),
        ] {
            tensors.push((format!("{p}{n}.weight"), vec![r as u64, c as u64], rand_vec(&mut seed, r * c, 0.15)));
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            let w = bf(rand_vec(&mut seed, h, 0.1).iter().map(|x| 1.0 + x));
            tensors.push((format!("{p}{n}.weight"), vec![h as u64], w));
        }
    }
    let mut w = JngWriter::create(path, JngOptions::default()).unwrap();
    for (name, shape, data) in &tensors {
        let view = TensorView::new(name, shape, data).unwrap();
        let enc = codec_for(name).encode(&view, &EncodeCtx::default()).unwrap();
        w.add_tensor_typed(name, &enc, Some(DType::BF16)).unwrap();
    }
    w.add_named_section(SectionKind::ARCHITECTURE, "config.json", CONFIG.as_bytes()).unwrap();
    w.finish().unwrap();
}

#[test]
fn repacked_tensors_decode_bit_exactly_and_the_rest_is_decoded() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.jng");
    write_model(&path);
    let reader = JngReader::open(&path).unwrap();
    let mut native = 0;
    for meta in reader.tensors() {
        let enc = reader.read_encoded(&meta.name).unwrap();
        let decoded = nano_genome::decode(&enc, &SharedStore::default()).unwrap();
        match repack(&enc).unwrap() {
            Some(m) => {
                native += 1;
                assert!(jng::native_format(&meta).is_ok(), "{}", meta.name);
                let back = m.to_f32();
                assert_eq!(back.len(), decoded.len());
                // Bit-identical except the sign of zero: the codec computes `s·(q−8)`
                // (−0 for a negative scale), the kernel `s·q + (−8s)` (+0); both are 0.
                for (a, b) in back.iter().zip(&decoded) {
                    assert!(a.to_bits() == b.to_bits() || (*a == 0.0 && *b == 0.0), "{}: {a} vs {b}", meta.name);
                }
            }
            None => assert!(jng::native_format(&meta).is_err(), "{} should be repackable", meta.name),
        }
    }
    // q, k, v, up per layer (2 layers) + embeddings + lm_head.
    assert_eq!(native, 4 * 2 + 2);

    let (model, report) = open(&path, &JngRunOptions { threads: 1, ..JngRunOptions::default() }).unwrap();
    assert_eq!(report.native_tensors, native);
    let plan = |n: &str| report.tensors.iter().find(|t| t.name == n).unwrap().clone();
    assert_eq!(plan("model.layers.0.self_attn.q_proj.weight").runtime, "q4g32");
    assert_eq!(plan("model.layers.0.self_attn.v_proj.weight").runtime, "q8g32");
    assert_eq!(plan("model.layers.0.mlp.up_proj.weight").runtime, "q4g64");
    let o = plan("model.layers.0.self_attn.o_proj.weight");
    assert!(!o.native && o.runtime == "bf16" && o.decoded_because.unwrap().contains("asymmetric"));
    assert!(!plan("model.layers.1.mlp.gate_proj.weight").native);
    assert_eq!(report.runtime_weight_bytes, report.tensors.iter().map(|t| t.runtime_bytes).sum::<u64>());
    assert_eq!(report.file_bytes, std::fs::metadata(&path).unwrap().len());

    // The same file with every tensor decoded to f32: logits agree (the fused int kernels
    // sum in a different order than the dense f32 dot, hence a tolerance).
    let f32_opts =
        JngRunOptions { native: false, decoded: WeightMode::Uniform(Format::F32), threads: 1, ..Default::default() };
    let (dense, rep2) = open(&path, &f32_opts).unwrap();
    assert_eq!(rep2.native_tensors, 0);
    let ids = [3u32, 17, 42, 5, 96, 0, 11];
    let a = model.next_logits(&ids, &mut model.new_cache(16).unwrap()).unwrap();
    let b = dense.next_logits(&ids, &mut dense.new_cache(16).unwrap()).unwrap();
    // `o_proj`/`down` are bf16 in `model` (decoded, rounded) and f32 in `dense`, so the
    // difference also contains bf16 rounding of those decoded weights.
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() <= 2e-2 * scale, "{x} vs {y}");
    }
    assert!(model.mem_stats().all_layers_bytes < dense.mem_stats().all_layers_bytes / 2);
}

#[test]
fn layer_streaming_equals_the_full_forward() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.jng");
    write_model(&path);
    let (model, _) = open(&path, &JngRunOptions { threads: 1, ..JngRunOptions::default() }).unwrap();
    let ids = [1u32, 2, 3, 40, 50, 60];
    let full = model.forward(&ids, &mut model.new_cache(8).unwrap(), None).unwrap();
    let mut x = model.embed(&ids).unwrap();
    model.run_layers(&mut x, ids.len(), 0..1, None, None).unwrap();
    model.run_layers(&mut x, ids.len(), 1..2, None, None).unwrap();
    model.final_norm(&mut x);
    assert_eq!(x, full);
}
