//! Native execution of rotated / GPTQ / asymmetric `.jng` encodings (`qa` kernels + FWHT of
//! the activation) against the decoded path on a tiny model that exercises every case:
//! Hadamard GPTQ with act-order (Kronecker rotation, `m = 3`), Hadamard RTN with padding
//! (520 = 8·65 inputs → 1024), plain act-order GPTQ, asymmetric 2/5/6-bit RTN, a short last
//! group, symmetric 8-bit embeddings (`q8`).

use nano_genome::gptq::Gptq;
use nano_genome::rotate::HadamardRtn;
use nano_genome::scalar::{Rtn, RtnConfig};
use nano_genome::{Calibration, EncodeCtx, SharedStore, TensorCodec, TensorView};
use nano_jng::{JngOptions, JngReader, JngWriter, SectionKind};
use nano_kernels::{Exec, Format};
use nano_runtime::jng::{self, JngRunOptions, Rotations, open, repack};
use nano_runtime::{Model, WeightMode};
use nano_tensor::DType;
use std::sync::Arc;

const CONFIG: &str = r#"{"architectures":["LlamaForCausalLM"],"hidden_size":96,"intermediate_size":520,
"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":101,"rope_theta":10000.0,
"rms_norm_eps":1e-5,"tie_word_embeddings":false,"max_position_embeddings":128,"hidden_act":"silu","eos_token_id":0}"#;

/// One seed for every tensor, as the pipeline does: q/k/v (and gate/up) share `R`.
const SEED: u64 = 1234;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| half::bf16::from_f32(self.next() * scale).to_f32()).collect()
    }
}

/// `H = XᵀX / n` of correlated inputs with uneven scales (GPTQ needs a real Hessian).
fn hessian(cols: usize, rng: &mut Rng) -> Vec<f32> {
    let samples = 3 * cols;
    let mut h = vec![0f64; cols * cols];
    let mut x = vec![0f64; cols];
    for _ in 0..samples {
        let common = f64::from(rng.next());
        let mut prev = 0.0;
        for (j, xj) in x.iter_mut().enumerate() {
            prev = 0.7 * prev + f64::from(rng.next());
            *xj = (0.5 + (j % 5) as f64) * (prev + common);
        }
        for a in 0..cols {
            for b in 0..cols {
                h[a * cols + b] += x[a] * x[b];
            }
        }
    }
    h.iter().map(|v| (v / samples as f64) as f32).collect()
}

fn codec_for(name: &str, layer: usize) -> Box<dyn TensorCodec> {
    let cfg = RtnConfig::new;
    let gptq = |bits, group, rotate| {
        let mut g = Gptq::new(cfg(bits, group, false));
        g.act_order = true;
        g.rotate = rotate;
        Box::new(g) as Box<dyn TensorCodec>
    };
    let rtn = |bits, group, sym| Box::new(Rtn { cfg: cfg(bits, group, sym) }) as Box<dyn TensorCodec>;
    let had = |bits, group, sym| Box::new(HadamardRtn { cfg: cfg(bits, group, sym) }) as Box<dyn TensorCodec>;
    let attn_qkv = ["q_proj", "k_proj", "v_proj"].iter().any(|s| name.contains(s));
    match (layer, name) {
        (_, n) if n.contains("embed_tokens") => rtn(8, 32, true),
        (_, n) if n.contains("lm_head") => rtn(5, 32, false),
        (0, _) if attn_qkv => gptq(3, 32, true),
        (0, n) if n.contains("o_proj") => had(4, 32, true),
        (0, n) if n.contains("gate_proj") || n.contains("up_proj") => gptq(4, 64, true), // 96 = 64 + 32
        (0, n) if n.contains("down_proj") => had(3, 128, false),                         // 520 → padded to 1024
        (_, _) if attn_qkv => gptq(3, 32, false),
        (_, n) if n.contains("o_proj") => rtn(6, 32, false),
        (_, n) if n.contains("gate_proj") || n.contains("up_proj") => rtn(2, 64, false),
        _ => had(5, 64, false),
    }
}

fn write_model(path: &std::path::Path) {
    let (h, f, v, kv) = (96usize, 520usize, 101usize, 48usize);
    let mut rng = Rng(7);
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>, usize)> = vec![
        ("model.embed_tokens.weight".into(), vec![v as u64, h as u64], rng.vec(v * h, 0.5), 0),
        ("lm_head.weight".into(), vec![v as u64, h as u64], rng.vec(v * h, 0.2), 0),
        ("model.norm.weight".into(), vec![h as u64], rng.vec(h, 0.1).iter().map(|x| 1.0 + x).collect(), 0),
    ];
    for i in 0..2 {
        let p = format!("model.layers.{i}.");
        for (n, r, c) in [
            ("self_attn.q_proj", h, h),
            ("self_attn.k_proj", kv, h),
            ("self_attn.v_proj", kv, h),
            ("self_attn.o_proj", h, h),
            ("mlp.gate_proj", f, h),
            ("mlp.up_proj", f, h),
            ("mlp.down_proj", h, f),
        ] {
            let mut w = rng.vec(r * c, 0.15);
            w[3] = 0.9; // an outlier, as real weights have
            tensors.push((format!("{p}{n}.weight"), vec![r as u64, c as u64], w, i));
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            let w = rng.vec(h, 0.1).iter().map(|x| 1.0 + x).collect();
            tensors.push((format!("{p}{n}.weight"), vec![h as u64], w, i));
        }
    }
    let (h_attn, h_mlp) = (hessian(h, &mut rng), hessian(h, &mut rng));
    let mut w = JngWriter::create(path, JngOptions::default()).unwrap();
    for (name, shape, data, layer) in &tensors {
        let view = TensorView::new(name, shape, data).unwrap();
        let hess = if name.contains("self_attn") { &h_attn } else { &h_mlp };
        let ctx = EncodeCtx {
            seed: SEED,
            calibration: Calibration { importance: None, hessian: Some(hess) },
            ..EncodeCtx::default()
        };
        let enc = if shape.len() == 2 {
            codec_for(name, *layer).encode(&view, &ctx).unwrap()
        } else {
            nano_genome::raw::Raw { dtype: DType::F32 }.encode(&view, &ctx).unwrap()
        };
        w.add_tensor_typed(name, &enc, Some(DType::BF16)).unwrap();
    }
    w.add_named_section(SectionKind::ARCHITECTURE, "config.json", CONFIG.as_bytes()).unwrap();
    w.finish().unwrap();
}

#[test]
fn every_lossy_matrix_repacks_to_the_decoder_values() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rot.jng");
    write_model(&path);
    let reader = JngReader::open(&path).unwrap();
    let rots = Rotations::default();
    for meta in reader.tensors() {
        if meta.shape.len() != 2 {
            continue;
        }
        let enc = reader.read_encoded(&meta.name).unwrap();
        let decoded = nano_genome::decode(&enc, &SharedStore::default()).unwrap();
        let m = jng::repack_with(&enc, &rots).unwrap().unwrap_or_else(|| panic!("{} not repacked", meta.name));
        let f = jng::native_format(&meta).unwrap();
        assert_eq!(m.format(), f, "{}", meta.name);
        let back = m.to_f32();
        let scale = decoded.iter().fold(0f32, |a, v| a.max(v.abs()));
        let rotated = enc.codec == nano_genome::rotate::CODEC;
        for (a, b) in back.iter().zip(&decoded) {
            if rotated {
                // Rᵀ applied in f32 by two implementations (the block mixing uses FMA here,
                // multiply-then-add in the decoder): a few ulps of the row scale.
                assert!((a - b).abs() <= 1e-6 * scale, "{}: {a} vs {b}", meta.name);
            } else {
                assert!(a.to_bits() == b.to_bits() || (*a == 0.0 && *b == 0.0), "{}: {a} vs {b}", meta.name);
            }
        }
    }
    // One rotation per (width, seed): q/k/v/gate/up/o share the 96-wide one.
    let a = rots.get(96, SEED).unwrap();
    assert!(Arc::ptr_eq(&a, &rots.get(96, SEED).unwrap()));
    // The kernels' R x equals the codec's R x.
    let gr = nano_genome::rotate::Rotation::new(520, SEED);
    let kr = rots.get(520, SEED).unwrap();
    assert_eq!((kr.n(), kr.p()), (520, 1024));
    let x: Vec<f32> = (0..520).map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0).collect();
    let mut want = vec![0f32; gr.p];
    gr.forward(&x, &mut want);
    let got = kr.apply(&Exec::new(1).unwrap(), &x, 1).unwrap();
    assert_eq!(got, want, "pure Hadamard (m = 1): bit-identical");
    let gr = nano_genome::rotate::Rotation::new(96, SEED);
    let mut want = vec![0f32; 96];
    gr.forward(&x[..96], &mut want);
    let got = a.apply(&Exec::new(1).unwrap(), &x[..96], 1).unwrap();
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 1e-6, "kron m = 3: {g} vs {w}");
    }
}

fn greedy(m: &Model, prompt: &[u32], steps: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    let mut cache = m.new_cache(prompt.len() + steps + 1).unwrap();
    let mut logits = m.next_logits(prompt, &mut cache).unwrap();
    let (mut out, mut all) = (Vec::new(), Vec::new());
    for _ in 0..steps {
        let t = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        out.push(t);
        all.push(logits.clone());
        logits = m.next_logits(&[t], &mut cache).unwrap();
    }
    (out, all)
}

#[test]
fn native_model_matches_the_decoded_model() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rot.jng");
    write_model(&path);
    for threads in [1, 3] {
        let (native, report) = open(&path, &JngRunOptions { threads, ..JngRunOptions::default() }).unwrap();
        // Every matrix runs natively: 7 per layer + embeddings + head.
        assert_eq!((report.native_tensors, report.decoded_tensors), (7 * 2 + 2, 0));
        let plan = |n: &str| report.tensors.iter().find(|t| t.name == n).unwrap().runtime.clone();
        assert_eq!(plan("model.layers.0.self_attn.q_proj.weight"), "qa3g32-had");
        assert_eq!(plan("model.layers.0.mlp.down_proj.weight"), "qa3g128-had");
        assert_eq!(plan("model.layers.1.self_attn.k_proj.weight"), "qa3g32");
        assert_eq!(plan("model.layers.1.mlp.up_proj.weight"), "qa2g64");
        assert_eq!(plan("model.embed_tokens.weight"), "q8g32");
        assert_eq!(plan("lm_head.weight"), "qa5g32");
        assert_eq!(native.mem_stats().all_layers_bytes as usize, {
            let b = |f: Format, r, c| f.bytes(r, c);
            let l0 = b(Format::Qa { bits: 3, group: 32, rot: Some(96) }, 96 + 48 + 48, 96)
                + b(Format::Qa { bits: 4, group: 32, rot: Some(96) }, 96, 96)
                + b(Format::Qa { bits: 4, group: 64, rot: Some(96) }, 2 * 520, 96)
                + b(Format::Qa { bits: 3, group: 128, rot: Some(1024) }, 96, 520);
            let l1 = b(Format::Qa { bits: 3, group: 32, rot: None }, 96 + 48 + 48, 96)
                + b(Format::Qa { bits: 6, group: 32, rot: None }, 96, 96)
                + b(Format::Qa { bits: 2, group: 64, rot: None }, 2 * 520, 96)
                + b(Format::Qa { bits: 5, group: 64, rot: Some(1024) }, 96, 520);
            l0 + l1 + 2 * 2 * 4 * 96
        });

        // Decoded to f32: the same weights (to a few ulps), multiplied as W x instead of
        // W'(R x). Rounding differs only in summation order and in where R is applied, a
        // relative error of order 1e-6 per layer; 1e-3 of the largest logit leaves room
        // for amplification through two layers and still catches any wrong code, scale,
        // zero point, group boundary or rotation (each of those moves logits by ≥ 1e-2).
        let f32_opts =
            JngRunOptions { native: false, decoded: WeightMode::Uniform(Format::F32), threads, ..Default::default() };
        let (dense, rep2) = open(&path, &f32_opts).unwrap();
        assert_eq!(rep2.native_tensors, 0);
        let prompt = [3u32, 17, 42, 5, 96, 0, 11, 64];
        let (ta, la) = greedy(&native, &prompt, 12);
        let (tb, lb) = greedy(&dense, &prompt, 12);
        for (a, b) in la.iter().zip(&lb) {
            let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() <= 1e-3 * scale, "t={threads}: {x} vs {y} (scale {scale})");
            }
        }
        assert_eq!(ta, tb, "greedy tokens");
        // Prefill of several tokens (batched FWHT + dot4 kernels) equals token-by-token.
        let all = native.next_logits(&prompt, &mut native.new_cache(16).unwrap()).unwrap();
        let mut c = native.new_cache(16).unwrap();
        let mut one = Vec::new();
        for &t in &prompt {
            one = native.next_logits(&[t], &mut c).unwrap();
        }
        let scale = one.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (x, y) in all.iter().zip(&one) {
            assert!((x - y).abs() <= 1e-4 * scale, "prefill vs step: {x} vs {y}");
        }

        // Decoded to bf16 (the old path): the RAM is what native execution saves.
        let (bf, _) = open(&path, &JngRunOptions { native: false, threads, ..Default::default() }).unwrap();
        assert!(native.mem_stats().all_layers_bytes * 3 < bf.mem_stats().all_layers_bytes);
    }
}

#[test]
fn plain_repack_still_refuses_what_it_cannot_execute() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rot.jng");
    write_model(&path);
    let reader = JngReader::open(&path).unwrap();
    let meta = reader.tensor("model.layers.0.mlp.down_proj.weight").unwrap().clone();
    let enc = reader.read_encoded(&meta.name).unwrap();
    // A forged rotated width is an integrity error, not a crash or a silent decode.
    let mut bad = enc.clone();
    bad.params["p"] = 520.into();
    assert!(repack(&bad).is_err());
    // A 1-bit grid has no qa layout: decoded instead.
    let w: Vec<f32> = (0..96 * 96).map(|i| ((i * 7) % 13) as f32 / 13.0 - 0.5).collect();
    let view = TensorView::new("w", &[96, 96], &w).unwrap();
    let one_bit = Rtn { cfg: RtnConfig::new(1, 32, true) }.encode(&view, &EncodeCtx::default()).unwrap();
    assert!(repack(&one_bit).unwrap().is_none());
}
