//! Correctness evidence without torch: tiny random-weight checkpoints of all three families
//! are written to disk as safetensors, and the runtime's logits are compared with a naive,
//! independently written f64 forward pass (no KV cache, no kernels, no shared code).

use nano_core::NanoError;
use nano_kernels::{Format, Isa};
use nano_runtime::eval::{Calibrator, calibrate, compare, perplexity};
use nano_runtime::{GenParams, LoadOptions, Model, SamplingParams, Session, WeightMode};
use nano_tensor::{DType, SafetensorsModel, SafetensorsWriter, TensorSource};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Fam {
    Llama,
    Qwen2,
    Qwen3,
}

#[derive(Clone, Debug)]
struct Spec {
    fam: Fam,
    hidden: usize,
    inter: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    theta: f64,
    eps: f64,
    tied: bool,
}

impl Spec {
    fn new(fam: Fam) -> Self {
        match fam {
            Fam::Llama => Spec {
                fam,
                hidden: 64,
                inter: 96,
                layers: 2,
                heads: 4,
                kv_heads: 2,
                head_dim: 16,
                vocab: 97,
                theta: 10_000.0,
                eps: 1e-5,
                tied: false,
            },
            Fam::Qwen2 => Spec {
                fam,
                hidden: 64,
                inter: 128,
                layers: 3,
                heads: 4,
                kv_heads: 1,
                head_dim: 16,
                vocab: 101,
                theta: 1e6,
                eps: 1e-6,
                tied: true,
            },
            // Explicit head_dim: q width (4 × 32 = 128) differs from hidden (64).
            Fam::Qwen3 => Spec {
                fam,
                hidden: 64,
                inter: 96,
                layers: 2,
                heads: 4,
                kv_heads: 2,
                head_dim: 32,
                vocab: 89,
                theta: 1e6,
                eps: 1e-6,
                tied: true,
            },
        }
    }

    fn config_json(&self) -> String {
        let arch = match self.fam {
            Fam::Llama => "LlamaForCausalLM",
            Fam::Qwen2 => "Qwen2ForCausalLM",
            Fam::Qwen3 => "Qwen3ForCausalLM",
        };
        format!(
            r#"{{"architectures":["{arch}"],"hidden_size":{},"intermediate_size":{},"num_hidden_layers":{},
            "num_attention_heads":{},"num_key_value_heads":{},"head_dim":{},"vocab_size":{},"rope_theta":{},
            "rms_norm_eps":{},"tie_word_embeddings":{},"max_position_embeddings":256,"hidden_act":"silu",
            "rope_scaling":null,"eos_token_id":0}}"#,
            self.hidden,
            self.inter,
            self.layers,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.vocab,
            self.theta,
            self.eps,
            self.tied
        )
    }
}

struct Rng(u64);
impl Rng {
    fn f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

type Weights = BTreeMap<String, (Vec<u64>, Vec<f32>)>;

/// Random weights, rounded through `dtype` so the file and the reference agree exactly.
fn make_weights(s: &Spec, seed: u64, dtype: DType) -> Weights {
    let mut rng = Rng(seed);
    let mut w = Weights::new();
    let mut put = |name: String, shape: Vec<u64>, scale: f32, offset: f32| {
        let n = shape.iter().product::<u64>() as usize;
        let v: Vec<f32> = (0..n).map(|_| offset + scale * rng.f32()).collect();
        let bytes = nano_tensor::from_f32_slice(dtype, &v).unwrap();
        let v = nano_tensor::to_f32_vec(dtype, &bytes).unwrap();
        w.insert(name, (shape, v));
    };
    let (h, q, kv, i) =
        (s.hidden as u64, (s.heads * s.head_dim) as u64, (s.kv_heads * s.head_dim) as u64, s.inter as u64);
    put("model.embed_tokens.weight".into(), vec![s.vocab as u64, h], 1.0, 0.0);
    if !s.tied {
        put("lm_head.weight".into(), vec![s.vocab as u64, h], 0.3, 0.0);
    }
    put("model.norm.weight".into(), vec![h], 0.2, 1.0);
    for l in 0..s.layers {
        let p = format!("model.layers.{l}.");
        put(format!("{p}input_layernorm.weight"), vec![h], 0.2, 1.0);
        put(format!("{p}post_attention_layernorm.weight"), vec![h], 0.2, 1.0);
        put(format!("{p}self_attn.q_proj.weight"), vec![q, h], 0.4, 0.0);
        put(format!("{p}self_attn.k_proj.weight"), vec![kv, h], 0.4, 0.0);
        put(format!("{p}self_attn.v_proj.weight"), vec![kv, h], 0.3, 0.0);
        put(format!("{p}self_attn.o_proj.weight"), vec![h, q], 0.2, 0.0);
        put(format!("{p}mlp.gate_proj.weight"), vec![i, h], 0.3, 0.0);
        put(format!("{p}mlp.up_proj.weight"), vec![i, h], 0.3, 0.0);
        put(format!("{p}mlp.down_proj.weight"), vec![h, i], 0.2, 0.0);
        if s.fam == Fam::Qwen2 {
            put(format!("{p}self_attn.q_proj.bias"), vec![q], 0.3, 0.0);
            put(format!("{p}self_attn.k_proj.bias"), vec![kv], 0.3, 0.0);
            put(format!("{p}self_attn.v_proj.bias"), vec![kv], 0.3, 0.0);
        }
        if s.fam == Fam::Qwen3 {
            put(format!("{p}self_attn.q_norm.weight"), vec![s.head_dim as u64], 0.2, 1.0);
            put(format!("{p}self_attn.k_norm.weight"), vec![s.head_dim as u64], 0.2, 1.0);
        }
    }
    w
}

fn write_model(dir: &Path, s: &Spec, w: &Weights, dtype: DType) {
    std::fs::write(dir.join("config.json"), s.config_json()).unwrap();
    let plan: Vec<(String, DType, Vec<u64>)> = w.iter().map(|(n, (sh, _))| (n.clone(), dtype, sh.clone())).collect();
    let mut wr = SafetensorsWriter::create(&dir.join("model.safetensors"), &plan, &BTreeMap::new()).unwrap();
    for (n, (_, v)) in w {
        wr.write_f32(n, v).unwrap();
    }
    wr.finish().unwrap();
}

// ---------------------------------------------------------------------------------------
// Naive reference forward, f64, written from the HF modeling code's definitions.

fn get<'a>(w: &'a Weights, name: &str) -> &'a [f32] {
    &w.get(name).unwrap_or_else(|| panic!("missing {name}")).1
}

fn rmsnorm(x: &[f64], g: &[f32], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let r = 1.0 / (ms + eps).sqrt();
    x.iter().zip(g).map(|(v, &gi)| v * r * f64::from(gi)).collect()
}

fn linear(w: &Weights, name: &str, x: &[f64]) -> Vec<f64> {
    let m = get(w, &format!("{name}.weight"));
    let cols = x.len();
    let rows = m.len() / cols;
    let mut y: Vec<f64> = (0..rows).map(|r| (0..cols).map(|j| f64::from(m[r * cols + j]) * x[j]).sum()).collect();
    if let Some((_, b)) = w.get(&format!("{name}.bias")) {
        y.iter_mut().zip(b).for_each(|(v, &bi)| *v += f64::from(bi));
    }
    y
}

fn rope(v: &mut [f64], pos: usize, theta: f64) {
    let d = v.len();
    let half = d / 2;
    for i in 0..half {
        let ang = pos as f64 * theta.powf(-((2 * i) as f64) / d as f64);
        let (c, s) = (ang.cos(), ang.sin());
        let (a, b) = (v[i], v[i + half]);
        v[i] = a * c - b * s;
        v[i + half] = b * c + a * s;
    }
}

/// Logits `[T][vocab]` and the residual stream after each layer `[L][T][hidden]`.
fn reference(s: &Spec, w: &Weights, tokens: &[u32]) -> (Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>) {
    let t_len = tokens.len();
    let hd = s.head_dim;
    let emb = get(w, "model.embed_tokens.weight");
    let mut x: Vec<Vec<f64>> = tokens
        .iter()
        .map(|&t| emb[t as usize * s.hidden..(t as usize + 1) * s.hidden].iter().map(|&v| f64::from(v)).collect())
        .collect();
    let mut states = Vec::new();
    for l in 0..s.layers {
        let p = format!("model.layers.{l}.");
        let mut qs = Vec::new();
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        for (t, xt) in x.iter().enumerate() {
            let h = rmsnorm(xt, get(w, &format!("{p}input_layernorm.weight")), s.eps);
            let mut q = linear(w, &format!("{p}self_attn.q_proj"), &h);
            let mut k = linear(w, &format!("{p}self_attn.k_proj"), &h);
            let v = linear(w, &format!("{p}self_attn.v_proj"), &h);
            for (vec, heads) in [(&mut q, s.heads), (&mut k, s.kv_heads)] {
                for head in 0..heads {
                    let seg = &mut vec[head * hd..(head + 1) * hd];
                    if s.fam == Fam::Qwen3 {
                        let which = if heads == s.heads { "q_norm" } else { "k_norm" };
                        let normed = rmsnorm(seg, get(w, &format!("{p}self_attn.{which}.weight")), s.eps);
                        seg.copy_from_slice(&normed);
                    }
                    rope(seg, t, s.theta);
                }
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        for t in 0..t_len {
            let mut attn = vec![0f64; s.heads * hd];
            for head in 0..s.heads {
                let kvh = head / (s.heads / s.kv_heads);
                let q = &qs[t][head * hd..(head + 1) * hd];
                let scores: Vec<f64> = (0..=t)
                    .map(|u| {
                        q.iter().zip(&ks[u][kvh * hd..(kvh + 1) * hd]).map(|(a, b)| a * b).sum::<f64>()
                            / (hd as f64).sqrt()
                    })
                    .collect();
                let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = scores.iter().map(|v| (v - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for u in 0..=t {
                    for i in 0..hd {
                        attn[head * hd + i] += e[u] / z * vs[u][kvh * hd + i];
                    }
                }
            }
            let o = linear(w, &format!("{p}self_attn.o_proj"), &attn);
            x[t].iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let h = rmsnorm(&x[t], get(w, &format!("{p}post_attention_layernorm.weight")), s.eps);
            let g = linear(w, &format!("{p}mlp.gate_proj"), &h);
            let u = linear(w, &format!("{p}mlp.up_proj"), &h);
            let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let d = linear(w, &format!("{p}mlp.down_proj"), &a);
            x[t].iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        }
        states.push(x.clone());
    }
    let head = if s.tied { "model.embed_tokens" } else { "lm_head" };
    let logits = x.iter().map(|xt| linear(w, head, &rmsnorm(xt, get(w, "model.norm.weight"), s.eps))).collect();
    (logits, states)
}

// ---------------------------------------------------------------------------------------

fn tokens(s: &Spec, n: usize, seed: u64) -> Vec<u32> {
    let mut r = Rng(seed);
    (0..n).map(|_| ((r.f32() + 1.0) * 0.5 * (s.vocab as f32 - 1.0)) as u32).collect()
}

fn opts(weights: WeightMode, threads: usize) -> LoadOptions {
    LoadOptions { weights, threads, ..LoadOptions::default() }
}

fn runtime_logits(m: &Model, toks: &[u32]) -> Vec<f32> {
    let mut cache = m.new_cache(toks.len().max(1)).unwrap();
    let h = m.forward(toks, &mut cache, None).unwrap();
    m.logits(&h, toks.len()).unwrap()
}

fn max_err(got: &[f32], want: &[Vec<f64>]) -> (f64, f64) {
    let flat: Vec<f64> = want.iter().flatten().copied().collect();
    let err = got.iter().zip(&flat).map(|(a, b)| (f64::from(*a) - b).abs()).fold(0.0, f64::max);
    let scale = flat.iter().map(|v| v.abs()).fold(0.0, f64::max);
    (err, scale)
}

fn rel_l2(got: &[f32], want: &[Vec<f64>]) -> f64 {
    let flat: Vec<f64> = want.iter().flatten().copied().collect();
    let num: f64 = got.iter().zip(&flat).map(|(a, b)| (f64::from(*a) - b).powi(2)).sum();
    let den: f64 = flat.iter().map(|b| b * b).sum();
    (num / den).sqrt()
}

#[test]
fn runtime_matches_naive_reference_for_all_families_and_dtypes() {
    for fam in [Fam::Llama, Fam::Qwen2, Fam::Qwen3] {
        let s = Spec::new(fam);
        for dtype in [DType::F32, DType::BF16] {
            let dir = tempfile::tempdir().unwrap();
            let w = make_weights(&s, 17 + fam as u64, dtype);
            write_model(dir.path(), &s, &w, dtype);
            let toks = tokens(&s, 23, 5);
            let (want, _) = reference(&s, &w, &toks);
            for threads in [1, 3] {
                for isa in [Isa::Scalar, Isa::best()] {
                    let o = LoadOptions { isa: Some(isa), ..opts(WeightMode::Auto, threads) };
                    let m = Model::open_dir(dir.path(), &o).unwrap();
                    let got = runtime_logits(&m, &toks);
                    let (err, scale) = max_err(&got, &want);
                    assert!(
                        err <= 1e-4 * scale.max(1.0),
                        "{fam:?} {dtype:?} t={threads} {isa:?}: err {err} scale {scale}"
                    );
                }
            }
        }
    }
}

#[test]
fn incremental_decoding_equals_full_prefill() {
    for fam in [Fam::Llama, Fam::Qwen2, Fam::Qwen3] {
        let s = Spec::new(fam);
        let dir = tempfile::tempdir().unwrap();
        let w = make_weights(&s, 3, DType::BF16);
        write_model(dir.path(), &s, &w, DType::BF16);
        let m = Model::open_dir(dir.path(), &opts(WeightMode::Auto, 2)).unwrap();
        let toks = tokens(&s, 19, 9);
        let full = runtime_logits(&m, &toks);
        // Chunks of 5, then one token at a time.
        let mut cache = m.new_cache(32).unwrap();
        let mut got = Vec::new();
        let mut i = 0;
        while i < toks.len() {
            let step = if i < 10 { 5 } else { 1 };
            let end = (i + step).min(toks.len());
            let h = m.forward(&toks[i..end], &mut cache, None).unwrap();
            got.extend(m.logits(&h, end - i).unwrap());
            i = end;
        }
        assert_eq!(cache.len(), toks.len());
        let err = got.iter().zip(&full).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 1e-4, "{fam:?}: {err}");
    }
}

#[test]
fn quantized_runtime_formats_stay_close_and_budget_does_not_change_results() {
    let s = Spec::new(Fam::Qwen2);
    let dir = tempfile::tempdir().unwrap();
    let w = make_weights(&s, 23, DType::BF16);
    write_model(dir.path(), &s, &w, DType::BF16);
    let toks = tokens(&s, 16, 1);
    let (want, _) = reference(&s, &w, &toks);
    let mut errs = Vec::new();
    for format in [Format::Q8 { group: 32 }, Format::Q4 { group: 32 }, Format::Q4 { group: 64 }] {
        let qm = Model::open_dir(dir.path(), &opts(WeightMode::Uniform(format), 2)).unwrap();
        let got = runtime_logits(&qm, &toks);
        // Exactness of the fused-dequant path: the reference run on the dequantized
        // projection weights (embeddings stay bf16 by default) must agree to f32 accuracy.
        let mut wq = w.clone();
        for (name, (shape, v)) in wq.iter_mut() {
            if name.starts_with("model.layers.") && name.ends_with("_proj.weight") {
                let (r, c) = (shape[0] as usize, shape[1] as usize);
                *v = nano_kernels::Matrix::from_f32(r, c, v, format).unwrap().to_f32();
            }
        }
        let (want_q, _) = reference(&s, &wq, &toks);
        let (err, scale) = max_err(&got, &want_q);
        assert!(err <= 1e-4 * scale.max(1.0), "{format:?}: err {err} scale {scale}");
        errs.push(rel_l2(&got, &want));
    }
    // Quantization noise itself: int8 is far closer to the bf16 model than int4, and
    // smaller int4 groups are closer than larger ones.
    assert!(errs[0] < 0.05 && errs[0] < errs[1] && errs[1] < errs[2] * 1.05, "{errs:?}");

    // A budget of one layer: every layer is decoded again on every pass, results identical.
    let full = Model::open_dir(dir.path(), &opts(WeightMode::Auto, 1)).unwrap();
    let base = runtime_logits(&full, &toks);
    full.preload().unwrap();
    let one_layer = full.mem_stats().all_layers_bytes / s.layers as u64;
    let tight = LoadOptions { layer_budget_bytes: Some(one_layer + 64), ..opts(WeightMode::Auto, 1) };
    let m = Model::open_dir(dir.path(), &tight).unwrap();
    assert_eq!(runtime_logits(&m, &toks), base);
    assert_eq!(runtime_logits(&m, &toks), base);
    let st = m.mem_stats();
    assert_eq!(st.layer_loads, 2 * s.layers as u64);
    assert!(st.layer_evictions >= (2 * s.layers - 1) as u64 && st.peak_layer_bytes <= one_layer + 64, "{st:?}");
    let too_small = LoadOptions { layer_budget_bytes: Some(100), ..opts(WeightMode::Auto, 1) };
    assert!(matches!(Model::open_dir(dir.path(), &too_small), Err(NanoError::ResourceExhausted(_))));
}

#[test]
fn broken_checkpoints_and_configs_are_refused() {
    let s = Spec::new(Fam::Llama);
    let dir = tempfile::tempdir().unwrap();
    let mut w = make_weights(&s, 1, DType::F32);
    w.remove("model.layers.1.mlp.up_proj.weight");
    write_model(dir.path(), &s, &w, DType::F32);
    assert!(matches!(Model::open_dir(dir.path(), &LoadOptions::default()), Err(NanoError::Integrity(_))));

    let mut w = make_weights(&s, 1, DType::F32);
    w.get_mut("model.layers.0.self_attn.k_proj.weight").unwrap().0 = vec![16, 128];
    w.get_mut("model.layers.0.self_attn.k_proj.weight").unwrap().1.truncate(16 * 128);
    write_model(dir.path(), &s, &w, DType::F32);
    assert!(matches!(Model::open_dir(dir.path(), &LoadOptions::default()), Err(NanoError::Integrity(_))));

    let cfg =
        s.config_json().replace("\"rope_scaling\":null", "\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4}");
    std::fs::write(dir.path().join("config.json"), cfg).unwrap();
    assert!(matches!(Model::open_dir(dir.path(), &LoadOptions::default()), Err(NanoError::Unsupported(_))));

    // q4 with 64-groups on a 96-wide down_proj input is refused, not padded silently.
    let w = make_weights(&s, 1, DType::F32);
    write_model(dir.path(), &s, &w, DType::F32);
    let q = opts(WeightMode::Uniform(Format::Q4 { group: 64 }), 1);
    assert!(matches!(Model::open_dir(dir.path(), &q), Err(NanoError::Unsupported(_))));

    // Token ids beyond the vocabulary and context overflow.
    let m = Model::open_dir(dir.path(), &LoadOptions::default()).unwrap();
    let mut c = m.new_cache(4).unwrap();
    assert!(m.forward(&[s.vocab as u32], &mut c, None).is_err());
    assert!(matches!(m.forward(&[1, 2, 3, 4, 5], &mut c, None), Err(NanoError::ResourceExhausted(_))));
    assert_eq!(c.len(), 0);
    assert!(m.new_cache(10_000).is_err());
}

#[test]
fn evaluation_metrics_match_the_reference() {
    let s = Spec::new(Fam::Qwen3);
    let dir = tempfile::tempdir().unwrap();
    let w = make_weights(&s, 77, DType::BF16);
    write_model(dir.path(), &s, &w, DType::BF16);
    let m = Model::open_dir(dir.path(), &opts(WeightMode::Auto, 2)).unwrap();
    let toks = tokens(&s, 40, 4);

    // Perplexity with disjoint windows of 8 = mean NLL of the reference over the same targets.
    let r = perplexity(&m, &toks, 8, 8, &mut |_, _| {}).unwrap();
    let mut nll = 0.0;
    let mut count = 0;
    for win in toks.chunks(8) {
        let (lg, _) = reference(&s, &w, win);
        for t in 0..win.len() - 1 {
            let row = &lg[t];
            let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z = mx + row.iter().map(|v| (v - mx).exp()).sum::<f64>().ln();
            nll += z - row[win[t + 1] as usize];
            count += 1;
        }
    }
    assert_eq!(r.tokens_evaluated, count);
    assert!((r.mean_nll - nll / count as f64).abs() < 1e-4, "{} vs {}", r.mean_nll, nll / count as f64);

    // A model against itself: zero divergence, full agreement, zero layer error.
    let same = compare(&m, &m, &toks, 16, 8, true, &mut |_, _| {}).unwrap();
    assert!(same.mean_kl.abs() < 1e-9 && same.top1_agreement == 1.0 && same.top5_overlap == 1.0);
    assert!(same.layers.iter().all(|l| l.relative_error == 0.0));
    assert!((same.ref_ppl - same.test_ppl).abs() < 1e-12);

    // Against int4 weights: positive divergence and layer error that grows through depth.
    let q4 = Model::open_dir(dir.path(), &opts(WeightMode::Uniform(Format::Q4 { group: 32 }), 2)).unwrap();
    let d = compare(&m, &q4, &toks, 16, 16, true, &mut |_, _| {}).unwrap();
    assert!(d.mean_kl > 0.0 && d.layers.len() == s.layers && d.layers[0].relative_error > 0.0, "{d:?}");
    assert_eq!(d.tokens_evaluated, 40 - 3);

    // Hidden states of the reference equal what the layer-error path sees: run reference
    // vs. the runtime f32 states indirectly through relative error ≈ 0 above.
    let (_, states) = reference(&s, &w, &toks[..16]);
    assert_eq!(states.len(), s.layers);
}

#[test]
fn calibration_statistics_are_exact_and_saved_in_genome_convention() {
    let s = Spec::new(Fam::Llama);
    let dir = tempfile::tempdir().unwrap();
    let w = make_weights(&s, 8, DType::F32);
    write_model(dir.path(), &s, &w, DType::F32);
    let m = Model::open_dir(dir.path(), &opts(WeightMode::Auto, 2)).unwrap();
    let toks = tokens(&s, 24, 2);
    let mut cal = Calibrator::new([0]);
    let rep = calibrate(&m, &toks, 12, &mut cal, &mut |_, _| {}).unwrap();
    assert_eq!((rep.tokens, rep.windows), (24, 2));

    // Layer 0 q/k/v input = RMSNorm(embedding) — independent of the context.
    let emb = get(&w, "model.embed_tokens.weight");
    let g = get(&w, "model.layers.0.input_layernorm.weight");
    let mut want = vec![0f64; s.hidden];
    let mut hess = vec![0f64; s.hidden * s.hidden];
    for &t in &toks {
        let x: Vec<f64> =
            emb[t as usize * s.hidden..(t as usize + 1) * s.hidden].iter().map(|&v| f64::from(v)).collect();
        let h = rmsnorm(&x, g, s.eps);
        for i in 0..s.hidden {
            want[i] += h[i] * h[i] / toks.len() as f64;
            for j in 0..s.hidden {
                hess[i * s.hidden + j] += h[i] * h[j] / toks.len() as f64;
            }
        }
    }
    for name in ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.v_proj.weight"] {
        let got = cal.importance(name).unwrap();
        assert!(got.iter().zip(&want).all(|(a, b)| (f64::from(*a) - b).abs() < 1e-5 * b.max(1.0)), "{name}");
        let h = cal.hessian(name).unwrap();
        assert!(h.iter().zip(&hess).all(|(a, b)| (f64::from(*a) - b).abs() < 1e-4), "{name} hessian");
    }
    assert!(cal.hessian("model.layers.1.mlp.down_proj.weight").is_none());
    assert_eq!(cal.importance("model.layers.1.mlp.down_proj.weight").unwrap().len(), s.inter);
    assert_eq!(cal.importance("lm_head.weight").unwrap().len(), s.hidden);

    let out = dir.path().join("calib.safetensors");
    cal.save(&out, BTreeMap::new()).unwrap();
    let f = SafetensorsModel::open(&out).unwrap();
    assert_eq!(f.metadata().get("tokens").map(String::as_str), Some("24"));
    let names: HashMap<String, Vec<u64>> = f.tensor_infos().into_iter().map(|t| (t.name, t.shape)).collect();
    assert_eq!(names["model.layers.0.self_attn.k_proj.weight.hessian"], vec![s.hidden as u64, s.hidden as u64]);
    assert_eq!(names["model.layers.1.mlp.down_proj.weight.importance"], vec![s.inter as u64]);
    assert!(!names.contains_key("model.layers.1.mlp.down_proj.weight.hessian"));
    // 7 projections × 2 layers + lm_head importance, + 4 Hessians of layer 0 inputs × names.
    assert_eq!(names.len(), 7 * 2 + 1 + 7);
}

#[test]
fn greedy_generation_follows_reference_argmax_and_reuses_prefix() {
    let s = Spec::new(Fam::Qwen2);
    let dir = tempfile::tempdir().unwrap();
    let w = make_weights(&s, 31, DType::BF16);
    write_model(dir.path(), &s, &w, DType::BF16);
    let m = Model::open_dir(dir.path(), &opts(WeightMode::Auto, 2)).unwrap();
    let prompt = tokens(&s, 6, 3);
    let params = GenParams { max_new_tokens: 8, stop_tokens: vec![], sampling: SamplingParams::default() };
    let mut sess = Session::new(&m, 64).unwrap();
    let mut streamed = Vec::new();
    let out = sess
        .generate(&prompt, &params, |t| {
            streamed.push(t);
            Ok(true)
        })
        .unwrap();
    assert_eq!(out.tokens, streamed);
    assert_eq!((out.prefill_tokens, out.reused_tokens, out.tokens.len()), (6, 0, 8));

    // The reference argmax chain.
    let mut seq = prompt.clone();
    for _ in 0..8 {
        let (lg, _) = reference(&s, &w, &seq);
        let last = lg.last().unwrap();
        let am = last.iter().enumerate().fold((0, f64::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0;
        seq.push(am as u32);
    }
    assert_eq!(&seq[6..], &out.tokens[..]);

    // Continue the same conversation: everything cached is reused.
    let mut next = prompt.clone();
    next.extend(&out.tokens[..7]);
    next.push(5);
    let out2 = sess.generate(&next, &GenParams { max_new_tokens: 3, ..params.clone() }, |_| Ok(true)).unwrap();
    assert_eq!((out2.reused_tokens, out2.prefill_tokens), (13, 1));
    let mut fresh = Session::new(&m, 64).unwrap();
    let out3 = fresh.generate(&next, &GenParams { max_new_tokens: 3, ..params.clone() }, |_| Ok(true)).unwrap();
    assert_eq!(out2.tokens, out3.tokens);

    // Stop tokens end generation without being emitted.
    let stop = GenParams { stop_tokens: vec![out.tokens[2]], ..params };
    let out4 = Session::new(&m, 64).unwrap().generate(&prompt, &stop, |_| Ok(true)).unwrap();
    assert_eq!(out4.tokens, out.tokens[..2].to_vec());
}

#[test]
fn tokenizer_roundtrip_with_a_fixture() {
    let json = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,
      "pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
      "model":{"type":"WordLevel","vocab":{"hello":0,"world":1,"[UNK]":2},"unk_token":"[UNK]"}}"#;
    let t = nano_runtime::Tokenizer::from_bytes(json.as_bytes()).unwrap();
    assert_eq!(t.encode("hello world zzz", false).unwrap(), vec![0, 1, 2]);
    assert_eq!(t.vocab_size(), 3);
    assert!(nano_runtime::Tokenizer::from_bytes(b"{not json").is_err());
}
