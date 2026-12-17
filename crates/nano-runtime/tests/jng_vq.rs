//! Native VQ execution of `.jng` models: bit-exact conversion, equivalence with the decoded
//! path, shared codebooks loaded once, and corrupt encodings refused.

use nano_genome::scalar::{Rtn, RtnConfig};
use nano_genome::vq::{Family, ScaleMode, VqCodec, VqConfig, train_shared};
use nano_genome::{EncodeCtx, Encoded, SharedStore, TensorCodec, TensorView};
use nano_jng::{JngOptions, JngReader, JngWriter, SectionKind};
use nano_kernels::Format;
use nano_runtime::jng::{JngRunOptions, open};
use nano_runtime::jng_vq::vq_native;
use nano_runtime::{Model, WeightMode};
use nano_tensor::DType;
use std::sync::Arc;

const CONFIG: &str = r#"{"architectures":["LlamaForCausalLM"],"hidden_size":64,"intermediate_size":128,
"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":97,"rope_theta":10000.0,
"rms_norm_eps":1e-5,"tie_word_embeddings":false,"max_position_embeddings":128,"hidden_act":"silu","eos_token_id":0}"#;

const SHARED_ID: &str = "mlp-in";

fn rand_vec(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let u = ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
            half::bf16::from_f32(u * scale).to_f32()
        })
        .collect()
}

fn vq(cfg: VqConfig) -> Box<dyn TensorCodec> {
    Box::new(VqCodec::new(VqConfig { max_iters: 8, ..cfg }))
}

/// Every VQ layout the kernel supports, a shared codebook, and one layout it does not.
fn codec_for(name: &str) -> Box<dyn TensorCodec> {
    if name.contains("q_proj") {
        vq(VqConfig::new(Family::Vq, 3, 9)) // the pipeline's vq-d3-k9, ragged last block
    } else if name.contains("k_proj") {
        vq(VqConfig::new(Family::Rvq { stages: 2 }, 4, 6))
    } else if name.contains("v_proj") {
        vq(VqConfig::new(Family::Pq { subspaces: 2 }, 2, 8).with_scale(ScaleMode::Group(8)))
    } else if name.contains("o_proj") {
        vq(VqConfig::new(Family::Vq, 2, 8).with_scale(ScaleMode::None))
    } else if name.contains("gate_proj") || name.contains("up_proj") {
        vq(VqConfig::new(Family::Vq, 4, 10).with_shared(SHARED_ID))
    } else if name.contains("down_proj") {
        // Group width 3 is not a multiple of d = 2: not executable by the LUT kernel.
        vq(VqConfig::new(Family::Vq, 2, 6).with_scale(ScaleMode::Group(3)))
    } else if name.contains("embed_tokens") || name.contains("lm_head") {
        Box::new(Rtn { cfg: RtnConfig::new(8, 32, true) })
    } else {
        Box::new(nano_genome::lossless::Lossless { kind: nano_genome::lossless::Half::Bf16 })
    }
}

type Tensors = Vec<(String, Vec<u64>, Vec<f32>)>;

fn tensors() -> Tensors {
    let (h, f, v, l) = (64usize, 128usize, 97usize, 2usize);
    let mut seed = 7u64;
    let one_plus = |seed: &mut u64| -> Vec<f32> {
        rand_vec(seed, h, 0.1).iter().map(|x| half::bf16::from_f32(1.0 + x).to_f32()).collect()
    };
    let mut t: Tensors = vec![
        ("model.embed_tokens.weight".into(), vec![v as u64, h as u64], rand_vec(&mut seed, v * h, 0.5)),
        ("lm_head.weight".into(), vec![v as u64, h as u64], rand_vec(&mut seed, v * h, 0.2)),
        ("model.norm.weight".into(), vec![h as u64], one_plus(&mut seed)),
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
            t.push((format!("{p}{n}.weight"), vec![r as u64, c as u64], rand_vec(&mut seed, r * c, 0.15)));
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            t.push((format!("{p}{n}.weight"), vec![h as u64], one_plus(&mut seed)));
        }
    }
    t
}

fn shared_store(t: &Tensors) -> SharedStore {
    let views: Vec<TensorView<'_>> = t
        .iter()
        .filter(|(n, ..)| n.contains("gate_proj") || n.contains("up_proj"))
        .map(|(n, s, d)| TensorView::new(n, s, d).unwrap())
        .collect();
    let cfg = VqConfig { max_iters: 8, ..VqConfig::new(Family::Vq, 4, 10) };
    let mut store = SharedStore::default();
    store.blobs.insert(SHARED_ID.into(), train_shared(&views, &cfg, 3).unwrap());
    store
}

/// Write the model; `tamper` may change one tensor's encoding before it is written.
fn write_model(path: &std::path::Path, tamper: impl Fn(&str, &mut Encoded)) {
    let t = tensors();
    let store = shared_store(&t);
    let ctx = EncodeCtx { shared: Some(&store), ..EncodeCtx::default() };
    let mut w = JngWriter::create(path, JngOptions::default()).unwrap();
    w.add_shared(&store).unwrap();
    for (name, shape, data) in &t {
        let view = TensorView::new(name, shape, data).unwrap();
        let mut enc = codec_for(name).encode(&view, &ctx).unwrap();
        tamper(name, &mut enc);
        w.add_tensor_typed(name, &enc, Some(DType::BF16)).unwrap();
    }
    w.add_named_section(SectionKind::ARCHITECTURE, "config.json", CONFIG.as_bytes()).unwrap();
    w.finish().unwrap();
}

#[test]
fn vq_tensors_convert_bit_exactly_and_unsupported_layouts_stay_decoded() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vq.jng");
    write_model(&path, |_, _| {});
    let reader = JngReader::open(&path).unwrap();
    let shared = reader.shared_store().unwrap();
    let mut native = 0;
    for meta in reader.tensors() {
        if !nano_genome::vq::is_vq_codec(&meta.codec) {
            continue;
        }
        let enc = reader.read_encoded(&meta.name).unwrap();
        let want = nano_genome::decode(&enc, &shared).unwrap();
        match vq_native(&enc, &shared).unwrap() {
            Some(m) => {
                native += 1;
                assert!(matches!(m.format(), Format::Vq(_)), "{}", meta.name);
                let got = m.to_f32();
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{}: not bit-exact", meta.name);
            }
            None => assert!(meta.name.contains("down_proj"), "{} should run natively", meta.name),
        }
    }
    assert_eq!(native, 6 * 2);
}

fn logits(model: &Model, ids: &[u32]) -> Vec<f32> {
    let mut cache = model.new_cache(ids.len() + 2).unwrap();
    let mut out = model.next_logits(ids, &mut cache).unwrap();
    out.extend(model.next_logits(&[5], &mut cache).unwrap());
    out
}

#[test]
fn native_vq_model_matches_the_decoded_model_and_uses_less_memory() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vq.jng");
    write_model(&path, |_, _| {});
    let ids = [3u32, 17, 42, 8, 91, 0, 55];
    for threads in [1, 3] {
        let native_opts = JngRunOptions { threads, decoded: WeightMode::Uniform(Format::F32), ..Default::default() };
        let decoded_opts = JngRunOptions { native_vq: false, ..native_opts.clone() };
        let (nm, nr) = open(&path, &native_opts).unwrap();
        let (dm, dr) = open(&path, &decoded_opts).unwrap();
        let plan = |n: &str| nr.tensors.iter().find(|t| t.name == n).unwrap().clone();
        assert_eq!(plan("model.layers.0.self_attn.q_proj.weight").runtime, "vq-d3-k9");
        assert_eq!(plan("model.layers.0.self_attn.k_proj.weight").runtime, "vq-d4-k6-m2");
        assert_eq!(plan("model.layers.0.self_attn.v_proj.weight").runtime, "vq-d2-k8-p2-g8");
        assert_eq!(plan("model.layers.1.mlp.up_proj.weight").runtime, "vq-d4-k10-shared");
        let down = plan("model.layers.0.mlp.down_proj.weight");
        assert!(!down.native && down.decoded_because.unwrap().contains("not a multiple"));
        // The shared codebook is one resident entry: 1024 codewords × 4 × f32.
        let book = plan(&format!("shared:{SHARED_ID}"));
        assert_eq!(book.runtime_bytes, 1024 * 4 * 4);
        assert_eq!(nr.native_tensors, 6 * 2 + 2);
        assert_eq!(nr.decoded_tensors, 2, "only the two down projections are decoded");
        assert!(nr.runtime_weight_bytes < dr.runtime_weight_bytes);
        assert!(dr.tensors.iter().filter(|t| t.runtime.starts_with("vq")).count() == 0);
        let (a, b) = (logits(&nm, &ids), logits(&dm, &ids));
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() <= 1e-4 * scale.max(1.0), "threads {threads}: {x} vs {y}");
        }
    }
}

#[test]
fn shared_codebooks_are_converted_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vq.jng");
    write_model(&path, |_, _| {});
    let (model, _) = open(&path, &JngRunOptions { threads: 1, ..Default::default() }).unwrap();
    model.preload().unwrap();
    let l0 = model.layer_weights(0).unwrap();
    let l1 = model.layer_weights(1).unwrap();
    let books: Vec<_> = [&l0.gate, &l0.up, &l1.gate, &l1.up].iter().map(|l| l.w.vq_books().unwrap().clone()).collect();
    assert!(books.iter().all(|b| Arc::ptr_eq(b, &books[0])));
    assert!(l0.q.w.vq_books().is_some() && !Arc::ptr_eq(l0.q.w.vq_books().unwrap(), &books[0]));
}

/// A named way to damage one encoded tensor.
type Damage = (&'static str, fn(&mut Encoded));

#[test]
fn corrupt_vq_encodings_are_integrity_errors() {
    let cases: [Damage; 3] = [
        ("truncated payload", |e| {
            e.payload.pop();
        }),
        ("geometry differs from the payload", |e| e.params["k"] = 10.into()),
        ("non-finite scale", |e| {
            e.payload[0] = 0x00;
            e.payload[1] = 0x7c; // f16 +inf
        }),
    ];
    for (what, f) in cases {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.jng");
        write_model(&path, |name, enc| {
            if name == "model.layers.1.self_attn.q_proj.weight" {
                f(enc);
            }
        });
        // Layers load lazily: the error surfaces when layer 1 is first loaded.
        let err = open(&path, &JngRunOptions { threads: 1, ..Default::default() })
            .and_then(|(m, _)| m.preload())
            .unwrap_err();
        assert!(matches!(err, nano_core::NanoError::Integrity(_)), "{what}: {err:?}");
    }
}
