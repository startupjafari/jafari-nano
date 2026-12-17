//! End-to-end: a tiny random Llama (bf16 safetensors, tied embeddings) + a word-level
//! tokenizer → the whole pipeline → `.jng` + Quality Guard + report.

use nano_core::NanoError;
use nano_pipeline::pipeline::{self, PipelineConfig};
use nano_pipeline::{
    CancelToken, CustomProfile, EmbeddingPolicy, Family, ProfileKind, ProgressEvent, Reporter, Spec, Stage,
};
use nano_tensor::{DType, SafetensorsWriter, bf16_to_f32, f32_to_bf16, from_f32_slice};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const CONFIG: &str = r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":64,"intermediate_size":128,
"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":64,"rope_theta":10000.0,
"rms_norm_eps":1e-5,"tie_word_embeddings":true,"max_position_embeddings":256,"hidden_act":"silu","eos_token_id":0}"#;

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
        (0..n).map(|_| bf16_to_f32(f32_to_bf16(self.next() * scale))).collect()
    }
}

fn write_model(dir: &Path) {
    let (h, f, v) = (64usize, 128usize, 64usize);
    let mut r = Rng(7);
    let mut t: Vec<(String, Vec<u64>, Vec<f32>)> =
        vec![("model.embed_tokens.weight".into(), vec![v as u64, h as u64], r.vec(v * h, 0.2))];
    for i in 0..2 {
        let p = format!("model.layers.{i}.");
        for (n, rows, cols) in [
            ("self_attn.q_proj", h, h),
            ("self_attn.k_proj", 32, h),
            ("self_attn.v_proj", 32, h),
            ("self_attn.o_proj", h, h),
            ("mlp.gate_proj", f, h),
            ("mlp.up_proj", f, h),
            ("mlp.down_proj", h, f),
        ] {
            t.push((format!("{p}{n}.weight"), vec![rows as u64, cols as u64], r.vec(rows * cols, 0.1)));
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            let w: Vec<f32> = r.vec(h, 0.1).iter().map(|x| bf16_to_f32(f32_to_bf16(1.0 + x))).collect();
            t.push((format!("{p}{n}.weight"), vec![h as u64], w));
        }
    }
    t.push(("model.norm.weight".into(), vec![h as u64], vec![1.0; h]));
    let plan: Vec<(String, DType, Vec<u64>)> = t.iter().map(|(n, s, _)| (n.clone(), DType::BF16, s.clone())).collect();
    let mut w = SafetensorsWriter::create(&dir.join("model.safetensors"), &plan, &BTreeMap::new()).unwrap();
    for (n, _, d) in &t {
        w.write_bytes(n, &from_f32_slice(DType::BF16, d).unwrap()).unwrap();
    }
    w.finish().unwrap();
    std::fs::write(dir.join("config.json"), CONFIG).unwrap();
    std::fs::write(dir.join("README.md"), "---\nlicense: apache-2.0\n---\n# tiny\n").unwrap();
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tokenizer.json"),
        dir.join("tokenizer.json"),
    )
    .unwrap();
}

/// A word sequence with structure (a noisy cycle), so the text is not uniform noise.
fn write_text(path: &Path, seed: u64, words: usize) {
    let mut r = Rng(seed);
    let mut s = String::new();
    let mut w = 1usize;
    for _ in 0..words {
        w = if r.next() > 0.0 { w % 63 + 1 } else { ((r.next() + 1.0) * 31.0) as usize % 63 + 1 };
        s.push_str(&format!("t{w} "));
    }
    std::fs::write(path, s).unwrap();
}

struct Fixture {
    _dir: tempfile::TempDir,
    model: PathBuf,
    root: PathBuf,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    std::fs::create_dir_all(&model).unwrap();
    write_model(&model);
    write_text(&dir.path().join("wikitext2-train.txt"), 1, 4000);
    write_text(&dir.path().join("wikitext2-test.txt"), 2, 1000);
    let root = dir.path().to_path_buf();
    Fixture { _dir: dir, model, root }
}

fn config(fx: &Fixture, name: &str, profile: ProfileKind) -> PipelineConfig {
    let mut c = PipelineConfig::new(
        &fx.model,
        &fx.root,
        &fx.root.join(format!("work-{name}")),
        &fx.root.join(format!("{name}.jng")),
        profile,
    );
    c.calibration.tokens = 512;
    c.heldout.tokens = 256;
    c.sensitivity_tokens = 64;
    c.ctx = 64;
    c.threads = 2;
    c.bench = Some(pipeline::BenchSpec { prompt_tokens: 16, decode_tokens: 4 });
    c.family_probes = Vec::new();
    // A compact menu keeps the test fast while covering every family.
    c.menu = Some(vec![
        Spec::Lossless,
        Spec::Rtn { bits: 2, group: 32, sym: false },
        Spec::Rtn { bits: 3, group: 128, sym: false },
        Spec::Rtn { bits: 4, group: 32, sym: false },
        Spec::Rtn { bits: 4, group: 32, sym: true },
        Spec::Rtn { bits: 8, group: 64, sym: true },
        Spec::Gptq { bits: 3, group: 32, sym: false, rotate: false },
        Spec::Gptq { bits: 4, group: 32, sym: true, rotate: false },
        Spec::Gptq { bits: 3, group: 32, sym: false, rotate: true },
        Spec::HadamardRtn { bits: 3, group: 32, sym: false },
        Spec::Vq { dim: 2, bits: 6 },
        Spec::DenseSparse { bits: 2, group: 32, sparse_bits: 0.5 },
    ]);
    c
}

fn run(c: &PipelineConfig) -> (Result<pipeline::Outcome, NanoError>, Vec<ProgressEvent>) {
    let events = Mutex::new(Vec::new());
    let sink = |e: &ProgressEvent| events.lock().unwrap().push(e.clone());
    let rep = Reporter::new(&sink, CancelToken::new());
    let out = pipeline::run(c, &rep);
    (out, events.into_inner().unwrap())
}

#[test]
fn balanced_profile_writes_a_checked_jng_and_a_report() {
    let fx = fixture();
    let mut c = config(&fx, "balanced", ProfileKind::Balanced);
    // A GPTQ probe refines the sensitivities of GPTQ candidates.
    c.family_probes = vec![Spec::Gptq { bits: 3, group: 32, sym: false, rotate: false }];
    let (out, events) = run(&c);
    let out = out.unwrap();
    let r = &out.report;
    // Every preparation stage reported progress, in order.
    let order: Vec<Stage> = events.iter().map(|e| e.stage).collect();
    for s in [
        Stage::License,
        Stage::Analyze,
        Stage::Calibrate,
        Stage::Candidates,
        Stage::Sensitivity,
        Stage::Allocate,
        Stage::QualityGuard,
    ] {
        assert!(order.contains(&s), "{s:?} missing");
    }
    assert!(order.iter().position(|s| *s == Stage::Calibrate) < order.iter().position(|s| *s == Stage::Candidates));
    // Calibration and evaluation used different files.
    assert_ne!(r.data.calibration.as_ref().unwrap().sha256, r.data.heldout.sha256);
    // A small random model at ~4.25 bits passes the balanced thresholds.
    assert_eq!(r.status, "passed", "{:?}", r.guard.attempts);
    let a = r.guard.attempts.last().unwrap();
    assert!(a.passed);
    {
        let q = r.quality_after.unwrap();
        assert!(q.mean_kl <= r.targets.thresholds.max_kl && q.ppl_ratio <= r.targets.thresholds.max_ppl_ratio);
        let path = out.output.as_ref().unwrap();
        // The kept model opens in the runtime; sections are there.
        let reader = nano_jng::JngReader::open(path).unwrap();
        for k in [
            nano_jng::SectionKind::TOKENIZER,
            nano_jng::SectionKind::ARCHITECTURE,
            nano_jng::SectionKind::LICENSE_MANIFEST,
            nano_jng::SectionKind::PRECISION_MAP,
            nano_jng::SectionKind::OPTIMIZATION_HISTORY,
            nano_jng::SectionKind::BENCHMARK_RESULTS,
            nano_jng::SectionKind::SOURCE_REFERENCES,
        ] {
            assert!(reader.sections().iter().any(|s| s.kind == k), "section {} missing", k.name());
        }
        let lic = reader.read_section_json(nano_jng::SectionKind::LICENSE_MANIFEST, None).unwrap().unwrap();
        assert!(lic["provenance"]["parents"][0]["files"][0]["sha256"].as_str().unwrap().len() == 64);
        reader.verify().unwrap().into_result().unwrap();
        let (m, rr) = nano_runtime::jng::open(path, &Default::default()).unwrap();
        assert_eq!(m.config().layers, 2);
        assert!(rr.native_tensors + rr.decoded_tensors > 0);
        assert!(r.speed_after.is_some() && r.speed_before.is_some());
        assert_eq!(r.runtime.as_ref().unwrap().native_tensors, rr.native_tensors);
        assert!(r.body_bits.unwrap() <= 4.25 + 1e-9, "{:?}", r.body_bits);
    }
    assert!(out.report_md.exists() && out.report_json.exists());
    let md = std::fs::read_to_string(&out.report_md).unwrap();
    assert!(md.contains("## Quality (held-out)") && md.contains("sha256"));
    let fam: nano_pipeline::sensitivity::SensitivityTable =
        nano_pipeline::work::read_json(&c.work_dir.join("sensitivity-gptq-b3-g32-asym.json")).unwrap();
    assert_eq!(fam.tensors.len(), 14);
    assert!(fam.tensors.iter().all(|t| t.s > 0.0 && t.probe_out_err > 0.0));

    // Resume: a second run reuses calibration, menus and the baseline.
    let (again, _) = run(&c);
    let again = again.unwrap();
    let resumed: Vec<&str> = again.report.stages.iter().filter(|s| s.resumed).map(|s| s.stage.as_str()).collect();
    assert!(resumed.contains(&"calibrate") && resumed.contains(&"baseline"), "{resumed:?}");
    assert_eq!(again.report.guard.attempts[0].body_bits, r.guard.attempts[0].body_bits);
    assert_eq!(again.report.guard.attempts[0].quality.mean_kl, r.guard.attempts[0].quality.mean_kl);
}

#[test]
fn lossless_profile_is_bit_exact_and_exact_in_quality() {
    let fx = fixture();
    let c = config(&fx, "lossless", ProfileKind::Lossless);
    let out = run(&c).0.unwrap();
    let r = &out.report;
    assert_eq!(r.status, "passed");
    assert_eq!(r.bit_exact_tensors, Some(2 * 9 + 2));
    let q = r.quality_after.unwrap();
    assert_eq!((q.mean_kl, q.ppl_ratio, q.top1_agreement), (0.0, 1.0, 1.0));
    assert!(r.data.calibration.is_none(), "lossless needs no calibration");
}

#[test]
fn impossible_targets_fail_honestly_and_keep_no_model() {
    let fx = fixture();
    let mut c = config(&fx, "impossible", ProfileKind::Custom);
    c.custom = Some(CustomProfile {
        body_bits: 2.7,
        max_kl: 1e-9,
        max_ppl_ratio: 1.0,
        min_top1: 1.0,
        families: [Family::Rtn].into(),
        native_only: false,
        embeddings: EmbeddingPolicy::Int4,
    });
    let out = run(&c).0.unwrap();
    let r = &out.report;
    assert_eq!(r.status, "failed-quality-guard");
    assert!(out.output.is_none() && !c.out.exists());
    assert!(r.guard.kept.is_none());
    assert!(!r.guard.attempts.is_empty() && r.guard.attempts.len() <= r.targets.max_repairs + 1);
    // Repairs raised the bits and lowered the error, and the report keeps the true numbers.
    let (first, last) = (&r.guard.attempts[0], r.guard.attempts.last().unwrap());
    assert!(last.body_bits >= first.body_bits);
    assert!(r.guard.attempts.iter().all(|a| a.quality.mean_kl > 1e-9 && !a.failures.is_empty()));
}

#[test]
fn cancellation_and_refused_licenses_stop_the_run() {
    let fx = fixture();
    let c = config(&fx, "cancelled", ProfileKind::Balanced);
    let sink = |_: &ProgressEvent| {};
    let token = CancelToken::new();
    token.cancel();
    let err = pipeline::run(&c, &Reporter::new(&sink, token)).unwrap_err();
    assert!(matches!(err, NanoError::Cancelled), "{err}");

    std::fs::write(fx.model.join("README.md"), "---\nlicense: other\n---\n").unwrap();
    let err = pipeline::run(&c, &Reporter::new(&sink, CancelToken::new())).unwrap_err();
    assert!(matches!(err, NanoError::PermissionDenied(_)), "{err}");
}
