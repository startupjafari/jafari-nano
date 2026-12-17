//! End-to-end tests on synthetic safetensors directories.

use crate::adaptive::{AdaptiveSpec, Evaluator, ObjectiveTerm, SearchStrategy, adaptive_fusion};
use crate::analysis::{AnalyzeOptions, MethodKind, Relation, Suggestion, analyze, analyze_with};
use crate::fixtures::{TOKENIZER, Tensors, config, perturb, random_weights, tiny, write_model};
use crate::layers::{LayerAnalysisOptions, analyze_layers};
use crate::merge::{LayerSlice, MergeMethod, MergeSpec, TokenizerDonor, merge};
use crate::methods;
use crate::model::FusionModel;
use crate::names::Family;
use crate::provenance::{PROVENANCE_FILE, Provenance, sha256_file};
use crate::schedule::{ParamValue, Scheduled, TensorFilter};
use crate::stats::tensor_seed;
use crate::tokenizer::TokenizerCompat;
use nano_core::{NanoError, NanoResult};
use nano_tensor::{DType, SafetensorsModel, TensorSource};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

struct Family3 {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    base: PathBuf,
    a: PathBuf,
    b: PathBuf,
}

/// A base and two fine-tunes of it (2 layers).
fn family3(layers: u64) -> Family3 {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().to_path_buf();
    let base_w = random_weights(layers, 1);
    let (base, a, b) = (root.join("base"), root.join("ft-a"), root.join("ft-b"));
    tiny(&base, layers, &base_w);
    tiny(&a, layers, &perturb(&base_w, 10, 0.05));
    tiny(&b, layers, &perturb(&base_w, 20, 0.05));
    Family3 { _tmp: tmp, root, base, a, b }
}

fn read(dir: &Path, name: &str) -> Vec<f32> {
    SafetensorsModel::open(dir).unwrap().read_f32(name).unwrap()
}

fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol, "element {i}: {x} vs {y}");
    }
}

const Q1: &str = "model.layers.1.self_attn.q_proj.weight";
const UP0: &str = "model.layers.0.mlp.up_proj.weight";

#[test]
fn finetunes_of_one_base_are_compatible() {
    let f = family3(2);
    let models = vec![FusionModel::open(&f.base).unwrap(), FusionModel::open(&f.a).unwrap()];
    let r = analyze_with(&models, &AnalyzeOptions { base: Some(0), ..Default::default() }).unwrap();
    assert!(r.architecture_equal && r.tensors.identical && r.tensors.layer_patterns_match);
    assert_eq!(r.tokenizers[0].compat, TokenizerCompat::Identical);
    let p = &r.lineage.pairs[0];
    assert_eq!(p.relation, Relation::SameBase);
    assert!(p.weighted_cosine.unwrap() > 0.98, "{p:?}");
    assert!(p.weighted_rel_distance.unwrap() < 0.2);
    assert_eq!(r.compatible_methods, MethodKind::ALL.to_vec());
    assert!(r.blockers.is_empty() && r.suggestions.is_empty());
    // Without a designated base, task-vector methods are not offered.
    let r = analyze(&models).unwrap();
    assert!(!r.allows(MethodKind::Ties) && r.allows(MethodKind::Linear) && r.allows(MethodKind::Slerp));
    assert!(r.check(MethodKind::Ties).unwrap_err().to_string().contains("no_base"));
}

#[test]
fn unrelated_models_are_refused_with_reasons() {
    let tmp = tempfile::tempdir().unwrap();
    let (x, y) = (tmp.path().join("x"), tmp.path().join("y"));
    tiny(&x, 2, &random_weights(2, 1));
    tiny(&y, 2, &random_weights(2, 2));
    let models = vec![FusionModel::open(&x).unwrap(), FusionModel::open(&y).unwrap()];
    let r = analyze(&models).unwrap();
    assert_eq!(r.lineage.pairs[0].relation, Relation::Unrelated);
    assert_eq!(r.compatible_methods, vec![MethodKind::Passthrough]);
    assert!(r.blockers.iter().any(|b| b.code == "unrelated_weights"));
    assert!(r.suggestions.iter().any(|s| matches!(s, Suggestion::MixtureOfExperts { .. })));
    assert!(r.warnings.iter().any(|w| w.code == "passthrough_unrelated"));
    // The merge itself refuses and leaves nothing behind.
    let out = tmp.path().join("out");
    let spec = MergeSpec::new(vec![x, y], None, MergeMethod::Slerp { t: 0.5.into() });
    let err = merge(&spec, &out).unwrap_err();
    assert!(matches!(&err, NanoError::Unsupported(m) if m.contains("unrelated_weights")), "{err}");
    assert!(!out.exists() && !tmp.path().join("out.partial").exists());
}

#[test]
fn structural_mismatches_block_and_suggest_distillation() {
    let tmp = tempfile::tempdir().unwrap();
    let (x, y, z) = (tmp.path().join("x"), tmp.path().join("y"), tmp.path().join("z"));
    let w = random_weights(2, 1);
    tiny(&x, 2, &w);
    // Deeper sibling: layer counts differ → averaging blocked, stacking still possible.
    let deeper = random_weights(3, 1);
    tiny(&y, 3, &deeper);
    let r = analyze(&[FusionModel::open(&x).unwrap(), FusionModel::open(&y).unwrap()]).unwrap();
    assert!(r.blockers.iter().any(|b| b.code == "dimension_mismatch" && b.message.contains("num_hidden_layers")));
    assert!(r.blockers.iter().any(|b| b.code == "tensor_set_mismatch"));
    assert_eq!(r.compatible_methods, vec![MethodKind::Passthrough]);
    assert!(r.suggestions.iter().any(|s| matches!(s, Suggestion::KnowledgeDistillation { .. })));
    // Different architecture and vocabulary: nothing is allowed; distillation over text.
    let mut cfg = config(2);
    cfg["architectures"] = serde_json::json!(["Qwen2ForCausalLM"]);
    cfg["model_type"] = "qwen2".into();
    let other_tok = TOKENIZER.replace(r#""abcd":7"#, r#""dcba":7"#);
    write_model(&z, &cfg, &w, DType::F32, &other_tok);
    let r = analyze(&[FusionModel::open(&x).unwrap(), FusionModel::open(&z).unwrap()]).unwrap();
    assert!(r.compatible_methods.is_empty());
    let codes: Vec<&str> = r.blockers.iter().map(|b| b.code.as_str()).collect();
    assert!(codes.contains(&"architecture_mismatch") && codes.contains(&"tokenizer_incompatible"), "{codes:?}");
    assert!(
        r.suggestions
            .iter()
            .any(|s| matches!(s, Suggestion::KnowledgeDistillation { mode, .. } if mode == "sequence_level"))
    );
}

#[test]
fn different_specials_warn_and_donor_decides() {
    let f = family3(2);
    let chat = f.root.join("chat");
    let w = perturb(&random_weights(2, 1), 30, 0.05);
    let mut cfg = config(2);
    cfg["eos_token_id"] = 7.into();
    write_model(&chat, &cfg, &w, DType::F32, &TOKENIZER.replace(r#""content":"<s>""#, r#""content":"<|im_end|>""#));
    let models = vec![FusionModel::open(&f.a).unwrap(), FusionModel::open(&chat).unwrap()];
    let r = analyze(&models).unwrap();
    assert_eq!(r.tokenizers[0].compat, TokenizerCompat::SameVocabDifferentSpecials);
    assert!(r.warnings.iter().any(|w| w.code == "tokenizer_specials_differ"));
    assert!(r.allows(MethodKind::Linear));
    let out = f.root.join("out");
    let mut spec = MergeSpec::new(
        vec![f.a.clone(), chat.clone()],
        None,
        MergeMethod::Linear { weights: vec![1.0.into(), 1.0.into()], normalize: true },
    );
    spec.tokenizer_donor = TokenizerDonor::Input(1);
    merge(&spec, &out).unwrap();
    assert_eq!(std::fs::read(out.join("tokenizer.json")).unwrap(), std::fs::read(chat.join("tokenizer.json")).unwrap());
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(out.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg["eos_token_id"], 7);
}

#[test]
fn linear_merge_writes_validated_output_with_provenance() {
    let f = family3(2);
    let out = f.root.join("linear");
    let spec = MergeSpec::new(
        vec![f.a.clone(), f.b.clone()],
        None,
        MergeMethod::Linear { weights: vec![1.0.into(), 3.0.into()], normalize: true },
    );
    let o = merge(&spec, &out).unwrap();
    assert!(o.validation.ok, "{:?}", o.validation);
    assert_eq!(o.tensors.len(), 2 + 2 * 9);
    let (a, b, m) = (read(&f.a, Q1), read(&f.b, Q1), read(&out, Q1));
    let expect: Vec<f32> =
        a.iter().zip(&b).map(|(x, y)| ((0.25 * f64::from(*x)) + 0.75 * f64::from(*y)) as f32).collect();
    close(&m, &expect, 1e-6);
    // Hand-checked element: weights 1:3 → 0.25·a + 0.75·b.
    assert!((m[0] - (0.25 * a[0] + 0.75 * b[0])).abs() < 1e-6);
    // Provenance: inputs hashed, method recorded, output hashes match the files.
    let p: Provenance = serde_json::from_slice(&std::fs::read(out.join(PROVENANCE_FILE)).unwrap()).unwrap();
    assert_eq!(p.method["method"], "linear");
    assert_eq!(p.inputs.len(), 2);
    let in_hash = p.inputs[0].files.iter().find(|h| h.name == "model.safetensors").unwrap();
    assert_eq!(in_hash.sha256, sha256_file(&f.a.join("model.safetensors")).unwrap().sha256);
    let out_hash = p.outputs.iter().find(|h| h.name == "model.safetensors").unwrap();
    assert_eq!(out_hash.sha256, sha256_file(&out.join("model.safetensors")).unwrap().sha256);
    assert!(out.join("tokenizer.json").is_file() && out.join("config.json").is_file());
    assert!(!out.join(".jafari-fusion-staging").exists());
    // A second merge into the same non-empty directory is refused.
    assert!(matches!(merge(&spec, &out), Err(NanoError::InvalidInput(_))));
}

#[test]
fn slerp_follows_a_layer_gradient() {
    let f = family3(2);
    let out = f.root.join("slerp");
    let spec = MergeSpec::new(
        vec![f.a.clone(), f.b.clone()],
        None,
        MergeMethod::Slerp { t: Scheduled::gradient(vec![0.0, 1.0]) },
    );
    merge(&spec, &out).unwrap();
    // t = 0 at layer 0 and on embeddings, t = 1 at layer 1 and on the final norm.
    assert_eq!(read(&out, UP0), read(&f.a, UP0));
    assert_eq!(read(&out, "model.embed_tokens.weight"), read(&f.a, "model.embed_tokens.weight"));
    close(&read(&out, Q1), &read(&f.b, Q1), 1e-6);
    close(&read(&out, "model.norm.weight"), &read(&f.b, "model.norm.weight"), 1e-6);
    // Constant t = 0.5 agrees with the per-tensor formula.
    let out2 = f.root.join("slerp2");
    merge(&MergeSpec::new(vec![f.a.clone(), f.b.clone()], None, MergeMethod::Slerp { t: 0.5.into() }), &out2).unwrap();
    let expect = methods::slerp(&read(&f.a, Q1), &read(&f.b, Q1), 0.5).unwrap();
    assert!(!expect.linear_fallback);
    assert_eq!(read(&out2, Q1), expect.values);
}

#[test]
fn task_arithmetic_ties_and_overrides_match_the_formulas() {
    let f = family3(2);
    let (base, a, b) = (read(&f.base, Q1), read(&f.a, Q1), read(&f.b, Q1));
    let out = f.root.join("ta");
    let spec = MergeSpec::new(
        vec![f.a.clone(), f.b.clone()],
        Some(f.base.clone()),
        MergeMethod::TaskArithmetic { lambdas: vec![1.0.into(), 0.5.into()] },
    );
    merge(&spec, &out).unwrap();
    assert_eq!(read(&out, Q1), methods::task_arithmetic(&base, &[&a, &b], &[1.0, 0.5]).unwrap());

    let out = f.root.join("ties");
    let density = Scheduled::constant(0.3)
        .with_override(TensorFilter { family: Some(Family::Mlp), ..Default::default() }, ParamValue::Const(1.0));
    let spec = MergeSpec::new(
        vec![f.a.clone(), f.b.clone()],
        Some(f.base.clone()),
        MergeMethod::Ties { weights: vec![1.0.into(), 1.0.into()], density, lambda: 1.0.into() },
    );
    merge(&spec, &out).unwrap();
    assert_eq!(read(&out, Q1), methods::ties(&base, &[&a, &b], &[1.0, 1.0], 0.3, 1.0).unwrap());
    let (bu, au, buu) = (read(&f.base, UP0), read(&f.a, UP0), read(&f.b, UP0));
    assert_eq!(read(&out, UP0), methods::ties(&bu, &[&au, &buu], &[1.0, 1.0], 1.0, 1.0).unwrap());
    // TIES at density 0.3 really trims: about 70% of entries of each τ are dropped, so
    // the output differs from Task Arithmetic.
    assert_ne!(read(&out, Q1), methods::task_arithmetic(&base, &[&a, &b], &[0.5, 0.5]).unwrap());
}

#[test]
fn dare_is_seeded_and_dare_ties_matches_the_formula() {
    let f = family3(2);
    let run = |seed: u64, ties: bool, name: &str| {
        let out = f.root.join(name);
        let mut spec = MergeSpec::new(
            vec![f.a.clone(), f.b.clone()],
            Some(f.base.clone()),
            MergeMethod::Dare { weights: vec![1.0.into(), 1.0.into()], drop: 0.5.into(), lambda: 1.0.into(), ties },
        );
        spec.seed = seed;
        merge(&spec, &out).unwrap();
        (out.clone(), sha256_file(&out.join("model.safetensors")).unwrap().sha256)
    };
    let (_, h1) = run(7, false, "d1");
    let (_, h2) = run(7, false, "d2");
    let (_, h3) = run(8, false, "d3");
    assert_eq!(h1, h2, "same seed must give identical weights");
    assert_ne!(h1, h3);
    let (out, _) = run(7, true, "dt");
    let (base, a, b) = (read(&f.base, Q1), read(&f.a, Q1), read(&f.b, Q1));
    let seeds = [tensor_seed(7, Q1, 0), tensor_seed(7, Q1, 1)];
    assert_eq!(read(&out, Q1), methods::dare(&base, &[&a, &b], &[1.0, 1.0], 0.5, 1.0, true, &seeds).unwrap());
}

#[test]
fn passthrough_stacks_layers_and_updates_config() {
    let tmp = tempfile::tempdir().unwrap();
    let (x, y) = (tmp.path().join("x"), tmp.path().join("y"));
    let wx = random_weights(2, 1);
    tiny(&x, 2, &wx);
    tiny(&y, 2, &perturb(&wx, 5, 0.05));
    let out = tmp.path().join("stack");
    let spec = MergeSpec::new(
        vec![x.clone(), y.clone()],
        None,
        MergeMethod::Passthrough {
            slices: vec![LayerSlice { model: 0, start: 0, end: 2 }, LayerSlice { model: 1, start: 1, end: 2 }],
            non_layer_from: 0,
        },
    );
    let o = merge(&spec, &out).unwrap();
    assert_eq!(o.num_hidden_layers, 3);
    assert_eq!(read(&out, "model.layers.2.mlp.up_proj.weight"), read(&y, "model.layers.1.mlp.up_proj.weight"));
    assert_eq!(read(&out, "model.layers.1.mlp.up_proj.weight"), read(&x, "model.layers.1.mlp.up_proj.weight"));
    assert_eq!(read(&out, "model.embed_tokens.weight"), read(&x, "model.embed_tokens.weight"));
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(out.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg["num_hidden_layers"], 3);
    // Self-stacking one model (layers 0,1,1).
    let out2 = tmp.path().join("self");
    let spec = MergeSpec::new(
        vec![x.clone()],
        None,
        MergeMethod::Passthrough {
            slices: vec![LayerSlice { model: 0, start: 0, end: 2 }, LayerSlice { model: 0, start: 1, end: 2 }],
            non_layer_from: 0,
        },
    );
    let o = merge(&spec, &out2).unwrap();
    assert!(o.compatibility.is_none() && o.validation.ok);
    assert_eq!(read(&out2, "model.layers.2.self_attn.q_proj.weight"), read(&x, Q1));
    // A slice past the end is rejected.
    let bad = MergeSpec::new(
        vec![x],
        None,
        MergeMethod::Passthrough { slices: vec![LayerSlice { model: 0, start: 1, end: 3 }], non_layer_from: 0 },
    );
    assert!(merge(&bad, &tmp.path().join("bad")).is_err());
    assert!(!tmp.path().join("bad").exists() && !tmp.path().join("bad.partial").exists());
}

#[test]
fn sharded_output_round_trips() {
    let f = family3(2);
    let one = f.root.join("one");
    let many = f.root.join("many");
    let mk = || {
        MergeSpec::new(
            vec![f.a.clone(), f.b.clone()],
            None,
            MergeMethod::Linear { weights: vec![1.0.into(), 1.0.into()], normalize: true },
        )
    };
    merge(&mk(), &one).unwrap();
    let mut spec = mk();
    spec.max_shard_bytes = 256;
    let o = merge(&spec, &many).unwrap();
    let shards = o.files.iter().filter(|f| f.name.ends_with(".safetensors")).count();
    assert!(shards > 3, "{shards} shards");
    assert!(many.join("model.safetensors.index.json").is_file());
    assert!(!many.join("model.safetensors").exists());
    let (m1, m2) = (SafetensorsModel::open(&one).unwrap(), SafetensorsModel::open(&many).unwrap());
    assert_eq!(m1.tensors().len(), m2.tensors().len());
    for t in m1.tensors() {
        assert_eq!(m1.read_f32(&t.name).unwrap(), m2.read_f32(&t.name).unwrap());
    }
}

#[test]
fn bf16_output_and_nan_inputs() {
    let f = family3(2);
    let out = f.root.join("bf16");
    let mut spec = MergeSpec::new(
        vec![f.a.clone(), f.b.clone()],
        None,
        MergeMethod::Linear { weights: vec![1.0.into(), 1.0.into()], normalize: true },
    );
    spec.output_dtype = Some(DType::BF16);
    let o = merge(&spec, &out).unwrap();
    assert!(o.validation.ok);
    let m = SafetensorsModel::open(&out).unwrap();
    assert_eq!(m.get(Q1).unwrap().dtype, DType::BF16);
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(out.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg["torch_dtype"], "bfloat16");

    // A NaN in one input: refused as an integrity error, nothing written.
    let mut w: Tensors = random_weights(2, 1);
    w[3].2[1] = f32::NAN;
    let broken = f.root.join("broken");
    tiny(&broken, 2, &w);
    let out = f.root.join("nan");
    let spec = MergeSpec::new(
        vec![f.base.clone(), broken],
        None,
        MergeMethod::Linear { weights: vec![1.0.into(), 1.0.into()], normalize: true },
    );
    let err = merge(&spec, &out).unwrap_err();
    assert!(matches!(err, NanoError::Integrity(_)), "{err}");
    assert!(!out.exists() && !f.root.join("nan.partial").exists());
}

#[test]
fn spec_validation_and_serde() {
    let p = PathBuf::from("x");
    let lin = |w: Vec<Scheduled>| MergeMethod::Linear { weights: w, normalize: true };
    assert!(MergeSpec::new(vec![p.clone()], None, lin(vec![1.0.into()])).validate().is_err());
    assert!(MergeSpec::new(vec![p.clone(), p.clone()], None, lin(vec![1.0.into()])).validate().is_err());
    assert!(
        MergeSpec::new(vec![p.clone()], None, MergeMethod::TaskArithmetic { lambdas: vec![1.0.into()] })
            .validate()
            .is_err()
    );
    assert!(MergeSpec::new(vec![p.clone(), p.clone()], None, MergeMethod::Slerp { t: 1.5.into() }).validate().is_err());
    let json = r#"{"inputs":["a","b"],"base":"base","seed":3,
        "method":{"method":"ties","weights":[1,1],"density":{"value":0.2,"overrides":[{"filter":{"family":"mlp"},"value":0.5}]}}}"#;
    let spec: MergeSpec = serde_json::from_str(json).unwrap();
    spec.validate().unwrap();
    assert_eq!(spec.method.kind(), MethodKind::Ties);
    assert_eq!(spec.max_shard_bytes, crate::merge::DEFAULT_MAX_SHARD_BYTES);
    let back: MergeSpec = serde_json::from_value(serde_json::to_value(&spec).unwrap()).unwrap();
    assert_eq!(back, spec);
}

#[test]
fn layer_analysis_measures_task_vectors() {
    let tmp = tempfile::tempdir().unwrap();
    let base_w = random_weights(2, 1);
    // ft1 changes only layer 1; ft2 is its mirror image (τ2 = −τ1).
    let delta = perturb(&base_w, 9, 0.1);
    let ft1: Tensors = base_w
        .iter()
        .zip(&delta)
        .map(|((n, s, b), (_, _, d))| {
            let v = if n.contains("layers.1.") { d.clone() } else { b.clone() };
            (n.clone(), s.clone(), v)
        })
        .collect();
    let ft2: Tensors = base_w
        .iter()
        .zip(&ft1)
        .map(|((n, s, b), (_, _, f))| (n.clone(), s.clone(), b.iter().zip(f).map(|(x, y)| 2.0 * x - y).collect()))
        .collect();
    let (pb, p1, p2) = (tmp.path().join("b"), tmp.path().join("f1"), tmp.path().join("f2"));
    tiny(&pb, 2, &base_w);
    tiny(&p1, 2, &ft1);
    tiny(&p2, 2, &ft2);
    let (mb, m1, m2) =
        (FusionModel::open(&pb).unwrap(), FusionModel::open(&p1).unwrap(), FusionModel::open(&p2).unwrap());
    let r =
        analyze_layers(&mb, &[&m1, &m2], &LayerAnalysisOptions { trim_density: 1.0, ..Default::default() }).unwrap();
    let layer0 = r.by_layer.iter().find(|g| g.key == "layer_0").unwrap();
    let layer1 = r.by_layer.iter().find(|g| g.key == "layer_1").unwrap();
    assert_eq!(layer0.rel_norm[0], Some(0.0));
    assert!(layer1.rel_norm[0].unwrap() > 0.05);
    // Mirror images: cosine −1, every overlapping entry conflicts.
    assert!((layer1.task_cosine[0].value.unwrap() + 1.0).abs() < 1e-6);
    assert!((layer1.sign_conflict.unwrap() - 1.0).abs() < 1e-12);
    assert_eq!(r.hints.recommended, MethodKind::Ties);
    assert!(r.hints.hot_layers.is_empty() || r.hints.hot_layers == vec![1]);
    let t = r.tensors.iter().find(|t| t.name == Q1).unwrap();
    let p = t.models[0].top10_energy.unwrap();
    assert!(p > 0.1 && p <= 1.0);
}

/// Synthetic evaluator: negative squared distance to a hidden target model.
struct TargetEvaluator {
    target: Vec<(String, Vec<f32>)>,
}

impl Evaluator for TargetEvaluator {
    fn score(&self, model_dir: &Path) -> NanoResult<BTreeMap<String, f64>> {
        let m = SafetensorsModel::open(model_dir)?;
        let mut err = 0.0f64;
        for (name, t) in &self.target {
            let v = m.read_f32(name)?;
            err += v.iter().zip(t).map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2)).sum::<f64>();
        }
        Ok(BTreeMap::from([("neg_sq_err".to_string(), -err), ("sq_err".to_string(), err)]))
    }
}

fn adaptive_setup() -> (Family3, TargetEvaluator, [f64; 3]) {
    let f = family3(4);
    // Hidden optimum: layers 0–1 at c = 0.2, layers 2–3 at 0.8, non-layer tensors at 0.5.
    let truth = [0.2, 0.8, 0.5];
    let (ma, mb) = (SafetensorsModel::open(&f.a).unwrap(), SafetensorsModel::open(&f.b).unwrap());
    let target = ma
        .tensors()
        .iter()
        .map(|t| {
            let c = match crate::names::layer_index(&t.name) {
                Some(l) if l < 2 => truth[0],
                Some(_) => truth[1],
                None => truth[2],
            };
            let (a, b) = (ma.read_f32(&t.name).unwrap(), mb.read_f32(&t.name).unwrap());
            (
                t.name.clone(),
                a.iter().zip(&b).map(|(x, y)| ((1.0 - c) * f64::from(*x) + c * f64::from(*y)) as f32).collect(),
            )
        })
        .collect();
    (f, TargetEvaluator { target }, truth)
}

fn adaptive_spec(f: &Family3, strategy: SearchStrategy, budget: usize) -> AdaptiveSpec {
    AdaptiveSpec {
        template: MergeSpec::new(
            vec![f.a.clone(), f.b.clone()],
            None,
            MergeMethod::Linear { weights: vec![1.0.into(), 1.0.into()], normalize: true },
        ),
        layer_groups: 2,
        split_attention: false,
        init: 0.5,
        bounds: [0.0, 1.0],
        budget,
        strategy,
        objective: vec![ObjectiveTerm { metric: "sq_err".into(), weight: -1.0 }],
        seed: 11,
        keep_candidates: false,
    }
}

#[test]
fn adaptive_coordinate_search_finds_the_hidden_coefficients() {
    let (f, eval, truth) = adaptive_setup();
    let work = f.root.join("adaptive");
    let spec = adaptive_spec(&f, SearchStrategy::Coordinate { step: 0.25, min_step: 0.01 }, 40);
    let r = adaptive_fusion(&spec, &eval, &work).unwrap();
    assert!(r.experimental);
    assert_eq!(r.blocks.len(), 3);
    assert!(r.candidates.len() <= 40);
    assert!(r.best_objective > r.initial_objective.unwrap());
    for (c, t) in r.best_coefficients.iter().zip(truth) {
        assert!((c - t).abs() < 0.05, "{:?} vs {truth:?}", r.best_coefficients);
    }
    // Only the best candidate's directory survives; it carries the experimental mark.
    let dirs: Vec<_> = std::fs::read_dir(&work).unwrap().filter_map(|e| e.ok()).filter(|e| e.path().is_dir()).collect();
    assert_eq!(dirs.len(), 1);
    let p: Provenance = serde_json::from_slice(&std::fs::read(r.best_dir.join(PROVENANCE_FILE)).unwrap()).unwrap();
    assert!(p.experimental && p.extra.unwrap()["jafari_adaptive_fusion"]["candidate"] == r.best);
    assert!(work.join("adaptive_report.json").is_file());
}

#[test]
fn adaptive_evolution_is_deterministic_and_improves() {
    let (f, eval, _) = adaptive_setup();
    let strategy = SearchStrategy::Evolution { population: 4, sigma: 0.2, decay: 0.7 };
    let r1 = adaptive_fusion(&adaptive_spec(&f, strategy.clone(), 24), &eval, &f.root.join("es1")).unwrap();
    let r2 = adaptive_fusion(&adaptive_spec(&f, strategy, 24), &eval, &f.root.join("es2")).unwrap();
    assert_eq!(r1.best_coefficients, r2.best_coefficients);
    assert!(r1.best_objective > r1.initial_objective.unwrap());
    assert_eq!(r1.candidates.len(), 24);
}

#[test]
fn adaptive_rejects_unsupported_templates() {
    let f = family3(2);
    let mut spec = adaptive_spec(&f, SearchStrategy::Coordinate { step: 0.1, min_step: 0.01 }, 5);
    spec.template = MergeSpec::new(
        vec![f.a.clone()],
        None,
        MergeMethod::Passthrough { slices: vec![LayerSlice { model: 0, start: 0, end: 1 }], non_layer_from: 0 },
    );
    let eval = TargetEvaluator { target: Vec::new() };
    assert!(matches!(adaptive_fusion(&spec, &eval, &f.root.join("w")), Err(NanoError::Unsupported(_))));
}
