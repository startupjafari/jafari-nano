//! Checks on real checkpoints (ignored by default: they read ~800 MB of local weights).
//!
//! ```text
//! cargo test -p nano-fusion --release --test real_models -- --ignored
//! ```
//!
//! Models are taken from `$JAFARI_NANO_RESEARCH_MODELS` or
//! `~/.cache/jafari-nano/research-models` (SmolLM2-135M, SmolLM2-135M-Instruct,
//! Qwen2.5-0.5B — Apache-2.0). Missing models skip the test with a message.

use nano_fusion::analysis::{AnalyzeOptions, MethodKind, Relation, Suggestion, analyze_with};
use nano_fusion::merge::{MergeMethod, MergeSpec, TokenizerDonor, merge};
use nano_fusion::model::FusionModel;
use nano_fusion::schedule::Scheduled;
use nano_tensor::SafetensorsModel;
use std::path::PathBuf;

fn models_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("JAFARI_NANO_RESEARCH_MODELS")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/jafari-nano/research-models")))?;
    let needed = ["SmolLM2-135M", "SmolLM2-135M-Instruct", "Qwen2.5-0.5B"];
    if needed.iter().all(|m| dir.join(m).join("config.json").is_file()) {
        Some(dir)
    } else {
        eprintln!("skipping: {needed:?} not found under {}", dir.display());
        None
    }
}

#[test]
#[ignore = "reads local research models"]
fn smollm2_pair_is_compatible_and_qwen_is_refused() {
    let Some(dir) = models_dir() else { return };
    let base = FusionModel::open(&dir.join("SmolLM2-135M")).unwrap();
    let inst = FusionModel::open(&dir.join("SmolLM2-135M-Instruct")).unwrap();
    let r = analyze_with(&[base, inst], &AnalyzeOptions { base: Some(0), ..Default::default() }).unwrap();
    assert_eq!(r.compatible_methods, MethodKind::ALL.to_vec(), "{:?}", r.blockers);
    assert_eq!(r.lineage.pairs[0].relation, Relation::SameBase);
    assert!(r.lineage.pairs[0].weighted_cosine.unwrap() > 0.99);
    assert_eq!(r.lineage.declared[0].matches_input, Some(0));

    let base = FusionModel::open(&dir.join("SmolLM2-135M")).unwrap();
    let qwen = FusionModel::open(&dir.join("Qwen2.5-0.5B")).unwrap();
    let r = analyze_with(&[base, qwen], &AnalyzeOptions::default()).unwrap();
    assert!(r.compatible_methods.is_empty());
    let codes: Vec<&str> = r.blockers.iter().map(|b| b.code.as_str()).collect();
    for c in ["architecture_mismatch", "dimension_mismatch", "tokenizer_incompatible", "layer_structure_mismatch"] {
        assert!(codes.contains(&c), "{c} missing in {codes:?}");
    }
    assert!(matches!(r.suggestions[0], Suggestion::KnowledgeDistillation { teacher: 1, student: 0, .. }));
}

#[test]
#[ignore = "reads local research models and writes ~270 MB"]
fn unit_task_vector_reproduces_the_instruct_model() {
    let Some(dir) = models_dir() else { return };
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("ta1");
    let inst = dir.join("SmolLM2-135M-Instruct");
    let mut spec = MergeSpec::new(
        vec![inst.clone()],
        Some(dir.join("SmolLM2-135M")),
        MergeMethod::TaskArithmetic { lambdas: vec![Scheduled::constant(1.0)] },
    );
    spec.tokenizer_donor = TokenizerDonor::Input(0);
    let o = merge(&spec, &out).unwrap();
    assert!(o.validation.ok);
    let (a, b) = (SafetensorsModel::open(&out).unwrap(), SafetensorsModel::open(&inst).unwrap());
    for t in b.tensors() {
        assert_eq!(a.read_bytes(&t.name).unwrap(), b.read_bytes(&t.name).unwrap(), "{}", t.name);
    }
}
