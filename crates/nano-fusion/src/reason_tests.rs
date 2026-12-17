//! Every analysis issue and suggestion is localizable: its code has an English template
//! (the catalog clients copy) whose `{param}` placeholders are exactly the issue's
//! `params`, and rendering the template gives the English `message`.

use crate::analysis::{AnalyzeOptions, CompatibilityReport, Issue, analyze, analyze_with};
use crate::fixtures::{TOKENIZER, config, perturb, random_weights, tiny, write_model};
use crate::model::FusionModel;
use nano_core::ReasonDetail;
use nano_core::reason::{render_template, template_params};
use nano_tensor::DType;
use std::collections::BTreeSet;

/// code → English template. `lineage_unmeasured.no_a` is `lineage_unmeasured` without the
/// model pair (similarity not measured at all).
pub(crate) const TEMPLATES: &[(&str, &str)] = &[
    ("architecture_mismatch", "architectures differ: {architectures} / model_type {model_types}"),
    ("architecture_unknown", "config.json declares no architecture"),
    ("dimension_mismatch", "{key} differs: {values}"),
    (
        "tensor_set_mismatch",
        "tensor names/shapes differ: missing per model {missing}, extra per model {extra}, {shape_mismatches} shape mismatches (e.g. {examples})",
    ),
    ("layer_structure_mismatch", "per-layer tensors differ in names or shapes; blocks cannot be stacked"),
    ("mixed_dtypes", "inputs store {dtypes}; arithmetic runs in f32 and the output uses the reference dtype"),
    (
        "tokenizer_specials_differ",
        "{a} and {b} share vocabulary and merges but differ in added/special tokens; the output takes the tokenizer of the chosen donor",
    ),
    ("tokenizer_incompatible", "{a} and {b} use different vocabularies: embedding rows mean different tokens"),
    ("tokenizer_unverifiable", "cannot compare tokenizers of {a} and {b} ({a_note} / {b_note})"),
    ("special_token_ids_differ", "config {key} differs: {values}; the output takes the tokenizer donor's ids"),
    ("distant_weights", "{a} and {b}: weighted cosine {cosine} — related but far apart; evaluate the result"),
    (
        "unrelated_weights",
        "{a} and {b}: weighted cosine {cosine} (< {threshold}) — not fine-tunes of one base; averaging independently trained weights destroys both models",
    ),
    ("lineage_unmeasured", "{a} and {b}: no comparable non-zero tensors"),
    ("lineage_unmeasured.no_a", "weight similarity was not measured"),
    ("lineage_contradiction", "{a}/{b}: the card declares a base link the weights do not show"),
    ("no_base", "task-vector methods (Task Arithmetic, TIES, DARE) need a designated base model"),
    ("slerp_needs_two", "SLERP interpolates exactly two models, got {count}"),
    (
        "passthrough_unrelated",
        "layer stacking of unrelated models is structurally possible but its hidden states are not aligned; expect a broken model unless evaluated and healed by training",
    ),
    (
        "suggestion.knowledge_distillation.logit",
        "weights cannot be merged; transfer {teacher}'s behaviour to {student} by training on its token distributions (needs a training run and data; not done by nano-fusion)",
    ),
    (
        "suggestion.knowledge_distillation.sequence_level",
        "weights cannot be merged; transfer {teacher}'s behaviour to {student} by training on its generated text (vocabularies differ) (needs a training run and data; not done by nano-fusion)",
    ),
    (
        "suggestion.mixture_of_experts",
        "same architecture and tokenizer but unrelated weights: keep each model's MLPs as experts behind a router trained on data (and attention/embeddings from one donor); needs training",
    ),
    (
        "suggestion.layer_stacking",
        "a passthrough (frankenmerge) is structurally possible but unaligned hidden states make it unlikely to work without healing; only with an evaluation",
    ),
    (
        "suggestion.not_possible.not_language_models",
        "the inputs are not all language models with known architectures; neither weight merging nor distillation can be set up automatically",
    ),
    ("suggestion.not_possible.no_method", "no merge method applies to these inputs"),
];

fn check(r: &ReasonDetail, seen: &mut BTreeSet<String>) {
    let key = if r.code == "lineage_unmeasured" && !r.params.contains_key("a") {
        "lineage_unmeasured.no_a".to_string()
    } else {
        r.code.clone()
    };
    seen.insert(key.clone());
    let t =
        TEMPLATES.iter().find(|(c, _)| *c == key).map(|(_, t)| *t).unwrap_or_else(|| panic!("no template for {key}"));
    let have: Vec<String> = r.params.keys().cloned().collect();
    assert_eq!(template_params(t), have, "{key}");
    assert!(r.params.values().all(|v| !v.is_empty()), "{key}: {:?}", r.params);
    assert_eq!(render_template(t, &r.params), r.message, "{key}");
}

fn issue(i: &Issue) -> ReasonDetail {
    ReasonDetail { code: i.code.clone(), message: i.message.clone(), params: i.params.clone() }
}

fn check_report(r: &CompatibilityReport, seen: &mut BTreeSet<String>) {
    for i in r.blockers.iter().chain(&r.warnings) {
        check(&issue(i), seen);
    }
    for s in &r.suggestions {
        check(&s.reason_detail(), seen);
    }
}

#[test]
fn every_issue_and_suggestion_renders_from_its_template() {
    let mut seen = BTreeSet::new();
    let tmp = tempfile::tempdir().unwrap();
    let dir = |n: &str| tmp.path().join(n);
    let open = |n: &str| FusionModel::open(&dir(n)).unwrap();
    let base_w = random_weights(2, 1);
    tiny(&dir("base"), 2, &base_w);
    tiny(&dir("ft"), 2, &perturb(&base_w, 10, 0.05));
    tiny(&dir("other"), 2, &random_weights(2, 2));
    tiny(&dir("deep"), 3, &random_weights(3, 1));
    // bf16 copy of a fine-tune: mixed dtypes.
    write_model(&dir("bf16"), &config(2), &perturb(&base_w, 11, 0.05), DType::BF16, TOKENIZER);
    // Same vocabulary, other specials and eos id.
    let mut chat_cfg = config(2);
    chat_cfg["eos_token_id"] = 7.into();
    write_model(
        &dir("chat"),
        &chat_cfg,
        &perturb(&base_w, 30, 0.05),
        DType::F32,
        &TOKENIZER.replace(r#""content":"<s>""#, r#""content":"<|im_end|>""#),
    );
    // Other architecture and vocabulary.
    let mut qcfg = config(2);
    qcfg["architectures"] = serde_json::json!(["Qwen2ForCausalLM"]);
    qcfg["model_type"] = "qwen2".into();
    write_model(&dir("qwen"), &qcfg, &base_w, DType::F32, &TOKENIZER.replace(r#""abcd":7"#, r#""dcba":7"#));
    // No architecture at all and a different vocabulary: distillation cannot be set up.
    let mut bare = config(2);
    bare.as_object_mut().unwrap().remove("architectures");
    write_model(&dir("bare"), &bare, &base_w, DType::F32, &TOKENIZER.replace(r#""abcd":7"#, r#""dcba":7"#));

    let pairs: &[&[&str]] = &[
        &["base", "ft"],
        &["base", "other"],
        &["base", "deep"],
        &["base", "bf16"],
        &["ft", "chat"],
        &["base", "qwen"],
        &["base", "bare"],
        &["base", "ft", "other"],
    ];
    for names in pairs {
        let models: Vec<FusionModel> = names.iter().map(|n| open(n)).collect();
        check_report(&analyze(&models).unwrap(), &mut seen);
        let opts = AnalyzeOptions { base: Some(0), similarity: false, ..Default::default() };
        check_report(&analyze_with(&models, &opts).unwrap(), &mut seen);
    }
    for code in [
        "architecture_mismatch",
        "dimension_mismatch",
        "tensor_set_mismatch",
        "mixed_dtypes",
        "tokenizer_specials_differ",
        "tokenizer_incompatible",
        "special_token_ids_differ",
        "unrelated_weights",
        "lineage_unmeasured.no_a",
        "no_base",
        "slerp_needs_two",
        "passthrough_unrelated",
        "suggestion.knowledge_distillation.logit",
        "suggestion.knowledge_distillation.sequence_level",
        "suggestion.mixture_of_experts",
        "suggestion.layer_stacking",
    ] {
        assert!(seen.contains(code), "scenarios never produced {code}: {seen:?}");
    }
}

#[test]
fn issues_without_params_keep_the_old_json_shape() {
    let i = Issue { code: "no_base".into(), message: "m".into(), blocks: vec![], params: Default::default() };
    let v = serde_json::to_value(&i).unwrap();
    assert!(v.get("params").is_none() && v.get("blocks").is_none());
    let back: Issue = serde_json::from_str(r#"{"code":"x","message":"y"}"#).unwrap();
    assert!(back.params.is_empty());
}
