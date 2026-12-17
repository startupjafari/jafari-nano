//! Compatibility analysis: can these models be merged, by which methods, and if not, why
//! and what to do instead.
//!
//! Weight-space merging is only meaningful when every tensor has the same name, shape and
//! *meaning* in all inputs: the same architecture and dimensions, the same tokenizer
//! (embedding row `i` is token `i`) and a common ancestor (fine-tunes of one base stay in
//! one loss basin; independently trained networks are permuted relative to each other and
//! averaging them destroys both). The first two are checked structurally; lineage is both
//! read from metadata and **measured**: per-tensor cosine similarity and relative distance
//! between the weights. Fine-tunes of one base sit at cosine ≈ 1; unrelated models near 0.

use crate::model::{FusionModel, last_segment};
use crate::names::{Family, family, layer_index, layer_pattern};
use crate::stats::{mean, median};
use crate::tokenizer::TokenizerCompat;
use nano_core::{NanoError, NanoResult, ReasonDetail, ReasonParams};
use nano_tensor::{SafetensorsModel, TensorInfo, TensorSource};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

/// Weighted cosine at or above this: the models share a base (fine-tunes measure ≥ 0.98).
pub const SAME_BASE_COSINE: f64 = 0.9;
/// Weighted cosine below this: unrelated weights; averaging would break the model.
pub const UNRELATED_COSINE: f64 = 0.3;
/// Lists of names in the report are capped to keep it readable.
const MAX_LISTED: usize = 20;

/// Merge methods the crate implements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MethodKind {
    Linear,
    Slerp,
    TaskArithmetic,
    Ties,
    Dare,
    DareTies,
    Passthrough,
}

impl MethodKind {
    pub const ALL: [MethodKind; 7] = [
        MethodKind::Linear,
        MethodKind::Slerp,
        MethodKind::TaskArithmetic,
        MethodKind::Ties,
        MethodKind::Dare,
        MethodKind::DareTies,
        MethodKind::Passthrough,
    ];
    /// Methods that average weights element-wise (need identical shapes and lineage).
    pub const AVERAGING: [MethodKind; 6] = [
        MethodKind::Linear,
        MethodKind::Slerp,
        MethodKind::TaskArithmetic,
        MethodKind::Ties,
        MethodKind::Dare,
        MethodKind::DareTies,
    ];
    /// Methods that combine task vectors relative to a base model.
    pub const NEED_BASE: [MethodKind; 4] =
        [MethodKind::TaskArithmetic, MethodKind::Ties, MethodKind::Dare, MethodKind::DareTies];

    pub fn as_str(self) -> &'static str {
        match self {
            MethodKind::Linear => "linear",
            MethodKind::Slerp => "slerp",
            MethodKind::TaskArithmetic => "task_arithmetic",
            MethodKind::Ties => "ties",
            MethodKind::Dare => "dare",
            MethodKind::DareTies => "dare_ties",
            MethodKind::Passthrough => "passthrough",
        }
    }
}

#[derive(Debug, Clone)]
pub struct AnalyzeOptions {
    /// Index of the base model among the inputs (task-vector methods need one).
    pub base: Option<usize>,
    /// Measure weight similarity (reads the weights; sampled per tensor).
    pub similarity: bool,
    /// Tensors larger than this are compared on evenly spaced row blocks of this size.
    pub max_elements_per_tensor: u64,
    /// Keep per-tensor similarity rows in the report.
    pub keep_per_tensor: bool,
}

impl Default for AnalyzeOptions {
    fn default() -> Self {
        Self { base: None, similarity: true, max_elements_per_tensor: 1 << 20, keep_per_tensor: true }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSummary {
    pub name: String,
    pub dir: PathBuf,
    pub architecture: Option<String>,
    pub model_type: Option<String>,
    pub tensors: usize,
    pub float_params: u64,
    pub dtypes: Vec<String>,
    pub tokenizer_vocab: Option<u64>,
    pub declared_base_model: Vec<String>,
    pub name_or_path: Option<String>,
    pub license: Option<String>,
}

/// One key dimension across all models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DimCheck {
    pub key: String,
    pub values: Vec<Option<u64>>,
    pub equal: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeMismatch {
    pub name: String,
    pub shapes: Vec<Option<Vec<u64>>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorSetCheck {
    /// Tensors present in every model.
    pub common: usize,
    /// Per model: number of tensors missing compared to model 0, and extra ones.
    pub missing_vs_first: Vec<usize>,
    pub extra_vs_first: Vec<usize>,
    /// A sample of the differing names.
    pub differing_names: Vec<String>,
    pub shape_mismatches: Vec<ShapeMismatch>,
    pub shape_mismatch_count: usize,
    /// Same per-layer tensor patterns (`model.layers.*.x`) with the same shapes — enough
    /// for layer stacking even when the number of layers differs.
    pub layer_patterns_match: bool,
    pub identical: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenizerPair {
    pub a: usize,
    pub b: usize,
    pub compat: TokenizerCompat,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorSimilarity {
    pub name: String,
    pub family: Family,
    pub layer: Option<u64>,
    /// Elements compared (fewer than the tensor's when sampled).
    pub compared: u64,
    pub sampled: bool,
    pub cosine: Option<f64>,
    /// `‖b − a‖ / ‖a‖`.
    pub rel_distance: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Relation {
    /// Measured weighted cosine ≥ [`SAME_BASE_COSINE`].
    SameBase,
    /// Between the thresholds: related but far apart (long continued training, heavy
    /// fine-tune) — merges may work but need an evaluation.
    Distant,
    /// Below [`UNRELATED_COSINE`].
    Unrelated,
    /// Nothing comparable was measured.
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairSimilarity {
    pub a: usize,
    pub b: usize,
    pub tensors_compared: usize,
    pub elements_compared: u64,
    /// Cosine of the concatenation of all compared tensors (dominated by large tensors).
    pub weighted_cosine: Option<f64>,
    /// `sqrt(Σ‖b−a‖² / Σ‖a‖²)` over the compared tensors.
    pub weighted_rel_distance: Option<f64>,
    pub mean_cosine: Option<f64>,
    pub median_cosine: Option<f64>,
    pub min_cosine: Option<f64>,
    pub min_cosine_tensor: Option<String>,
    pub median_rel_distance: Option<f64>,
    pub max_rel_distance: Option<f64>,
    /// Weighted cosine per family (attention, mlp, …).
    pub by_family: BTreeMap<String, f64>,
    pub relation: Relation,
    pub per_tensor: Vec<TensorSimilarity>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeclaredLink {
    /// Model that declares the base.
    pub model: usize,
    /// The declared base as written in the card.
    pub declared: String,
    /// The input that matches it, if any.
    pub matches_input: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineageReport {
    pub declared: Vec<DeclaredLink>,
    /// Pairs `(reference, other)`; the reference is the base when given, else model 0.
    pub pairs: Vec<PairSimilarity>,
    pub measured: bool,
}

/// A blocker or warning of the analysis. `code` is stable (clients translate by it), the
/// English `message` is rendered from the code's template with `params` (see
/// `nano_core::reason`); `lineage_unmeasured` without `a`/`b` uses the
/// `lineage_unmeasured.no_a` template.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Issue {
    pub code: String,
    pub message: String,
    /// Methods this issue rules out (empty for warnings).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocks: Vec<MethodKind>,
    /// Dynamic values of `message`, by name (empty for fixed texts).
    #[serde(default, skip_serializing_if = "ReasonParams::is_empty")]
    pub params: ReasonParams,
}

/// What to do when weights cannot be merged directly. Every variant carries the English
/// `reason` plus its stable `reason_code` and `reason_params` for translation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Suggestion {
    /// Train a student on a teacher's outputs (logits when the vocabularies match,
    /// generated text otherwise). Not implemented in this crate.
    KnowledgeDistillation {
        teacher: usize,
        student: usize,
        mode: String,
        reason: String,
        #[serde(default)]
        reason_code: String,
        #[serde(default, skip_serializing_if = "ReasonParams::is_empty")]
        reason_params: ReasonParams,
    },
    /// Keep the models' MLPs as experts behind a trained router. Not implemented here.
    MixtureOfExperts {
        reason: String,
        #[serde(default)]
        reason_code: String,
        #[serde(default, skip_serializing_if = "ReasonParams::is_empty")]
        reason_params: ReasonParams,
    },
    /// Layer stacking is structurally possible but unproven for these inputs.
    LayerStacking {
        reason: String,
        #[serde(default)]
        reason_code: String,
        #[serde(default, skip_serializing_if = "ReasonParams::is_empty")]
        reason_params: ReasonParams,
    },
    NotPossible {
        reason: String,
        #[serde(default)]
        reason_code: String,
        #[serde(default, skip_serializing_if = "ReasonParams::is_empty")]
        reason_params: ReasonParams,
    },
}

impl Suggestion {
    /// The reason as a localizable [`ReasonDetail`].
    pub fn reason_detail(&self) -> ReasonDetail {
        let (reason, code, params) = match self {
            Self::KnowledgeDistillation { reason, reason_code, reason_params, .. }
            | Self::MixtureOfExperts { reason, reason_code, reason_params }
            | Self::LayerStacking { reason, reason_code, reason_params }
            | Self::NotPossible { reason, reason_code, reason_params } => (reason, reason_code, reason_params),
        };
        ReasonDetail { code: code.clone(), message: reason.clone(), params: params.clone() }
    }
}

/// `a, b, c` for a list of displayable values (`?` for a missing one).
fn list<T: std::fmt::Display>(values: &[Option<T>]) -> String {
    values.iter().map(|v| v.as_ref().map_or_else(|| "?".to_string(), |v| v.to_string())).collect::<Vec<_>>().join(", ")
}

fn params<const N: usize>(pairs: [(&str, String); N]) -> ReasonParams {
    pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompatibilityReport {
    pub models: Vec<ModelSummary>,
    pub base: Option<usize>,
    pub architecture_equal: bool,
    pub dims: Vec<DimCheck>,
    pub tensors: TensorSetCheck,
    pub tokenizers: Vec<TokenizerPair>,
    pub lineage: LineageReport,
    pub compatible_methods: Vec<MethodKind>,
    pub blockers: Vec<Issue>,
    pub warnings: Vec<Issue>,
    pub suggestions: Vec<Suggestion>,
}

impl CompatibilityReport {
    /// Whether any weight-averaging method is allowed.
    pub fn weights_mergeable(&self) -> bool {
        self.compatible_methods.iter().any(|m| MethodKind::AVERAGING.contains(m))
    }

    pub fn allows(&self, m: MethodKind) -> bool {
        self.compatible_methods.contains(&m)
    }

    /// `Ok` if `m` is allowed, else an `Unsupported` error listing every blocker for it.
    pub fn check(&self, m: MethodKind) -> NanoResult<()> {
        if self.allows(m) {
            return Ok(());
        }
        let reasons: Vec<String> = self
            .blockers
            .iter()
            .filter(|i| i.blocks.contains(&m))
            .map(|i| format!("[{}] {}", i.code, i.message))
            .collect();
        Err(NanoError::Unsupported(format!("{} merge refused: {}", m.as_str(), reasons.join("; "))))
    }
}

/// Analyze with default options (no base, sampled similarity).
pub fn analyze(models: &[FusionModel]) -> NanoResult<CompatibilityReport> {
    analyze_with(models, &AnalyzeOptions::default())
}

pub fn analyze_with(models: &[FusionModel], opts: &AnalyzeOptions) -> NanoResult<CompatibilityReport> {
    if models.len() < 2 {
        return Err(NanoError::InvalidInput("compatibility analysis needs at least two models".into()));
    }
    if let Some(b) = opts.base
        && b >= models.len()
    {
        return Err(NanoError::InvalidInput(format!("base index {b} out of {} models", models.len())));
    }
    let mut blockers: Vec<Issue> = Vec::new();
    let mut warnings: Vec<Issue> = Vec::new();
    let block = |code: &str, message: String, params: ReasonParams, blocks: &[MethodKind]| Issue {
        code: code.into(),
        message,
        blocks: blocks.to_vec(),
        params,
    };
    let warn = |code: &str, message: String, params: ReasonParams| Issue {
        code: code.into(),
        message,
        blocks: Vec::new(),
        params,
    };

    let summaries: Vec<ModelSummary> = models.iter().map(summary).collect();

    // Architecture.
    let archs: Vec<Option<&String>> = models.iter().map(|m| m.config.architecture.as_ref()).collect();
    let types: Vec<Option<&String>> = models.iter().map(|m| m.config.model_type.as_ref()).collect();
    let architecture_equal = archs.windows(2).all(|w| w[0] == w[1]) && types.windows(2).all(|w| w[0] == w[1]);
    if !architecture_equal {
        let (a, t) = (list(&archs), list(&types));
        blockers.push(block(
            "architecture_mismatch",
            format!("architectures differ: {a} / model_type {t}"),
            params([("architectures", a), ("model_types", t)]),
            &MethodKind::ALL,
        ));
    } else if archs[0].is_none() {
        warnings.push(warn("architecture_unknown", "config.json declares no architecture".into(), ReasonParams::new()));
    }

    // Key dimensions.
    let dim = |k: &str, f: &dyn Fn(&FusionModel) -> Option<u64>| {
        let values: Vec<Option<u64>> = models.iter().map(f).collect();
        let equal = values.windows(2).all(|w| w[0] == w[1]);
        DimCheck { key: k.into(), values, equal }
    };
    let dims = vec![
        dim("hidden_size", &|m| m.config.hidden_size),
        dim("num_hidden_layers", &|m| m.config.num_hidden_layers),
        dim("num_attention_heads", &|m| m.config.num_attention_heads),
        dim("num_key_value_heads", &|m| m.config.num_key_value_heads),
        dim("head_dim", &|m| m.config.effective_head_dim()),
        dim("intermediate_size", &|m| m.config.intermediate_size),
        dim("vocab_size", &|m| m.config.vocab_size),
        dim("num_experts", &|m| m.config.moe.as_ref().map(|x| u64::from(x.num_experts))),
    ];
    for d in dims.iter().filter(|d| !d.equal) {
        let blocks: &[MethodKind] =
            if d.key == "num_hidden_layers" { &MethodKind::AVERAGING } else { &MethodKind::ALL };
        let values = list(&d.values);
        blockers.push(block(
            "dimension_mismatch",
            format!("{} differs: {values}", d.key),
            params([("key", d.key.clone()), ("values", values)]),
            blocks,
        ));
    }

    // Tensor names and shapes.
    let tensors = tensor_check(models);
    if !tensors.identical {
        let counts = |v: &[usize]| v.iter().map(usize::to_string).collect::<Vec<_>>().join(", ");
        let (missing, extra) = (counts(&tensors.missing_vs_first), counts(&tensors.extra_vs_first));
        let shape = tensors.shape_mismatch_count.to_string();
        let examples = tensors
            .differing_names
            .iter()
            .chain(tensors.shape_mismatches.iter().map(|s| &s.name))
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ");
        blockers.push(block(
            "tensor_set_mismatch",
            format!(
                "tensor names/shapes differ: missing per model {missing}, extra per model {extra}, \
                 {shape} shape mismatches (e.g. {examples})"
            ),
            params([("missing", missing), ("extra", extra), ("shape_mismatches", shape), ("examples", examples)]),
            &MethodKind::AVERAGING,
        ));
    }
    if !tensors.layer_patterns_match {
        blockers.push(block(
            "layer_structure_mismatch",
            "per-layer tensors differ in names or shapes; blocks cannot be stacked".into(),
            ReasonParams::new(),
            &[MethodKind::Passthrough],
        ));
    }
    let mut dtypes: BTreeSet<String> = BTreeSet::new();
    for s in &summaries {
        dtypes.extend(s.dtypes.iter().cloned());
    }
    if dtypes.len() > 1 {
        let list = dtypes.iter().cloned().collect::<Vec<_>>().join(", ");
        warnings.push(warn(
            "mixed_dtypes",
            format!("inputs store {list}; arithmetic runs in f32 and the output uses the reference dtype"),
            params([("dtypes", list)]),
        ));
    }

    // Tokenizers.
    let mut tokenizers = Vec::new();
    for b in 1..models.len() {
        let compat = models[0].tokenizer.compare(&models[b].tokenizer);
        tokenizers.push(TokenizerPair { a: 0, b, compat });
        let names = || params([("a", models[0].name.clone()), ("b", models[b].name.clone())]);
        match compat {
            TokenizerCompat::Identical => {}
            TokenizerCompat::SameVocabDifferentSpecials => warnings.push(warn(
                "tokenizer_specials_differ",
                format!(
                    "{} and {} share vocabulary and merges but differ in added/special tokens; \
                     the output takes the tokenizer of the chosen donor",
                    models[0].name, models[b].name
                ),
                names(),
            )),
            TokenizerCompat::Incompatible => blockers.push(block(
                "tokenizer_incompatible",
                format!(
                    "{} and {} use different vocabularies: embedding rows mean different tokens",
                    models[0].name, models[b].name
                ),
                names(),
                &MethodKind::ALL,
            )),
            TokenizerCompat::Unverifiable => {
                let note = |m: &FusionModel| m.tokenizer.note.clone().unwrap_or_else(|| "no details".into());
                let (na, nb) = (note(&models[0]), note(&models[b]));
                let mut p = names();
                p.insert("a_note".into(), na.clone());
                p.insert("b_note".into(), nb.clone());
                warnings.push(warn(
                    "tokenizer_unverifiable",
                    format!("cannot compare tokenizers of {} and {} ({na} / {nb})", models[0].name, models[b].name),
                    p,
                ))
            }
        }
    }

    // Special-token ids in config.json (chat fine-tunes often change bos/eos/pad).
    for key in ["bos_token_id", "eos_token_id", "pad_token_id"] {
        let vals: Vec<String> = models
            .iter()
            .map(|m| m.config.raw.get(key).map_or_else(|| "absent".to_string(), |v| v.to_string()))
            .collect();
        if vals.windows(2).any(|w| w[0] != w[1]) {
            let values = vals.join(", ");
            warnings.push(warn(
                "special_token_ids_differ",
                format!("config {key} differs: {values}; the output takes the tokenizer donor's ids"),
                params([("key", key.to_string()), ("values", values)]),
            ));
        }
    }

    // Lineage: declared.
    let mut declared = Vec::new();
    for (i, m) in models.iter().enumerate() {
        for d in &m.card.base_model {
            let seg = last_segment(d);
            let matches_input =
                models.iter().enumerate().find(|(j, o)| *j != i && o.identities().contains(&seg)).map(|(j, _)| j);
            declared.push(DeclaredLink { model: i, declared: d.clone(), matches_input });
        }
    }

    // Lineage: measured.
    let reference = opts.base.unwrap_or(0);
    let mut pairs = Vec::new();
    if opts.similarity {
        for b in (0..models.len()).filter(|&b| b != reference) {
            pairs.push(pair_similarity(&models[reference], &models[b], reference, b, opts)?);
        }
    }
    for p in &pairs {
        let (na, nb) = (&models[p.a].name, &models[p.b].name);
        let pair = || params([("a", na.clone()), ("b", nb.clone())]);
        let cosine = format!("{:.3}", p.weighted_cosine.unwrap_or(f64::NAN));
        match p.relation {
            Relation::SameBase => {}
            Relation::Distant => {
                let mut pp = pair();
                pp.insert("cosine".into(), cosine.clone());
                warnings.push(warn(
                    "distant_weights",
                    format!("{na} and {nb}: weighted cosine {cosine} — related but far apart; evaluate the result"),
                    pp,
                ))
            }
            Relation::Unrelated => {
                let mut pp = pair();
                pp.insert("cosine".into(), cosine.clone());
                pp.insert("threshold".into(), UNRELATED_COSINE.to_string());
                blockers.push(block(
                    "unrelated_weights",
                    format!(
                        "{na} and {nb}: weighted cosine {cosine} (< {UNRELATED_COSINE}) — not fine-tunes of one base; \
                         averaging independently trained weights destroys both models"
                    ),
                    pp,
                    &MethodKind::AVERAGING,
                ))
            }
            Relation::Unknown => {
                if tensors.identical {
                    warnings.push(warn(
                        "lineage_unmeasured",
                        format!("{na} and {nb}: no comparable non-zero tensors"),
                        pair(),
                    ));
                }
            }
        }
        let declared_link = declared.iter().any(|d| {
            (d.model == p.a && d.matches_input == Some(p.b)) || (d.model == p.b && d.matches_input == Some(p.a))
        });
        if declared_link && p.relation == Relation::Unrelated {
            warnings.push(warn(
                "lineage_contradiction",
                format!("{na}/{nb}: the card declares a base link the weights do not show"),
                params([("a", na.clone()), ("b", nb.clone())]),
            ));
        }
    }
    if !opts.similarity && tensors.identical {
        warnings.push(warn("lineage_unmeasured", "weight similarity was not measured".into(), ReasonParams::new()));
    }

    // Method requirements.
    if opts.base.is_none() {
        blockers.push(block(
            "no_base",
            "task-vector methods (Task Arithmetic, TIES, DARE) need a designated base model".into(),
            ReasonParams::new(),
            &MethodKind::NEED_BASE,
        ));
    }
    if models.len() != 2 {
        blockers.push(block(
            "slerp_needs_two",
            format!("SLERP interpolates exactly two models, got {}", models.len()),
            params([("count", models.len().to_string())]),
            &[MethodKind::Slerp],
        ));
    }

    let compatible_methods: Vec<MethodKind> =
        MethodKind::ALL.into_iter().filter(|m| !blockers.iter().any(|i| i.blocks.contains(m))).collect();
    if compatible_methods.contains(&MethodKind::Passthrough) && pairs.iter().any(|p| p.relation == Relation::Unrelated)
    {
        warnings.push(warn(
            "passthrough_unrelated",
            "layer stacking of unrelated models is structurally possible but its hidden states are not aligned; \
             expect a broken model unless evaluated and healed by training"
                .into(),
            ReasonParams::new(),
        ));
    }

    let suggestions = suggest(models, &summaries, &blockers, &compatible_methods);
    Ok(CompatibilityReport {
        models: summaries,
        base: opts.base,
        architecture_equal,
        dims,
        tensors,
        tokenizers,
        lineage: LineageReport { declared, pairs, measured: opts.similarity },
        compatible_methods,
        blockers,
        warnings,
        suggestions,
    })
}

fn summary(m: &FusionModel) -> ModelSummary {
    let dtypes: BTreeSet<String> = m.weights.tensors().iter().map(|t| t.dtype.safetensors_name().to_string()).collect();
    ModelSummary {
        name: m.name.clone(),
        dir: m.dir.clone(),
        architecture: m.config.architecture.clone(),
        model_type: m.config.model_type.clone(),
        tensors: m.weights.tensors().len(),
        float_params: m.weights.float_params(),
        dtypes: dtypes.into_iter().collect(),
        tokenizer_vocab: m.tokenizer.vocab_size,
        declared_base_model: m.card.base_model.clone(),
        name_or_path: m.card.name_or_path.clone(),
        license: m.card.license.clone(),
    }
}

fn tensor_check(models: &[FusionModel]) -> TensorSetCheck {
    let names: Vec<BTreeSet<&str>> =
        models.iter().map(|m| m.weights.tensors().iter().map(|t| t.name.as_str()).collect()).collect();
    let first = &names[0];
    let mut common: BTreeSet<&str> = first.clone();
    for n in &names[1..] {
        common = common.intersection(n).copied().collect();
    }
    let mut differing = BTreeSet::new();
    let mut missing_vs_first = Vec::new();
    let mut extra_vs_first = Vec::new();
    for n in &names {
        let missing: Vec<&&str> = first.difference(n).collect();
        let extra: Vec<&&str> = n.difference(first).collect();
        missing_vs_first.push(missing.len());
        extra_vs_first.push(extra.len());
        differing.extend(missing.into_iter().chain(extra).map(|s| s.to_string()));
    }
    let mut shape_mismatches = Vec::new();
    let mut shape_mismatch_count = 0;
    for name in &common {
        let shapes: Vec<Option<Vec<u64>>> =
            models.iter().map(|m| m.weights.get(name).map(|t| t.shape.clone())).collect();
        if shapes.windows(2).any(|w| w[0] != w[1]) {
            shape_mismatch_count += 1;
            if shape_mismatches.len() < MAX_LISTED {
                shape_mismatches.push(ShapeMismatch { name: name.to_string(), shapes });
            }
        }
    }
    // Per-layer patterns: pattern → shape must agree across models.
    let patterns: Vec<BTreeMap<String, Vec<u64>>> = models
        .iter()
        .map(|m| {
            m.weights.tensors().iter().filter_map(|t| layer_pattern(&t.name).map(|p| (p, t.shape.clone()))).collect()
        })
        .collect();
    let layer_patterns_match = !patterns[0].is_empty() && patterns.windows(2).all(|w| w[0] == w[1]);
    let identical = differing.is_empty() && shape_mismatch_count == 0;
    TensorSetCheck {
        common: common.len(),
        missing_vs_first,
        extra_vs_first,
        differing_names: differing.into_iter().take(MAX_LISTED).collect(),
        shape_mismatches,
        shape_mismatch_count,
        layer_patterns_match,
        identical,
    }
}

/// Read a tensor, or — when it has more than `max` elements — up to `max` elements taken
/// as four evenly spaced blocks of whole rows (the same rows in every model).
pub fn read_sampled(src: &SafetensorsModel, info: &TensorInfo, max: u64) -> NanoResult<(Vec<f32>, bool)> {
    if info.numel() <= max {
        return Ok((src.read_f32(&info.name)?, false));
    }
    let (rows, cols) = info.rows_cols();
    if cols >= max || rows < 4 {
        let mut v = src.read_rows_f32(&info.name, 0, 1)?;
        v.truncate(max as usize);
        return Ok((v, true));
    }
    let chunk = (max / cols / 4).max(1);
    let mut out = Vec::with_capacity((chunk * cols * 4) as usize);
    for k in 0..4u64 {
        let start = k * (rows - chunk) / 3;
        out.extend(src.read_rows_f32(&info.name, start, chunk)?);
    }
    Ok((out, true))
}

fn pair_similarity(
    ma: &FusionModel,
    mb: &FusionModel,
    a: usize,
    b: usize,
    opts: &AnalyzeOptions,
) -> NanoResult<PairSimilarity> {
    let mut per_tensor = Vec::new();
    let (mut dot_ab, mut nn_a, mut nn_b, mut diff2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut fam: BTreeMap<String, (f64, f64, f64)> = BTreeMap::new();
    let mut elements = 0u64;
    for ta in ma.weights.tensors() {
        let Some(tb) = mb.weights.get(&ta.name) else { continue };
        if ta.shape != tb.shape || !ta.dtype.is_float() || !tb.dtype.is_float() {
            continue;
        }
        let (va, sampled) = read_sampled(&ma.weights, ta, opts.max_elements_per_tensor)?;
        let (vb, _) = read_sampled(&mb.weights, tb, opts.max_elements_per_tensor)?;
        let (mut d, mut x, mut y, mut e) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&p, &q) in va.iter().zip(&vb) {
            let (p, q) = (f64::from(p), f64::from(q));
            d += p * q;
            x += p * p;
            y += q * q;
            e += (q - p) * (q - p);
        }
        dot_ab += d;
        nn_a += x;
        nn_b += y;
        diff2 += e;
        elements += va.len() as u64;
        let f = fam.entry(family(&ta.name).as_str().to_string()).or_default();
        f.0 += d;
        f.1 += x;
        f.2 += y;
        let cos = if x > 0.0 && y > 0.0 { Some((d / (x.sqrt() * y.sqrt())).clamp(-1.0, 1.0)) } else { None };
        let rel = if x > 0.0 { Some(e.sqrt() / x.sqrt()) } else { None };
        per_tensor.push(TensorSimilarity {
            name: ta.name.clone(),
            family: family(&ta.name),
            layer: layer_index(&ta.name),
            compared: va.len() as u64,
            sampled,
            cosine: cos,
            rel_distance: rel,
        });
    }
    let cosines: Vec<f64> = per_tensor.iter().filter_map(|t| t.cosine).collect();
    let rels: Vec<f64> = per_tensor.iter().filter_map(|t| t.rel_distance).collect();
    let weighted_cosine =
        if nn_a > 0.0 && nn_b > 0.0 { Some((dot_ab / (nn_a.sqrt() * nn_b.sqrt())).clamp(-1.0, 1.0)) } else { None };
    let min = per_tensor.iter().filter_map(|t| t.cosine.map(|c| (c, &t.name))).min_by(|x, y| x.0.total_cmp(&y.0));
    let relation = match weighted_cosine {
        Some(c) if c >= SAME_BASE_COSINE => Relation::SameBase,
        Some(c) if c >= UNRELATED_COSINE => Relation::Distant,
        Some(_) => Relation::Unrelated,
        None => Relation::Unknown,
    };
    let tensors_compared = per_tensor.len();
    Ok(PairSimilarity {
        a,
        b,
        tensors_compared,
        elements_compared: elements,
        weighted_cosine,
        weighted_rel_distance: if nn_a > 0.0 { Some((diff2 / nn_a).sqrt()) } else { None },
        mean_cosine: mean(&cosines),
        median_cosine: median(&cosines),
        min_cosine: min.map(|m| m.0),
        min_cosine_tensor: min.map(|m| m.1.clone()),
        median_rel_distance: median(&rels),
        max_rel_distance: rels.iter().copied().max_by(f64::total_cmp),
        by_family: fam
            .into_iter()
            .filter(|(_, (_, x, y))| *x > 0.0 && *y > 0.0)
            .map(|(k, (d, x, y))| (k, d / (x.sqrt() * y.sqrt())))
            .collect(),
        relation,
        per_tensor: if opts.keep_per_tensor { per_tensor } else { Vec::new() },
    })
}

fn is_language_model(arch: Option<&str>) -> bool {
    arch.is_some_and(|a| {
        a.ends_with("ForCausalLM") || a.ends_with("LMHeadModel") || a.ends_with("ForConditionalGeneration")
    })
}

fn suggest(
    models: &[FusionModel],
    summaries: &[ModelSummary],
    blockers: &[Issue],
    compatible: &[MethodKind],
) -> Vec<Suggestion> {
    if compatible.iter().any(|m| MethodKind::AVERAGING.contains(m)) {
        return Vec::new();
    }
    let structural = blockers.iter().any(|i| {
        matches!(
            i.code.as_str(),
            "architecture_mismatch" | "dimension_mismatch" | "tensor_set_mismatch" | "tokenizer_incompatible"
        )
    });
    let unrelated = blockers.iter().any(|i| i.code == "unrelated_weights");
    let mut out = Vec::new();
    let all_lm = models.iter().all(|m| is_language_model(m.config.architecture.as_deref()));
    if structural {
        if all_lm {
            let teacher = (0..summaries.len()).max_by_key(|&i| summaries[i].float_params).unwrap_or(0);
            let student = (0..summaries.len()).min_by_key(|&i| summaries[i].float_params).unwrap_or(0);
            let same_vocab = blockers.iter().all(|i| i.code != "tokenizer_incompatible");
            let mode = if same_vocab { "logit" } else { "sequence_level" };
            out.push(Suggestion::KnowledgeDistillation {
                teacher,
                student,
                mode: mode.into(),
                reason: format!(
                    "weights cannot be merged; transfer {}'s behaviour to {} by training on its {} \
                     (needs a training run and data; not done by nano-fusion)",
                    summaries[teacher].name,
                    summaries[student].name,
                    if same_vocab { "token distributions" } else { "generated text (vocabularies differ)" }
                ),
                reason_code: format!("suggestion.knowledge_distillation.{mode}"),
                reason_params: params([
                    ("teacher", summaries[teacher].name.clone()),
                    ("student", summaries[student].name.clone()),
                ]),
            });
        } else {
            out.push(Suggestion::NotPossible {
                reason: "the inputs are not all language models with known architectures; neither weight merging \
                         nor distillation can be set up automatically"
                    .into(),
                reason_code: "suggestion.not_possible.not_language_models".into(),
                reason_params: ReasonParams::new(),
            });
        }
    } else if unrelated {
        out.push(Suggestion::MixtureOfExperts {
            reason: "same architecture and tokenizer but unrelated weights: keep each model's MLPs as experts \
                     behind a router trained on data (and attention/embeddings from one donor); needs training"
                .into(),
            reason_code: "suggestion.mixture_of_experts".into(),
            reason_params: ReasonParams::new(),
        });
        if compatible.contains(&MethodKind::Passthrough) {
            out.push(Suggestion::LayerStacking {
                reason: "a passthrough (frankenmerge) is structurally possible but unaligned hidden states make it \
                         unlikely to work without healing; only with an evaluation"
                    .into(),
                reason_code: "suggestion.layer_stacking".into(),
                reason_params: ReasonParams::new(),
            });
        }
    }
    if out.is_empty() {
        out.push(Suggestion::NotPossible {
            reason: "no merge method applies to these inputs".into(),
            reason_code: "suggestion.not_possible.no_method".into(),
            reason_params: ReasonParams::new(),
        });
    }
    out
}
