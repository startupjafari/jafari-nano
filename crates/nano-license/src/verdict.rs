//! Vocabulary of the engine: licenses, operations, conditions, reasons and verdicts.
//!
//! Every type here is serializable because verdicts end up in job records, the model
//! library and the `.jng` License Manifest. Condition and reason payloads are
//! `Cow<'static, str>` so the permission matrix can be a compile-time constant table
//! (no runtime parsing that could fail) while deserialized values stay owned.

use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;

/// A license (or license family) the engine knows terms for.
///
/// Generic ids (`BsdUnspecified`, `OpenRail`, `LlamaUnspecified`, `Falcon`) exist because a
/// tag often names a family without the variant; their verdicts are deliberately
/// conservative because the variants differ in exactly the clauses that matter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LicenseId {
    Apache2,
    Mit,
    Bsd2Clause,
    Bsd3Clause,
    Bsd3ClauseClear,
    /// "BSD" without a variant (could be 0/2/3/4-clause).
    BsdUnspecified,
    Cc0,
    CcBy4,
    CcBySa4,
    CcByNc4,
    CcByNcSa4,
    /// The generic `openrail` tag: the OpenRAIL family without the exact variant.
    OpenRail,
    CreativeMlOpenRailM,
    CreativeMlOpenRailPlusPlusM,
    Llama2,
    Llama3,
    Llama31,
    Llama32,
    Llama33,
    Llama4,
    /// "Llama" without a version: versions differ (e.g. the distillation clause).
    LlamaUnspecified,
    Gemma,
    /// Qwen LICENSE AGREEMENT (e.g. Qwen2.5-72B); most Qwen models are Apache-2.0 instead.
    Qwen,
    /// Qwen RESEARCH LICENSE AGREEMENT (e.g. Qwen2.5-3B).
    QwenResearch,
    /// Tongyi Qianwen LICENSE AGREEMENT (Qwen 1 / 1.5 era).
    TongyiQianwen,
    TongyiQianwenResearch,
    /// DEEPSEEK LICENSE AGREEMENT v1.0 (DeepSeek LLM/Coder/V2/V3 weights; R1 is MIT).
    DeepSeek,
    /// Mistral AI Research License (MRL-0.1).
    MistralResearch,
    /// TII Falcon licenses (several versions with different clauses).
    Falcon,
    /// Liquid AI LFM Open License.
    Lfm,
}

impl LicenseId {
    /// Every id, in table order.
    pub const ALL: [LicenseId; 30] = [
        Self::Apache2,
        Self::Mit,
        Self::Bsd2Clause,
        Self::Bsd3Clause,
        Self::Bsd3ClauseClear,
        Self::BsdUnspecified,
        Self::Cc0,
        Self::CcBy4,
        Self::CcBySa4,
        Self::CcByNc4,
        Self::CcByNcSa4,
        Self::OpenRail,
        Self::CreativeMlOpenRailM,
        Self::CreativeMlOpenRailPlusPlusM,
        Self::Llama2,
        Self::Llama3,
        Self::Llama31,
        Self::Llama32,
        Self::Llama33,
        Self::Llama4,
        Self::LlamaUnspecified,
        Self::Gemma,
        Self::Qwen,
        Self::QwenResearch,
        Self::TongyiQianwen,
        Self::TongyiQianwenResearch,
        Self::DeepSeek,
        Self::MistralResearch,
        Self::Falcon,
        Self::Lfm,
    ];

    /// Stable snake_case key (same as the serde form).
    pub fn key(self) -> &'static str {
        match self {
            Self::Apache2 => "apache2",
            Self::Mit => "mit",
            Self::Bsd2Clause => "bsd2_clause",
            Self::Bsd3Clause => "bsd3_clause",
            Self::Bsd3ClauseClear => "bsd3_clause_clear",
            Self::BsdUnspecified => "bsd_unspecified",
            Self::Cc0 => "cc0",
            Self::CcBy4 => "cc_by4",
            Self::CcBySa4 => "cc_by_sa4",
            Self::CcByNc4 => "cc_by_nc4",
            Self::CcByNcSa4 => "cc_by_nc_sa4",
            Self::OpenRail => "open_rail",
            Self::CreativeMlOpenRailM => "creative_ml_open_rail_m",
            Self::CreativeMlOpenRailPlusPlusM => "creative_ml_open_rail_plus_plus_m",
            Self::Llama2 => "llama2",
            Self::Llama3 => "llama3",
            Self::Llama31 => "llama31",
            Self::Llama32 => "llama32",
            Self::Llama33 => "llama33",
            Self::Llama4 => "llama4",
            Self::LlamaUnspecified => "llama_unspecified",
            Self::Gemma => "gemma",
            Self::Qwen => "qwen",
            Self::QwenResearch => "qwen_research",
            Self::TongyiQianwen => "tongyi_qianwen",
            Self::TongyiQianwenResearch => "tongyi_qianwen_research",
            Self::DeepSeek => "deep_seek",
            Self::MistralResearch => "mistral_research",
            Self::Falcon => "falcon",
            Self::Lfm => "lfm",
        }
    }

    /// The family a generic id refines into, used when a tag says "bsd" and the file says
    /// "BSD-3-Clause": that is a refinement, not a conflict.
    pub(crate) fn refines(self, generic: LicenseId) -> bool {
        use LicenseId::*;
        match generic {
            BsdUnspecified => matches!(self, Bsd2Clause | Bsd3Clause | Bsd3ClauseClear),
            OpenRail => matches!(self, CreativeMlOpenRailM | CreativeMlOpenRailPlusPlusM),
            LlamaUnspecified => matches!(self, Llama2 | Llama3 | Llama31 | Llama32 | Llama33 | Llama4),
            _ => false,
        }
    }
}

/// What the user wants to do with a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    /// Run the model locally for oneself.
    LocalUse,
    /// Use the model (or its outputs) in a commercial product or service.
    CommercialUse,
    /// Change weights in place: fine-tune, edit, prune.
    ModifyWeights,
    /// Compress the weights (quantization, JNG codecs).
    Quantize,
    /// Merge / fuse weights of several models.
    Merge,
    /// Any other derived model built from the weights.
    CreateDerivative,
    /// Train another model on this model's outputs.
    Distill,
    /// Share an unmodified copy (including hosting it for third parties where the license
    /// counts that as distribution).
    Redistribute,
    /// Share a derived model.
    RedistributeDerivative,
}

impl Operation {
    pub const ALL: [Operation; 9] = [
        Self::LocalUse,
        Self::CommercialUse,
        Self::ModifyWeights,
        Self::Quantize,
        Self::Merge,
        Self::CreateDerivative,
        Self::Distill,
        Self::Redistribute,
        Self::RedistributeDerivative,
    ];

    /// Index into a matrix row.
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    /// Operations whose result is a new model derived from the input.
    pub fn produces_derivative(self) -> bool {
        matches!(
            self,
            Self::ModifyWeights
                | Self::Quantize
                | Self::Merge
                | Self::CreateDerivative
                | Self::Distill
                | Self::RedistributeDerivative
        )
    }

    /// Operations that hand the model to third parties by definition.
    pub fn distributes(self) -> bool {
        matches!(self, Self::Redistribute | Self::RedistributeDerivative)
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::LocalUse => "local_use",
            Self::CommercialUse => "commercial_use",
            Self::ModifyWeights => "modify_weights",
            Self::Quantize => "quantize",
            Self::Merge => "merge",
            Self::CreateDerivative => "create_derivative",
            Self::Distill => "distill",
            Self::Redistribute => "redistribute",
            Self::RedistributeDerivative => "redistribute_derivative",
        }
    }
}

impl fmt::Display for Operation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.key())
    }
}

/// An obligation attached to an allowed operation. Modeled explicitly (not as free text)
/// so the NOTICE generator and the UI can act on each kind.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Condition {
    /// Ship a copy of the license / agreement text (or, for CC, its URI).
    IncludeLicenseText,
    /// Keep copyright, patent, trademark and attribution notices and any NOTICE file.
    KeepCopyrightNotices,
    /// Ship this exact notice line (in a "Notice" text file).
    NoticeText { text: Cow<'static, str> },
    /// Modified files / weights must carry a prominent statement that they were changed.
    MarkModifications,
    /// Prominently display an attribution phrase (product docs, website, UI).
    Attribution {
        phrase: Cow<'static, str>,
        /// An accepted alternative phrase, when the license offers one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        or_phrase: Option<Cow<'static, str>>,
    },
    /// The name of a distributed derived model must begin with this prefix.
    DerivativeNamePrefix { prefix: Cow<'static, str> },
    /// Use must comply with this acceptable-use / prohibited-use policy.
    AcceptableUsePolicy { url: Cow<'static, str> },
    /// The use restrictions must be passed on, as enforceable terms, to every recipient.
    PassThroughUseRestrictions,
    /// A separate license is needed above this many monthly active users.
    UserCountThreshold { monthly_active_users: u64 },
    /// Commercial rights end above this annual revenue (USD).
    RevenueThreshold { annual_usd: u64 },
    /// Only non-commercial use (research, evaluation, personal) is licensed.
    NonCommercialOnly,
    /// Derived material may only be shared under this license.
    ShareAlike { license: Cow<'static, str> },
    /// Names of the licensor/contributors may not be used to endorse derived products.
    NoEndorsement,
    /// No additional terms or technical measures restricting recipients' rights.
    NoAdditionalRestrictions,
    /// Anything else, stated in words.
    Other { text: Cow<'static, str> },
}

impl Condition {
    /// One-line English description (UI strings are translated by the caller by `kind`).
    pub fn describe(&self) -> String {
        match self {
            Self::IncludeLicenseText => "Include the full license text with every copy.".into(),
            Self::KeepCopyrightNotices => {
                "Keep all copyright, patent, trademark and attribution notices and NOTICE files.".into()
            }
            Self::NoticeText { text } => format!("Ship this notice in a NOTICE file: \"{text}\""),
            Self::MarkModifications => "State prominently that the model was modified.".into(),
            Self::Attribution { phrase, or_phrase: None } => format!("Prominently display \"{phrase}\"."),
            Self::Attribution { phrase, or_phrase: Some(alt) } => {
                format!("Prominently display \"{phrase}\" or \"{alt}\".")
            }
            Self::DerivativeNamePrefix { prefix } => {
                format!("The name of a distributed derived model must begin with \"{prefix}\".")
            }
            Self::AcceptableUsePolicy { url } => format!("Use must comply with the acceptable-use policy: {url}"),
            Self::PassThroughUseRestrictions => {
                "Pass the use restrictions on to every recipient as enforceable terms.".into()
            }
            Self::UserCountThreshold { monthly_active_users } => {
                format!("A separate license is required above {monthly_active_users} monthly active users.")
            }
            Self::RevenueThreshold { annual_usd } => {
                format!("Commercial use is licensed only below USD {annual_usd} annual revenue.")
            }
            Self::NonCommercialOnly => "Non-commercial use only.".into(),
            Self::ShareAlike { license } => format!("Derived models may only be shared under {license}."),
            Self::NoEndorsement => "Do not use the licensors' names to endorse or promote derived products.".into(),
            Self::NoAdditionalRestrictions => {
                "Do not impose additional terms or technical measures that restrict recipients.".into()
            }
            Self::Other { text } => text.to_string(),
        }
    }
}

/// Why something needs confirmation or is forbidden: a stable `code` (for translations and
/// tests), an English message and the dynamic values the message was built from
/// (`params`, see `nano_core::reason` for the conventions). Fixed texts have no params.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Reason {
    pub code: Cow<'static, str>,
    pub message: Cow<'static, str>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, String>,
}

impl Reason {
    pub const fn fixed(code: &'static str, message: &'static str) -> Self {
        Self { code: Cow::Borrowed(code), message: Cow::Borrowed(message), params: BTreeMap::new() }
    }

    pub fn new(code: &'static str, message: String) -> Self {
        Self { code: Cow::Borrowed(code), message: Cow::Owned(message), params: BTreeMap::new() }
    }

    /// Add one param (builder style).
    pub fn with(mut self, name: &str, value: impl ToString) -> Self {
        self.params.insert(name.to_string(), value.to_string());
        self
    }
}

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.message, self.code)
    }
}

/// The answer for one operation. Ordered from least to most restrictive.
///
/// `RequiresConfirmation` carries the conditions that apply once the user confirms, so a
/// confirmation never loses the obligations (see [`crate::check`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum Verdict {
    Allowed,
    AllowedWithConditions { conditions: Vec<Condition> },
    RequiresConfirmation { reasons: Vec<Reason>, conditions: Vec<Condition> },
    Forbidden { reasons: Vec<Reason> },
}

impl Verdict {
    fn severity(&self) -> u8 {
        match self {
            Self::Allowed => 0,
            Self::AllowedWithConditions { .. } => 1,
            Self::RequiresConfirmation { .. } => 2,
            Self::Forbidden { .. } => 3,
        }
    }

    /// True for `Allowed` and `AllowedWithConditions`.
    pub fn is_allowed(&self) -> bool {
        self.severity() <= 1
    }

    pub fn is_forbidden(&self) -> bool {
        matches!(self, Self::Forbidden { .. })
    }

    pub fn needs_confirmation(&self) -> bool {
        matches!(self, Self::RequiresConfirmation { .. })
    }

    /// Conditions that apply (empty for `Allowed` and `Forbidden`).
    pub fn conditions(&self) -> &[Condition] {
        match self {
            Self::AllowedWithConditions { conditions } | Self::RequiresConfirmation { conditions, .. } => conditions,
            _ => &[],
        }
    }

    /// Reasons for confirmation or refusal (empty otherwise).
    pub fn reasons(&self) -> &[Reason] {
        match self {
            Self::RequiresConfirmation { reasons, .. } | Self::Forbidden { reasons } => reasons,
            _ => &[],
        }
    }

    /// `Allowed` or `AllowedWithConditions` depending on whether there are conditions.
    pub(crate) fn allowed_with(conditions: Vec<Condition>) -> Self {
        if conditions.is_empty() { Self::Allowed } else { Self::AllowedWithConditions { conditions } }
    }
}

/// Combine verdicts: the most restrictive wins, conditions and reasons are united (order
/// kept, duplicates dropped). An empty input is `Allowed`.
pub fn combine<I: IntoIterator<Item = Verdict>>(verdicts: I) -> Verdict {
    let mut severity = 0u8;
    let mut conditions: Vec<Condition> = Vec::new();
    let mut confirm: Vec<Reason> = Vec::new();
    let mut forbid: Vec<Reason> = Vec::new();
    for v in verdicts {
        severity = severity.max(v.severity());
        match v {
            Verdict::Allowed => {}
            Verdict::AllowedWithConditions { conditions: c } => push_unique(&mut conditions, c),
            Verdict::RequiresConfirmation { reasons, conditions: c } => {
                push_unique(&mut confirm, reasons);
                push_unique(&mut conditions, c);
            }
            Verdict::Forbidden { reasons } => push_unique(&mut forbid, reasons),
        }
    }
    match severity {
        0 => Verdict::Allowed,
        1 => Verdict::AllowedWithConditions { conditions },
        2 => Verdict::RequiresConfirmation { reasons: confirm, conditions },
        _ => Verdict::Forbidden { reasons: forbid },
    }
}

pub(crate) fn push_unique<T: PartialEq>(into: &mut Vec<T>, items: impl IntoIterator<Item = T>) {
    for item in items {
        if !into.contains(&item) {
            into.push(item);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combine_most_restrictive_wins_and_unites_conditions() {
        let a = Verdict::AllowedWithConditions { conditions: vec![Condition::IncludeLicenseText] };
        let b = Verdict::AllowedWithConditions {
            conditions: vec![Condition::IncludeLicenseText, Condition::MarkModifications],
        };
        assert_eq!(
            combine([a.clone(), b.clone(), Verdict::Allowed]),
            Verdict::AllowedWithConditions {
                conditions: vec![Condition::IncludeLicenseText, Condition::MarkModifications]
            }
        );
        let c = Verdict::RequiresConfirmation { reasons: vec![Reason::fixed("x", "x")], conditions: vec![] };
        assert!(combine([a.clone(), c.clone()]).needs_confirmation());
        assert_eq!(combine([a, c]).conditions(), &[Condition::IncludeLicenseText]);
        let f = Verdict::Forbidden { reasons: vec![Reason::fixed("f", "f")] };
        assert!(combine([b, f]).is_forbidden());
        assert_eq!(combine(Vec::new()), Verdict::Allowed);
    }

    #[test]
    fn operation_index_matches_table_order() {
        for (i, op) in Operation::ALL.iter().enumerate() {
            assert_eq!(op.index(), i);
        }
    }

    #[test]
    fn verdict_and_condition_round_trip_json() {
        let v = Verdict::RequiresConfirmation {
            reasons: vec![Reason::fixed("a.b", "msg")],
            conditions: vec![
                Condition::Attribution {
                    phrase: "Built with Qwen".into(),
                    or_phrase: Some("Improved using Qwen".into()),
                },
                Condition::UserCountThreshold { monthly_active_users: 700_000_000 },
                Condition::NonCommercialOnly,
            ],
        };
        let json = serde_json::to_string(&v).unwrap();
        assert!(json.contains("\"verdict\":\"requires_confirmation\""));
        assert!(json.contains("\"kind\":\"user_count_threshold\""));
        let back: Verdict = serde_json::from_str(&json).unwrap();
        assert_eq!(back, v);
        for id in LicenseId::ALL {
            assert_eq!(serde_json::to_string(&id).unwrap(), format!("\"{}\"", id.key()));
        }
        for op in Operation::ALL {
            assert_eq!(serde_json::to_string(&op).unwrap(), format!("\"{}\"", op.key()));
        }
    }
}
