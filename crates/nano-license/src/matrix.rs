//! The permission matrix: one row of terms per license, one rule per [`Operation`].
//!
//! It is data, compiled in as a constant table (type-checked, nothing to parse at runtime)
//! and versioned by [`MATRIX_VERSION`]: bump it whenever a rule changes so stored
//! decisions and manifests can say which table produced them. Every row has the URL of the
//! license text it was encoded from.
//!
//! Encoding policy (conservative by design):
//! - `Allow` / `Cond` only where the clause was checked against the published text
//!   (see `docs/platform/nano-license.md`, "Источники").
//! - Where the exact terms were not verified, or depend on a variant the tag does not
//!   name, the rule is `Confirm` — never `Allow`.
//! - `Forbid` only where the text clearly forbids the operation.
//! - Rules here describe the operation alone; [`crate::evaluate`] adds the commercial and
//!   distribution rules from the [`crate::UseContext`], the agreement acceptance and the
//!   identification confidence.
//!
//! This is an engineering aid, not legal advice.

use crate::verdict::{Condition, LicenseId, Operation, Reason, Verdict};
use std::borrow::Cow;

/// Version of the table below. Format: `YYYY-MM-DD.N`.
pub const MATRIX_VERSION: &str = "2026-12-17.1";

/// One cell of the matrix.
#[derive(Debug, Clone, Copy)]
pub enum Rule {
    Allow,
    Cond(&'static [Condition]),
    Confirm(&'static Reason, &'static [Condition]),
    Forbid(&'static Reason),
}

impl Rule {
    pub fn to_verdict(&self) -> Verdict {
        match self {
            Rule::Allow => Verdict::Allowed,
            Rule::Cond(c) => Verdict::allowed_with(c.to_vec()),
            Rule::Confirm(r, c) => {
                Verdict::RequiresConfirmation { reasons: vec![(*r).clone()], conditions: c.to_vec() }
            }
            Rule::Forbid(r) => Verdict::Forbidden { reasons: vec![(*r).clone()] },
        }
    }
}

/// The encoded terms of one license.
#[derive(Debug, Clone, Copy)]
pub struct LicenseTerms {
    pub id: LicenseId,
    /// Human-readable name (also `nano_core::License::name`).
    pub name: &'static str,
    /// SPDX id where one exists.
    pub spdx: Option<&'static str>,
    /// Where the encoded text was read.
    pub source_url: &'static str,
    /// Plainly permissive: loads without asking (TD-004).
    pub permissive: bool,
    /// The license is an agreement the user must accept before any use (Llama, Gemma, ...).
    pub agreement: bool,
    /// Non-commercial only.
    pub non_commercial: bool,
    /// Share-alike: derived material must be shared under this license.
    pub share_alike: bool,
    /// Forbids using the materials or outputs to improve any *other* LLM
    /// (Llama 2, Llama 3, Tongyi Qianwen).
    pub no_improving_other_llms: bool,
    /// One rule per [`Operation`], in `Operation::ALL` order.
    pub rules: [Rule; 9],
}

impl LicenseTerms {
    pub fn rule(&self, op: Operation) -> &Rule {
        &self.rules[op.index()]
    }
}

/// Terms for a license id. Every id has a row (checked by a test).
pub fn terms(id: LicenseId) -> &'static LicenseTerms {
    // A linear scan over 30 rows is cheaper than any map and keeps the table a plain const.
    TABLE.iter().find(|t| t.id == id).unwrap_or(&UNREACHABLE_FALLBACK)
}

/// All rows (for docs, UI tables and tests).
pub fn all_terms() -> &'static [LicenseTerms] {
    TABLE
}

// ---- building blocks -------------------------------------------------------------------

const fn s(text: &'static str) -> Cow<'static, str> {
    Cow::Borrowed(text)
}
const LIC: Condition = Condition::IncludeLicenseText;
const NOTICES: Condition = Condition::KeepCopyrightNotices;
const MODS: Condition = Condition::MarkModifications;
const NC: Condition = Condition::NonCommercialOnly;
const PASS: Condition = Condition::PassThroughUseRestrictions;
const NOADD: Condition = Condition::NoAdditionalRestrictions;
const fn notice(text: &'static str) -> Condition {
    Condition::NoticeText { text: s(text) }
}
const fn aup(url: &'static str) -> Condition {
    Condition::AcceptableUsePolicy { url: s(url) }
}
const fn attribution(phrase: &'static str) -> Condition {
    Condition::Attribution { phrase: s(phrase), or_phrase: None }
}
const fn prefix(p: &'static str) -> Condition {
    Condition::DerivativeNamePrefix { prefix: s(p) }
}
const fn mau(n: u64) -> Condition {
    Condition::UserCountThreshold { monthly_active_users: n }
}
const fn other(text: &'static str) -> Condition {
    Condition::Other { text: s(text) }
}
const fn sa(license: &'static str) -> Condition {
    Condition::ShareAlike { license: s(license) }
}

const A: Rule = Rule::Allow;

/// A row where the first seven operations share one rule and the two distribution
/// operations have their own.
const fn row7(
    local: Rule,
    commercial: Rule,
    derive: Rule,
    distill: Rule,
    redist: Rule,
    redist_derived: Rule,
) -> [Rule; 9] {
    [local, commercial, derive, derive, derive, derive, distill, redist, redist_derived]
}

static MISSING_ROW: Reason = Reason::fixed("matrix.missing_row", "No terms encoded for this license.");
static UNREACHABLE_FALLBACK: LicenseTerms = LicenseTerms {
    id: LicenseId::BsdUnspecified,
    name: "unknown",
    spdx: None,
    source_url: "",
    permissive: false,
    agreement: true,
    non_commercial: false,
    share_alike: false,
    no_improving_other_llms: false,
    rules: [Rule::Confirm(&MISSING_ROW, &[]); 9],
};

// ---- permissive ------------------------------------------------------------------------

const APACHE_REDIST: &[Condition] = &[LIC, NOTICES];
const APACHE_REDIST_DERIVED: &[Condition] = &[LIC, NOTICES, MODS];
const MIT_REDIST: &[Condition] = &[LIC, NOTICES];
const BSD3_REDIST: &[Condition] = &[LIC, NOTICES, Condition::NoEndorsement];

static BSD_VARIANT: Reason = Reason::fixed(
    "bsd.variant_unknown",
    "\"BSD\" without a variant: redistribution conditions differ between 0/2/3/4-clause BSD; check the license file.",
);

// ---- Creative Commons ------------------------------------------------------------------

const CC_BY_REDIST: &[Condition] = &[NOTICES, LIC, NOADD];
const CC_BY_REDIST_DERIVED: &[Condition] = &[NOTICES, LIC, NOADD, MODS];
const CC_BY_SA_REDIST_DERIVED: &[Condition] = &[NOTICES, LIC, NOADD, MODS, sa("CC-BY-SA-4.0")];
const CC_NC_USE: &[Condition] = &[NC];
const CC_NC_REDIST: &[Condition] = &[NC, NOTICES, LIC, NOADD];
const CC_NC_REDIST_DERIVED: &[Condition] = &[NC, NOTICES, LIC, NOADD, MODS];
const CC_NC_SA_REDIST_DERIVED: &[Condition] = &[NC, NOTICES, LIC, NOADD, MODS, sa("CC-BY-NC-SA-4.0")];
static CC_NC_COMMERCIAL: Reason =
    Reason::fixed("cc.non_commercial", "The CC BY-NC license does not permit commercial use.");
static CC_SA_DISTILL: Reason = Reason::fixed(
    "cc.sa_distill_unsettled",
    "Whether a model trained on this model's outputs is Adapted Material under a ShareAlike license is unsettled; if it is, sharing it triggers ShareAlike.",
);

// ---- OpenRAIL --------------------------------------------------------------------------

const RAIL_M_URL: &str = "https://github.com/CompVis/stable-diffusion/blob/main/LICENSE";
const RAIL_PP_URL: &str = "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md";
const RAIL_M_USE: &[Condition] = &[aup(RAIL_M_URL)];
const RAIL_M_REDIST: &[Condition] = &[aup(RAIL_M_URL), PASS, LIC, NOTICES];
const RAIL_M_REDIST_DERIVED: &[Condition] = &[aup(RAIL_M_URL), PASS, LIC, NOTICES, MODS];
const RAIL_PP_USE: &[Condition] = &[aup(RAIL_PP_URL)];
const RAIL_PP_REDIST: &[Condition] = &[aup(RAIL_PP_URL), PASS, LIC, NOTICES];
const RAIL_PP_REDIST_DERIVED: &[Condition] = &[aup(RAIL_PP_URL), PASS, LIC, NOTICES, MODS];
static OPENRAIL_GENERIC: Reason = Reason::fixed(
    "openrail.variant_unknown",
    "Generic OpenRAIL tag: the exact OpenRAIL variant (and its use restrictions) is not named; read the license file.",
);
const OPENRAIL_GENERIC_C: &[Condition] = &[PASS, LIC];

// ---- Llama -----------------------------------------------------------------------------

const LLAMA_MAU: Condition = mau(700_000_000);
static LLAMA_NO_IMPROVE: Reason = Reason::fixed(
    "llama.no_improving_other_llms",
    "This Llama license forbids using the model or its outputs to improve any other large language model; allowed only if the trained model is the same Llama version or a derivative of it.",
);

const L2_AUP: Condition = aup("https://ai.meta.com/llama/use-policy/");
const L2_NOTICE: Condition = notice(
    "Llama 2 is licensed under the LLAMA 2 Community License, Copyright (c) Meta Platforms, Inc. All Rights Reserved.",
);
const L2_USE: &[Condition] = &[L2_AUP];
const L2_COMMERCIAL: &[Condition] = &[L2_AUP, LLAMA_MAU];
const L2_REDIST: &[Condition] = &[LIC, L2_NOTICE, L2_AUP];

const L3_AUP: Condition = aup("https://llama.meta.com/llama3/use-policy");
const L3_NOTICE: Condition = notice(
    "Meta Llama 3 is licensed under the Meta Llama 3 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.",
);
const L3_USE: &[Condition] = &[L3_AUP];
const L3_COMMERCIAL: &[Condition] = &[L3_AUP, LLAMA_MAU];
const L3_REDIST: &[Condition] = &[LIC, L3_NOTICE, attribution("Built with Meta Llama 3"), L3_AUP];
const L3_REDIST_DERIVED: &[Condition] =
    &[LIC, L3_NOTICE, attribution("Built with Meta Llama 3"), L3_AUP, prefix("Llama 3")];

const BUILT_WITH_LLAMA: Condition = attribution("Built with Llama");
const LLAMA_PREFIX: Condition = prefix("Llama");
const LLAMA_EU_MULTIMODAL: Condition = other(
    "The acceptable-use policy of this Llama version restricts rights in its multimodal models for individuals domiciled in, or companies with a principal place of business in, the EU; check the policy for vision models.",
);

const L31_AUP: Condition = aup("https://llama.meta.com/llama3_1/use-policy");
const L31_NOTICE: Condition = notice(
    "Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.",
);
const L31_USE: &[Condition] = &[L31_AUP];
const L31_COMMERCIAL: &[Condition] = &[L31_AUP, LLAMA_MAU];
const L31_REDIST: &[Condition] = &[LIC, L31_NOTICE, BUILT_WITH_LLAMA, L31_AUP];
const L31_REDIST_DERIVED: &[Condition] = &[LIC, L31_NOTICE, BUILT_WITH_LLAMA, L31_AUP, LLAMA_PREFIX];

const L32_AUP: Condition = aup("https://www.llama.com/llama3_2/use-policy");
const L32_NOTICE: Condition = notice(
    "Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.",
);
const L32_USE: &[Condition] = &[L32_AUP, LLAMA_EU_MULTIMODAL];
const L32_COMMERCIAL: &[Condition] = &[L32_AUP, LLAMA_EU_MULTIMODAL, LLAMA_MAU];
const L32_REDIST: &[Condition] = &[LIC, L32_NOTICE, BUILT_WITH_LLAMA, L32_AUP, LLAMA_EU_MULTIMODAL];
const L32_REDIST_DERIVED: &[Condition] =
    &[LIC, L32_NOTICE, BUILT_WITH_LLAMA, L32_AUP, LLAMA_EU_MULTIMODAL, LLAMA_PREFIX];

const L33_AUP: Condition = aup("https://www.llama.com/llama3_3/use-policy");
const L33_NOTICE: Condition = notice(
    "Llama 3.3 is licensed under the Llama 3.3 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.",
);
const L33_USE: &[Condition] = &[L33_AUP];
const L33_COMMERCIAL: &[Condition] = &[L33_AUP, LLAMA_MAU];
const L33_REDIST: &[Condition] = &[LIC, L33_NOTICE, BUILT_WITH_LLAMA, L33_AUP];
const L33_REDIST_DERIVED: &[Condition] = &[LIC, L33_NOTICE, BUILT_WITH_LLAMA, L33_AUP, LLAMA_PREFIX];

const L4_AUP: Condition = aup("https://www.llama.com/llama4/use-policy");
const L4_NOTICE: Condition = notice(
    "Llama 4 is licensed under the Llama 4 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.",
);
const L4_USE: &[Condition] = &[L4_AUP, LLAMA_EU_MULTIMODAL];
const L4_COMMERCIAL: &[Condition] = &[L4_AUP, LLAMA_EU_MULTIMODAL, LLAMA_MAU];
const L4_REDIST: &[Condition] = &[LIC, L4_NOTICE, BUILT_WITH_LLAMA, L4_AUP, LLAMA_EU_MULTIMODAL];
const L4_REDIST_DERIVED: &[Condition] = &[LIC, L4_NOTICE, BUILT_WITH_LLAMA, L4_AUP, LLAMA_EU_MULTIMODAL, LLAMA_PREFIX];

static LLAMA_VERSION: Reason = Reason::fixed(
    "llama.version_unknown",
    "Llama license without a version: versions differ (distillation, attribution, naming); identify the exact version.",
);

// ---- Gemma -----------------------------------------------------------------------------

const GEMMA_PUP: Condition = aup("https://ai.google.dev/gemma/prohibited_use_policy");
const GEMMA_USE: &[Condition] = &[GEMMA_PUP];
const GEMMA_NOTICE: Condition =
    notice("Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms");
const GEMMA_REDIST: &[Condition] = &[GEMMA_PUP, PASS, LIC, GEMMA_NOTICE];
const GEMMA_REDIST_DERIVED: &[Condition] = &[GEMMA_PUP, PASS, LIC, GEMMA_NOTICE, MODS];
static GEMMA_REDIST_UNVERIFIED: Reason = Reason::fixed(
    "gemma.distribution_terms_unverified",
    "Gemma Terms of Use §3.1 distribution conditions are encoded from memory and were not re-verified for this matrix version; check the current terms.",
);

// ---- Qwen / Tongyi Qianwen -------------------------------------------------------------

const QWEN_MAU: Condition = mau(100_000_000);
const QWEN_ATTRIBUTION: Condition =
    Condition::Attribution { phrase: s("Built with Qwen"), or_phrase: Some(s("Improved using Qwen")) };
const QWEN_NOTICE: Condition =
    notice("Qwen is licensed under the Qwen LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.");
const QWEN_COMMERCIAL: &[Condition] = &[QWEN_MAU];
const QWEN_REDIST: &[Condition] = &[LIC, QWEN_NOTICE];
const QWEN_REDIST_DERIVED: &[Condition] = &[LIC, QWEN_NOTICE, MODS, QWEN_ATTRIBUTION];
const QWEN_R_NOTICE: Condition = notice(
    "Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.",
);
const QWEN_R_REDIST: &[Condition] = &[NC, LIC, QWEN_R_NOTICE];
const QWEN_R_REDIST_DERIVED: &[Condition] = &[NC, LIC, QWEN_R_NOTICE, MODS, QWEN_ATTRIBUTION];
static QWEN_R_COMMERCIAL: Reason = Reason::fixed(
    "qwen_research.non_commercial",
    "The Qwen RESEARCH LICENSE AGREEMENT grants rights for non-commercial (research or evaluation) purposes only.",
);

const TONGYI_NOTICE: Condition = notice(
    "Tongyi Qianwen is licensed under the Tongyi Qianwen LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.",
);
const TONGYI_REDIST: &[Condition] = &[LIC, TONGYI_NOTICE];
const TONGYI_REDIST_DERIVED: &[Condition] = &[LIC, TONGYI_NOTICE, MODS];
static TONGYI_NO_IMPROVE: Reason = Reason::fixed(
    "tongyi.no_improving_other_llms",
    "The Tongyi Qianwen license forbids using the materials or outputs to improve any other large language model; allowed only if the trained model is Tongyi Qianwen or a derivative of it.",
);
static TONGYI_R_UNVERIFIED: Reason = Reason::fixed(
    "tongyi_research.terms_unverified",
    "Tongyi Qianwen RESEARCH license: terms beyond non-commercial research use are not encoded; read the agreement.",
);
static TONGYI_R_COMMERCIAL: Reason = Reason::fixed(
    "tongyi_research.non_commercial",
    "The Tongyi Qianwen RESEARCH license is for non-commercial research use.",
);

// ---- DeepSeek --------------------------------------------------------------------------

const DEEPSEEK_URL: &str = "https://github.com/deepseek-ai/DeepSeek-LLM/blob/main/LICENSE-MODEL";
const DEEPSEEK_USE: &[Condition] = &[aup(DEEPSEEK_URL)];
const DEEPSEEK_REDIST: &[Condition] = &[aup(DEEPSEEK_URL), PASS, LIC, NOTICES];
const DEEPSEEK_REDIST_DERIVED: &[Condition] = &[aup(DEEPSEEK_URL), PASS, LIC, NOTICES, MODS];
static DEEPSEEK_REDIST_R: Reason = Reason::fixed(
    "deepseek.distribution_terms_partial",
    "DeepSeek License §4 distribution conditions are only partly encoded (use-restriction flow-down and license copy verified); hosting the model for third parties also counts as distribution.",
);

// ---- Mistral Research License ----------------------------------------------------------

const MRL_NOTICE: Condition = notice("Licensed by Mistral AI under the Mistral AI Research License");
const MRL_REDIST: &[Condition] = &[NC, LIC, MRL_NOTICE];
const MRL_REDIST_DERIVED: &[Condition] = &[NC, LIC, MRL_NOTICE, MODS];
static MRL_COMMERCIAL: Reason = Reason::fixed(
    "mrl.research_only",
    "The Mistral AI Research License permits only research, non-profit and non-commercial use.",
);
static MRL_DERIVED_UNVERIFIED: Reason = Reason::fixed(
    "mrl.derivative_distribution_unverified",
    "Distribution terms for derivatives under the Mistral AI Research License are not fully encoded; read §2 and §4.",
);

// ---- Falcon / LFM ----------------------------------------------------------------------

static FALCON_VARIANT: Reason = Reason::fixed(
    "falcon.variant_unknown",
    "TII Falcon licenses differ by version (e.g. the Falcon 180B license forbids hosting as an API without permission; attribution wording varies); read the model's license.",
);
const FALCON_C: &[Condition] = &[aup("https://falconllm.tii.ae/falcon-terms-and-conditions.html")];
static LFM_COMMERCIAL: Reason = Reason::fixed(
    "lfm.revenue_threshold",
    "LFM Open License: commercial rights apply only to entities below USD 10M annual revenue; confirm eligibility.",
);
static LFM_UNVERIFIED: Reason = Reason::fixed(
    "lfm.terms_unverified",
    "LFM Open License terms for derivatives and redistribution are not fully encoded; read the license.",
);
const LFM_COMMERCIAL_C: &[Condition] = &[Condition::RevenueThreshold { annual_usd: 10_000_000 }];
const LFM_REDIST_C: &[Condition] = &[LIC, NOTICES];

// ---- the table -------------------------------------------------------------------------

const fn permissive(
    id: LicenseId,
    name: &'static str,
    spdx: &'static str,
    url: &'static str,
    redist: &'static [Condition],
    redist_derived: &'static [Condition],
) -> LicenseTerms {
    LicenseTerms {
        id,
        name,
        spdx: Some(spdx),
        source_url: url,
        permissive: true,
        agreement: false,
        non_commercial: false,
        share_alike: false,
        no_improving_other_llms: false,
        rules: row7(A, A, A, A, Rule::Cond(redist), Rule::Cond(redist_derived)),
    }
}

const fn agreement(id: LicenseId, name: &'static str, url: &'static str, rules: [Rule; 9]) -> LicenseTerms {
    LicenseTerms {
        id,
        name,
        spdx: None,
        source_url: url,
        permissive: false,
        agreement: true,
        non_commercial: false,
        share_alike: false,
        no_improving_other_llms: false,
        rules,
    }
}

const fn llama31_like(
    id: LicenseId,
    name: &'static str,
    url: &'static str,
    usec: &'static [Condition],
    commercial: &'static [Condition],
    redist: &'static [Condition],
    redist_derived: &'static [Condition],
) -> LicenseTerms {
    agreement(
        id,
        name,
        url,
        row7(
            Rule::Cond(usec),
            Rule::Cond(commercial),
            Rule::Cond(usec),
            Rule::Cond(usec),
            Rule::Cond(redist),
            Rule::Cond(redist_derived),
        ),
    )
}

static TABLE: &[LicenseTerms] = &[
    permissive(
        LicenseId::Apache2,
        "Apache-2.0",
        "Apache-2.0",
        "https://www.apache.org/licenses/LICENSE-2.0",
        APACHE_REDIST,
        APACHE_REDIST_DERIVED,
    ),
    permissive(LicenseId::Mit, "MIT", "MIT", "https://opensource.org/license/mit", MIT_REDIST, MIT_REDIST),
    permissive(
        LicenseId::Bsd2Clause,
        "BSD-2-Clause",
        "BSD-2-Clause",
        "https://opensource.org/license/bsd-2-clause",
        MIT_REDIST,
        MIT_REDIST,
    ),
    permissive(
        LicenseId::Bsd3Clause,
        "BSD-3-Clause",
        "BSD-3-Clause",
        "https://opensource.org/license/bsd-3-clause",
        BSD3_REDIST,
        BSD3_REDIST,
    ),
    permissive(
        LicenseId::Bsd3ClauseClear,
        "BSD-3-Clause-Clear",
        "BSD-3-Clause-Clear",
        "https://spdx.org/licenses/BSD-3-Clause-Clear.html",
        BSD3_REDIST,
        BSD3_REDIST,
    ),
    LicenseTerms {
        id: LicenseId::BsdUnspecified,
        name: "BSD (variant not specified)",
        spdx: None,
        source_url: "https://spdx.org/licenses/",
        permissive: false,
        agreement: false,
        non_commercial: false,
        share_alike: false,
        no_improving_other_llms: false,
        rules: row7(A, A, A, A, Rule::Confirm(&BSD_VARIANT, MIT_REDIST), Rule::Confirm(&BSD_VARIANT, MIT_REDIST)),
    },
    LicenseTerms {
        id: LicenseId::Cc0,
        name: "CC0-1.0",
        spdx: Some("CC0-1.0"),
        source_url: "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
        permissive: true,
        agreement: false,
        non_commercial: false,
        share_alike: false,
        no_improving_other_llms: false,
        rules: [A; 9],
    },
    LicenseTerms {
        id: LicenseId::CcBy4,
        name: "CC-BY-4.0",
        spdx: Some("CC-BY-4.0"),
        source_url: "https://creativecommons.org/licenses/by/4.0/legalcode",
        permissive: false,
        agreement: false,
        non_commercial: false,
        share_alike: false,
        no_improving_other_llms: false,
        rules: row7(A, A, A, A, Rule::Cond(CC_BY_REDIST), Rule::Cond(CC_BY_REDIST_DERIVED)),
    },
    LicenseTerms {
        id: LicenseId::CcBySa4,
        name: "CC-BY-SA-4.0",
        spdx: Some("CC-BY-SA-4.0"),
        source_url: "https://creativecommons.org/licenses/by-sa/4.0/legalcode",
        permissive: false,
        agreement: false,
        non_commercial: false,
        share_alike: true,
        no_improving_other_llms: false,
        rules: row7(
            A,
            A,
            A,
            Rule::Confirm(&CC_SA_DISTILL, &[]),
            Rule::Cond(CC_BY_REDIST),
            Rule::Cond(CC_BY_SA_REDIST_DERIVED),
        ),
    },
    LicenseTerms {
        id: LicenseId::CcByNc4,
        name: "CC-BY-NC-4.0",
        spdx: Some("CC-BY-NC-4.0"),
        source_url: "https://creativecommons.org/licenses/by-nc/4.0/legalcode",
        permissive: false,
        agreement: false,
        non_commercial: true,
        share_alike: false,
        no_improving_other_llms: false,
        rules: row7(
            Rule::Cond(CC_NC_USE),
            Rule::Forbid(&CC_NC_COMMERCIAL),
            Rule::Cond(CC_NC_USE),
            Rule::Cond(CC_NC_USE),
            Rule::Cond(CC_NC_REDIST),
            Rule::Cond(CC_NC_REDIST_DERIVED),
        ),
    },
    LicenseTerms {
        id: LicenseId::CcByNcSa4,
        name: "CC-BY-NC-SA-4.0",
        spdx: Some("CC-BY-NC-SA-4.0"),
        source_url: "https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode",
        permissive: false,
        agreement: false,
        non_commercial: true,
        share_alike: true,
        no_improving_other_llms: false,
        rules: row7(
            Rule::Cond(CC_NC_USE),
            Rule::Forbid(&CC_NC_COMMERCIAL),
            Rule::Cond(CC_NC_USE),
            Rule::Confirm(&CC_SA_DISTILL, CC_NC_USE),
            Rule::Cond(CC_NC_REDIST),
            Rule::Cond(CC_NC_SA_REDIST_DERIVED),
        ),
    },
    agreement(
        LicenseId::OpenRail,
        "OpenRAIL (variant not specified)",
        "https://www.licenses.ai/",
        [Rule::Confirm(&OPENRAIL_GENERIC, OPENRAIL_GENERIC_C); 9],
    ),
    agreement(
        LicenseId::CreativeMlOpenRailM,
        "CreativeML Open RAIL-M",
        RAIL_M_URL,
        row7(
            Rule::Cond(RAIL_M_USE),
            Rule::Cond(RAIL_M_USE),
            Rule::Cond(RAIL_M_USE),
            Rule::Cond(RAIL_M_USE),
            Rule::Cond(RAIL_M_REDIST),
            Rule::Cond(RAIL_M_REDIST_DERIVED),
        ),
    ),
    agreement(
        LicenseId::CreativeMlOpenRailPlusPlusM,
        "CreativeML Open RAIL++-M",
        RAIL_PP_URL,
        row7(
            Rule::Cond(RAIL_PP_USE),
            Rule::Cond(RAIL_PP_USE),
            Rule::Cond(RAIL_PP_USE),
            Rule::Cond(RAIL_PP_USE),
            Rule::Cond(RAIL_PP_REDIST),
            Rule::Cond(RAIL_PP_REDIST_DERIVED),
        ),
    ),
    LicenseTerms {
        no_improving_other_llms: true,
        ..agreement(
            LicenseId::Llama2,
            "Llama 2 Community License",
            "https://github.com/meta-llama/llama/blob/main/LICENSE",
            row7(
                Rule::Cond(L2_USE),
                Rule::Cond(L2_COMMERCIAL),
                Rule::Cond(L2_USE),
                Rule::Confirm(&LLAMA_NO_IMPROVE, L2_USE),
                Rule::Cond(L2_REDIST),
                Rule::Cond(L2_REDIST),
            ),
        )
    },
    LicenseTerms {
        no_improving_other_llms: true,
        ..agreement(
            LicenseId::Llama3,
            "Meta Llama 3 Community License",
            "https://github.com/meta-llama/llama3/blob/main/LICENSE",
            row7(
                Rule::Cond(L3_USE),
                Rule::Cond(L3_COMMERCIAL),
                Rule::Cond(L3_USE),
                Rule::Confirm(&LLAMA_NO_IMPROVE, L3_USE),
                Rule::Cond(L3_REDIST),
                Rule::Cond(L3_REDIST_DERIVED),
            ),
        )
    },
    llama31_like(
        LicenseId::Llama31,
        "Llama 3.1 Community License",
        "https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE",
        L31_USE,
        L31_COMMERCIAL,
        L31_REDIST,
        L31_REDIST_DERIVED,
    ),
    llama31_like(
        LicenseId::Llama32,
        "Llama 3.2 Community License",
        "https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/LICENSE",
        L32_USE,
        L32_COMMERCIAL,
        L32_REDIST,
        L32_REDIST_DERIVED,
    ),
    llama31_like(
        LicenseId::Llama33,
        "Llama 3.3 Community License",
        "https://github.com/meta-llama/llama-models/blob/main/models/llama3_3/LICENSE",
        L33_USE,
        L33_COMMERCIAL,
        L33_REDIST,
        L33_REDIST_DERIVED,
    ),
    llama31_like(
        LicenseId::Llama4,
        "Llama 4 Community License",
        "https://github.com/meta-llama/llama-models/blob/main/models/llama4/LICENSE",
        L4_USE,
        L4_COMMERCIAL,
        L4_REDIST,
        L4_REDIST_DERIVED,
    ),
    agreement(
        LicenseId::LlamaUnspecified,
        "Llama Community License (version not specified)",
        "https://www.llama.com/",
        [Rule::Confirm(&LLAMA_VERSION, &[LIC]); 9],
    ),
    agreement(
        LicenseId::Gemma,
        "Gemma Terms of Use",
        "https://ai.google.dev/gemma/terms",
        row7(
            Rule::Cond(GEMMA_USE),
            Rule::Cond(GEMMA_USE),
            Rule::Cond(GEMMA_USE),
            Rule::Cond(GEMMA_USE),
            Rule::Confirm(&GEMMA_REDIST_UNVERIFIED, GEMMA_REDIST),
            Rule::Confirm(&GEMMA_REDIST_UNVERIFIED, GEMMA_REDIST_DERIVED),
        ),
    ),
    agreement(
        LicenseId::Qwen,
        "Qwen LICENSE AGREEMENT",
        "https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/blob/main/LICENSE",
        row7(A, Rule::Cond(QWEN_COMMERCIAL), A, A, Rule::Cond(QWEN_REDIST), Rule::Cond(QWEN_REDIST_DERIVED)),
    ),
    LicenseTerms {
        non_commercial: true,
        ..agreement(
            LicenseId::QwenResearch,
            "Qwen RESEARCH LICENSE AGREEMENT",
            "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE",
            row7(
                Rule::Cond(CC_NC_USE),
                Rule::Forbid(&QWEN_R_COMMERCIAL),
                Rule::Cond(CC_NC_USE),
                Rule::Cond(CC_NC_USE),
                Rule::Cond(QWEN_R_REDIST),
                Rule::Cond(QWEN_R_REDIST_DERIVED),
            ),
        )
    },
    LicenseTerms {
        no_improving_other_llms: true,
        ..agreement(
            LicenseId::TongyiQianwen,
            "Tongyi Qianwen LICENSE AGREEMENT",
            "https://huggingface.co/Qwen/Qwen-7B/blob/main/LICENSE",
            row7(
                A,
                Rule::Cond(QWEN_COMMERCIAL),
                A,
                Rule::Confirm(&TONGYI_NO_IMPROVE, &[]),
                Rule::Cond(TONGYI_REDIST),
                Rule::Cond(TONGYI_REDIST_DERIVED),
            ),
        )
    },
    LicenseTerms {
        non_commercial: true,
        ..agreement(
            LicenseId::TongyiQianwenResearch,
            "Tongyi Qianwen RESEARCH LICENSE AGREEMENT",
            "https://huggingface.co/Qwen/Qwen-1_8B/blob/main/LICENSE",
            row7(
                Rule::Confirm(&TONGYI_R_UNVERIFIED, CC_NC_USE),
                Rule::Forbid(&TONGYI_R_COMMERCIAL),
                Rule::Confirm(&TONGYI_R_UNVERIFIED, CC_NC_USE),
                Rule::Confirm(&TONGYI_R_UNVERIFIED, CC_NC_USE),
                Rule::Confirm(&TONGYI_R_UNVERIFIED, CC_NC_USE),
                Rule::Confirm(&TONGYI_R_UNVERIFIED, CC_NC_USE),
            ),
        )
    },
    agreement(
        LicenseId::DeepSeek,
        "DEEPSEEK LICENSE AGREEMENT",
        DEEPSEEK_URL,
        row7(
            Rule::Cond(DEEPSEEK_USE),
            Rule::Cond(DEEPSEEK_USE),
            Rule::Cond(DEEPSEEK_USE),
            Rule::Cond(DEEPSEEK_USE),
            Rule::Confirm(&DEEPSEEK_REDIST_R, DEEPSEEK_REDIST),
            Rule::Confirm(&DEEPSEEK_REDIST_R, DEEPSEEK_REDIST_DERIVED),
        ),
    ),
    LicenseTerms {
        non_commercial: true,
        ..agreement(
            LicenseId::MistralResearch,
            "Mistral AI Research License",
            "https://mistral.ai/licenses/MRL-0.1.md",
            row7(
                Rule::Cond(CC_NC_USE),
                Rule::Forbid(&MRL_COMMERCIAL),
                Rule::Cond(CC_NC_USE),
                Rule::Cond(CC_NC_USE),
                Rule::Cond(MRL_REDIST),
                Rule::Confirm(&MRL_DERIVED_UNVERIFIED, MRL_REDIST_DERIVED),
            ),
        )
    },
    agreement(
        LicenseId::Falcon,
        "TII Falcon License",
        "https://falconllm.tii.ae/falcon-terms-and-conditions.html",
        [Rule::Confirm(&FALCON_VARIANT, FALCON_C); 9],
    ),
    agreement(
        LicenseId::Lfm,
        "LFM Open License",
        "https://huggingface.co/LiquidAI/LFM2-1.2B/blob/main/LICENSE",
        [
            A,
            Rule::Confirm(&LFM_COMMERCIAL, LFM_COMMERCIAL_C),
            Rule::Confirm(&LFM_UNVERIFIED, &[]),
            Rule::Confirm(&LFM_UNVERIFIED, &[]),
            Rule::Confirm(&LFM_UNVERIFIED, &[]),
            Rule::Confirm(&LFM_UNVERIFIED, &[]),
            Rule::Confirm(&LFM_UNVERIFIED, &[]),
            Rule::Confirm(&LFM_UNVERIFIED, LFM_REDIST_C),
            Rule::Confirm(&LFM_UNVERIFIED, LFM_REDIST_C),
        ],
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_license_has_exactly_one_row_with_a_source() {
        for id in LicenseId::ALL {
            let rows: Vec<_> = TABLE.iter().filter(|t| t.id == id).collect();
            assert_eq!(rows.len(), 1, "{id:?}");
            assert!(rows[0].source_url.starts_with("https://"), "{id:?}");
            assert!(!rows[0].name.is_empty());
        }
        assert_eq!(TABLE.len(), LicenseId::ALL.len());
    }

    #[test]
    fn only_verified_permissive_rows_allow_everything_without_conditions() {
        for t in TABLE {
            let all_allow = t.rules.iter().all(|r| matches!(r, Rule::Allow));
            if all_allow {
                assert_eq!(t.id, LicenseId::Cc0);
            }
            if t.permissive {
                assert!(!t.agreement && !t.non_commercial && !t.share_alike, "{:?}", t.id);
            }
        }
    }

    #[test]
    fn non_commercial_rows_forbid_commercial_use() {
        for t in TABLE.iter().filter(|t| t.non_commercial) {
            assert!(matches!(t.rule(Operation::CommercialUse), Rule::Forbid(_)), "{:?}", t.id);
        }
    }

    #[test]
    fn share_alike_rows_carry_the_condition_on_derived_distribution() {
        for t in TABLE.iter().filter(|t| t.share_alike) {
            let v = t.rule(Operation::RedistributeDerivative).to_verdict();
            assert!(v.conditions().iter().any(|c| matches!(c, Condition::ShareAlike { .. })), "{:?}", t.id);
        }
    }

    #[test]
    fn matrix_version_format() {
        let (date, n) = MATRIX_VERSION.split_once('.').unwrap();
        assert_eq!(date.len(), 10);
        assert!(n.parse::<u32>().is_ok());
    }
}
