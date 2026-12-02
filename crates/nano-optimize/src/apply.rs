//! Safe auto-apply policy (ARCHITECTURE §6.10, R-07).
//!
//! Nothing is applied unless asked for (`optimize apply --yes`; the daemon never calls
//! this on its own). A recommendation is accepted only if **all** hold:
//! 1. it was selected (`--id`), or no selection was given;
//! 2. it changes something and has a config key (advisory ones cannot be written);
//! 3. it is [`Status::Verified`] (a significant A/B on this machine and model);
//! 4. if it is quality-relevant (model, quantization, KV type, context): a quality gate
//!    for exactly this change passed (quality ≥ baseline − tolerance, paired A/B);
//! 5. its evidence is not noisy, unless `allow_noisy`;
//! 6. its risk does not exceed `max_risk`.

use crate::recommend::{Level, Recommendation, Status};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApplyPolicy {
    /// Recommendation ids to consider; empty = all.
    pub ids: Vec<String>,
    /// Accept verified evidence measured on a loaded host (smoke). Off by default.
    pub allow_noisy: bool,
    pub max_risk: Level,
}

impl Default for ApplyPolicy {
    fn default() -> Self {
        ApplyPolicy { ids: Vec::new(), allow_noisy: false, max_risk: Level::Medium }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "reason", content = "detail")]
pub enum Rejection {
    NotSelected,
    Unchanged,
    /// Advisory: no config key exists for this parameter yet.
    NoConfigKey,
    Unverified,
    QualityGateMissing,
    QualityGateFailed(Vec<String>),
    /// The gate was measured for a different value or model.
    QualityGateMismatch,
    NoisyEvidence,
    RiskTooHigh(Level),
}

impl std::fmt::Display for Rejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Rejection::NotSelected => write!(f, "not selected"),
            Rejection::Unchanged => write!(f, "proposed value equals the current one"),
            Rejection::NoConfigKey => write!(f, "advisory: no config key for this parameter"),
            Rejection::Unverified => write!(f, "unverified: no significant A/B on this machine and model"),
            Rejection::QualityGateMissing => {
                write!(
                    f,
                    "quality-relevant change without a quality A/B (run autotune --quality or pass quality results)"
                )
            }
            Rejection::QualityGateFailed(r) => write!(f, "quality gate failed: {}", r.join("; ")),
            Rejection::QualityGateMismatch => write!(f, "quality gate covers a different value"),
            Rejection::NoisyEvidence => write!(f, "evidence measured on a noisy host (use --allow-noisy for a smoke)"),
            Rejection::RiskTooHigh(l) => write!(f, "risk {l:?} above --max-risk"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rejected {
    pub id: String,
    pub rejection: Rejection,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ApplyPlan {
    pub accepted: Vec<Recommendation>,
    pub rejected: Vec<Rejected>,
}

/// Why `rec` may not be applied automatically, if it may not.
pub fn check(rec: &Recommendation, policy: &ApplyPolicy) -> Result<(), Rejection> {
    if !policy.ids.is_empty() && !policy.ids.iter().any(|i| i == &rec.id) {
        return Err(Rejection::NotSelected);
    }
    if rec.current == rec.proposed {
        return Err(Rejection::Unchanged);
    }
    if rec.config_key.is_none() {
        return Err(Rejection::NoConfigKey);
    }
    if rec.status != Status::Verified {
        return Err(Rejection::Unverified);
    }
    // Quality-relevant changes: the param-level flag is authoritative, not the field.
    if rec.quality_relevant || rec.param.quality_relevant() {
        let Some(g) = &rec.quality_gate else { return Err(Rejection::QualityGateMissing) };
        let key = rec.config_key.as_deref().unwrap_or_default();
        if !g.covers(key, &rec.proposed) {
            return Err(Rejection::QualityGateMismatch);
        }
        if !g.passed {
            return Err(Rejection::QualityGateFailed(g.reasons.clone()));
        }
    }
    if rec.evidence_noisy && !policy.allow_noisy {
        return Err(Rejection::NoisyEvidence);
    }
    if rec.risk > policy.max_risk {
        return Err(Rejection::RiskTooHigh(rec.risk));
    }
    Ok(())
}

pub fn plan(recs: &[Recommendation], policy: &ApplyPolicy) -> ApplyPlan {
    let mut out = ApplyPlan::default();
    for r in recs {
        match check(r, policy) {
            Ok(()) => out.accepted.push(r.clone()),
            Err(rejection) => out.rejected.push(Rejected { id: r.id.clone(), rejection }),
        }
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::evidence::Evidence;
    use crate::quality_gate::{self, GatePolicy};
    use crate::recommend::Param;
    use serde_json::json;

    pub fn rec(
        id: &str,
        param: Param,
        key: &str,
        current: serde_json::Value,
        proposed: serde_json::Value,
    ) -> Recommendation {
        Recommendation {
            id: id.into(),
            param,
            config_key: Some(key.into()),
            current,
            proposed,
            expected: vec![],
            evidence: vec![Evidence::from_ab("e", "f", "s", "fp", None, None, false, true)],
            confidence: Level::High,
            risk: Level::Low,
            status: Status::Verified,
            evidence_noisy: false,
            quality_relevant: param.quality_relevant(),
            quality_gate: None,
            rationale: String::new(),
            warnings: vec![],
        }
    }

    fn gate(param: &str, candidate: &str, pass_b: impl Fn(usize) -> bool) -> crate::quality_gate::QualityGateRecord {
        let a = quality_gate::tests::quality_result(52, |i| i % 3 != 0);
        let b = quality_gate::tests::quality_result(52, pass_b);
        quality_gate::evaluate(param, json!("f16"), json!(candidate), &a, &b, GatePolicy::default())
    }

    #[test]
    fn verified_non_quality_change_is_accepted() {
        let r = rec("threads", Param::Threads, "resources.threads", json!(2), json!(3));
        assert_eq!(check(&r, &ApplyPolicy::default()), Ok(()));
    }

    #[test]
    fn quality_relevant_changes_are_never_applied_without_a_passing_ab() {
        let base = rec("kv_cache_type", Param::KvCacheType, "inference.kv_cache_type", json!("f16"), json!("q8_0"));
        // Even if someone clears the flag on the recommendation, the parameter decides.
        let mut sneaky = base.clone();
        sneaky.quality_relevant = false;
        for r in [&base, &sneaky] {
            assert_eq!(check(r, &ApplyPolicy::default()), Err(Rejection::QualityGateMissing));
        }
        let mut failed = base.clone();
        failed.quality_gate = Some(gate("inference.kv_cache_type", "q8_0", |i| i % 3 != 0 && i % 5 != 1));
        assert!(matches!(check(&failed, &ApplyPolicy::default()), Err(Rejection::QualityGateFailed(_))));
        let mut other_value = base.clone();
        other_value.quality_gate = Some(gate("inference.kv_cache_type", "q4_0", |i| i % 3 != 0));
        assert_eq!(check(&other_value, &ApplyPolicy::default()), Err(Rejection::QualityGateMismatch));
        let mut ok = base.clone();
        ok.quality_gate = Some(gate("inference.kv_cache_type", "q8_0", |i| i % 3 != 0));
        assert_eq!(check(&ok, &ApplyPolicy::default()), Ok(()));
        // Model changes are high risk: they also need --max-risk high.
        let mut model = rec("model:small", Param::Model, "inference.models_by_tier.small", json!("a"), json!("b"));
        model.risk = Level::High;
        assert_eq!(check(&model, &ApplyPolicy::default()), Err(Rejection::QualityGateMissing));
        let mut g = gate("inference.models_by_tier.small", "b", |i| i % 3 != 0);
        g.candidate_value = json!("b");
        model.quality_gate = Some(g);
        assert_eq!(check(&model, &ApplyPolicy::default()), Err(Rejection::RiskTooHigh(Level::High)));
        let high = ApplyPolicy { max_risk: Level::High, ..Default::default() };
        assert_eq!(check(&model, &high), Ok(()));
    }

    #[test]
    fn unverified_noisy_advisory_and_unselected_are_rejected() {
        let mut r = rec("threads", Param::Threads, "resources.threads", json!(2), json!(3));
        r.status = Status::Unverified;
        assert_eq!(check(&r, &ApplyPolicy::default()), Err(Rejection::Unverified));
        let mut n = rec("threads", Param::Threads, "resources.threads", json!(2), json!(3));
        n.evidence_noisy = true;
        assert_eq!(check(&n, &ApplyPolicy::default()), Err(Rejection::NoisyEvidence));
        assert_eq!(check(&n, &ApplyPolicy { allow_noisy: true, ..Default::default() }), Ok(()));
        let mut adv = rec("threads_batch", Param::ThreadsBatch, "x", json!(2), json!(4));
        adv.config_key = None;
        assert_eq!(check(&adv, &ApplyPolicy::default()), Err(Rejection::NoConfigKey));
        let sel = ApplyPolicy { ids: vec!["no_repack".into()], ..Default::default() };
        assert_eq!(check(&n, &sel), Err(Rejection::NotSelected));
        let same = rec("threads", Param::Threads, "resources.threads", json!(2), json!(2));
        assert_eq!(check(&same, &ApplyPolicy::default()), Err(Rejection::Unchanged));
        let p = plan(&[same, r, adv], &ApplyPolicy::default());
        assert!(p.accepted.is_empty());
        assert_eq!(p.rejected.len(), 3);
    }
}
