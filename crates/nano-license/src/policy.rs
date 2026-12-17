//! Verdicts for one model: matrix rule + use context + agreement + identification
//! confidence + the user's stored decisions.
//!
//! Decisions are stored by the caller (registry, model library); this module only defines
//! the serializable [`Acceptance`] record and a pure [`check`] over a slice of them.

use crate::identify::{Confidence, Identification, Identified};
use crate::matrix::terms;
use crate::verdict::{Condition, LicenseId, Operation, Reason, Verdict, combine, push_unique};
use serde::{Deserialize, Serialize};

/// How the result will be used. Changes verdicts: commercial use adds the license's
/// commercial rule, distribution adds its (re)distribution rule.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct UseContext {
    /// The model or its outputs are used commercially.
    pub commercial: bool,
    /// The result will be shared with others (including hosting it for third parties).
    pub will_distribute: bool,
}

impl UseContext {
    pub const PERSONAL: UseContext = UseContext { commercial: false, will_distribute: false };

    /// A decision taken under `self` also answers a question under `other` when `self`
    /// is at least as broad.
    pub fn covers(&self, other: &UseContext) -> bool {
        (self.commercial || !other.commercial) && (self.will_distribute || !other.will_distribute)
    }
}

/// A user's answer to a confirmation, persisted by the caller.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Acceptance {
    /// [`Identified::license_hash`] (or the caller's model-specific key for unknown
    /// licenses without a text). A changed license text means a new question.
    pub license_hash: String,
    pub operation: Operation,
    /// The context the user confirmed for; it covers narrower contexts.
    #[serde(default)]
    pub context: UseContext,
    /// Unix seconds.
    pub accepted_at: u64,
    /// Who accepted (user id or name).
    pub by: String,
}

/// Verdict without any stored decisions (what the user would be asked now).
pub fn evaluate(identified: &Identified, op: Operation, ctx: UseContext) -> Verdict {
    check(identified, op, ctx, "", &[])
}

/// Verdict for `op` on a model whose license was `identified`, given stored decisions.
///
/// - `Forbidden` is final: no acceptance overrides it.
/// - An acceptance for this `license_hash` and `op` under a covering context answers every
///   confirmation of this operation; the conditions stay.
/// - The license *agreement* (Llama, Gemma, ...) is asked once per license: any stored
///   acceptance for this `license_hash` means the user already accepted it.
pub fn check(
    identified: &Identified,
    op: Operation,
    ctx: UseContext,
    license_hash: &str,
    acceptances: &[Acceptance],
) -> Verdict {
    let mut extra: Vec<Reason> = Vec::new();
    let mut agreement: Option<Reason> = None;
    let base = match &identified.identification {
        Identification::Known { license } => {
            let t = terms(*license);
            if t.agreement {
                agreement = Some(agreement_reason(t.name));
            }
            if identified.confidence == Confidence::Low {
                extra.push(
                    Reason::new(
                        "identify.low_confidence",
                        format!(
                            "The license was identified as {} with low confidence; check the license file.",
                            t.name
                        ),
                    )
                    .with("license", t.name),
                );
            }
            matrix_verdict(*license, op, ctx)
        }
        Identification::Ambiguous { candidates } => {
            let names: Vec<&str> = candidates.iter().map(|c| terms(*c).name).collect();
            extra.push(Reason::new(
                "identify.ambiguous",
                format!(
                    "License signals disagree ({}); the most restrictive terms are shown. Check which license applies.",
                    names.join(", ")
                ),
            )
            .with("licenses", names.join(", ")));
            combine(candidates.iter().map(|c| matrix_verdict(*c, op, ctx)))
        }
        Identification::Unknown { raw } => {
            // Two texts under one code: without `raw` a client uses the `identify.unknown.no_raw`
            // template (the `<code>.no_<param>` convention for an absent optional param).
            let reason = match raw {
                Some(r) => Reason::new(
                    "identify.unknown",
                    format!("Unrecognized license \"{r}\": its terms are unknown; read it before {op}."),
                )
                .with("raw", r),
                None => Reason::new(
                    "identify.unknown",
                    format!("The license is missing or unknown; its terms are unknown; check before {op}."),
                ),
            };
            extra.push(reason.with("op", op.key()));
            Verdict::Allowed
        }
    };
    if base.is_forbidden() {
        return base;
    }
    let answered = !license_hash.is_empty()
        && acceptances.iter().any(|a| a.license_hash == license_hash && a.operation == op && a.context.covers(&ctx));
    if answered {
        return Verdict::allowed_with(base.conditions().to_vec());
    }
    let agreement_accepted = !license_hash.is_empty() && acceptances.iter().any(|a| a.license_hash == license_hash);
    let mut reasons: Vec<Reason> = Vec::new();
    if let Some(r) = agreement.filter(|_| !agreement_accepted) {
        reasons.push(r);
    }
    push_unique(&mut reasons, base.reasons().iter().cloned());
    push_unique(&mut reasons, extra);
    if reasons.is_empty() {
        base
    } else {
        Verdict::RequiresConfirmation { reasons, conditions: base.conditions().to_vec() }
    }
}

fn agreement_reason(name: &str) -> Reason {
    Reason::new(
        "license.agreement",
        format!("{name} is an agreement with use restrictions; using the model means accepting it."),
    )
    .with("license", name)
}

/// The matrix rule for `op` plus the rules the context brings in.
pub(crate) fn matrix_verdict(id: LicenseId, op: Operation, ctx: UseContext) -> Verdict {
    let t = terms(id);
    let mut parts = vec![t.rule(op).to_verdict()];
    if ctx.commercial && op != Operation::CommercialUse {
        parts.push(t.rule(Operation::CommercialUse).to_verdict());
    }
    if ctx.will_distribute {
        match op {
            Operation::LocalUse | Operation::CommercialUse => parts.push(t.rule(Operation::Redistribute).to_verdict()),
            Operation::Redistribute | Operation::RedistributeDerivative => {}
            // Distillation: whether a student trained on outputs is a derivative of the
            // teacher is unsettled for some licenses and explicit for others (Llama 3.1+,
            // Gemma, RAIL). We treat it as one: over-compliance costs a NOTICE line.
            _ => parts.push(t.rule(Operation::RedistributeDerivative).to_verdict()),
        }
    }
    combine(parts)
}

/// Conditions of a verdict of the given kind, for tests and UI.
pub fn has_condition(v: &Verdict, pred: impl Fn(&Condition) -> bool) -> bool {
    v.conditions().iter().any(pred)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identify::{LicenseEvidence, identify};
    use crate::verdict::Operation::*;

    fn id(tag: &str) -> Identified {
        identify(&LicenseEvidence { tag: Some(tag), ..Default::default() })
    }
    const P: UseContext = UseContext::PERSONAL;
    const COM: UseContext = UseContext { commercial: true, will_distribute: false };
    const DIST: UseContext = UseContext { commercial: false, will_distribute: true };
    const BOTH: UseContext = UseContext { commercial: true, will_distribute: true };

    fn accept(hash: &str, op: Operation, ctx: UseContext) -> Acceptance {
        Acceptance { license_hash: hash.into(), operation: op, context: ctx, accepted_at: 1, by: "tester".into() }
    }

    #[test]
    fn permissive_licenses_allow_everything_with_distribution_conditions() {
        for tag in ["apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "bsd-3-clause-clear"] {
            let l = id(tag);
            for op in [LocalUse, CommercialUse, ModifyWeights, Quantize, Merge, CreateDerivative, Distill] {
                assert_eq!(evaluate(&l, op, P), Verdict::Allowed, "{tag} {op}");
                assert_eq!(evaluate(&l, op, COM), Verdict::Allowed, "{tag} {op}");
            }
            for op in [Redistribute, RedistributeDerivative] {
                let v = evaluate(&l, op, P);
                assert!(v.is_allowed(), "{tag} {op}");
                assert!(has_condition(&v, |c| *c == Condition::IncludeLicenseText), "{tag} {op}");
                assert!(has_condition(&v, |c| *c == Condition::KeepCopyrightNotices), "{tag} {op}");
            }
            // Distributing a quantized copy brings in the derivative-distribution rule.
            assert!(evaluate(&l, Quantize, DIST).conditions().contains(&Condition::IncludeLicenseText));
        }
        let apache = id("apache-2.0");
        assert!(evaluate(&apache, RedistributeDerivative, P).conditions().contains(&Condition::MarkModifications));
        assert!(!evaluate(&apache, Redistribute, P).conditions().contains(&Condition::MarkModifications));
        assert!(evaluate(&id("bsd-3-clause"), Redistribute, P).conditions().contains(&Condition::NoEndorsement));
        assert!(!evaluate(&id("bsd-2-clause"), Redistribute, P).conditions().contains(&Condition::NoEndorsement));
    }

    #[test]
    fn cc0_has_no_conditions() {
        for op in Operation::ALL {
            assert_eq!(evaluate(&id("cc0-1.0"), op, BOTH), Verdict::Allowed);
        }
    }

    #[test]
    fn bsd_without_variant_asks_before_redistribution() {
        let l = id("bsd");
        assert_eq!(evaluate(&l, LocalUse, COM), Verdict::Allowed);
        assert!(evaluate(&l, Redistribute, P).needs_confirmation());
        assert!(evaluate(&l, Quantize, DIST).needs_confirmation());
    }

    #[test]
    fn unknown_other_and_missing_ask_for_everything_even_local_use() {
        for l in [id("other"), identify(&LicenseEvidence::default()), id("acme-license")] {
            for op in Operation::ALL {
                for ctx in [P, COM, DIST, BOTH] {
                    let v = evaluate(&l, op, ctx);
                    assert!(v.needs_confirmation(), "{op} {ctx:?}");
                    assert_eq!(v.reasons()[0].code, "identify.unknown");
                }
            }
        }
    }

    #[test]
    fn acceptance_answers_the_same_question_only() {
        let l = id("other");
        let key = "model-weights-sha";
        let acc = [accept(key, LocalUse, P)];
        assert_eq!(check(&l, LocalUse, P, key, &acc), Verdict::Allowed);
        // A different operation, a broader context or another model: asked again.
        assert!(check(&l, Quantize, P, key, &acc).needs_confirmation());
        assert!(check(&l, LocalUse, COM, key, &acc).needs_confirmation());
        assert!(check(&l, LocalUse, P, "other-model", &acc).needs_confirmation());
        // A broader decision covers a narrower context.
        let acc = [accept(key, LocalUse, BOTH)];
        assert_eq!(check(&l, LocalUse, COM, key, &acc), Verdict::Allowed);
        // Without a key nothing is ever considered answered.
        assert!(check(&l, LocalUse, P, "", &[accept("", LocalUse, BOTH)]).needs_confirmation());
    }

    #[test]
    fn creative_commons() {
        let by = id("cc-by-4.0");
        assert_eq!(evaluate(&by, CommercialUse, P), Verdict::Allowed);
        let v = evaluate(&by, RedistributeDerivative, P);
        for c in [
            Condition::KeepCopyrightNotices,
            Condition::IncludeLicenseText,
            Condition::MarkModifications,
            Condition::NoAdditionalRestrictions,
        ] {
            assert!(v.conditions().contains(&c));
        }

        let sa = id("cc-by-sa-4.0");
        assert_eq!(evaluate(&sa, Merge, P), Verdict::Allowed);
        assert!(has_condition(&evaluate(&sa, Merge, DIST), |c| matches!(c, Condition::ShareAlike { .. })));
        assert!(evaluate(&sa, Distill, P).needs_confirmation());

        for tag in ["cc-by-nc-4.0", "cc-by-nc-sa-4.0"] {
            let nc = id(tag);
            let v = evaluate(&nc, LocalUse, P);
            assert_eq!(v, Verdict::AllowedWithConditions { conditions: vec![Condition::NonCommercialOnly] });
            assert!(evaluate(&nc, CommercialUse, P).is_forbidden());
            for op in Operation::ALL {
                assert!(evaluate(&nc, op, COM).is_forbidden(), "{tag} {op} commercial");
            }
            assert!(evaluate(&nc, Redistribute, DIST).is_allowed());
            // No acceptance overrides Forbidden.
            let acc = [accept("h", CommercialUse, BOTH)];
            assert!(check(&nc, CommercialUse, COM, "h", &acc).is_forbidden());
        }
        assert!(has_condition(&evaluate(&id("cc-by-nc-sa-4.0"), RedistributeDerivative, P), |c| {
            *c == Condition::ShareAlike { license: "CC-BY-NC-SA-4.0".into() }
        }));
    }

    #[test]
    fn llama_agreement_is_asked_once_then_conditions_apply() {
        let l = id("llama3.1");
        let key = l.license_hash().unwrap();
        let v = check(&l, LocalUse, P, &key, &[]);
        assert!(v.needs_confirmation());
        assert_eq!(v.reasons()[0].code, "license.agreement");
        assert!(has_condition(&v, |c| matches!(c, Condition::AcceptableUsePolicy { .. })));
        let acc = [accept(&key, LocalUse, P)];
        let v = check(&l, LocalUse, P, &key, &acc);
        assert!(v.is_allowed());
        // The agreement is not asked again for other operations.
        assert!(check(&l, Quantize, P, &key, &acc).is_allowed());
        let v = check(&l, CommercialUse, P, &key, &acc);
        assert!(v.conditions().contains(&Condition::UserCountThreshold { monthly_active_users: 700_000_000 }));
        // Distillation is allowed in 3.1 (no "improve other LLMs" clause) ...
        assert!(check(&l, Distill, P, &key, &acc).is_allowed());
        // ... but a distributed student must carry the name prefix and attribution.
        let v = check(&l, Distill, DIST, &key, &acc);
        assert!(v.conditions().contains(&Condition::DerivativeNamePrefix { prefix: "Llama".into() }));
        assert!(
            v.conditions().contains(&Condition::Attribution { phrase: "Built with Llama".into(), or_phrase: None })
        );
        let v = check(&l, Redistribute, P, &key, &acc);
        assert!(has_condition(
            &v,
            |c| matches!(c, Condition::NoticeText { text } if text.starts_with("Llama 3.1 is licensed"))
        ));
        assert!(!v.conditions().iter().any(|c| matches!(c, Condition::DerivativeNamePrefix { .. })));
    }

    #[test]
    fn llama_versions_differ_where_the_texts_differ() {
        for tag in ["llama2", "llama3"] {
            let l = id(tag);
            let key = l.license_hash().unwrap();
            let acc = [accept(&key, LocalUse, P)];
            let v = check(&l, Distill, P, &key, &acc);
            assert!(v.needs_confirmation(), "{tag}");
            assert_eq!(v.reasons()[0].code, "llama.no_improving_other_llms");
        }
        let l2 = evaluate(&id("llama2"), RedistributeDerivative, P);
        assert!(
            !l2.conditions()
                .iter()
                .any(|c| matches!(c, Condition::Attribution { .. } | Condition::DerivativeNamePrefix { .. }))
        );
        let l3 = evaluate(&id("llama3"), RedistributeDerivative, P);
        assert!(l3.conditions().contains(&Condition::DerivativeNamePrefix { prefix: "Llama 3".into() }));
        assert!(
            l3.conditions()
                .contains(&Condition::Attribution { phrase: "Built with Meta Llama 3".into(), or_phrase: None })
        );
        for tag in ["llama3.2", "llama3.3", "llama4"] {
            let v = evaluate(&id(tag), RedistributeDerivative, P);
            assert!(v.conditions().contains(&Condition::DerivativeNamePrefix { prefix: "Llama".into() }), "{tag}");
        }
        for tag in ["llama3.2", "llama4"] {
            assert!(has_condition(&evaluate(&id(tag), LocalUse, P), |c| matches!(c, Condition::Other { .. })), "{tag}");
        }
        let unspecified = identify(&LicenseEvidence { name: Some("llama community license"), ..Default::default() });
        assert_eq!(unspecified.license(), Some(LicenseId::LlamaUnspecified));
        let key = unspecified.license_hash().unwrap();
        let acc = [accept(&key, LocalUse, P)];
        assert!(check(&unspecified, Quantize, P, &key, &acc).needs_confirmation());
    }

    #[test]
    fn gemma_rail_deepseek_qwen_mrl_falcon_lfm() {
        // Gemma: commercial use allowed after the agreement; distribution needs confirmation.
        let g = id("gemma");
        let key = g.license_hash().unwrap();
        let acc = [accept(&key, LocalUse, P)];
        assert!(check(&g, CommercialUse, P, &key, &acc).is_allowed());
        let v = check(&g, Redistribute, P, &key, &acc);
        assert!(v.needs_confirmation());
        assert!(v.conditions().contains(&Condition::PassThroughUseRestrictions));

        for tag in ["creativeml-openrail-m", "openrail++"] {
            let r = id(tag);
            let key = r.license_hash().unwrap();
            let acc = [accept(&key, LocalUse, P)];
            assert!(check(&r, CommercialUse, P, &key, &acc).is_allowed(), "{tag}");
            let v = check(&r, RedistributeDerivative, P, &key, &acc);
            assert!(v.is_allowed(), "{tag}");
            assert!(v.conditions().contains(&Condition::PassThroughUseRestrictions));
            assert!(v.conditions().contains(&Condition::MarkModifications));
        }
        // Generic OpenRAIL: every operation asks even after the agreement.
        let o = id("openrail");
        let key = o.license_hash().unwrap();
        let acc = [accept(&key, LocalUse, P)];
        assert!(check(&o, Quantize, P, &key, &acc).needs_confirmation());

        let d = id("deepseek");
        let key = d.license_hash().unwrap();
        let acc = [accept(&key, LocalUse, P)];
        assert!(check(&d, CommercialUse, P, &key, &acc).is_allowed());
        assert!(check(&d, Redistribute, P, &key, &acc).needs_confirmation());

        let q = id("qwen");
        let key = q.license_hash().unwrap();
        let acc = [accept(&key, LocalUse, P)];
        let v = check(&q, CommercialUse, P, &key, &acc);
        assert!(v.conditions().contains(&Condition::UserCountThreshold { monthly_active_users: 100_000_000 }));
        assert!(has_condition(&check(&q, Distill, DIST, &key, &acc), |c| matches!(c, Condition::Attribution { .. })));
        assert!(check(&id("qwen-research"), CommercialUse, P, &key, &acc).is_forbidden());
        assert!(evaluate(&id("qwen-research"), LocalUse, COM).is_forbidden());
        assert!(evaluate(&id("tongyi-qianwen"), Distill, P).needs_confirmation());
        assert!(evaluate(&id("tongyi-qianwen-research"), CommercialUse, P).is_forbidden());

        let m = id("mrl");
        assert!(evaluate(&m, CommercialUse, P).is_forbidden());
        assert!(evaluate(&m, Quantize, COM).is_forbidden());
        let key = m.license_hash().unwrap();
        let acc = [accept(&key, LocalUse, P)];
        assert!(check(&m, Quantize, P, &key, &acc).conditions().contains(&Condition::NonCommercialOnly));

        let f = id("falcon");
        let key = f.license_hash().unwrap();
        let acc = [accept(&key, LocalUse, P)];
        assert!(check(&f, LocalUse, P, &key, &acc).is_allowed());
        assert!(check(&f, CommercialUse, P, &key, &acc).needs_confirmation());

        let lfm = id("lfm1.0");
        let key = lfm.license_hash().unwrap();
        let acc = [accept(&key, LocalUse, P)];
        let v = check(&lfm, CommercialUse, P, &key, &acc);
        assert!(v.conditions().contains(&Condition::RevenueThreshold { annual_usd: 10_000_000 }));
    }

    #[test]
    fn every_license_and_operation_has_a_verdict_and_nothing_restrictive_is_plainly_allowed() {
        for lid in LicenseId::ALL {
            let l = Identified {
                identification: Identification::Known { license: lid },
                confidence: Confidence::High,
                signals: vec![],
                text_sha256: None,
            };
            let t = terms(lid);
            for op in Operation::ALL {
                for ctx in [P, COM, DIST, BOTH] {
                    let v = evaluate(&l, op, ctx);
                    if t.agreement {
                        assert!(!v.is_allowed(), "{lid:?} {op} must ask for the agreement first");
                    }
                    if t.non_commercial && ctx.commercial {
                        assert!(v.is_forbidden(), "{lid:?} {op}");
                    }
                }
            }
        }
    }

    #[test]
    fn low_confidence_and_ambiguous_ask() {
        let weak = identify(&LicenseEvidence {
            text: Some(&format!("{} see the Apache License, Version 2.0 January 2004", "x ".repeat(10))),
            ..Default::default()
        });
        // Title without clauses: medium, permissive, allowed.
        assert_eq!(weak.confidence, Confidence::Medium);
        let amb = identify(&LicenseEvidence {
            tag: Some("mit"),
            text: Some("LLAMA 2 COMMUNITY LICENSE AGREEMENT"),
            ..Default::default()
        });
        let v = evaluate(&amb, LocalUse, P);
        assert!(v.needs_confirmation());
        assert!(v.reasons().iter().any(|r| r.code == "identify.ambiguous"));
        // The most restrictive candidate's conditions are shown.
        assert!(has_condition(&v, |c| matches!(c, Condition::AcceptableUsePolicy { .. })));
        // Ambiguity between MIT and CC-BY-NC: commercial use is forbidden.
        let amb = identify(&LicenseEvidence { tag: Some("mit"), spdx: Some("CC-BY-NC-4.0"), ..Default::default() });
        assert!(evaluate(&amb, CommercialUse, P).is_forbidden());
        // An acceptance for the exact operation answers the ambiguity.
        let acc = [accept("k", LocalUse, P)];
        assert!(check(&id_mit_llama(), LocalUse, P, "k", &acc).is_allowed());
    }

    fn id_mit_llama() -> Identified {
        identify(&LicenseEvidence {
            tag: Some("mit"),
            text: Some("LLAMA 2 COMMUNITY LICENSE AGREEMENT"),
            ..Default::default()
        })
    }

    #[test]
    fn acceptance_round_trips_and_context_defaults_to_personal() {
        let json = r#"{"license_hash":"ab","operation":"quantize","accepted_at":5,"by":"u"}"#;
        let a: Acceptance = serde_json::from_str(json).unwrap();
        assert_eq!(a.context, UseContext::PERSONAL);
        let back: Acceptance = serde_json::from_str(&serde_json::to_string(&a).unwrap()).unwrap();
        assert_eq!(back, a);
    }
}
