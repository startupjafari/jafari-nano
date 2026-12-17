//! Combination checks for operations over several models (merge/fusion, distillation from
//! several teachers, any derivative with several parents).
//!
//! Each input gets its own [`check`] verdict; the combined verdict is the most restrictive
//! of them plus conflicts that only exist between licenses: incompatible share-alike
//! obligations, non-commercial inputs in commercial use, derivative-name prefixes that
//! cannot both begin one name, and "do not improve other LLMs" clauses.

use crate::identify::Identified;
use crate::matrix::{MATRIX_VERSION, terms};
use crate::policy::{Acceptance, UseContext, check};
use crate::verdict::{Condition, LicenseId, Operation, Reason, Verdict, combine};
use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};

/// Upper bound on inputs of one combination (a merge of hundreds of models is a bug).
pub const MAX_INPUTS: usize = 256;

/// One model taking part in the operation.
#[derive(Debug, Clone, Copy)]
pub struct CombinationInput<'a> {
    /// How the model is called in messages and the NOTICE (repo id, file name, ...).
    pub label: &'a str,
    pub identified: &'a Identified,
    /// Key for stored decisions (see [`Identified::license_hash`]).
    pub license_hash: &'a str,
}

/// The per-input part of a [`Combined`] result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputVerdict {
    pub label: String,
    /// License display name.
    pub license: String,
    /// The single identified license, if unambiguous.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license_id: Option<LicenseId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    pub license_hash: String,
    pub verdict: Verdict,
}

/// Result of [`check_combination`]. Serializable for job records and manifests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Combined {
    pub operation: Operation,
    pub context: UseContext,
    pub matrix_version: String,
    /// The verdict for the whole operation.
    pub verdict: Verdict,
    pub inputs: Vec<InputVerdict>,
    /// Conflicts between inputs (already folded into `verdict`).
    pub conflicts: Vec<Reason>,
}

/// Check `op` over several models.
pub fn check_combination(
    inputs: &[CombinationInput<'_>],
    op: Operation,
    ctx: UseContext,
    acceptances: &[Acceptance],
) -> NanoResult<Combined> {
    if inputs.is_empty() {
        return Err(NanoError::InvalidInput("a combination needs at least one input model".into()));
    }
    if inputs.len() > MAX_INPUTS {
        return Err(NanoError::InvalidInput(format!(
            "a combination of {} models exceeds the limit of {MAX_INPUTS}",
            inputs.len()
        )));
    }
    let per_input: Vec<InputVerdict> = inputs
        .iter()
        .map(|i| {
            let license_id = i.identified.license();
            InputVerdict {
                label: i.label.to_string(),
                license: i.identified.display_name(),
                license_id,
                source_url: license_id.map(|id| terms(id).source_url.to_string()),
                license_hash: i.license_hash.to_string(),
                verdict: check(i.identified, op, ctx, i.license_hash, acceptances),
            }
        })
        .collect();

    let mut forbidden: Vec<Reason> = Vec::new();
    let mut confirm: Vec<Reason> = Vec::new();
    let distributing = ctx.will_distribute || op.distributes();
    let derived = op.produces_derivative();

    // Non-commercial inputs in commercial use.
    if ctx.commercial || op == Operation::CommercialUse {
        for i in inputs {
            if let Some(nc) = i.identified.candidates().into_iter().find(|c| terms(*c).non_commercial) {
                forbidden.push(Reason::new(
                    "combination.non_commercial_input",
                    format!(
                        "Input \"{}\" is under {} (non-commercial only); the combined result cannot be used commercially.",
                        i.label,
                        terms(nc).name
                    ),
                )
                .with("input", i.label)
                .with("license", terms(nc).name));
            }
        }
    }

    if derived && distributing {
        share_alike_conflicts(inputs, &mut forbidden, &mut confirm);
        prefix_conflicts(&per_input, &mut forbidden);
    }

    if matches!(op, Operation::Merge | Operation::Distill | Operation::CreateDerivative) && inputs.len() > 1 {
        for i in inputs {
            for lid in i.identified.candidates().into_iter().filter(|c| terms(*c).no_improving_other_llms) {
                for other in inputs.iter().filter(|o| o.label != i.label) {
                    if other.identified.license() != Some(lid) {
                        confirm.push(Reason::new(
                            "combination.no_improving_other_llms",
                            format!(
                                "{} (input \"{}\") forbids using it to improve any other large language model; confirm that \"{}\" is the same model family or a derivative of it.",
                                terms(lid).name,
                                i.label,
                                other.label
                            ),
                        )
                        .with("license", terms(lid).name)
                        .with("input", i.label)
                        .with("other", other.label));
                    }
                }
            }
        }
    }

    let mut conflicts = forbidden.clone();
    conflicts.extend(confirm.iter().cloned());
    let mut parts: Vec<Verdict> = per_input.iter().map(|i| i.verdict.clone()).collect();
    if !forbidden.is_empty() {
        parts.push(Verdict::Forbidden { reasons: forbidden });
    }
    if !confirm.is_empty() {
        parts.push(Verdict::RequiresConfirmation { reasons: confirm, conditions: vec![] });
    }
    Ok(Combined {
        operation: op,
        context: ctx,
        matrix_version: MATRIX_VERSION.to_string(),
        verdict: combine(parts),
        inputs: per_input,
        conflicts,
    })
}

/// Licenses whose material may be folded into a share-alike adaptation: they impose no
/// obligation beyond attribution/notices that the share-alike license itself keeps.
fn share_alike_donor(id: LicenseId) -> bool {
    terms(id).permissive || id == LicenseId::CcBy4
}

fn share_alike_conflicts(inputs: &[CombinationInput<'_>], forbidden: &mut Vec<Reason>, confirm: &mut Vec<Reason>) {
    let mut sa: Vec<LicenseId> = Vec::new();
    for i in inputs {
        for c in i.identified.candidates() {
            if terms(c).share_alike && !sa.contains(&c) {
                sa.push(c);
            }
        }
    }
    match sa.len() {
        0 => {}
        1 => {
            let s = sa[0];
            for i in inputs {
                let cands = i.identified.candidates();
                if cands.is_empty() {
                    confirm.push(Reason::new(
                        "combination.share_alike_unknown_input",
                        format!(
                            "{} requires the derived model to be shared under {} only; the license of input \"{}\" is unknown, so compatibility cannot be checked.",
                            terms(s).name,
                            terms(s).name,
                            i.label
                        ),
                    )
                    .with("license", terms(s).name)
                    .with("input", i.label));
                    continue;
                }
                for c in cands {
                    if c != s && !share_alike_donor(c) {
                        forbidden.push(Reason::new(
                            "combination.share_alike_incompatible",
                            format!(
                                "{} requires the derived model to be shared under {} without additional restrictions, but input \"{}\" is under {}, whose terms cannot be dropped.",
                                terms(s).name,
                                terms(s).name,
                                i.label,
                                terms(c).name
                            ),
                        )
                        .with("license", terms(s).name)
                        .with("input", i.label)
                        .with("input_license", terms(c).name));
                    }
                }
            }
        }
        _ => {
            let names: Vec<&str> = sa.iter().map(|s| terms(*s).name).collect();
            forbidden.push(Reason::new(
                "combination.share_alike_conflict",
                format!(
                    "Share-alike licenses {} each require the derived model to be shared under themselves; both cannot hold.",
                    names.join(", ")
                ),
            )
            .with("licenses", names.join(", ")));
        }
    }
}

fn prefix_conflicts(per_input: &[InputVerdict], forbidden: &mut Vec<Reason>) {
    let mut prefixes: Vec<String> = Vec::new();
    for i in per_input {
        for c in i.verdict.conditions() {
            if let Condition::DerivativeNamePrefix { prefix } = c
                && !prefixes.iter().any(|p| p == prefix.as_ref())
            {
                prefixes.push(prefix.to_string());
            }
        }
    }
    for (a_idx, a) in prefixes.iter().enumerate() {
        for b in prefixes.iter().skip(a_idx + 1) {
            if !a.starts_with(b.as_str()) && !b.starts_with(a.as_str()) {
                forbidden.push(
                    Reason::new(
                        "combination.name_prefix_conflict",
                        format!("The derived model's name would have to begin with both \"{a}\" and \"{b}\"."),
                    )
                    .with("first", a)
                    .with("second", b),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identify::{LicenseEvidence, identify};
    use Operation::*;

    fn id(tag: &str) -> Identified {
        identify(&LicenseEvidence { tag: Some(tag), ..Default::default() })
    }
    const P: UseContext = UseContext::PERSONAL;
    const COM: UseContext = UseContext { commercial: true, will_distribute: false };
    const DIST: UseContext = UseContext { commercial: false, will_distribute: true };

    fn run(models: &[(&str, &Identified)], op: Operation, ctx: UseContext, acc: &[Acceptance]) -> Combined {
        let hashes: Vec<String> = models.iter().map(|(_, i)| i.license_hash().unwrap_or_default()).collect();
        let inputs: Vec<CombinationInput<'_>> = models
            .iter()
            .zip(&hashes)
            .map(|((label, identified), h)| CombinationInput { label, identified, license_hash: h })
            .collect();
        check_combination(&inputs, op, ctx, acc).unwrap()
    }

    fn agree(i: &Identified) -> Acceptance {
        Acceptance {
            license_hash: i.license_hash().unwrap(),
            operation: LocalUse,
            context: UseContext::default(),
            accepted_at: 0,
            by: "t".into(),
        }
    }

    #[test]
    fn permissive_merge_unites_conditions() {
        let (a, m) = (id("apache-2.0"), id("mit"));
        let c = run(&[("a", &a), ("m", &m)], Merge, P, &[]);
        assert_eq!(c.verdict, Verdict::Allowed);
        let c = run(&[("a", &a), ("m", &m)], Merge, DIST, &[]);
        assert!(c.verdict.is_allowed());
        assert!(c.verdict.conditions().contains(&Condition::MarkModifications));
        assert!(c.verdict.conditions().contains(&Condition::IncludeLicenseText));
        assert!(c.conflicts.is_empty());
        assert_eq!(c.matrix_version, MATRIX_VERSION);
    }

    #[test]
    fn most_restrictive_wins() {
        let (a, l) = (id("apache-2.0"), id("llama3.1"));
        let c = run(&[("a", &a), ("l", &l)], Merge, P, &[]);
        assert!(c.verdict.needs_confirmation(), "Llama agreement not accepted yet");
        let c = run(&[("a", &a), ("l", &l)], Merge, DIST, &[agree(&l)]);
        assert!(c.verdict.is_allowed());
        assert!(c.verdict.conditions().contains(&Condition::DerivativeNamePrefix { prefix: "Llama".into() }));
    }

    #[test]
    fn non_commercial_input_in_commercial_use_is_forbidden_with_explanation() {
        let (a, nc) = (id("apache-2.0"), id("cc-by-nc-4.0"));
        let c = run(&[("a", &a), ("nc", &nc)], Merge, COM, &[]);
        assert!(c.verdict.is_forbidden());
        assert!(
            c.conflicts.iter().any(|r| r.code == "combination.non_commercial_input" && r.message.contains("\"nc\""))
        );
        // Non-commercial, local: allowed with the NC condition.
        let c = run(&[("a", &a), ("nc", &nc)], Merge, P, &[]);
        assert_eq!(c.verdict, Verdict::AllowedWithConditions { conditions: vec![Condition::NonCommercialOnly] });
    }

    #[test]
    fn share_alike_rules() {
        let (sa, nc, by, a, l, nc_sa) = (
            id("cc-by-sa-4.0"),
            id("cc-by-nc-4.0"),
            id("cc-by-4.0"),
            id("apache-2.0"),
            id("llama3.1"),
            id("cc-by-nc-sa-4.0"),
        );
        // SA + permissive donors, distributed: fine, SA condition carried.
        let c = run(&[("sa", &sa), ("by", &by), ("a", &a)], Merge, DIST, &[]);
        assert!(c.verdict.is_allowed(), "{:?}", c.verdict);
        assert!(c.verdict.conditions().iter().any(|x| matches!(x, Condition::ShareAlike { .. })));
        // SA + NC, distributed: SA needs commercial freedom, NC forbids it.
        let c = run(&[("sa", &sa), ("nc", &nc)], Merge, DIST, &[]);
        assert!(c.verdict.is_forbidden());
        assert!(c.conflicts.iter().any(|r| r.code == "combination.share_alike_incompatible"));
        // SA + Llama, distributed: Llama's terms cannot be dropped.
        let c = run(&[("sa", &sa), ("l", &l)], Merge, DIST, &[agree(&l)]);
        assert!(c.verdict.is_forbidden());
        // Two different SA licenses.
        let c = run(&[("sa", &sa), ("ncsa", &nc_sa)], CreateDerivative, DIST, &[]);
        assert!(c.conflicts.iter().any(|r| r.code == "combination.share_alike_conflict"));
        // Kept local: share-alike is not triggered.
        let c = run(&[("sa", &sa), ("nc", &nc)], Merge, P, &[]);
        assert!(c.verdict.is_allowed());
        // Unknown input next to SA: asks.
        let u = id("other");
        let c = run(&[("sa", &sa), ("u", &u)], Merge, DIST, &[]);
        assert!(c.conflicts.iter().any(|r| r.code == "combination.share_alike_unknown_input"));
    }

    #[test]
    fn llama3_merged_with_another_family_asks() {
        let (l3, q) = (id("llama3"), id("apache-2.0"));
        let c = run(&[("l3", &l3), ("q", &q)], Merge, P, &[agree(&l3)]);
        assert!(c.verdict.needs_confirmation());
        assert!(c.conflicts.iter().any(|r| r.code == "combination.no_improving_other_llms"));
        // Two Llama 3 fine-tunes: no conflict.
        let l3b = id("llama3");
        let c = run(&[("l3", &l3), ("l3b", &l3b)], Merge, P, &[agree(&l3)]);
        assert!(c.conflicts.is_empty());
        assert!(c.verdict.is_allowed());
    }

    #[test]
    fn llama3_and_llama31_prefixes_are_compatible() {
        let (l3, l31) = (id("llama3"), id("llama3.1"));
        let c = run(&[("l3", &l3), ("l31", &l31)], RedistributeDerivative, DIST, &[agree(&l3), agree(&l31)]);
        assert!(!c.conflicts.iter().any(|r| r.code == "combination.name_prefix_conflict"));
    }

    #[test]
    fn prefix_conflict_detection() {
        let mk = |p: &str| InputVerdict {
            label: p.into(),
            license: p.into(),
            license_id: None,
            source_url: None,
            license_hash: String::new(),
            verdict: Verdict::AllowedWithConditions {
                conditions: vec![Condition::DerivativeNamePrefix { prefix: p.to_string().into() }],
            },
        };
        let mut f = Vec::new();
        prefix_conflicts(&[mk("Llama"), mk("Llama 3")], &mut f);
        assert!(f.is_empty());
        prefix_conflicts(&[mk("Llama"), mk("Acme")], &mut f);
        assert_eq!(f.len(), 1);
    }

    #[test]
    fn empty_and_oversized_inputs_are_rejected() {
        assert!(check_combination(&[], Merge, P, &[]).is_err());
        let a = id("mit");
        let many = vec![CombinationInput { label: "a", identified: &a, license_hash: "h" }; MAX_INPUTS + 1];
        assert!(check_combination(&many, Merge, P, &[]).is_err());
    }

    #[test]
    fn combined_round_trips_json() {
        let (a, l) = (id("apache-2.0"), id("llama3.1"));
        let c = run(&[("a", &a), ("l", &l)], Merge, DIST, &[agree(&l)]);
        let back: Combined = serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
        assert_eq!(back, c);
    }
}
