//! NOTICE generation for a derived or redistributed model.
//!
//! The NOTICE is built only from an allowed [`Combined`] result: a refused or unconfirmed
//! operation has no NOTICE, so a caller cannot ship one by accident.

use crate::combination::Combined;
use crate::matrix::MATRIX_VERSION;
use crate::verdict::{Condition, Reason, Verdict};
use nano_core::{NanoError, NanoResult};
use std::fmt::Write as _;

/// Check a derived model's name against every `DerivativeNamePrefix` condition.
pub fn check_derivative_name(name: &str, verdict: &Verdict) -> Result<(), Reason> {
    for c in verdict.conditions() {
        if let Condition::DerivativeNamePrefix { prefix } = c
            && !name.trim_start().starts_with(prefix.as_ref())
        {
            return Err(Reason::new(
                "notice.name_prefix",
                format!("The model name \"{name}\" must begin with \"{prefix}\"."),
            )
            .with("name", name)
            .with("prefix", prefix));
        }
    }
    Ok(())
}

/// The NOTICE text that must ship with `model_name`, produced by `combined.operation`.
///
/// Errors: `PermissionDenied` when the operation is forbidden or still needs confirmation;
/// `InvalidInput` when the name breaks a naming rule.
pub fn notice_text(model_name: &str, combined: &Combined) -> NanoResult<String> {
    match &combined.verdict {
        Verdict::Forbidden { reasons } => {
            return Err(NanoError::PermissionDenied(format!("operation is forbidden: {}", join(reasons))));
        }
        Verdict::RequiresConfirmation { reasons, .. } => {
            return Err(NanoError::PermissionDenied(format!("operation needs confirmation first: {}", join(reasons))));
        }
        _ => {}
    }
    let name = model_name.trim();
    if name.is_empty() {
        return Err(NanoError::InvalidInput("model name is empty".into()));
    }
    check_derivative_name(name, &combined.verdict).map_err(|r| NanoError::InvalidInput(r.message.into_owned()))?;

    let conditions = combined.verdict.conditions();
    let mut out = String::new();
    let _ = writeln!(out, "NOTICE — {name}");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "This model was produced with Jafari Nano (operation: {}) from the following model(s):",
        combined.operation
    );
    for (n, i) in combined.inputs.iter().enumerate() {
        let _ = write!(out, "  {}. {} — license: {}", n + 1, i.label, i.license);
        if let Some(url) = &i.source_url {
            let _ = write!(out, " ({url})");
        }
        let _ = writeln!(out);
    }

    let notices: Vec<&str> = conditions
        .iter()
        .filter_map(|c| match c {
            Condition::NoticeText { text } => Some(text.as_ref()),
            _ => None,
        })
        .collect();
    if !notices.is_empty() {
        let _ = writeln!(out, "\nRequired notices:");
        for t in notices {
            let _ = writeln!(out, "  {t}");
        }
    }

    let attributions: Vec<String> = conditions
        .iter()
        .filter_map(|c| match c {
            Condition::Attribution { phrase, or_phrase: None } => Some(format!("\"{phrase}\"")),
            Condition::Attribution { phrase, or_phrase: Some(alt) } => Some(format!("\"{phrase}\" (or \"{alt}\")")),
            _ => None,
        })
        .collect();
    if !attributions.is_empty() {
        let _ = writeln!(out, "\nAttribution (display prominently with the model and any product using it):");
        for a in attributions {
            let _ = writeln!(out, "  {a}");
        }
    }

    let mut obligations: Vec<String> = Vec::new();
    for c in conditions {
        let line = match c {
            Condition::IncludeLicenseText => {
                "The full text of each license listed above is distributed with this model.".to_string()
            }
            Condition::KeepCopyrightNotices => {
                "All copyright, patent, trademark and attribution notices and NOTICE files of the original models are retained."
                    .to_string()
            }
            Condition::MarkModifications => format!(
                "This model is a modified version of the model(s) above ({}); it is not the original release.",
                combined.operation
            ),
            Condition::AcceptableUsePolicy { url } => format!("Use is subject to the acceptable-use policy at {url}."),
            Condition::PassThroughUseRestrictions => "The use restrictions of the original licenses apply to every recipient and must be passed on to anyone who receives this model.".to_string(),
            Condition::UserCountThreshold { monthly_active_users } => format!(
                "Products or services above {monthly_active_users} monthly active users need a separate license from the original licensor."
            ),
            Condition::RevenueThreshold { annual_usd } => format!(
                "Commercial use is licensed only to entities below USD {annual_usd} annual revenue."
            ),
            Condition::NonCommercialOnly => "This model may be used for non-commercial purposes only.".to_string(),
            Condition::ShareAlike { license } => format!("This model is shared under {license}; derived models must be shared under {license} as well."),
            Condition::NoEndorsement => "The names of the original licensors may not be used to endorse or promote products derived from this model.".to_string(),
            Condition::NoAdditionalRestrictions => "No additional terms or technical measures may restrict recipients' rights under the original licenses.".to_string(),
            Condition::DerivativeNamePrefix { prefix } => format!("Names of distributed models derived from this one must begin with \"{prefix}\"."),
            Condition::Other { text } => text.to_string(),
            Condition::NoticeText { .. } | Condition::Attribution { .. } => continue,
        };
        if !obligations.contains(&line) {
            obligations.push(line);
        }
    }
    if !obligations.is_empty() {
        let _ = writeln!(out, "\nTerms that apply:");
        for o in obligations {
            let _ = writeln!(out, "  - {o}");
        }
    }
    let _ = writeln!(
        out,
        "\nGenerated by the Jafari Nano License Engine (matrix {MATRIX_VERSION}). This file is an engineering aid, not legal advice; the license texts govern."
    );
    Ok(out)
}

fn join(reasons: &[Reason]) -> String {
    reasons.iter().map(|r| r.message.as_ref()).collect::<Vec<_>>().join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::combination::{CombinationInput, check_combination};
    use crate::identify::{Identified, LicenseEvidence, identify};
    use crate::policy::{Acceptance, UseContext};
    use crate::verdict::Operation;

    fn id(tag: &str) -> Identified {
        identify(&LicenseEvidence { tag: Some(tag), ..Default::default() })
    }
    const DIST: UseContext = UseContext { commercial: false, will_distribute: true };

    fn combined(models: &[(&str, &Identified)], op: Operation) -> Combined {
        let hashes: Vec<String> = models.iter().map(|(_, i)| i.license_hash().unwrap()).collect();
        let acc: Vec<Acceptance> = hashes
            .iter()
            .map(|h| Acceptance {
                license_hash: h.clone(),
                operation: Operation::LocalUse,
                context: UseContext::default(),
                accepted_at: 0,
                by: "t".into(),
            })
            .collect();
        let inputs: Vec<CombinationInput<'_>> = models
            .iter()
            .zip(&hashes)
            .map(|((label, identified), h)| CombinationInput { label, identified, license_hash: h })
            .collect();
        check_combination(&inputs, op, DIST, &acc).unwrap()
    }

    #[test]
    fn llama_apache_merge_notice() {
        let (l, a) = (id("llama3.1"), id("apache-2.0"));
        let c = combined(&[("meta-llama/Llama-3.1-8B", &l), ("acme/adapter", &a)], Operation::Merge);
        let err = notice_text("Acme-Merge-8B", &c).unwrap_err();
        assert!(matches!(err, NanoError::InvalidInput(_)), "{err}");
        let text = notice_text("Llama-Acme-Merge-8B", &c).unwrap();
        assert!(text.starts_with("NOTICE — Llama-Acme-Merge-8B"));
        assert!(text.contains("1. meta-llama/Llama-3.1-8B — license: Llama 3.1 Community License"));
        assert!(text.contains("2. acme/adapter — license: Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0)"));
        assert!(text.contains("Llama 3.1 is licensed under the Llama 3.1 Community License"));
        assert!(text.contains("\"Built with Llama\""));
        assert!(text.contains("acceptable-use policy at https://llama.meta.com/llama3_1/use-policy"));
        assert!(text.contains("modified version"));
        assert!(text.contains("not legal advice"));
    }

    #[test]
    fn qwen_attribution_alternative_and_nc() {
        let q = id("qwen-research");
        let c = combined(&[("Qwen/Qwen2.5-3B", &q)], Operation::Quantize);
        let text = notice_text("qwen-3b-q4", &c).unwrap();
        assert!(text.contains("\"Built with Qwen\" (or \"Improved using Qwen\")"));
        assert!(text.contains("non-commercial purposes only"));
    }

    #[test]
    fn forbidden_or_unconfirmed_has_no_notice() {
        let (sa, nc) = (id("cc-by-sa-4.0"), id("cc-by-nc-4.0"));
        let c = combined(&[("sa", &sa), ("nc", &nc)], Operation::Merge);
        assert!(matches!(notice_text("x", &c), Err(NanoError::PermissionDenied(_))));
        let u = id("other");
        let inputs = [CombinationInput { label: "u", identified: &u, license_hash: "k" }];
        let c = check_combination(&inputs, Operation::Quantize, DIST, &[]).unwrap();
        assert!(matches!(notice_text("x", &c), Err(NanoError::PermissionDenied(_))));
    }

    #[test]
    fn check_name_prefix() {
        let v = Verdict::AllowedWithConditions {
            conditions: vec![Condition::DerivativeNamePrefix { prefix: "Llama 3".into() }],
        };
        assert!(check_derivative_name("Llama 3 Acme", &v).is_ok());
        assert!(check_derivative_name("Acme Llama 3", &v).is_err());
        assert!(check_derivative_name("anything", &Verdict::Allowed).is_ok());
    }
}
