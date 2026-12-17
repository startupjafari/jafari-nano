//! Every reason the engine produces is localizable: its code has an English template whose
//! `{param}` placeholders are all in `params`, and rendering the template with the params
//! gives exactly the English `message` (so a client catalog keyed by code can reproduce
//! the server text in any language). The table below is the English catalog clients copy.

use nano_core::reason::{ReasonParams, render_template, template_params};
use nano_license::identify::{Confidence, Identification, Identified};
use nano_license::{
    CombinationInput, Condition, LicenseId, Operation, Reason, UseContext, Verdict, check_combination,
    check_derivative_name, evaluate,
};
use std::collections::BTreeSet;

/// code → English template. Fixed reasons: the message itself. `identify.unknown.no_raw`
/// is the variant of `identify.unknown` without the optional `raw` param.
const TEMPLATES: &[(&str, &str)] = &[
    ("identify.low_confidence", "The license was identified as {license} with low confidence; check the license file."),
    (
        "identify.ambiguous",
        "License signals disagree ({licenses}); the most restrictive terms are shown. Check which license applies.",
    ),
    ("identify.unknown", "Unrecognized license \"{raw}\": its terms are unknown; read it before {op}."),
    ("identify.unknown.no_raw", "The license is missing or unknown; its terms are unknown; check before {op}."),
    ("license.agreement", "{license} is an agreement with use restrictions; using the model means accepting it."),
    (
        "combination.non_commercial_input",
        "Input \"{input}\" is under {license} (non-commercial only); the combined result cannot be used commercially.",
    ),
    (
        "combination.no_improving_other_llms",
        "{license} (input \"{input}\") forbids using it to improve any other large language model; confirm that \"{other}\" is the same model family or a derivative of it.",
    ),
    (
        "combination.share_alike_unknown_input",
        "{license} requires the derived model to be shared under {license} only; the license of input \"{input}\" is unknown, so compatibility cannot be checked.",
    ),
    (
        "combination.share_alike_incompatible",
        "{license} requires the derived model to be shared under {license} without additional restrictions, but input \"{input}\" is under {input_license}, whose terms cannot be dropped.",
    ),
    (
        "combination.share_alike_conflict",
        "Share-alike licenses {licenses} each require the derived model to be shared under themselves; both cannot hold.",
    ),
    (
        "combination.name_prefix_conflict",
        "The derived model's name would have to begin with both \"{first}\" and \"{second}\".",
    ),
    ("notice.name_prefix", "The model name \"{name}\" must begin with \"{prefix}\"."),
];

fn template_for(r: &Reason) -> Option<&'static str> {
    let code = r.code.as_ref();
    let variant = (code == "identify.unknown" && !r.params.contains_key("raw")).then_some("identify.unknown.no_raw");
    let key = variant.unwrap_or(code);
    TEMPLATES.iter().find(|(c, _)| *c == key).map(|(_, t)| *t)
}

/// A reason is either fixed (no params, the message is its own template) or rendered
/// from its template exactly.
fn assert_localizable(r: &Reason, seen: &mut BTreeSet<String>) {
    seen.insert(r.code.to_string());
    match template_for(r) {
        Some(t) => {
            let params: ReasonParams = r.params.clone();
            let needed = template_params(t);
            let have: Vec<String> = params.keys().cloned().collect();
            assert_eq!(needed, have, "{}: template params vs reason params", r.code);
            assert!(params.values().all(|v| !v.is_empty()), "{}: empty param in {:?}", r.code, params);
            assert_eq!(render_template(t, &params), r.message, "{}", r.code);
        }
        None => {
            assert!(r.params.is_empty(), "{}: params without a template: {:?}", r.code, r.params);
            assert!(!r.message.contains('{'), "{}: {}", r.code, r.message);
        }
    }
}

fn known(id: LicenseId, confidence: Confidence) -> Identified {
    Identified { identification: Identification::Known { license: id }, confidence, signals: vec![], text_sha256: None }
}

fn all_reasons(v: &Verdict) -> Vec<Reason> {
    v.reasons().to_vec()
}

const CONTEXTS: [UseContext; 4] = [
    UseContext { commercial: false, will_distribute: false },
    UseContext { commercial: true, will_distribute: false },
    UseContext { commercial: false, will_distribute: true },
    UseContext { commercial: true, will_distribute: true },
];

#[test]
fn every_single_model_reason_renders_from_its_template() {
    let mut seen = BTreeSet::new();
    let mut idents: Vec<Identified> = Vec::new();
    for id in LicenseId::ALL {
        idents.push(known(id, Confidence::High));
        idents.push(known(id, Confidence::Low));
    }
    idents.push(Identified {
        identification: Identification::Ambiguous { candidates: vec![LicenseId::Apache2, LicenseId::CcByNc4] },
        confidence: Confidence::Medium,
        signals: vec![],
        text_sha256: None,
    });
    for raw in [Some("my-custom-license".to_string()), None] {
        idents.push(Identified {
            identification: Identification::Unknown { raw },
            confidence: Confidence::Low,
            signals: vec![],
            text_sha256: None,
        });
    }
    for ident in &idents {
        for op in Operation::ALL {
            for ctx in CONTEXTS {
                for r in all_reasons(&evaluate(ident, op, ctx)) {
                    assert_localizable(&r, &mut seen);
                }
            }
        }
    }
    for code in ["identify.low_confidence", "identify.ambiguous", "identify.unknown", "license.agreement"] {
        assert!(seen.contains(code), "scenario sweep never produced {code}: {seen:?}");
    }
}

#[test]
fn every_combination_reason_renders_from_its_template() {
    let mut seen = BTreeSet::new();
    let unknown = Identified {
        identification: Identification::Unknown { raw: None },
        confidence: Confidence::Low,
        signals: vec![],
        text_sha256: None,
    };
    let mut pool: Vec<(String, Identified)> =
        LicenseId::ALL.iter().map(|id| (format!("org/{}", id.key()), known(*id, Confidence::High))).collect();
    pool.push(("org/unknown".into(), unknown));
    // Every pair (and the pair's both orders) under every derivative operation and context.
    for (a_label, a) in &pool {
        for (b_label, b) in &pool {
            if a_label == b_label {
                continue;
            }
            let inputs = [
                CombinationInput { label: a_label, identified: a, license_hash: "" },
                CombinationInput { label: b_label, identified: b, license_hash: "" },
            ];
            for op in [Operation::Merge, Operation::Distill, Operation::RedistributeDerivative] {
                for ctx in CONTEXTS {
                    let c = check_combination(&inputs, op, ctx, &[]).unwrap();
                    for r in c.conflicts.iter().chain(c.verdict.reasons()) {
                        assert_localizable(r, &mut seen);
                    }
                    for i in &c.inputs {
                        for r in i.verdict.reasons() {
                            assert_localizable(r, &mut seen);
                        }
                    }
                }
            }
        }
    }
    for code in [
        "combination.non_commercial_input",
        "combination.no_improving_other_llms",
        "combination.share_alike_incompatible",
        "combination.share_alike_unknown_input",
    ] {
        assert!(seen.contains(code), "scenario sweep never produced {code}: {seen:?}");
    }
    // `combination.name_prefix_conflict` needs two different name prefixes; the matrix has
    // only Llama's, so it cannot be produced here (its template is still in the table).
    // Two share-alike licenses at once.
    let sa = known(LicenseId::CcBySa4, Confidence::High);
    let nc_sa = known(LicenseId::CcByNcSa4, Confidence::High);
    let inputs = [
        CombinationInput { label: "a", identified: &sa, license_hash: "" },
        CombinationInput { label: "b", identified: &nc_sa, license_hash: "" },
    ];
    let c = check_combination(&inputs, Operation::RedistributeDerivative, CONTEXTS[0], &[]).unwrap();
    assert!(c.conflicts.iter().any(|r| r.code == "combination.share_alike_conflict"), "{:?}", c.conflicts);
    for r in &c.conflicts {
        assert_localizable(r, &mut seen);
    }
}

#[test]
fn name_prefix_reason_renders_from_its_template() {
    let v =
        Verdict::AllowedWithConditions { conditions: vec![Condition::DerivativeNamePrefix { prefix: "Llama".into() }] };
    let r = check_derivative_name("my-model", &v).unwrap_err();
    assert_localizable(&r, &mut BTreeSet::new());
    assert_eq!(r.params.get("name").map(String::as_str), Some("my-model"));
}

#[test]
fn reasons_serialize_params_only_when_present() {
    let fixed = serde_json::to_value(Reason::fixed("cc.non_commercial", "text")).unwrap();
    assert!(fixed.get("params").is_none());
    let with = serde_json::to_value(Reason::new("license.agreement", "x".into()).with("license", "Gemma")).unwrap();
    assert_eq!(with["params"]["license"], "Gemma");
    // Records written before `params` existed still load.
    let old: Reason = serde_json::from_str(r#"{"code":"a.b","message":"m"}"#).unwrap();
    assert!(old.params.is_empty());
}
