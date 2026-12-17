//! Public-API walk-through: identify two models from their LICENSE files, ask the user
//! once, merge, generate the NOTICE and record provenance.

use nano_license::{
    Acceptance, CombinationInput, FileRecord, LicenseEvidence, LicenseRecord, Operation, OperationRecord, Provenance,
    Source, UseContext, check, check_combination, identify, notice_text, sha256_hex, to_core_license,
};

const APACHE: &str = include_str!("fixtures/apache-2.0.txt");
const MIT: &str = include_str!("fixtures/mit.txt");
const LLAMA31_HEAD: &str = "LLAMA 3.1 COMMUNITY LICENSE AGREEMENT\nLlama 3.1 Version Release Date: July 23, 2024\n";

#[test]
fn merge_apache_and_llama_then_ship() {
    let apache = identify(&LicenseEvidence { tag: Some("apache-2.0"), text: Some(APACHE), ..Default::default() });
    let llama = identify(&LicenseEvidence { tag: Some("llama3.1"), text: Some(LLAMA31_HEAD), ..Default::default() });
    assert!(!to_core_license(&apache).requires_acceptance);
    assert!(to_core_license(&llama).requires_acceptance);

    let (ha, hl) = (apache.license_hash().unwrap(), llama.license_hash().unwrap());
    assert_eq!(hl, sha256_hex(LLAMA31_HEAD.as_bytes()));
    let ctx = UseContext { commercial: false, will_distribute: true };

    // First run: the Llama agreement must be accepted.
    let inputs = [
        CombinationInput { label: "acme/base-apache", identified: &apache, license_hash: &ha },
        CombinationInput { label: "meta-llama/Llama-3.1-8B", identified: &llama, license_hash: &hl },
    ];
    let first = check_combination(&inputs, Operation::Merge, ctx, &[]).unwrap();
    assert!(first.verdict.needs_confirmation());

    // The user confirms for the Llama input; the decision is stored by the caller.
    let decisions = vec![Acceptance {
        license_hash: hl.clone(),
        operation: Operation::Merge,
        context: ctx,
        accepted_at: 1,
        by: "owner".into(),
    }];
    let second = check_combination(&inputs, Operation::Merge, ctx, &decisions).unwrap();
    assert!(second.verdict.is_allowed(), "{:?}", second.verdict);
    // Same question is not asked again, and the agreement covers other operations too.
    assert!(check(&llama, Operation::Quantize, UseContext::PERSONAL, &hl, &decisions).is_allowed());

    let notice = notice_text("Llama-Acme-Merge", &second).unwrap();
    assert!(notice.contains("Built with Llama"));
    assert!(notice.contains("Apache-2.0"));

    let leaf = |repo: &str, text: &str, ident| Provenance {
        source: Source::Hub { hub: "huggingface".into() },
        repo: Some(repo.into()),
        revision: Some("main".into()),
        files: vec![FileRecord { path: "model.safetensors".into(), sha256: sha256_hex(repo.as_bytes()), size: 1 }],
        license: LicenseRecord::from_identified(ident, Some(text.into())),
        parents: vec![],
        operations: vec![],
    };
    let derived = Provenance {
        source: Source::Derived,
        repo: None,
        revision: None,
        files: vec![],
        license: LicenseRecord { id: None, name: "see NOTICE".into(), spdx: None, sha256: None, text: Some(notice) },
        parents: vec![leaf("acme/base-apache", APACHE, &apache), leaf("meta-llama/Llama-3.1-8B", LLAMA31_HEAD, &llama)],
        operations: vec![OperationRecord {
            kind: Operation::Merge,
            tool_version: "test".into(),
            params_json: serde_json::json!({"method": "linear", "weights": [0.5, 0.5]}),
            at: 2,
        }],
    };
    let back = Provenance::from_json(derived.to_json().unwrap().as_bytes()).unwrap();
    assert_eq!(back, derived);
    assert_eq!(back.lineage_licenses().len(), 3);
}

#[test]
fn mit_file_with_llama_tag_is_ambiguous_and_asks() {
    let r = identify(&LicenseEvidence { tag: Some("llama3"), text: Some(MIT), ..Default::default() });
    assert_eq!(r.candidates().len(), 2);
    let v = check(&r, Operation::LocalUse, UseContext::PERSONAL, r.text_sha256.as_deref().unwrap(), &[]);
    assert!(v.needs_confirmation());
}
