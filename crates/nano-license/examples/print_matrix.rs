//! Print the permission matrix as a Markdown table (used for docs/platform/nano-license.md).
//!
//! `cargo run -p nano-license --example print_matrix`
//!
//! Cells show the verdict for a personal, non-distributing context *after* the license
//! agreement (if any) was accepted: `A` allowed, `C` allowed with conditions,
//! `?` needs confirmation, `X` forbidden.

use nano_license::{
    Acceptance, Confidence, Identification, Identified, MATRIX_VERSION, Operation, UseContext, Verdict, all_terms,
    check,
};

fn cell(v: &Verdict) -> &'static str {
    match v {
        Verdict::Allowed => "A",
        Verdict::AllowedWithConditions { .. } => "C",
        Verdict::RequiresConfirmation { .. } => "?",
        Verdict::Forbidden { .. } => "X",
    }
}

fn main() {
    println!("Matrix {MATRIX_VERSION}\n");
    let header: Vec<&str> = Operation::ALL.iter().map(|o| o.key()).collect();
    println!("| License | agreement | {} |", header.join(" | "));
    println!("|---|---|{}", "---|".repeat(header.len()));
    for t in all_terms() {
        let identified = Identified {
            identification: Identification::Known { license: t.id },
            confidence: Confidence::High,
            signals: vec![],
            text_sha256: None,
        };
        let key = identified.license_hash().unwrap_or_default();
        // The agreement counts as accepted through a decision on *another* operation, so
        // each cell shows the operation's own verdict once the agreement is out of the way.
        let accepted_other = |op: Operation| {
            [Acceptance {
                license_hash: key.clone(),
                operation: if op == Operation::LocalUse { Operation::CommercialUse } else { Operation::LocalUse },
                context: UseContext::PERSONAL,
                accepted_at: 0,
                by: "matrix".into(),
            }]
        };
        let cells: Vec<&str> = Operation::ALL
            .iter()
            .map(|op| cell(&check(&identified, *op, UseContext::PERSONAL, &key, &accepted_other(*op))))
            .collect();
        println!("| {} | {} | {} |", t.name, if t.agreement { "да" } else { "—" }, cells.join(" | "));
    }
}
