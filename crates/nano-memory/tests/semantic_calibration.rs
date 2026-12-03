//! Semantic-cache calibration on the trap set (`datasets/cache/`), as regression tests.
//!
//! - Structural traps (numbers, dates, units, negation, language, relative time, personal
//!   data) must be refused by the guards alone, whatever the embedder. On the holdout
//!   split two known leaks remain (see `KNOWN_TEST_LEAKS`).
//! - With the deterministic lexical embedder the guards must remove ≥ 90 % of the false
//!   hits that similarity alone would serve.
//!
//! The exit criterion with the real static embedder is `tests/static_calibration.rs`
//! (feature `calibration`); the full report:
//! `cargo run -p nano-memory --release --features calibration --example calibrate_semantic`.

use nano_memory::LexicalEmbedder;
use nano_memory::calibration::{
    Criterion, LabeledPair, PairLabel, calibrate, default_thresholds, load_pairs, score_pairs,
};
use std::path::PathBuf;

fn split(name: &str) -> Vec<LabeledPair> {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../datasets/cache").join(format!("traps.{name}.jsonl"));
    load_pairs(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn trap_set_is_large_enough_for_the_bound() {
    for name in ["dev", "test"] {
        let pairs = split(name);
        let traps = pairs.iter().filter(|p| p.label == PairLabel::Trap).count();
        // 0 false hits out of n traps gives a 95 % upper bound ≤ 1 % only for n ≥ 368.
        assert!(traps >= 368, "{name}: {traps} traps");
        assert!(pairs.iter().any(|p| p.label == PairLabel::Paraphrase));
        assert!(pairs.iter().all(|p| p.split == name));
    }
    let dev_seeds: std::collections::BTreeSet<String> = split("dev").into_iter().map(|p| p.seed).collect();
    assert!(split("test").iter().all(|p| !dev_seeds.contains(&p.seed)), "splits share a seed");
}

/// Holdout pairs that pass the guards although structural, found at the single holdout
/// evaluation and deliberately not fixed (fixing guards on holdout findings would turn the
/// holdout into dev data): the ordinal "second" ("What is the second language of Brazil?")
/// collides with the time unit and is not read as a number. Both are below the calibrated
/// threshold (no false hit). Fix together with a fresh holdout (PHASE-8.md, open issues).
const KNOWN_TEST_LEAKS: usize = 2;

#[test]
fn structural_traps_are_refused_by_guards_alone() {
    const STRUCTURAL: &[&str] = &["number", "date", "unit", "negation", "language", "relative_time", "personal"];
    let emb = LexicalEmbedder::default();
    for name in ["dev", "test"] {
        let pairs = split(name);
        let scores = score_pairs(&pairs, &emb).unwrap();
        let leaked: Vec<&LabeledPair> = pairs
            .iter()
            .zip(&scores)
            .filter(|(p, s)| STRUCTURAL.contains(&p.category.as_str()) && s.guards.is_ok())
            .map(|(p, _)| p)
            .collect();
        for p in &leaked {
            eprintln!("{name}: [{}] {:?} -> {:?}", p.category, p.stored, p.query);
        }
        let allowed = if name == "test" { KNOWN_TEST_LEAKS } else { 0 };
        assert!(leaked.len() <= allowed, "{name}: {} structural traps pass the guards", leaked.len());
    }
}

#[test]
fn guards_remove_most_similarity_false_hits() {
    let report = calibrate(
        &split("dev"),
        &split("test"),
        &LexicalEmbedder::default(),
        &default_thresholds(),
        Criterion::default(),
    )
    .unwrap();
    println!("{}", report.render());
    let row = report.test.as_ref().expect("a dev threshold exists");
    assert!(row.false_hits_without_guards >= 10 * row.false_hits.max(1), "{row:?}");
}
