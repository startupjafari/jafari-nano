//! The committed quality sets must stay valid (Jafari Mix v1, Phase 10): format, unique
//! ids, all 19 task classes with ≥ 60 tasks each, both splits and both languages per class
//! and per split, every expected answer passing its own check, the test split in
//! `jafari-mix/test/` matching its frozen sha256 manifest, and the algo traps split loading.

use nano_bench::dataset::{self, Split};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn datasets_dir() -> Option<PathBuf> {
    let crate_dir = std::fs::canonicalize(env!("CARGO_MANIFEST_DIR")).ok()?;
    let d = crate_dir.join("../../datasets");
    d.join("quality").exists().then_some(d)
}

#[derive(Default, Debug)]
struct Counts {
    n: usize,
    dev: usize,
    test: usize,
    ru_test: usize,
    en_test: usize,
    ru: usize,
    en: usize,
}

#[test]
fn jafari_mix_is_valid_and_self_consistent() {
    let Some(root) = datasets_dir() else {
        eprintln!("datasets/quality not found; skipping");
        return;
    };
    let ds = dataset::load(&[root.join("quality")]).expect("load");
    let rep = dataset::validate(&ds);
    assert!(rep.errors.is_empty(), "{:#?}", &rep.errors[..rep.errors.len().min(20)]);
    let mut per: BTreeMap<String, Counts> = BTreeMap::new();
    for t in &ds.tasks {
        let e = per.entry(t.class.as_str().to_string()).or_default();
        e.n += 1;
        let ru = t.lang == nano_core::Language::Ru;
        if ru {
            e.ru += 1;
        } else {
            e.en += 1;
        }
        match t.split {
            Split::Dev => e.dev += 1,
            Split::Test => {
                e.test += 1;
                if ru {
                    e.ru_test += 1;
                } else {
                    e.en_test += 1;
                }
            }
            Split::Traps => panic!("{}: traps split is reserved for datasets/algo", t.id),
        }
    }
    assert_eq!(per.len(), 19, "classes: {:?}", per.keys());
    for (class, c) in &per {
        assert!(c.n >= 60, "{class}: {} tasks", c.n);
        assert!(c.dev > 0 && c.test >= 25, "{class}: {c:?}");
        assert!(c.ru > 0 && c.en > 0 && c.ru_test > 0 && c.en_test > 0, "{class}: {c:?}");
    }
    // The test split lives only under jafari-mix/test/ (router_eval and other readers of the
    // flat directory see dev only).
    for t in &ds.tasks {
        assert!(t.split == Split::Dev || t.suite == "jafari-mix", "{}", t.id);
    }
    let flat = dataset::load(&[root.join("quality/jafari-mix/arith.jsonl")]).expect("flat");
    assert!(flat.tasks.iter().all(|t| t.split == Split::Dev));
}

#[test]
fn frozen_test_split_matches_manifest() {
    let Some(root) = datasets_dir() else {
        return;
    };
    let r = dataset::verify_manifest(&root.join("quality/jafari-mix/test")).expect("manifest");
    assert!(r.passed(), "test split differs from MANIFEST.sha256 (R-06): {r:?}");
    assert_eq!(r.ok.len(), 19);
}

#[test]
fn algo_sets_load_with_traps_split() {
    let Some(root) = datasets_dir() else {
        return;
    };
    let algo = root.join("algo");
    if !algo.exists() {
        return;
    }
    let ds = dataset::load(&[algo]).expect("algo");
    assert!(ds.tasks.iter().any(|t| t.split == Split::Traps));
    let rep = dataset::validate(&ds);
    assert!(rep.errors.is_empty(), "{:#?}", &rep.errors[..rep.errors.len().min(20)]);
}
