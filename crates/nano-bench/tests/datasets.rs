//! The committed quality sets must stay valid: format, unique ids, ≥ 50 tasks per class,
//! both splits and both languages per class, and every expected answer passing its check.

use std::collections::BTreeMap;
use std::path::PathBuf;

fn quality_dir() -> Option<PathBuf> {
    let crate_dir = std::fs::canonicalize(env!("CARGO_MANIFEST_DIR")).ok()?;
    let d = crate_dir.join("../../datasets/quality");
    d.exists().then_some(d)
}

#[test]
fn jafari_mix_is_valid_and_self_consistent() {
    let Some(dir) = quality_dir() else {
        eprintln!("datasets/quality not found; skipping");
        return;
    };
    let ds = nano_bench::dataset::load(&[dir]).expect("load");
    let rep = nano_bench::dataset::validate(&ds);
    assert!(rep.errors.is_empty(), "{:#?}", &rep.errors[..rep.errors.len().min(20)]);
    let mut per: BTreeMap<String, (usize, usize, usize, usize)> = BTreeMap::new();
    for t in &ds.tasks {
        let e = per.entry(t.class.as_str().to_string()).or_default();
        e.0 += 1;
        if t.split == nano_bench::dataset::Split::Dev {
            e.1 += 1;
        }
        if t.lang == nano_core::Language::Ru {
            e.2 += 1;
        } else {
            e.3 += 1;
        }
    }
    assert!(per.len() >= 13, "classes: {:?}", per.keys());
    for (class, (n, dev, ru, en)) in per {
        assert!(n >= 50, "{class}: {n} tasks");
        assert!(dev > 0 && dev < n, "{class}: dev={dev} of {n}");
        assert!(ru > 0 && en > 0, "{class}: ru={ru} en={en}");
    }
}
