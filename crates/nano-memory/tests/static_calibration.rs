//! Phase 8 exit criterion with the real static embedder (`blink-multilingual-64M-int8`):
//! on the holdout split, the semantic cache's false-hit rate at the threshold chosen on
//! dev has a Clopper–Pearson 95 % upper bound ≤ 1 %.
//!
//! Needs the feature `calibration` and the model (not in the repo; Phase 0 put it into
//! `~/.cache/jafari-nano/embedders/`). Without the model the test is skipped with a note.
//!
//! `cargo test -p nano-memory --features calibration --test static_calibration -- --nocapture`

use nano_memory::calibration::{Criterion, StaticEmbedder, calibrate, default_thresholds, load_pairs};
use std::path::PathBuf;

#[test]
fn static_embedder_meets_the_exit_criterion() {
    let Some(dir) = StaticEmbedder::resolve_dir(None, None) else {
        eprintln!("SKIPPED: static embedder model not installed (see crates/nano-specialist)");
        return;
    };
    let emb = StaticEmbedder::load(&dir).unwrap();
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../datasets/cache");
    let dev = load_pairs(&data.join("traps.dev.jsonl")).unwrap();
    let test = load_pairs(&data.join("traps.test.jsonl")).unwrap();
    let report = calibrate(&dev, &test, &emb, &default_thresholds(), Criterion::default()).unwrap();
    println!("{}", report.render());
    assert!(report.passes(), "test false-hit upper bound above 1 %");
}
