//! Semantic-cache calibration on the trap set (`datasets/cache/`, RISKS R-05, Phase 8).
//!
//! Sweeps the cosine threshold on the dev split with the shipped decision rule (similarity
//! AND all guards), picks the lowest threshold whose false-hit rate has a Clopper–Pearson
//! 95 % upper bound ≤ `--max-dev-upper` (default 0.5 %), then evaluates the test split once
//! at that threshold against the exit criterion `--max-upper` (default 1 %).
//!
//! ```text
//! cargo run -p nano-memory --release --example calibrate_semantic -- \
//!     [--embedder static[:<model_dir>] | lexical] [--data datasets/cache] [--max-upper 0.01] \
//!     [--max-dev-upper 0.005] [--json out.json] [--dev-only]
//! ```
//! `--dev-only` sweeps and inspects the dev split without touching the test split.
//! `static` (default) loads the Phase 0 static embedder (`blink-multilingual-64M-int8`,
//! found by `StaticEmbedder::resolve_dir`). Exit code 0 = criterion met, 1 = not met,
//! 2 = usage / missing data.

use nano_core::Embedder;
use nano_memory::LexicalEmbedder;
use nano_memory::calibration::{Criterion, StaticEmbedder, calibrate, default_thresholds, load_pairs};
use std::path::PathBuf;

fn die(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(2);
}

fn main() {
    let mut embedder = "static".to_string();
    let mut data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../datasets/cache");
    let mut crit = Criterion::default();
    let mut json_out: Option<PathBuf> = None;
    let mut dev_only = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| die(&format!("{a} needs a value")));
        match a.as_str() {
            "--embedder" => embedder = val(),
            "--data" => data = PathBuf::from(val()),
            "--max-upper" => crit.max_upper = val().parse().unwrap_or_else(|_| die("--max-upper: a number")),
            "--max-dev-upper" => {
                crit.max_dev_upper = val().parse().unwrap_or_else(|_| die("--max-dev-upper: a number"))
            }
            "--json" => json_out = Some(PathBuf::from(val())),
            "--dev-only" => dev_only = true,
            other => die(&format!("unknown argument {other}")),
        }
    }
    let emb: Box<dyn Embedder> = match embedder.split_once(':') {
        _ if embedder == "lexical" => Box::new(LexicalEmbedder::default()),
        None if embedder == "static" => {
            let dir = StaticEmbedder::resolve_dir(None, None)
                .unwrap_or_else(|| die("static embedder not found; pass --embedder static:<model_dir>"));
            Box::new(StaticEmbedder::load(&dir).unwrap_or_else(|e| die(&format!("{}: {e}", dir.display()))))
        }
        Some(("static", dir)) => {
            Box::new(StaticEmbedder::load(dir.as_ref()).unwrap_or_else(|e| die(&format!("{dir}: {e}"))))
        }
        _ => die("--embedder: static[:<dir>] | lexical"),
    };
    let dev = load_pairs(&data.join("traps.dev.jsonl")).unwrap_or_else(|e| die(&format!("dev split: {e}")));
    let test = if dev_only {
        Vec::new()
    } else {
        load_pairs(&data.join("traps.test.jsonl")).unwrap_or_else(|e| die(&format!("test split: {e}")))
    };
    let report = calibrate(&dev, &test, emb.as_ref(), &default_thresholds(), crit)
        .unwrap_or_else(|e| die(&format!("calibration: {e}")));
    print!("{}", report.render());
    if let Some(path) = json_out {
        let json = serde_json::to_string_pretty(&report).expect("report serializes");
        std::fs::write(&path, json).unwrap_or_else(|e| die(&format!("{}: {e}", path.display())));
    }
    std::process::exit(if report.passes() { 0 } else { 1 });
}
