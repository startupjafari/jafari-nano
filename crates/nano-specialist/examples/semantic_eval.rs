//! Coverage and precision of the semantic specialist on Jafari Mix **dev** tasks.
//!
//! `cargo run --release -p nano-specialist --example semantic_eval -- <embedder dir> <class.jsonl>... [--half A|B] [--verbose]`
//!
//! Only `split == "dev"` lines are read (`--split probe` reads `semantic_probe.jsonl`, our own
//! real-user formulations; `expected: null` there means the specialist must refuse). Half A =
//! even task numbers (tuning), B = odd (checking). The `choice` check is approximated by a
//! case-insensitive prefix match.

use nano_specialist::StaticEmbedder;
use nano_specialist::semantic::{SemanticModel, Task};
use std::sync::Arc;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = std::path::PathBuf::from(&args[0]);
    let half = args.iter().position(|a| a == "--half").and_then(|i| args.get(i + 1)).cloned();
    let verbose = args.iter().any(|a| a == "--verbose");
    let split = args.iter().position(|a| a == "--split").and_then(|i| args.get(i + 1)).cloned().unwrap_or("dev".into());
    let files: Vec<&String> = args[1..].iter().filter(|a| a.ends_with(".jsonl")).collect();
    let model = SemanticModel::new(Arc::new(StaticEmbedder::load(&dir).expect("embedder")));
    let t0 = std::time::Instant::now();
    let mut calls = 0usize;
    for f in files {
        let (mut n, mut covered, mut correct) = (0, 0, 0);
        for line in std::fs::read_to_string(f).expect("read").lines() {
            let v: serde_json::Value = serde_json::from_str(line).expect("json");
            if v["split"] != split.as_str() {
                continue;
            }
            let id = v["id"].as_str().unwrap_or("");
            let num: u32 = id.rsplit('-').next().and_then(|s| s.parse().ok()).unwrap_or(0);
            match half.as_deref() {
                Some("A") if !num.is_multiple_of(2) => continue,
                Some("B") if num.is_multiple_of(2) => continue,
                _ => {}
            }
            let task = Task::from_class(v["class"].as_str().unwrap_or("")).expect("classify/similarity file");
            let input = v["input"].as_str().unwrap_or("");
            // `null`: the specialist must refuse.
            let expected = v["expected"].as_str().map(str::to_lowercase).unwrap_or_else(|| "\u{0}refuse".into());
            n += 1;
            calls += 1;
            match model.answer(task, input) {
                Ok(d) => {
                    covered += 1;
                    let a = d.answer.to_lowercase();
                    let ok = a == expected
                        || (a.starts_with(&expected)
                            && !a[expected.len()..].chars().next().is_some_and(char::is_alphanumeric));
                    correct += ok as u32;
                    if verbose || !ok {
                        println!(
                            "{} {id} expected={expected} got={:?} ({})",
                            if ok { "ok " } else { "BAD" },
                            d.answer,
                            d.reason
                        );
                    }
                }
                Err(why) => {
                    if verbose {
                        println!("--  {id} {why}");
                    }
                }
            }
        }
        println!("{f}: n={n} covered={covered} correct={correct}");
    }
    println!("{calls} requests in {:.1} ms", t0.elapsed().as_secs_f64() * 1000.0);
}
