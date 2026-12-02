//! Parity/benchmark helper. Reads JSON lines `{"text": ...}` from stdin and writes
//! `{"ids": [...], "vec": [...]}` per line, so ids and vectors can be compared with the
//! Python reference at scale.
//!
//! `cargo run --release -p nano-specialist --example parity_dump -- <model_dir> < in.jsonl > out.jsonl`

use nano_core::Embedder;
use nano_specialist::StaticEmbedder;
use std::io::{BufRead, Write};
use std::path::PathBuf;

fn main() {
    let dir = std::env::args().nth(1).map(PathBuf::from).or_else(|| StaticEmbedder::resolve_dir(None, None));
    let Some(dir) = dir else {
        eprintln!("usage: parity_dump <model_dir> < in.jsonl");
        std::process::exit(2);
    };
    let emb = StaticEmbedder::load(&dir).unwrap_or_else(|e| {
        eprintln!("load failed: {e}");
        std::process::exit(1);
    });
    eprintln!("loaded {} dim={}", emb.id(), emb.dim());
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("stdin");
        let v: serde_json::Value = serde_json::from_str(&line).expect("json line");
        let text = v["text"].as_str().unwrap_or("");
        let ids = emb.tokenizer().encode(text);
        let vec = emb.embed_one(text);
        writeln!(out, "{}", serde_json::json!({"ids": ids, "vec": vec})).expect("stdout");
    }
}
