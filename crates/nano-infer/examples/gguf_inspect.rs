//! Print the GGUF metadata summary Nano extracts, for every `.gguf` in a directory.
//! `cargo run -p nano-infer --example gguf_inspect -- <dir-or-file>`

use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let arg = std::env::args().nth(1).map(PathBuf::from).expect("usage: gguf_inspect <dir|file>");
    let mut files: Vec<PathBuf> = if arg.is_dir() {
        std::fs::read_dir(&arg)
            .expect("readable dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
            .collect()
    } else {
        vec![arg]
    };
    files.sort();
    for f in files {
        let t = Instant::now();
        match nano_infer::gguf::read_file(&f) {
            Ok(meta) => {
                let s = meta.summary();
                let lic = nano_infer::license::classify(
                    s.license.as_deref(),
                    s.license_name.as_deref(),
                    s.license_link.as_deref(),
                );
                println!(
                    "{:<38} arch={:<8} quant={:<7} params={:>11} ctx={:<6} layers={:<3} kv/tok={:>7} vocab={:<7} chat={} license={}{} ({:.1} ms, header {} KiB)",
                    f.file_name().unwrap().to_string_lossy(),
                    s.architecture.as_deref().unwrap_or("?"),
                    s.quantization.as_deref().unwrap_or("?"),
                    s.parameters,
                    s.context_length.map_or("?".into(), |c| c.to_string()),
                    s.block_count.map_or("?".into(), |c| c.to_string()),
                    s.kv_bytes_per_token.map_or("?".into(), |c| c.to_string()),
                    s.vocab_size.unwrap_or(0),
                    s.has_chat_template,
                    lic.name,
                    if lic.requires_acceptance { " [acceptance]" } else { "" },
                    t.elapsed().as_secs_f64() * 1000.0,
                    meta.header_bytes / 1024,
                );
                if std::env::var_os("GGUF_KEYS").is_some() {
                    for (k, v) in &meta.metadata {
                        if !k.starts_with("tokenizer.ggml.") && k != "tokenizer.chat_template" {
                            println!("    {k} = {v:?}");
                        }
                    }
                }
            }
            Err(e) => println!("{}: ERROR {e}", f.display()),
        }
    }
}
