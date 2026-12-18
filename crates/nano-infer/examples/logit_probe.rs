//! Teacher-forced logit probe of the Jafari runtime, for comparisons against other engines
//! (llama.cpp, a numpy reference) on exactly the same token ids.
//!
//! ```text
//! # Render an OpenAI chat request (messages + tools) with the tool template and tokenize it.
//! cargo run --release -p nano-infer --example logit_probe -- render REQUEST.json MODEL_DIR OUT_PREFIX
//! # Run ids (JSON array) with a prefill chunk size and print top-k log-probabilities for every
//! # position >= FROM as JSON lines; optional greedy continuation of GREEDY tokens.
//! cargo run --release -p nano-infer --example logit_probe -- run MODEL_DIR IDS.json \
//!     [--chunk 32] [--threads 0] [--isa auto] [--weights auto] [--from N] [--topk 10] \
//!     [--greedy 0] [--dump FILE.f32]
//! ```
//!
//! `--dump` writes the full logits of the printed positions as little-endian f32 rows.

use nano_infer::toolcall::{self, ToolChoice, ToolFormat, ToolSpec, Turn, TurnRole};
use nano_runtime::{LoadOptions, Model, Tokenizer, WeightMode};
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        Some("render") if args.len() == 4 => render(&args[1], &args[2], &args[3]),
        Some("run") if args.len() >= 3 => run(&args[1], &args[2], &args[3..]),
        _ => Err("usage: logit_probe render REQ MODEL OUT | run MODEL IDS [opts]".to_string()),
    };
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn s<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

fn render(req: &str, model: &str, out: &str) -> Result<(), String> {
    let req: Value = serde_json::from_slice(&std::fs::read(req).map_err(s)?).map_err(s)?;
    let dir = Path::new(model);
    let tc: Value = serde_json::from_slice(&std::fs::read(dir.join("tokenizer_config.json")).map_err(s)?).map_err(s)?;
    let format = ToolFormat::detect(tc["chat_template"].as_str());
    let turns: Vec<Turn> = req["messages"]
        .as_array()
        .ok_or("messages")?
        .iter()
        .map(|m| {
            let role = match m["role"].as_str() {
                Some("system") => TurnRole::System,
                Some("assistant") => TurnRole::Assistant,
                Some("tool") => TurnRole::Tool,
                _ => TurnRole::User,
            };
            Turn::new(role, m["content"].as_str().unwrap_or_default())
        })
        .collect();
    let tools: Vec<ToolSpec> = req["tools"]
        .as_array()
        .map(|a| a.iter().map(|t| serde_json::from_value(t["function"].clone())).collect::<Result<_, _>>())
        .transpose()
        .map_err(s)?
        .unwrap_or_default();
    let r = toolcall::render(&format, &turns, &tools, &ToolChoice::Auto, false).map_err(s)?;
    let tok = Tokenizer::from_path(&dir.join("tokenizer.json")).map_err(s)?;
    let ids = tok.encode(&r.prompt, true).map_err(s)?;
    std::fs::write(format!("{out}.txt"), &r.prompt).map_err(s)?;
    std::fs::write(format!("{out}.ids.json"), serde_json::to_vec(&ids).map_err(s)?).map_err(s)?;
    eprintln!("format {} · {} chars · {} tokens", format.name(), r.prompt.len(), ids.len());
    Ok(())
}

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = l.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln() + max;
    l.iter().map(|&v| v as f64 - lse).collect()
}

fn topk(lp: &[f64], k: usize) -> Vec<(u32, f64)> {
    let mut idx: Vec<u32> = (0..lp.len() as u32).collect();
    idx.select_nth_unstable_by(k, |a, b| lp[*b as usize].total_cmp(&lp[*a as usize]));
    idx.truncate(k);
    idx.sort_by(|a, b| lp[*b as usize].total_cmp(&lp[*a as usize]));
    idx.into_iter().map(|i| (i, lp[i as usize])).collect()
}

fn run(model: &str, ids: &str, opts: &[String]) -> Result<(), String> {
    let mut chunk = 32usize;
    let mut threads = 0usize;
    let mut isa = "auto".to_string();
    let mut weights = "auto".to_string();
    let mut from: Option<usize> = None;
    let mut k = 10usize;
    let mut greedy = 0usize;
    let mut dump: Option<String> = None;
    let mut it = opts.iter();
    while let Some(o) = it.next() {
        let v = it.next().ok_or(format!("{o} needs a value"))?;
        match o.as_str() {
            "--chunk" => chunk = v.parse().map_err(s)?,
            "--threads" => threads = v.parse().map_err(s)?,
            "--isa" => isa = v.clone(),
            "--weights" => weights = v.clone(),
            "--from" => from = Some(v.parse().map_err(s)?),
            "--topk" => k = v.parse().map_err(s)?,
            "--greedy" => greedy = v.parse().map_err(s)?,
            "--dump" => dump = Some(v.clone()),
            _ => return Err(format!("unknown option {o}")),
        }
    }
    let ids: Vec<u32> = serde_json::from_slice(&std::fs::read(ids).map_err(s)?).map_err(s)?;
    let dir = Path::new(model);
    let opts = LoadOptions {
        weights: WeightMode::parse(&weights).map_err(s)?,
        threads,
        isa: Some(nano_kernels::Isa::parse(&isa).map_err(s)?),
        ..LoadOptions::default()
    };
    let m = Model::open_dir(dir, &opts).map_err(s)?;
    let tok = Tokenizer::from_path(&dir.join("tokenizer.json")).map_err(s)?;
    let hidden = m.config().hidden;
    let from = from.unwrap_or(ids.len() - 1).min(ids.len() - 1);
    let mut cache = m.new_cache(ids.len() + greedy + 1).map_err(s)?;
    let mut dumpf = dump.map(std::fs::File::create).transpose().map_err(s)?;
    let t0 = std::time::Instant::now();
    let mut out = std::io::stdout().lock();
    let mut last = Vec::new();
    let mut emit = |pos: usize, logits: &[f32], next: Option<u32>, out: &mut dyn Write| -> Result<(), String> {
        if let Some(f) = dumpf.as_mut() {
            let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
            f.write_all(&bytes).map_err(s)?;
        }
        let lp = log_softmax(logits);
        let top = topk(&lp, k);
        let line = json!({
            "pos": pos,
            "next": next,
            "next_lp": next.map(|t| lp[t as usize]),
            "top": top.iter().map(|(i, l)| json!([i, l, tok.decode(&[*i], false).unwrap_or_default()])).collect::<Vec<_>>(),
        });
        writeln!(out, "{line}").map_err(s)
    };
    let mut p0 = 0usize;
    for c in ids.chunks(chunk.max(1)) {
        let h = m.forward(c, &mut cache, None).map_err(s)?;
        let n = c.len();
        let lo = from.max(p0);
        if lo < p0 + n {
            let rows = &h[(lo - p0) * hidden..];
            let logits = m.logits(rows, p0 + n - lo).map_err(s)?;
            let v = m.config().vocab;
            for (r, pos) in (lo..p0 + n).enumerate() {
                emit(pos, &logits[r * v..(r + 1) * v], ids.get(pos + 1).copied(), &mut out)?;
                if pos + 1 == ids.len() {
                    last = logits[r * v..(r + 1) * v].to_vec();
                }
            }
        }
        p0 += n;
    }
    eprintln!("prefill {} tokens in {:.1} s", ids.len(), t0.elapsed().as_secs_f64());
    let mut generated = Vec::new();
    for _ in 0..greedy {
        let next =
            last.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0
                as u32;
        generated.push(next);
        last = m.next_logits(&[next], &mut cache).map_err(s)?;
        emit(p0, &last, None, &mut out)?;
        p0 += 1;
    }
    if greedy > 0 {
        eprintln!("greedy ids {generated:?}");
        eprintln!("greedy text {:?}", tok.decode(&generated, false).map_err(s)?);
    }
    Ok(())
}
