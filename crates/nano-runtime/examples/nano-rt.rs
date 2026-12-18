//! `nano-rt` — measurement tool of the Jafari Neural Runtime (perplexity, model comparison,
//! generation, calibration capture, throughput). Wave B's Quality Guard drives it; every
//! subcommand prints a human summary to stderr and, with `--json`, one JSON object to stdout.
//!
//! ```text
//! cargo run --release -p nano-runtime --example nano-rt -- ppl --model DIR --text FILE --max-tokens 20000 --ctx 512
//! cargo run --release -p nano-runtime --example nano-rt -- compare --ref DIR --test DIR --test-weights q4g64 --text FILE
//! cargo run --release -p nano-runtime --example nano-rt -- generate --model DIR --prompt "The capital of France is"
//! cargo run --release -p nano-runtime --example nano-rt -- calibrate --model DIR --text FILE --out calib.safetensors
//! cargo run --release -p nano-runtime --example nano-rt -- bench --model DIR --threads 4 --weights bf16
//! ```

use clap::{Args, Parser, Subcommand};
use nano_core::{NanoError, NanoResult};
use nano_runtime::eval::{Calibrator, calibrate, compare, perplexity};
use nano_runtime::jng::JngRunOptions;
use nano_runtime::{
    GenParams, LayerPolicy, LoadOptions, Model, SamplingParams, Session, TextStream, Tokenizer, WeightMode, mem,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Largest text file read for evaluation.
const MAX_TEXT_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Parser)]
#[command(name = "nano-rt", about = "Jafari Neural Runtime measurements")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone)]
struct RunOpts {
    /// Weight storage: auto (bf16 stays bf16, f32 stays f32) | f32 | bf16 | q8[gN] | q4[gN].
    #[arg(long, default_value = "auto")]
    weights: String,
    /// Worker threads (0 = physical cores, `nano_kernels::default_threads`).
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Kernel path: auto | avx2 | neon | scalar.
    #[arg(long, default_value = "auto")]
    isa: String,
    /// Byte budget for decoder layers in MiB (resident + decodes in flight).
    #[arg(long)]
    budget_mb: Option<u64>,
    /// Residency policy under the budget: pinned (pinned set + streaming window) | lru.
    #[arg(long, default_value = "pinned")]
    policy: String,
    /// Streaming slots filled ahead by the prefetch worker (0 = no prefetch).
    #[arg(long, default_value_t = 1)]
    prefetch: usize,
    /// `.jng` models: decode VQ tensors instead of running them on the lookup-table kernel.
    #[arg(long)]
    no_native_vq: bool,
    /// Also quantize embeddings / lm_head when --weights is q8/q4.
    #[arg(long)]
    quantize_embeddings: bool,
}

impl RunOpts {
    /// A Hugging Face directory, or a `.jng` file (native repack + VQ, `--weights` = format
    /// of decoded tensors).
    fn load(&self, dir: &Path) -> NanoResult<Model> {
        let weights = WeightMode::parse(&self.weights)?;
        let policy = LayerPolicy::parse(&self.policy)?;
        let budget = self.budget_mb.map(|m| m * 1024 * 1024);
        let isa = nano_kernels::Isa::parse(&self.isa)?;
        let t = Instant::now();
        let m = if dir.extension().is_some_and(|e| e == "jng") {
            let jo = JngRunOptions {
                native_vq: !self.no_native_vq,
                decoded: weights,
                threads: self.threads,
                isa: Some(isa),
                layer_budget_bytes: budget,
                layer_policy: policy,
                prefetch_layers: self.prefetch,
                ..JngRunOptions::default()
            };
            let (m, r) = nano_runtime::jng::open(dir, &jo)?;
            eprintln!(
                "jng: {} native / {} decoded tensors, {} MiB weights at run time",
                r.native_tensors,
                r.decoded_tensors,
                r.runtime_weight_bytes >> 20
            );
            m
        } else {
            let opts = LoadOptions {
                weights,
                embeddings: self.quantize_embeddings.then_some(weights),
                layer_budget_bytes: budget,
                layer_policy: policy,
                prefetch_layers: self.prefetch,
                threads: self.threads,
                isa: Some(isa),
                native: None,
            };
            Model::open_dir(dir, &opts)?
        };
        eprintln!(
            "loaded {} ({:?}, {} layers) weights={} threads={} isa={} in {:.2}s",
            dir.display(),
            m.config().arch,
            m.config().layers,
            weights.name(),
            m.exec().threads(),
            m.exec().isa().name(),
            t.elapsed().as_secs_f64()
        );
        Ok(m)
    }
}

#[derive(Args, Clone)]
struct TextOpts {
    /// UTF-8 text file to evaluate on.
    #[arg(long)]
    text: PathBuf,
    /// Use only the first N tokens of the text.
    #[arg(long)]
    max_tokens: Option<usize>,
    /// Use only the first N bytes of the text (same text for models with different tokenizers).
    #[arg(long)]
    max_bytes: Option<usize>,
    #[arg(long, default_value_t = 512)]
    ctx: usize,
    /// Window stride (default: ctx = disjoint windows).
    #[arg(long)]
    stride: Option<usize>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Perplexity on a text file.
    Ppl {
        #[arg(long)]
        model: PathBuf,
        #[command(flatten)]
        text: TextOpts,
        #[command(flatten)]
        run: RunOpts,
        #[arg(long)]
        json: bool,
    },
    /// Logits KL / top-k agreement / per-layer error of a test model against a reference.
    Compare {
        #[arg(long = "ref")]
        reference: PathBuf,
        /// Test model directory (default: the reference, e.g. with other --test-weights).
        #[arg(long)]
        test: Option<PathBuf>,
        #[arg(long, default_value = "auto")]
        ref_weights: String,
        #[arg(long, default_value = "auto")]
        test_weights: String,
        /// Also compare the residual stream after every layer.
        #[arg(long)]
        layers: bool,
        #[command(flatten)]
        text: TextOpts,
        #[arg(long, default_value_t = 0)]
        threads: usize,
        #[arg(long)]
        json: bool,
    },
    /// Generate a continuation (streams text to stdout).
    Generate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 48)]
        max_new: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0)]
        top_k: usize,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value_t = 2048)]
        context: usize,
        #[command(flatten)]
        run: RunOpts,
        #[arg(long)]
        json: bool,
    },
    /// Capture `<weight>.importance` (and `.hessian` for selected layers) as safetensors.
    Calibrate {
        #[arg(long)]
        model: PathBuf,
        #[command(flatten)]
        text: TextOpts,
        #[arg(long)]
        out: PathBuf,
        /// Decoder layers whose full XᵀX/n is captured, e.g. `0,11,23`.
        #[arg(long, value_delimiter = ',')]
        hessian_layers: Vec<usize>,
        #[command(flatten)]
        run: RunOpts,
        #[arg(long)]
        json: bool,
    },
    /// Dump the token ids of a prompt and the logits of its last position (JSON on stdout),
    /// for comparison with an external reference implementation.
    Logits {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[command(flatten)]
        run: RunOpts,
    },
    /// Prefill and decode throughput.
    Bench {
        #[arg(long)]
        model: PathBuf,
        /// Prompt tokens for the prefill measurement.
        #[arg(long, default_value_t = 128)]
        prefill: usize,
        /// Tokens decoded one at a time after the prefill.
        #[arg(long, default_value_t = 32)]
        decode: usize,
        #[command(flatten)]
        run: RunOpts,
        #[arg(long)]
        json: bool,
    },
}

fn read_tokens(tok: &Tokenizer, t: &TextOpts) -> NanoResult<Vec<u32>> {
    let len = std::fs::metadata(&t.text)?.len();
    if len > MAX_TEXT_BYTES {
        return Err(NanoError::ResourceExhausted(format!("{}: {len} bytes", t.text.display())));
    }
    let mut text = std::fs::read_to_string(&t.text)?;
    if let Some(b) = t.max_bytes {
        let mut cut = b.min(text.len());
        while !text.is_char_boundary(cut) {
            cut -= 1;
        }
        text.truncate(cut);
    }
    // Tokenize a generous prefix first (≈ 4 bytes per token for English) to keep runs short.
    let mut ids = match t.max_tokens {
        Some(n) => {
            let mut cut = (n * 8).min(text.len());
            while !text.is_char_boundary(cut) {
                cut += 1;
            }
            let ids = tok.encode(&text[..cut], false)?;
            if ids.len() > n { ids } else { tok.encode(&text, false)? }
        }
        None => tok.encode(&text, false)?,
    };
    if let Some(n) = t.max_tokens {
        ids.truncate(n);
    }
    Ok(ids)
}

fn progress(label: &'static str) -> impl FnMut(usize, usize) {
    let started = Instant::now();
    move |done, total| {
        if done == total || done % 4 == 0 {
            eprint!("\r{label}: window {done}/{total} ({:.0}s)", started.elapsed().as_secs_f64());
            if done == total {
                eprintln!();
            }
        }
    }
}

fn rss_json() -> serde_json::Value {
    mem::rss().map_or(serde_json::Value::Null, |r| json!(r))
}

fn emit(json_out: bool, v: serde_json::Value) {
    if json_out {
        println!("{v}");
    }
}

fn main() {
    if let Err(e) = run(Cli::parse()) {
        eprintln!("error: {e}");
        std::process::exit(e.exit_code());
    }
}

fn run(cli: Cli) -> NanoResult<()> {
    match cli.cmd {
        Cmd::Ppl { model, text, run, json: j } => {
            let tok = Tokenizer::from_path(&model)?;
            let ids = read_tokens(&tok, &text)?;
            let m = run.load(&model)?;
            let r = perplexity(&m, &ids, text.ctx, text.stride.unwrap_or(text.ctx), &mut progress("ppl"))?;
            let rss = mem::rss();
            // Tokenizer-independent view: bits per UTF-8 byte of the scored text. The bytes of
            // unscored tokens (first token of each window) are excluded proportionally.
            let bytes = tok.decode(&ids, false)?.len() as f64;
            let scored_bytes = bytes * r.tokens_evaluated as f64 / ids.len() as f64;
            let bpb = r.nll_sum / std::f64::consts::LN_2 / scored_bytes;
            eprintln!("bits per byte {bpb:.4} ({bytes} bytes, {:.3} bytes/token)", bytes / ids.len() as f64);
            eprintln!(
                "ppl {:.4}  (mean NLL {:.5} over {} tokens, ctx {} stride {}, {:.1} tok/s, {:.1}s, peak RSS {} MiB)",
                r.ppl,
                r.mean_nll,
                r.tokens_evaluated,
                r.ctx,
                r.stride,
                r.tokens_per_second,
                r.seconds,
                rss.map_or(0, |r| r.peak_bytes >> 20)
            );
            emit(
                j,
                json!({"model": model, "weights": run.weights, "threads": m.exec().threads(), "report": r, "mem": json!(m.mem_stats()), "rss": rss_json()}),
            );
        }
        Cmd::Compare { reference, test, ref_weights, test_weights, layers, text, threads, json: j } => {
            let test = test.unwrap_or_else(|| reference.clone());
            let tok = Tokenizer::from_path(&reference)?;
            let ids = read_tokens(&tok, &text)?;
            let ro = RunOpts {
                weights: ref_weights,
                threads,
                isa: "auto".into(),
                budget_mb: None,
                policy: "pinned".into(),
                prefetch: 1,
                no_native_vq: false,
                quantize_embeddings: false,
            };
            let to = RunOpts { weights: test_weights, ..ro.clone() };
            let rm = ro.load(&reference)?;
            let tm = to.load(&test)?;
            let r =
                compare(&rm, &tm, &ids, text.ctx, text.stride.unwrap_or(text.ctx), layers, &mut progress("compare"))?;
            eprintln!(
                "KL {:.6} (max {:.4})  top-1 {:.4}  top-5 {:.4}  ppl ref {:.4} test {:.4}  over {} tokens in {:.1}s",
                r.mean_kl,
                r.max_kl,
                r.top1_agreement,
                r.top5_overlap,
                r.ref_ppl,
                r.test_ppl,
                r.tokens_evaluated,
                r.seconds
            );
            for l in &r.layers {
                eprintln!(
                    "  layer {:>3}: rel err {:.5}  1-cos {:.6}",
                    l.layer, l.relative_error, l.mean_cosine_distance
                );
            }
            emit(
                j,
                json!({"ref": reference, "test": test, "ref_weights": ro.weights, "test_weights": to.weights, "report": r, "rss": rss_json()}),
            );
        }
        Cmd::Generate { model, prompt, max_new, temperature, top_k, top_p, seed, context, run, json: j } => {
            let tok = Tokenizer::from_path(&model)?;
            let m = run.load(&model)?;
            // Decode all layers before timing, so prefill speed excludes first-use loading.
            m.preload()?;
            let ids = tok.encode(&prompt, true)?;
            let mut stop = m.config().eos.clone();
            for s in ["<|endoftext|>", "<|im_end|>", "<|end_of_text|>"] {
                stop.extend(tok.token_to_id(s));
            }
            let params = GenParams {
                max_new_tokens: max_new,
                stop_tokens: stop,
                sampling: SamplingParams { temperature, top_k, top_p, seed },
            };
            let mut sess = Session::new(&m, context)?;
            let mut stream = TextStream::new();
            let mut text = String::new();
            print!("{prompt}");
            let out = sess.generate(&ids, &params, |t| {
                if let Some(d) = stream.push(&tok, t)? {
                    if !j {
                        print!("{d}");
                        let _ = std::io::stdout().flush();
                    }
                    text.push_str(&d);
                }
                Ok(true)
            })?;
            println!();
            let prefill_tps = out.prefill_tokens as f64 / out.prefill_seconds.max(1e-9);
            let decode_tps = out.decode_tokens as f64 / out.decode_seconds.max(1e-9);
            eprintln!(
                "prompt {} tokens: prefill {:.1} tok/s; {} generated, decode {:.1} tok/s; stop {:?}",
                out.prefill_tokens,
                prefill_tps,
                out.tokens.len(),
                decode_tps,
                out.stop
            );
            emit(
                j,
                json!({"prompt": prompt, "completion": text, "tokens": out.tokens, "stop": format!("{:?}", out.stop),
                "prefill_tokens_per_second": prefill_tps, "decode_tokens_per_second": decode_tps, "rss": rss_json()}),
            );
        }
        Cmd::Calibrate { model, text, out, hessian_layers, run, json: j } => {
            let tok = Tokenizer::from_path(&model)?;
            let ids = read_tokens(&tok, &text)?;
            let m = run.load(&model)?;
            let mut cal = Calibrator::new(hessian_layers.iter().copied());
            let r = calibrate(&m, &ids, text.ctx, &mut cal, &mut progress("calibrate"))?;
            let mut meta = BTreeMap::new();
            meta.insert("model".into(), model.display().to_string());
            meta.insert("text".into(), text.text.display().to_string());
            meta.insert("ctx".into(), text.ctx.to_string());
            meta.insert("weights".into(), run.weights.clone());
            meta.insert(
                "hessian_layers".into(),
                hessian_layers.iter().map(ToString::to_string).collect::<Vec<_>>().join(","),
            );
            cal.save(&out, meta)?;
            eprintln!(
                "calibration: {} tokens, {} importance vectors, {} Hessians → {} ({:.1}s)",
                r.tokens,
                r.tensors,
                r.hessian_tensors,
                out.display(),
                r.seconds
            );
            emit(j, json!({"model": model, "out": out, "report": r, "rss": rss_json()}));
        }
        Cmd::Logits { model, prompt, run } => {
            let tok = Tokenizer::from_path(&model)?;
            let ids = tok.encode(&prompt, false)?;
            let m = run.load(&model)?;
            let mut cache = m.new_cache(ids.len().max(1))?;
            let logits = m.next_logits(&ids, &mut cache)?;
            let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (id, v) in top.iter().take(5) {
                eprintln!("  {id:>7} {v:>9.4} {:?}", tok.decode(&[*id as u32], false)?);
            }
            println!("{}", json!({"ids": ids, "last_logits": logits}));
        }
        Cmd::Bench { model, prefill, decode, run, json: j } => {
            let m = run.load(&model)?;
            let t = Instant::now();
            m.preload()?;
            let load_s = t.elapsed().as_secs_f64();
            // Deterministic pseudo-text: ids spread over the vocabulary (throughput does not
            // depend on token values).
            let vocab = m.config().vocab as u64;
            let ids: Vec<u32> = (0..prefill as u64).map(|i| ((i * 7919 + 13) % vocab) as u32).collect();
            let mut cache = m.new_cache(prefill + decode + 1)?;
            let cpu0 = mem::cpu_seconds();
            let t = Instant::now();
            let mut logits = m.next_logits(&ids, &mut cache)?;
            let prefill_s = t.elapsed().as_secs_f64();
            let cpu1 = mem::cpu_seconds();
            let mut sampler = nano_runtime::Sampler::new(SamplingParams::default())?;
            let t = Instant::now();
            for _ in 0..decode {
                let next = sampler.sample(&logits)?;
                logits = m.next_logits(&[next], &mut cache)?;
            }
            let decode_s = t.elapsed().as_secs_f64();
            let cpu2 = mem::cpu_seconds();
            let per_cpu = |a: Option<f64>, b: Option<f64>, n: usize| match (a, b) {
                (Some(a), Some(b)) if b > a => Some(n as f64 / (b - a)),
                _ => None,
            };
            let (p_cpu, d_cpu) = (per_cpu(cpu0, cpu1, prefill), per_cpu(cpu1, cpu2, decode));
            let st = m.mem_stats();
            let (ptps, dtps) = (prefill as f64 / prefill_s, decode as f64 / decode_s.max(1e-9));
            eprintln!(
                "prefill {prefill} tok: {ptps:.1} tok/s ({:.1} tok/CPU·s) | decode {decode} tok: {dtps:.2} tok/s ({:.2} tok/CPU·s) | weights {} MiB resident + {} MiB layers (decode {:.2}s, {} loads, {} evictions) | peak RSS {} MiB",
                p_cpu.unwrap_or(f64::NAN),
                d_cpu.unwrap_or(f64::NAN),
                st.resident_bytes >> 20,
                st.all_layers_bytes >> 20,
                st.decode_seconds,
                st.layer_loads,
                st.layer_evictions,
                mem::rss().map_or(0, |r| r.peak_bytes >> 20)
            );
            emit(
                j,
                json!({"model": model, "weights": run.weights, "threads": m.exec().threads(), "isa": m.exec().isa().name(),
                "prefill_tokens": prefill, "prefill_tokens_per_second": ptps, "decode_tokens": decode,
                "decode_tokens_per_second": dtps, "prefill_tokens_per_cpu_second": p_cpu,
                "decode_tokens_per_cpu_second": d_cpu, "load_average": std::fs::read_to_string("/proc/loadavg").ok(), "preload_seconds": load_s, "mem": json!(m.mem_stats()), "rss": rss_json()}),
            );
        }
    }
    Ok(())
}
