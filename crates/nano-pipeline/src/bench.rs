//! Speed and memory of a model as the runtime executes it (ТЗ-3 §20, §27).
//!
//! File size is not RAM and not speed: a `.jng` tensor runs either *native* (repacked into
//! the int4/int8 kernels, stays compressed in RAM) or *decoded* (to bf16/f32 at load). The
//! benchmark therefore reports the runtime representation next to the timings. Peak RSS is
//! only meaningful in a fresh process (the pipeline itself holds calibration data), so the
//! `jno bench` subcommand runs this in its own process.
//!
//! Timings are wall-clock and CPU-time; on a shared machine (TD-040) the per-CPU-second
//! numbers are the comparable ones.

use nano_core::NanoResult;
use nano_runtime::Model;
use nano_runtime::mem::{cpu_seconds, rss};
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Speed {
    pub threads: usize,
    pub prefill_tokens: usize,
    pub prefill_tokens_per_second: f64,
    pub prefill_tokens_per_cpu_second: Option<f64>,
    /// Time to first token: prefill of the prompt + logits of its last position.
    pub ttft_seconds: f64,
    pub decode_tokens: usize,
    pub decode_tokens_per_second: f64,
    pub decode_tokens_per_cpu_second: Option<f64>,
    /// Bytes of weights held by the runtime (resident + all layers).
    pub weight_bytes: u64,
    pub load_seconds: f64,
    pub rss_bytes: Option<u64>,
    pub peak_rss_bytes: Option<u64>,
}

/// Greedy prefill + decode on `prompt` (all layers preloaded first; `load_seconds` covers
/// opening + preloading).
pub fn measure(model: &Model, load_seconds: f64, prompt: &[u32], decode: usize) -> NanoResult<Speed> {
    let t0 = Instant::now();
    model.preload()?;
    let load_seconds = load_seconds + t0.elapsed().as_secs_f64();
    let mut cache = model.new_cache(prompt.len() + decode + 1)?;
    let c0 = cpu_seconds();
    let t = Instant::now();
    let mut logits = model.next_logits(prompt, &mut cache)?;
    let ttft = t.elapsed().as_secs_f64();
    let c1 = cpu_seconds();
    let t = Instant::now();
    for _ in 0..decode {
        let mut best = 0;
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = i;
            }
        }
        logits = model.next_logits(&[best as u32], &mut cache)?;
    }
    let dec = t.elapsed().as_secs_f64();
    let c2 = cpu_seconds();
    let per_cpu = |a: Option<f64>, b: Option<f64>, n: usize| match (a, b) {
        (Some(a), Some(b)) if b > a => Some(n as f64 / (b - a)),
        _ => None,
    };
    let st = model.mem_stats();
    let r = rss();
    Ok(Speed {
        threads: model.exec().threads(),
        prefill_tokens: prompt.len(),
        prefill_tokens_per_second: prompt.len() as f64 / ttft.max(1e-9),
        prefill_tokens_per_cpu_second: per_cpu(c0, c1, prompt.len()),
        ttft_seconds: ttft,
        decode_tokens: decode,
        decode_tokens_per_second: decode as f64 / dec.max(1e-9),
        decode_tokens_per_cpu_second: per_cpu(c1, c2, decode),
        weight_bytes: st.resident_bytes + st.all_layers_bytes,
        load_seconds,
        rss_bytes: r.map(|r| r.current_bytes),
        peak_rss_bytes: r.map(|r| r.peak_bytes),
    })
}
