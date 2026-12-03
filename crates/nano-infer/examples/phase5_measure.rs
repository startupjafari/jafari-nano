//! Phase 5 smoke measurements of `LlamaServerBackend` (docs/phases/PHASE-5.md).
//!
//! ```text
//! NANO_TEST_LLAMA_DIR=~/.cache/jafari-nano/runtimes/llama-b12859/llama-b12859 \
//! NANO_TEST_MODELS_DIR=~/.cache/jafari-nano/models \
//! cargo run -p nano-infer --release --example phase5_measure -- [model.gguf ...] > out.json
//! ```
//! Env: `MEASURE_REPACK` = `1` | `0` | `both` (default `both`), `MEASURE_REPS` (default 3),
//! `MEASURE_CTX` (default 4096). Settings match Phase 0 Profile B: 2 threads, ctx 4096,
//! 1 slot, `--cache-ram 0`, CPU only. JSON goes to stdout, progress to stderr.
//!
//! Per model and repack mode: llama-bench tg128 (same threads/repack), cold load (model
//! file evicted from the page cache first; `MEASURE_EVICT=0` disables) and warm load,
//! child RSS, decode t/s measured by Nano vs reported by llama-server vs llama-bench,
//! cancellation latency in decode and in prompt processing, restart cost after a kill,
//! and the host load average (runs with loadavg ≥ 2.0 on this 4-vCPU host are `noisy`).

use nano_core::{CancellationToken, GenParams, GenRequest, InferenceBackend, RuntimeLimits};
use nano_infer::llama::InstancePhase;
use nano_infer::testing::{load_avg, real_env, spec_for_file, test_limits};
use nano_infer::{LlamaServerBackend, LlamaServerConfig, proc_stats};
use serde_json::{Value, json};
use std::path::Path;
use std::time::{Duration, Instant};

const NOISY_LOADAVG: f32 = 2.0;

fn median(mut v: Vec<f64>) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

fn max(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::NAN, f64::max)
}

fn raw(prompt: &str, n: u32) -> GenRequest {
    GenRequest {
        messages: Vec::new(),
        prompt: Some(prompt.into()),
        params: GenParams { max_tokens: n, temperature: 0.0, seed: Some(1), ..GenParams::default() },
        json_schema: None,
        cache_prompt: false,
    }
}

fn mib(b: u64) -> f64 {
    b as f64 / 1048576.0
}

/// llama-bench tg128 with the same threads and repack setting (CPU only).
fn bench_tg(llama: &Path, model: &Path, threads: u32, repack: bool, reps: u32) -> Value {
    let out = std::process::Command::new(llama.join("llama-bench"))
        .args(["-m"])
        .arg(model)
        .args(["-t", &threads.to_string(), "-p", "0", "-n", "128", "-r", &reps.to_string(), "-ngl", "0"])
        .args(["--repack", if repack { "1" } else { "0" }, "-o", "json"])
        .env_clear()
        .envs(nano_infer::llama::child_env_allowlist())
        .output();
    let Ok(out) = out else { return json!({"error": "llama-bench did not start"}) };
    let parsed: Value = serde_json::from_slice(&out.stdout).unwrap_or(Value::Null);
    match parsed.as_array().and_then(|a| a.first()) {
        Some(r) => json!({"tg128_avg_ts": r["avg_ts"], "tg128_stddev_ts": r["stddev_ts"], "reps": reps}),
        None => json!({"error": String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("no output")}),
    }
}

/// Drops the model file from the page cache (GNU `dd iflag=nocache count=0`, i.e.
/// `posix_fadvise(DONTNEED)` — no root needed; pages mapped by running processes stay).
fn evict_page_cache(path: &Path) -> bool {
    std::process::Command::new("dd")
        .arg(format!("if={}", path.display()))
        .args(["iflag=nocache", "count=0", "status=none"])
        .status()
        .is_ok_and(|s| s.success())
}

async fn wait_ready(b: &LlamaServerBackend, h: &nano_core::ModelHandle) -> f64 {
    let t = Instant::now();
    while b.instance_phase(h) != Some(InstancePhase::Ready) && t.elapsed() < Duration::from_secs(60) {
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    t.elapsed().as_secs_f64() * 1000.0
}

/// Streams `prompt`, cancels after `after_tokens` tokens or `after_ms`, returns the report.
async fn cancel_once(
    b: &LlamaServerBackend,
    h: &nano_core::ModelHandle,
    prompt: &str,
    after_tokens: Option<usize>,
    after_ms: u64,
) -> Value {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(4096);
    let cancel = CancellationToken::new();
    let c2 = cancel.clone();
    let canceller = tokio::spawn(async move {
        if let Some(n) = after_tokens {
            let mut got = 0;
            while rx.recv().await.is_some() {
                got += 1;
                if got == n {
                    break;
                }
            }
        } else {
            tokio::time::sleep(Duration::from_millis(after_ms)).await;
        }
        let at = Instant::now();
        c2.cancel();
        while rx.recv().await.is_some() {}
        at
    });
    let res = b.generate(h, raw(prompt, 2000), Some(tx), cancel).await;
    let returned = Instant::now();
    let at = canceller.await.expect("canceller");
    let report = b.last_cancel(h);
    let restart_ms = if report.is_some_and(|r| r.killed) { Some(wait_ready(b, h).await) } else { None };
    json!({
        "cancelled": matches!(res, Err(nano_core::NanoError::Cancelled)),
        "generate_returned_ms": returned.duration_since(at).as_secs_f64() * 1000.0,
        "report": report,
        "restart_ms": restart_ms,
    })
}

async fn measure(llama: &Path, model: &Path, repack: bool, reps: u32, ctx: u32) -> Value {
    let spec = spec_for_file(model);
    let limits = RuntimeLimits { no_repack: !repack, context_tokens: ctx, ..test_limits(ctx) };
    let load_before = load_avg();
    eprintln!("== {} repack={repack} (loadavg {load_before:?})", spec.id);

    let bench = bench_tg(llama, model, limits.threads, repack, reps);
    eprintln!("   llama-bench: {bench}");

    let b = LlamaServerBackend::new(LlamaServerConfig::new(llama)).expect("runtime");
    let evicted = std::env::var("MEASURE_EVICT").as_deref() != Ok("0") && evict_page_cache(model);
    let t = Instant::now();
    let h = b.load(&spec, &limits, CancellationToken::new()).await.expect("load");
    let cold_load_ms = t.elapsed().as_secs_f64() * 1000.0;
    let pid = b.instance_pid(&h).expect("pid");
    let after_load = proc_stats::proc_mem(pid).unwrap_or_default();

    // Warm-up (first decode touches the weights).
    let _ = b.generate(&h, raw("Hello", 8), None, CancellationToken::new()).await;

    let mut nano_tps = Vec::new();
    let mut server_tps = Vec::new();
    let mut ttft = Vec::new();
    let mut tokens = Vec::new();
    for _ in 0..reps {
        let (out, timings) = b
            .generate_detailed(&h, raw("1, 2, 3, 4, 5,", 128), None, CancellationToken::new())
            .await
            .expect("generate");
        nano_tps.push(out.stats.decode_tokens_per_s);
        server_tps.push(timings.as_ref().map_or(f64::NAN, |t| t.predicted_per_second));
        ttft.push(out.stats.ttft_ms);
        tokens.push(out.stats.completion_tokens);
    }
    let after_gen = proc_stats::proc_mem(pid).unwrap_or_default();
    let nano = median(nano_tps.clone());
    let server = median(server_tps.clone());
    let bench_ts = bench["tg128_avg_ts"].as_f64().unwrap_or(f64::NAN);
    eprintln!("   decode t/s: nano {nano:.1} | server {server:.1} | bench {bench_ts:.1}");

    let mut decode_cancels = Vec::new();
    for _ in 0..reps {
        decode_cancels.push(cancel_once(&b, &h, "1, 2, 3, 4, 5,", Some(20), 0).await);
    }
    let long: String =
        (0..140).map(|i| format!("The quick brown fox jumps over the lazy dog number {i}. ")).collect::<String>();
    let mut prefill_cancels = Vec::new();
    for _ in 0..reps {
        prefill_cancels.push(cancel_once(&b, &h, &long, None, 300).await);
    }
    let stopped = |v: &[Value]| -> Vec<f64> {
        v.iter().map(|c| c["report"]["stopped_after_ms"].as_f64().unwrap_or(f64::NAN)).collect()
    };
    let (ds, ps) = (stopped(&decode_cancels), stopped(&prefill_cancels));
    let exited =
        |v: &[Value]| -> Vec<f64> { v.iter().filter_map(|c| c["report"]["exited_after_ms"].as_f64()).collect() };
    let exits: Vec<f64> = exited(&decode_cancels).into_iter().chain(exited(&prefill_cancels)).collect();
    eprintln!(
        "   cancel stopped_after_ms: decode max {:.1} | prefill max {:.1} | full exit after kill max {:.1}",
        max(&ds),
        max(&ps),
        max(&exits)
    );

    b.unload(&h).await.expect("unload");
    let t = Instant::now();
    let h = b.load(&spec, &limits, CancellationToken::new()).await.expect("reload");
    let warm_load_ms = t.elapsed().as_secs_f64() * 1000.0;
    let pid2 = b.instance_pid(&h).expect("pid");
    b.unload(&h).await.expect("unload");
    let no_orphans = !proc_stats::is_alive(pid) && {
        let end = Instant::now() + Duration::from_secs(3);
        while proc_stats::is_alive(pid2) && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(10));
        }
        !proc_stats::is_alive(pid2)
    };
    let load_after = load_avg();
    let noisy = load_before.into_iter().chain(load_after).any(|l| l >= NOISY_LOADAVG);
    json!({
        "model": spec.id.as_str(),
        "file_mib": mib(spec.size_bytes.unwrap_or(0)),
        "repack": repack,
        "threads": limits.threads,
        "ctx": ctx,
        "runtime": b.runtime().label(),
        "cold_load_ms": cold_load_ms,
        "warm_load_ms": warm_load_ms,
        "page_cache": if evicted {
            "cold: model file evicted from page cache before load (runtime libraries stay cached); warm: cached"
        } else {
            "not evicted: cold = fresh process with the model file cached"
        },
        "rss_after_load_mib": mib(after_load.rss_bytes),
        "anon_after_load_mib": mib(after_load.rss_anon_bytes),
        "file_after_load_mib": mib(after_load.rss_file_bytes),
        "rss_hwm_after_decode_mib": mib(after_gen.hwm_bytes),
        "decode": {
            "nano_tps_median": nano,
            "server_tps_median": server,
            "bench_tg128_tps": bench_ts,
            "nano_vs_server_pct": (server - nano) / server * 100.0,
            "nano_vs_bench_pct": (bench_ts - nano) / bench_ts * 100.0,
            "nano_tps": nano_tps,
            "server_tps": server_tps,
            "completion_tokens": tokens,
            "ttft_ms_median": median(ttft),
        },
        "bench": bench,
        "cancel_decode": decode_cancels,
        "cancel_prefill": prefill_cancels,
        "cancel_decode_stopped_max_ms": max(&ds),
        "cancel_prefill_stopped_max_ms": max(&ps),
        "cancel_kill_exit_max_ms": max(&exits),
        "backend_stats": b.stats(),
        "no_orphans": no_orphans,
        "loadavg_before": load_before,
        "loadavg_after": load_after,
        "noisy": noisy,
    })
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() {
    let Some((llama, models)) = real_env() else {
        eprintln!("set NANO_TEST_LLAMA_DIR and NANO_TEST_MODELS_DIR");
        std::process::exit(2);
    };
    let mut names: Vec<String> = std::env::args().skip(1).collect();
    if names.is_empty() {
        names = vec!["SmolLM2-135M-Instruct-Q4_K_M.gguf".into(), "Qwen3-0.6B-Q4_K_M.gguf".into()];
    }
    let reps: u32 = std::env::var("MEASURE_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3).max(1);
    let ctx: u32 = std::env::var("MEASURE_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    let modes: Vec<bool> = match std::env::var("MEASURE_REPACK").as_deref() {
        Ok("1") => vec![true],
        Ok("0") => vec![false],
        _ => vec![true, false],
    };
    let mut runs = Vec::new();
    for name in &names {
        let model = models.join(name);
        if !model.is_file() {
            eprintln!("skip {name}: not found");
            continue;
        }
        for &repack in &modes {
            runs.push(measure(&llama, &model, repack, reps, ctx).await);
        }
    }
    println!("{}", serde_json::to_string_pretty(&json!({ "runs": runs })).unwrap_or_default());
}
