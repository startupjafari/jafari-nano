//! `runtime`: llama-bench-style prefill/decode through llama-server, plus the
//! **B-runtime** baseline (`llama-bench` of the same build, model and threads).
//!
//! The prompt is sent as a token array of exactly `pp` tokens (llama-native `/completion`),
//! generation is `tg` tokens with `ignore_eos`, `cache_prompt=false`, temperature 0.
//! Prefill/decode speed come from the server's own timings; TTFT is client side.

use super::{
    CommonOpts, ServerOpts, Session, finish, log_path, model_hint, needs_more, new_result, profile_info, result_path,
};
use crate::error::BenchResultT;
use crate::llama::run_llama_bench;
use crate::sampler;
use crate::schema::{BenchResult, Better, Metric, MetricDef, Status, Suite};
use clap::Args;
use serde_json::json;

#[derive(Debug, Clone, Args)]
pub struct RuntimeOpts {
    #[command(flatten)]
    pub common: CommonOpts,
    #[command(flatten)]
    pub server: ServerOpts,
    /// Prompt tokens per request.
    #[arg(long, default_value_t = 512)]
    pub pp: u32,
    /// Generated tokens per request.
    #[arg(long, default_value_t = 128)]
    pub tg: u32,
    #[arg(long, default_value_t = 5)]
    pub repeats: u32,
    #[arg(long, default_value_t = 10)]
    pub max_repeats: u32,
    /// Skip the llama-bench (B-runtime) part.
    #[arg(long)]
    pub no_llama_bench: bool,
    /// llama-bench `-r`.
    #[arg(long, default_value_t = 5)]
    pub bench_reps: u32,
}

pub async fn run(o: &RuntimeOpts) -> BenchResultT<BenchResult> {
    let mut r = new_result(Suite::Runtime, "runtime.pp_tg", &o.common);
    let path = result_path(&o.common, Suite::Runtime, model_hint(&o.server, &o.common).as_deref());
    let mut sess = match Session::start(&o.server, &o.common, &r.env, &log_path(&path, "server")).await {
        Ok(s) => s,
        Err(e) => {
            r.status = Status::Failed;
            r.error = Some(e.to_string());
            return finish(r, &path);
        }
    };
    r.runtime = Some(sess.runtime.clone());
    r.model = sess.model.clone();
    r.profile = profile_info(&o.common, &r.env, sess.threads, sess.ctx);
    r.repeats.warmup = 1;
    r.repeats.repeats = o.repeats;
    r.repeats.max_repeats = o.max_repeats.max(o.repeats);
    r.repeats.key_metrics = vec!["server.pp_tps".into(), "server.tg_tps".into()];

    let outcome = measure(o, &mut sess, &mut r).await;
    sess.stop();
    if let Err(e) = outcome {
        r.status = Status::Failed;
        r.error = Some(e.to_string());
        return finish(r, &path);
    }

    // B-runtime: llama-bench with the same build, model, threads and repack setting.
    if !o.no_llama_bench
        && let (Some(rt), Some(cfg)) = (sess.runtime_handle.as_ref(), sess.cfg.as_ref())
    {
        match run_llama_bench(rt, &cfg.model, cfg.threads, o.pp, o.tg, o.bench_reps, !cfg.no_repack) {
            Ok((args, rows)) => {
                let thr = o.common.cv_threshold;
                for row in &rows {
                    let key = format!("llama_bench.{}_tps", if row.n_prompt > 0 { "pp" } else { "tg" });
                    let def = if row.n_prompt > 0 { MetricDef::PrefillTps } else { MetricDef::DecodeTps };
                    r.put(&key, Metric::new(def, "tok/s", Better::Higher, row.samples_ts.clone(), thr));
                }
                r.repeats.key_metrics.extend(["llama_bench.pp_tps".to_string(), "llama_bench.tg_tps".to_string()]);
                let overhead = |srv: &str, lb: &str| -> Option<f64> {
                    let s = r.metrics.get(srv)?.summary.median;
                    let b = r.metrics.get(lb)?.summary.median;
                    (b > 0.0).then(|| (b - s) / b * 100.0)
                };
                let tg_over = overhead("server.tg_tps", "llama_bench.tg_tps");
                let pp_over = overhead("server.pp_tps", "llama_bench.pp_tps");
                r.extra["llama_bench"] = json!({ "args": args, "rows": rows });
                r.extra["server_overhead_pct"] = json!({ "tg": tg_over, "pp": pp_over,
                    "definition": "(llama-bench median − server median) / llama-bench median × 100; target ≤ 5 (TD-002)" });
            }
            Err(e) => r.notes.push(format!("llama-bench failed: {e}")),
        }
    }
    finish(r, &path)
}

async fn measure(o: &RuntimeOpts, sess: &mut Session, r: &mut BenchResult) -> BenchResultT<()> {
    // Exactly `pp` prompt tokens: cycle the tokenized fixed text.
    let seed_text = format!("{}\n{}", super::RU_TEXT, super::EN_TEXT);
    let base = sess.http.tokenize(&seed_text).await?;
    if base.is_empty() {
        return Err(crate::error::BenchError::Runtime("tokenize returned no tokens".into()));
    }
    let tokens: Vec<i64> = base.iter().cycle().take(o.pp as usize).copied().collect();
    let body = json!({
        "prompt": tokens, "n_predict": o.tg, "ignore_eos": true, "temperature": 0.0,
        "cache_prompt": false, "stream": true,
    });
    sess.http.stream("/completion", &body).await?; // warm-up, not recorded

    let sampler = sess.pid().map(|p| sampler::start(p, sampler::DEFAULT_INTERVAL));
    let (mut pp, mut tg, mut ttft, mut cpu) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let thr = o.common.cv_threshold;
    while needs_more(&[&pp, &tg], o.repeats as usize, o.max_repeats.max(o.repeats) as usize, thr) {
        let c0 = sess.pid().and_then(crate::procfs::cpu_seconds_of);
        let g = sess.http.stream("/completion", &body).await?;
        let c1 = sess.pid().and_then(crate::procfs::cpu_seconds_of);
        let t = g.timings.unwrap_or_default();
        pp.push(t.prompt_per_second);
        tg.push(t.predicted_per_second);
        if let Some(x) = g.ttft_ms {
            ttft.push(x);
        }
        if let (Some(a), Some(b)) = (c0, c1) {
            cpu.push(b - a);
        }
        if (t.prompt_n as u32) != o.pp || (t.predicted_n as u32) != o.tg {
            r.notes.push(format!("token counts differ: prompt_n={} predicted_n={}", t.prompt_n, t.predicted_n));
        }
    }
    r.put("server.pp_tps", Metric::new(MetricDef::PrefillTps, "tok/s", Better::Higher, pp, thr));
    r.put("server.tg_tps", Metric::new(MetricDef::DecodeTps, "tok/s", Better::Higher, tg, thr));
    r.put("server.ttft_ms", Metric::new(MetricDef::Ttft, "ms", Better::Lower, ttft, thr));
    if !cpu.is_empty() {
        r.put("server.cpu_s_per_request", Metric::new(MetricDef::CpuSeconds, "s", Better::Lower, cpu, thr));
    }
    if let Some(s) = sampler {
        let mut rep = s.stop();
        rep.downsample(o.common.max_series);
        r.resources = Some(rep);
    }
    if let Some(ready) = sess.ready {
        r.put("server.ready_ms", Metric::single(MetricDef::WarmStart, "ms", Better::Lower, ready.ready_ms));
    }
    r.extra = json!({ "pp": o.pp, "tg": o.tg });
    Ok(())
}
