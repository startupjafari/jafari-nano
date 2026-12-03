//! `service`: end-to-end requests against an OpenAI-compatible endpoint (the spawned
//! llama-server now, the Nano API later). Short and long prompt, streaming, fixed output
//! length (`ignore_eos`, llama.cpp extension), `cache_prompt=false`. Per request: TTFT,
//! total latency, prefill/decode speed (backend timings) and CPU seconds of the server tree.

use super::{
    CommonOpts, ServerOpts, Session, finish, log_path, model_hint, needs_more, new_result, profile_info, result_path,
};
use crate::error::BenchResultT;
use crate::sampler;
use crate::schema::{BenchResult, Better, Metric, MetricDef, Status, Suite};
use clap::Args;
use serde_json::json;

#[derive(Debug, Clone, Args)]
pub struct ServiceOpts {
    #[command(flatten)]
    pub common: CommonOpts,
    #[command(flatten)]
    pub server: ServerOpts,
    #[arg(long, default_value_t = 5)]
    pub repeats: u32,
    #[arg(long, default_value_t = 10)]
    pub max_repeats: u32,
    /// Tokens generated per request.
    #[arg(long, default_value_t = 64)]
    pub n_predict: u32,
    /// Model name sent in the request body (external endpoints may require it).
    #[arg(long, default_value = "local")]
    pub model_alias: String,
    /// Do not send llama.cpp-specific fields (`ignore_eos`, `cache_prompt`,
    /// `chat_template_kwargs`) — for strict OpenAI-compatible endpoints.
    #[arg(long)]
    pub plain_openai: bool,
}

pub async fn run(o: &ServiceOpts) -> BenchResultT<BenchResult> {
    let mut r = new_result(Suite::Service, "service.short_long", &o.common);
    let path = result_path(&o.common, Suite::Service, model_hint(&o.server, &o.common).as_deref());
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
    r.repeats.key_metrics =
        vec!["short.decode_tps".into(), "long.prefill_tps".into(), "long.decode_tps".into(), "long.ttft_ms".into()];
    let res = measure(o, &mut sess, &mut r).await;
    sess.stop();
    if let Err(e) = res {
        r.status = Status::Failed;
        r.error = Some(e.to_string());
    }
    finish(r, &path)
}

fn body(o: &ServiceOpts, prompt: &str) -> serde_json::Value {
    let mut b = json!({
        "model": o.model_alias,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": o.n_predict,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    if !o.plain_openai {
        b["ignore_eos"] = json!(true);
        b["cache_prompt"] = json!(false);
        b["chat_template_kwargs"] = json!({"enable_thinking": false});
    }
    b
}

async fn measure(o: &ServiceOpts, sess: &mut Session, r: &mut BenchResult) -> BenchResultT<()> {
    let long = super::long_prompt();
    let workloads = [("short", super::SHORT_PROMPT.to_string()), ("long", long)];
    // One warm-up request, not recorded (BENCHMARK_PLAN §5.3).
    sess.http.stream("/v1/chat/completions", &body(o, super::SHORT_PROMPT)).await?;
    let sampler = sess.pid().map(|p| sampler::start(p, sampler::DEFAULT_INTERVAL));
    let thr = o.common.cv_threshold;
    let max = o.max_repeats.max(o.repeats) as usize;
    for (name, prompt) in &workloads {
        let b = body(o, prompt);
        let (mut ttft, mut total, mut dec, mut pre, mut cpu, mut ptok) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        loop {
            let key: Vec<&[f64]> = if *name == "short" { vec![&dec] } else { vec![&pre, &dec, &ttft] };
            if !needs_more(&key, o.repeats as usize, max, thr) {
                break;
            }
            let c0 = sess.pid().and_then(crate::procfs::cpu_seconds_of);
            let g = sess.http.stream("/v1/chat/completions", &b).await?;
            let c1 = sess.pid().and_then(crate::procfs::cpu_seconds_of);
            if let Some(t) = g.ttft_ms {
                ttft.push(t);
            }
            total.push(g.total_ms);
            if let Some(t) = g.timings {
                dec.push(t.predicted_per_second);
                pre.push(t.prompt_per_second);
            }
            if let Some(p) = g.prompt_tokens {
                ptok.push(p as f64);
            }
            if let (Some(a), Some(b)) = (c0, c1) {
                cpu.push(b - a);
            }
        }
        r.put(&format!("{name}.ttft_ms"), Metric::new(MetricDef::Ttft, "ms", Better::Lower, ttft, thr));
        r.put(&format!("{name}.total_ms"), Metric::new(MetricDef::TotalLatency, "ms", Better::Lower, total, thr));
        if !dec.is_empty() {
            r.put(&format!("{name}.decode_tps"), Metric::new(MetricDef::DecodeTps, "tok/s", Better::Higher, dec, thr));
            r.put(
                &format!("{name}.prefill_tps"),
                Metric::new(MetricDef::PrefillTps, "tok/s", Better::Higher, pre, thr),
            );
        }
        if !cpu.is_empty() {
            r.put(&format!("{name}.cpu_s"), Metric::new(MetricDef::CpuSeconds, "s", Better::Lower, cpu, thr));
        }
        if let Some(p) = ptok.first() {
            r.notes.push(format!("{name}: prompt_tokens={p}, n_predict={}", o.n_predict));
        }
    }
    if let Some(s) = sampler {
        let mut rep = s.stop();
        rep.downsample(o.common.max_series);
        r.put("peak_rss_mib", Metric::single(MetricDef::PeakRam, "MiB", Better::Lower, rep.peak_rss_mib));
        r.put("avg_rss_mib", Metric::single(MetricDef::AvgRam, "MiB", Better::Lower, rep.avg_rss_mib));
        if let Some(p) = rep.cgroup.as_ref().and_then(|c| c.peak_mib) {
            r.put("cgroup_peak_mib", Metric::single(MetricDef::PeakRam, "MiB", Better::Lower, p));
        }
        r.resources = Some(rep);
    }
    Ok(())
}
