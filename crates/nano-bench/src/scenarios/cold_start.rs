//! `cold-start`: process start → ready, model load and first token; cold (model pages
//! evicted from the page cache) vs warm (file read into the cache first). Cold and warm
//! are never mixed in one metric (BENCHMARK_PLAN §1.3).

use super::{CommonOpts, ServerOpts, SpawnPlan, finish, log_path, model_hint, new_result, profile_info, result_path};
use crate::error::{BenchError, BenchResultT};
use crate::llama::{self, LlamaServer};
use crate::pagecache;
use crate::schema::{BenchResult, Better, Metric, MetricDef, Status, Suite};
use clap::Args;
use serde_json::json;
use std::time::Duration;

#[derive(Debug, Clone, Args)]
pub struct ColdStartOpts {
    #[command(flatten)]
    pub common: CommonOpts,
    #[command(flatten)]
    pub server: ServerOpts,
    /// Cold/warm pairs.
    #[arg(long, default_value_t = 3)]
    pub repeats: u32,
}

pub async fn run(o: &ColdStartOpts) -> BenchResultT<BenchResult> {
    let mut r = new_result(Suite::ColdStart, "cold_start.cold_warm", &o.common);
    let path = result_path(&o.common, Suite::ColdStart, model_hint(&o.server, &o.common).as_deref());
    if o.server.endpoint.is_some() {
        r.status = Status::Skipped;
        r.error = Some("cold-start needs a spawned server (--model), not --endpoint".into());
        return finish(r, &path);
    }
    // Resolve (and hash) before measuring: hashing reads the file, so it precedes eviction.
    let plan = match SpawnPlan::resolve(&o.server, &o.common, &r.env) {
        Ok(p) => p,
        Err(e) => {
            r.status = Status::Failed;
            r.error = Some(e.to_string());
            return finish(r, &path);
        }
    };
    r.runtime = Some(plan.runtime_info());
    r.model = Some(plan.model.clone());
    r.profile = profile_info(&o.common, &r.env, Some(plan.cfg.threads), Some(plan.cfg.ctx));
    r.repeats.warmup = 0;
    r.repeats.repeats = o.repeats;
    r.repeats.max_repeats = o.repeats;
    r.repeats.key_metrics = vec!["cold.ready_ms".into(), "warm.ready_ms".into()];

    let log = log_path(&path, "server");
    let thr = o.common.cv_threshold;
    let mut series: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
    let mut runs = Vec::new();
    let mut failure = None;
    'outer: for rep in 0..o.repeats {
        for mode in ["cold", "warm"] {
            let cache = if mode == "cold" {
                let ev = pagecache::evict(&plan.cfg.model);
                if !ev.ok {
                    r.notes.push(format!("rep {rep}: eviction not verified: {ev:?}"));
                }
                json!(ev)
            } else {
                if let Err(e) = pagecache::warm(&plan.cfg.model) {
                    r.notes.push(format!("warm read failed: {e}"));
                }
                json!(pagecache::cached_fraction(&plan.cfg.model))
            };
            match one_start(&plan, &log, o.server.ready_timeout_s).await {
                Ok(m) => {
                    for (k, v) in [
                        ("ready_ms", Some(m.ready_ms)),
                        ("model_load_ms", m.model_load_ms),
                        ("first_token_ms", m.first_token_ms),
                        ("vm_hwm_mib", Some(m.vm_hwm_mib)),
                    ] {
                        if let Some(v) = v {
                            series.entry(format!("{mode}.{k}")).or_default().push(v);
                        }
                    }
                    runs.push(json!({"rep": rep, "mode": mode, "page_cache": cache, "measure": m}));
                }
                Err(e) => {
                    failure = Some(format!("rep {rep} {mode}: {e}"));
                    break 'outer;
                }
            }
        }
    }
    for (k, v) in series {
        let (def, unit, better) = if k.ends_with("vm_hwm_mib") {
            (MetricDef::PeakRam, "MiB", Better::Lower)
        } else if k.ends_with("model_load_ms") {
            (MetricDef::ModelLoad, "ms", Better::Lower)
        } else if k.ends_with("first_token_ms") {
            (MetricDef::Ttft, "ms", Better::Lower)
        } else if k.starts_with("cold") {
            (MetricDef::ColdStart, "ms", Better::Lower)
        } else {
            (MetricDef::WarmStart, "ms", Better::Lower)
        };
        r.put(&k, Metric::new(def, unit, better, v, thr));
    }
    r.extra = json!({
        "runs": runs,
        "definitions": {
            "ready_ms": "exec → /health 200",
            "model_load_ms": "first /health answer (503 while loading) → 200",
            "first_token_ms": "exec → first streamed token of an 8-token request sent right after ready",
        }
    });
    if let Some(f) = failure {
        r.status = if r.metrics.is_empty() { Status::Failed } else { Status::Partial };
        r.error = Some(f);
    }
    finish(r, &path)
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
struct StartMeasure {
    ready_ms: f64,
    model_load_ms: Option<f64>,
    first_token_ms: Option<f64>,
    vm_hwm_mib: f64,
}

async fn one_start(plan: &SpawnPlan, log: &std::path::Path, timeout_s: u64) -> BenchResultT<StartMeasure> {
    let mut cfg = plan.cfg.clone();
    cfg.port = llama::free_port()?;
    let mut server = LlamaServer::spawn(&plan.runtime, &cfg, log)?;
    let http = server.client()?;
    let ready = server.wait_ready(&http, Duration::from_secs(timeout_s)).await?;
    let body = json!({
        "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8, "temperature": 0.0,
        "stream": true, "cache_prompt": false, "chat_template_kwargs": {"enable_thinking": false},
    });
    let sent_ms = server.spawned_at.elapsed().as_secs_f64() * 1000.0;
    let g = http.stream("/v1/chat/completions", &body).await;
    let hwm = crate::procfs::read_mem(server.pid).map(|m| m.vm_hwm_kib as f64 / 1024.0).unwrap_or(0.0);
    server.kill();
    let g = g.map_err(|e| BenchError::Runtime(format!("first request: {e}")))?;
    Ok(StartMeasure {
        ready_ms: ready.ready_ms,
        model_load_ms: ready.first_response_ms.map(|f| ready.ready_ms - f),
        first_token_ms: g.ttft_ms.map(|t| sent_ms + t),
        vm_hwm_mib: hwm,
    })
}
