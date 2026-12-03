//! Engine statistics: counters since start plus a latency window (`GET /api/v1/stats`,
//! Desktop dashboard).

use nano_core::{NanoError, Response};
use nano_infer::LoadedInfo;
use nano_memory::CacheStats;
use nano_router::RouterStats;
use serde::Serialize;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;

/// Latency samples kept for percentiles.
pub const LATENCY_WINDOW: usize = 1024;

#[derive(Debug, Clone, Default, Serialize)]
pub struct LatencyStats {
    /// Samples in the window (the last [`LATENCY_WINDOW`] successful requests).
    pub n: usize,
    pub avg_ms: Option<f64>,
    pub p50_ms: Option<f64>,
    pub p95_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineStats {
    pub uptime_s: f64,
    pub hardware_profile: String,
    pub requests: u64,
    pub succeeded: u64,
    pub errors: u64,
    /// Errors by `NanoError::code` (`cancelled`, `timeout`, `resource_exhausted`, ...).
    pub errors_by_code: BTreeMap<String, u64>,
    /// Final route of successful responses (`cache` for cache hits).
    pub by_route: BTreeMap<String, u64>,
    pub cache_hits: BTreeMap<String, u64>,
    pub escalations: u64,
    pub replans: u64,
    pub degraded: u64,
    pub latency: LatencyStats,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    /// Mean decode speed over responses that generated tokens.
    pub decode_tokens_per_s_avg: Option<f64>,
    /// Measured CPU per request (only requests that ran alone are measured).
    pub cpu_ms_avg: Option<f64>,
    pub cpu_measured_requests: u64,
    pub in_flight: u32,
    /// Requests waiting for a neural slot.
    pub queue_depth: u32,
    pub queue_capacity: u32,
    pub max_parallel_inference: u32,
    pub cache: Option<CacheStats>,
    pub loaded_models: Vec<LoadedInfo>,
    pub router: RouterStats,
}

#[derive(Debug, Default)]
struct Counters {
    requests: u64,
    succeeded: u64,
    errors: u64,
    errors_by_code: BTreeMap<String, u64>,
    by_route: BTreeMap<String, u64>,
    cache_hits: BTreeMap<String, u64>,
    escalations: u64,
    replans: u64,
    degraded: u64,
    latency: VecDeque<f64>,
    prompt_tokens: u64,
    completion_tokens: u64,
    tps_sum: f64,
    tps_n: u64,
    cpu_sum: f64,
    cpu_n: u64,
}

#[derive(Debug, Default)]
pub(crate) struct StatsCollector {
    c: Mutex<Counters>,
}

fn pct(sorted: &[f64], q: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let i = ((sorted.len() as f64 - 1.0) * q).round() as usize;
    Some(sorted[i])
}

impl StatsCollector {
    pub(crate) fn record(&self, res: &Result<Response, NanoError>, replans: u64) {
        let mut c = self.c.lock().unwrap_or_else(|p| p.into_inner());
        c.requests += 1;
        c.replans += replans;
        match res {
            Ok(r) => {
                c.succeeded += 1;
                *c.by_route.entry(r.provenance.route.to_string()).or_default() += 1;
                if let Some(layer) = &r.provenance.cache_layer {
                    *c.cache_hits.entry(layer.clone()).or_default() += 1;
                }
                c.escalations += r.provenance.escalations.len() as u64;
                c.degraded += u64::from(r.provenance.degraded);
                if c.latency.len() == LATENCY_WINDOW {
                    c.latency.pop_front();
                }
                c.latency.push_back(r.stats.total_ms);
                c.prompt_tokens += u64::from(r.stats.prompt_tokens);
                c.completion_tokens += u64::from(r.stats.completion_tokens);
                if let Some(t) = r.stats.decode_tokens_per_s.filter(|t| *t > 0.0) {
                    c.tps_sum += t;
                    c.tps_n += 1;
                }
                if let Some(cpu) = r.stats.cpu_ms {
                    c.cpu_sum += cpu;
                    c.cpu_n += 1;
                }
            }
            Err(e) => {
                c.errors += 1;
                *c.errors_by_code.entry(e.code().to_string()).or_default() += 1;
            }
        }
    }

    pub(crate) fn fill(&self, s: &mut EngineStats) {
        let c = self.c.lock().unwrap_or_else(|p| p.into_inner());
        let mut lat: Vec<f64> = c.latency.iter().copied().collect();
        lat.sort_by(f64::total_cmp);
        s.requests = c.requests;
        s.succeeded = c.succeeded;
        s.errors = c.errors;
        s.errors_by_code = c.errors_by_code.clone();
        s.by_route = c.by_route.clone();
        s.cache_hits = c.cache_hits.clone();
        s.escalations = c.escalations;
        s.replans = c.replans;
        s.degraded = c.degraded;
        s.latency = LatencyStats {
            n: lat.len(),
            avg_ms: (!lat.is_empty()).then(|| lat.iter().sum::<f64>() / lat.len() as f64),
            p50_ms: pct(&lat, 0.5),
            p95_ms: pct(&lat, 0.95),
        };
        s.prompt_tokens = c.prompt_tokens;
        s.completion_tokens = c.completion_tokens;
        s.decode_tokens_per_s_avg = (c.tps_n > 0).then(|| c.tps_sum / c.tps_n as f64);
        s.cpu_ms_avg = (c.cpu_n > 0).then(|| c.cpu_sum / c.cpu_n as f64);
        s.cpu_measured_requests = c.cpu_n;
    }
}
