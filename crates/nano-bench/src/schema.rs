//! Result format, schema v1 (`docs/bench/schema-v1.json`, BENCHMARK_PLAN §6).
//!
//! One JSON file per run. Every number is traceable: environment, noise, versions,
//! model sha256, exact runtime args and the raw samples behind each metric.

use crate::env::{EngineInfo, Environment, Noise};
use crate::quality::QualityReport;
use crate::sampler::ResourceReport;
use crate::stats::Summary;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub const SCHEMA_ID: &str = "jafari-nano.bench.v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Suite {
    Micro,
    Runtime,
    Service,
    ColdStart,
    Quality,
}

impl Suite {
    pub fn as_str(self) -> &'static str {
        match self {
            Suite::Micro => "micro",
            Suite::Runtime => "runtime",
            Suite::Service => "service",
            Suite::ColdStart => "cold_start",
            Suite::Quality => "quality",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Ok,
    Partial,
    Failed,
    Skipped,
}

/// Direction of improvement for a metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Better {
    Higher,
    Lower,
}

/// Metric definitions of BENCHMARK_PLAN §3. Every [`Metric`] names one of these in `def`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricDef {
    ColdStart,
    WarmStart,
    ModelLoad,
    Ttft,
    TotalLatency,
    DecodeTps,
    PrefillTps,
    CpuSeconds,
    CpuUtilization,
    PeakRam,
    AvgRam,
    Quality,
    CpuSecondsPerCorrect,
    Stability,
    /// In-process operation latency (micro suite).
    OpLatency,
}

impl MetricDef {
    /// Short definition, mirrors BENCHMARK_PLAN §3 (the document is normative).
    pub fn describe(self) -> &'static str {
        match self {
            MetricDef::ColdStart => "exec → ready (health 200), model pages evicted from page cache",
            MetricDef::WarmStart => "exec → ready (health 200), model pages in page cache",
            MetricDef::ModelLoad => "backend model load: first HTTP answer (503 loading) → health 200",
            MetricDef::Ttft => "request sent → first non-empty token received (client side, streaming)",
            MetricDef::TotalLatency => "request sent → last byte of the response",
            MetricDef::DecodeTps => "generated tokens / generation time (backend timings)",
            MetricDef::PrefillTps => "prompt tokens / prefill time (backend timings)",
            MetricDef::CpuSeconds => "CPU seconds of the measured process tree (utime+stime) per unit of work",
            MetricDef::CpuUtilization => "CPU seconds / wall time / available cores",
            MetricDef::PeakRam => "peak memory: process-tree RSS (VmHWM) and cgroup memory.peak when dedicated",
            MetricDef::AvgRam => "mean of 10 Hz samples of RSS / cgroup memory.current",
            MetricDef::Quality => "class-specific quality metric (accuracy of programmatic checks), BENCHMARK_PLAN §8",
            MetricDef::CpuSecondsPerCorrect => "Σ CPU seconds over a task set / number of correct answers",
            MetricDef::Stability => "share of errors / OOM / timeouts",
            MetricDef::OpLatency => "wall time of one in-process operation (micro suite)",
        }
    }
}

/// One metric: summary statistics plus the raw samples it was computed from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Metric {
    pub def: MetricDef,
    pub unit: String,
    pub better: Better,
    #[serde(flatten)]
    pub summary: Summary,
    /// CV above the run's threshold.
    pub noisy: bool,
    pub samples: Vec<f64>,
}

impl Metric {
    /// Non-finite samples are dropped (JSON has no NaN/inf; files must round-trip).
    pub fn new(def: MetricDef, unit: &str, better: Better, mut samples: Vec<f64>, cv_threshold: f64) -> Metric {
        samples.retain(|x| x.is_finite());
        let summary = Summary::of(&samples);
        let noisy = summary.n >= 2 && summary.cv > cv_threshold;
        Metric { def, unit: unit.to_string(), better, summary, noisy, samples }
    }

    /// A single value (n = 1), e.g. a total. Never flagged noisy by itself.
    pub fn single(def: MetricDef, unit: &str, better: Better, value: f64) -> Metric {
        Metric::new(def, unit, better, vec![value], f64::INFINITY)
    }
}

/// Runtime (backend) identification and exact arguments (TD-015).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct RuntimeInfo {
    pub backend: String,
    pub build: Option<String>,
    pub version: Option<String>,
    pub binary: Option<String>,
    pub args: Vec<String>,
    pub endpoint: Option<String>,
}

/// Hardware profile under which the run happened. `emulated` = Docker cgroup limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ProfileInfo {
    pub id: Option<String>,
    pub emulated: bool,
    pub cpuset: Option<String>,
    pub mem_limit_mib: Option<u64>,
    pub threads: Option<u32>,
    pub ctx: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ModelInfo {
    pub id: String,
    pub file: String,
    pub sha256: Option<String>,
    pub size_bytes: Option<u64>,
    pub quant: Option<String>,
}

/// Repeat policy actually applied (BENCHMARK_PLAN §5.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepeatPolicy {
    pub warmup: u32,
    pub repeats: u32,
    pub max_repeats: u32,
    pub cv_threshold: f64,
    /// Metric names whose CV decides extra repeats / the noisy flag.
    pub key_metrics: Vec<String>,
}

impl Default for RepeatPolicy {
    fn default() -> Self {
        RepeatPolicy { warmup: 1, repeats: 5, max_repeats: 10, cv_threshold: 0.05, key_metrics: Vec::new() }
    }
}

/// A complete result file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchResult {
    pub schema: String,
    pub suite: Suite,
    pub suite_version: String,
    /// Scenario name inside the suite (e.g. `service.short`, `quality.b0`).
    pub name: String,
    pub created_utc: String,
    pub engine: EngineInfo,
    pub runtime: Option<RuntimeInfo>,
    pub profile: ProfileInfo,
    pub env: Environment,
    pub noise: Noise,
    pub model: Option<ModelInfo>,
    pub repeats: RepeatPolicy,
    /// Definitions are normative in BENCHMARK_PLAN §3; `def` of each metric points there.
    pub metric_defs_ref: String,
    pub metrics: BTreeMap<String, Metric>,
    pub resources: Option<ResourceReport>,
    pub quality: Option<QualityReport>,
    /// Any key metric over the CV threshold, or a loaded host.
    pub noisy: bool,
    pub noisy_reasons: Vec<String>,
    pub status: Status,
    pub error: Option<String>,
    pub notes: Vec<String>,
    /// Extra structured data of a scenario (e.g. llama-bench rows).
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub extra: serde_json::Value,
}

impl BenchResult {
    pub fn new(suite: Suite, name: &str, noise: Noise) -> BenchResult {
        BenchResult {
            schema: SCHEMA_ID.to_string(),
            suite,
            suite_version: "0.1".to_string(),
            name: name.to_string(),
            created_utc: crate::env::utc_now(),
            engine: EngineInfo::capture(),
            runtime: None,
            profile: ProfileInfo::default(),
            env: Environment::capture(),
            noise,
            model: None,
            repeats: RepeatPolicy::default(),
            metric_defs_ref: "docs/BENCHMARK_PLAN.md#3-метрики-точные-определения".to_string(),
            metrics: BTreeMap::new(),
            resources: None,
            quality: None,
            noisy: false,
            noisy_reasons: Vec::new(),
            status: Status::Ok,
            error: None,
            notes: Vec::new(),
            extra: serde_json::Value::Null,
        }
    }

    pub fn put(&mut self, key: &str, m: Metric) {
        self.metrics.insert(key.to_string(), m);
    }

    /// Recompute `noisy` from the key metrics and the host-noise verdict.
    pub fn finalize_noise(&mut self) {
        let mut reasons = Vec::new();
        if self.noise.noisy_host {
            let after = self.noise.after.as_ref().map(|a| a.loadavg[0]);
            reasons.push(format!(
                "host loadavg(1m) before={:.2} after={} ≥ quiet threshold {:.2}",
                self.noise.before.loadavg[0],
                after.map_or("n/a".to_string(), |a| format!("{a:.2}")),
                self.noise.max_quiet_load
            ));
        }
        let keys: Vec<String> = if self.repeats.key_metrics.is_empty() {
            self.metrics.keys().cloned().collect()
        } else {
            self.repeats.key_metrics.clone()
        };
        for k in keys {
            if let Some(m) = self.metrics.get(&k)
                && m.noisy
            {
                reasons.push(format!(
                    "{k}: CV {:.1}% > {:.1}%",
                    m.summary.cv * 100.0,
                    self.repeats.cv_threshold * 100.0
                ));
            }
        }
        self.noisy = !reasons.is_empty();
        self.noisy_reasons = reasons;
    }

    pub fn write(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let json = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        std::fs::write(path, json + "\n")
    }

    pub fn read(path: &Path) -> Result<BenchResult, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let v: BenchResult = serde_json::from_str(&raw).map_err(|e| format!("{}: {e}", path.display()))?;
        if v.schema != SCHEMA_ID {
            return Err(format!("{}: schema `{}` is not `{SCHEMA_ID}`", path.display(), v.schema));
        }
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metric_noise_flag() {
        let m = Metric::new(MetricDef::DecodeTps, "tok/s", Better::Higher, vec![10.0, 10.1, 9.9, 10.0, 10.05], 0.05);
        assert!(!m.noisy);
        let m = Metric::new(MetricDef::DecodeTps, "tok/s", Better::Higher, vec![10.0, 14.0, 7.0, 12.0, 9.0], 0.05);
        assert!(m.noisy);
        assert!(!Metric::single(MetricDef::PeakRam, "MiB", Better::Lower, 5.0).noisy);
        let m = Metric::new(MetricDef::Ttft, "ms", Better::Lower, vec![1.0, f64::NAN, 3.0], 0.05);
        assert_eq!(m.samples, vec![1.0, 3.0]);
    }

    #[test]
    fn roundtrip_and_noise_reasons() {
        let mut r = BenchResult::new(Suite::Service, "t", Noise { max_quiet_load: 0.5, ..Default::default() });
        r.noise.before.loadavg = [f64::NAN; 3];
        r.put("ttft_ms", Metric::new(MetricDef::Ttft, "ms", Better::Lower, vec![100.0, 200.0, 50.0], 0.05));
        r.finalize_noise();
        assert!(r.noisy);
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("r.json");
        r.write(&p).unwrap();
        let back = BenchResult::read(&p).unwrap();
        assert_eq!(back.metrics["ttft_ms"].summary.n, 3);
        assert_eq!(back.suite, Suite::Service);
        assert!(back.noise.before.loadavg[0].is_nan());
    }
}
