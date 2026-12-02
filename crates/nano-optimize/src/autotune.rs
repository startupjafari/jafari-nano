//! On-site autotune: record types and the pure analysis (the measuring code is in
//! [`crate::runner`]).
//!
//! TD-014: threads ∈ {physical, physical + 1, all logical}; decode (`-t`) and prefill
//! (`-tb`) are chosen separately. TD-015: KV f16 vs q8_0 on a short and a long prompt,
//! repack on vs off. Each A/B uses repeats and the noise band of `nano-bench compare`:
//! a difference counts only if |Δ| > max(3 %, 2 × max CV) **and** the 95 % bootstrap CI of
//! the median difference excludes 0. Records are stored per machine fingerprint + model
//! sha256 (`<data_dir>/optimize/autotune/<fingerprint>-<sha16>.json`).

use crate::energy::EnergyStatus;
use crate::machine::MachineId;
use crate::quality_gate::QualityGateRecord;
use nano_bench::compare::{CompareConfig, MIN_SAMPLES, MetricDelta, Verdict, compare};
use nano_bench::schema::BenchResult;
use nano_bench::stats::{Summary, bootstrap_median_diff_ci};
use nano_core::{NanoError, NanoResult, ResourceSnapshot};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Samples of one configuration (`value` = thread count or ubatch size).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Series {
    pub value: u32,
    pub summary: Summary,
    pub samples: Vec<f64>,
}

impl Series {
    pub fn new(value: u32, samples: Vec<f64>) -> Series {
        Series { value, summary: Summary::of(&samples), samples }
    }
}

/// Threads A/B (llama-bench, rounds in rotating order to spread drift over candidates).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThreadsTune {
    pub physical: u32,
    pub logical: u32,
    pub affinity: u32,
    pub candidates: Vec<u32>,
    /// tg t/s per thread count (decode → `-t`).
    pub decode: Vec<Series>,
    /// pp t/s per thread count (prefill → `-tb`).
    pub prefill: Vec<Series>,
    pub pp: u32,
    pub tg: u32,
    pub rounds: u32,
    pub reps: u32,
    pub repack: bool,
    /// Exact llama-bench command lines, one per round.
    pub args: Vec<Vec<String>>,
}

/// Optional ubatch A/B for prefill (`-ub`), at fixed threads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchTune {
    pub threads: u32,
    pub prefill: Vec<Series>,
    pub pp: u32,
    pub args: Vec<Vec<String>>,
}

/// A/B of two `nano-bench runtime` results (llama-server, schema v1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairAnalysis {
    /// Baseline label, e.g. `kv=f16`.
    pub label_a: String,
    /// Candidate label, e.g. `kv=q8_0`.
    pub label_b: String,
    pub file_a: String,
    pub file_b: String,
    pub comparable: bool,
    pub warnings: Vec<String>,
    /// `nano-bench compare` verdicts (B vs A): server.pp_tps, tg_tps, ttft_ms, cpu_s_per_request.
    pub metrics: Vec<MetricDelta>,
    /// Peak anon / RSS of the server tree during the measured requests (10 Hz sampler).
    pub anon_a_mib: Option<f64>,
    pub anon_b_mib: Option<f64>,
    pub rss_a_mib: Option<f64>,
    pub rss_b_mib: Option<f64>,
    /// loadavg(1m): min before … max after over both runs.
    pub loadavg: (f64, f64),
    pub noisy: bool,
    /// Largest CV among the compared metrics of both runs.
    pub max_cv: f64,
    /// Joules per run when RAPL is readable (never estimated).
    pub energy_j: Option<(f64, f64)>,
}

/// Memory difference that counts as real: memory is allocated, not timed, so a fixed
/// threshold is used instead of a CV band (max(16 MiB, 3 %)).
pub const MEM_MIN_DELTA_MIB: f64 = 16.0;
pub const MEM_MIN_DELTA_REL: f64 = 0.03;

impl PairAnalysis {
    pub fn metric(&self, name: &str) -> Option<&MetricDelta> {
        self.metrics.iter().find(|m| m.metric == name)
    }

    pub fn verdict(&self, name: &str) -> Verdict {
        self.metric(name).map_or(Verdict::InsufficientData, |m| m.verdict)
    }

    /// Anon MiB saved by B relative to A (positive = B uses less).
    pub fn anon_saving_mib(&self) -> Option<f64> {
        Some(self.anon_a_mib? - self.anon_b_mib?)
    }

    /// True if the anon difference exceeds the memory threshold.
    pub fn anon_significant(&self) -> bool {
        match (self.anon_a_mib, self.anon_b_mib) {
            (Some(a), Some(b)) if a > 0.0 => {
                let d = (a - b).abs();
                d >= MEM_MIN_DELTA_MIB && d / a >= MEM_MIN_DELTA_REL
            }
            _ => false,
        }
    }
}

/// A host is quiet when loadavg(1m) is strictly below the threshold (NaN is never quiet).
pub fn is_quiet(loadavg_1m: f64, max_quiet_load: f64) -> bool {
    loadavg_1m < max_quiet_load
}

/// Analyze `b` (candidate) against `a` (baseline).
///
/// `noisy` = loadavg(1m) **before** either run ≥ `max_quiet_load`, or a compared metric over
/// its CV threshold. nano-bench's own `noisy` also looks at loadavg *after* the run, which
/// the measured server raises by itself, so it is not used here (see `crate::runner`).
pub fn analyze_pair(
    a: &BenchResult,
    b: &BenchResult,
    labels: (&str, &str),
    files: (&str, &str),
    max_quiet_load: f64,
) -> PairAnalysis {
    let c = compare(a, b, &CompareConfig::default());
    let anon = |r: &BenchResult| r.resources.as_ref().map(|x| x.peak_anon_mib).filter(|v| *v > 0.0);
    let rss = |r: &BenchResult| r.resources.as_ref().map(|x| x.peak_rss_mib).filter(|v| *v > 0.0);
    let before = a.noise.before.loadavg[0].min(b.noise.before.loadavg[0]);
    let after = [a, b].iter().filter_map(|r| r.noise.after.as_ref().map(|n| n.loadavg[0])).fold(f64::NAN, f64::max);
    let after = if after.is_nan() { before } else { after.max(before) };
    let max_cv = c
        .metrics
        .iter()
        .filter_map(|m| Some(a.metrics.get(&m.metric)?.summary.cv.max(b.metrics.get(&m.metric)?.summary.cv)))
        .fold(0.0, f64::max);
    let noisy = !(is_quiet(a.noise.before.loadavg[0], max_quiet_load)
        && is_quiet(b.noise.before.loadavg[0], max_quiet_load))
        || c.metrics.iter().any(|m| {
            a.metrics.get(&m.metric).is_some_and(|x| x.noisy) || b.metrics.get(&m.metric).is_some_and(|x| x.noisy)
        });
    PairAnalysis {
        label_a: labels.0.to_string(),
        label_b: labels.1.to_string(),
        file_a: files.0.to_string(),
        file_b: files.1.to_string(),
        comparable: c.comparable,
        warnings: c.warnings,
        metrics: c.metrics,
        anon_a_mib: anon(a),
        anon_b_mib: anon(b),
        rss_a_mib: rss(a),
        rss_b_mib: rss(b),
        loadavg: (before, after),
        noisy,
        max_cv,
        energy_j: None,
    }
}

/// KV f16 (A) vs q8_0 (B) on a short and a long prompt at the same context.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvTune {
    pub ctx: u32,
    pub short: Option<PairAnalysis>,
    pub long: Option<PairAnalysis>,
}

/// Start/stop costs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct LifecycleTune {
    /// `nano-bench cold-start` result file (cold/warm ready, model load, first token).
    pub cold_start_file: Option<String>,
    pub cold_ready_ms: Option<Summary>,
    pub warm_ready_ms: Option<Summary>,
    pub cold_model_load_ms: Option<Summary>,
    pub warm_model_load_ms: Option<Summary>,
    /// SIGTERM → process exit (how `nano-infer` unloads), ms.
    pub unload_ms: Option<Series>,
    /// RSS released by the unload (RSS right before SIGTERM), MiB.
    pub rss_before_unload_mib: Option<Summary>,
    pub notes: Vec<String>,
}

/// Identity of the tuned model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ModelRef {
    pub id: String,
    pub file: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub quantization: Option<String>,
    pub architecture: Option<String>,
}

/// One autotune run for (machine, model).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutotuneRecord {
    pub schema: String,
    pub created_utc: String,
    pub machine: MachineId,
    pub model: ModelRef,
    pub runtime_build: Option<String>,
    /// Threads in use when the run started (config or TD-014 default).
    pub baseline_threads: u32,
    pub loadavg_before: [f64; 3],
    pub loadavg_after: [f64; 3],
    pub top_cpu_before: Vec<String>,
    pub max_quiet_load: f64,
    pub threads: Option<ThreadsTune>,
    pub batch: Option<BatchTune>,
    pub kv: Option<KvTune>,
    /// Repack on (A) vs `--no-repack` (B).
    pub repack: Option<PairAnalysis>,
    pub lifecycle: Option<LifecycleTune>,
    pub quality: Vec<QualityGateRecord>,
    pub energy: EnergyStatus,
    pub noisy: bool,
    pub noisy_reasons: Vec<String>,
    pub errors: Vec<String>,
    /// Directory with the raw result files and logs of this run.
    pub raw_dir: String,
    /// Sections kept from an earlier run for the same (machine, model) that this run did
    /// not re-measure, e.g. `"threads from 2026-12-02T15:43:27Z (loadavg 1.55–2.16)"`.
    #[serde(default)]
    pub carried: Vec<String>,
}

impl AutotuneRecord {
    pub fn matches(&self, fingerprint: &str, sha256: &str) -> bool {
        self.machine.fingerprint == fingerprint && self.model.sha256 == sha256
    }

    pub fn loadavg_range(&self) -> (f64, f64) {
        (self.loadavg_before[0], self.loadavg_after[0].max(self.loadavg_before[0]))
    }

    /// Keep the sections of `old` (same machine and model) that this run did not measure,
    /// so a partial run (e.g. `--quality` only) does not erase earlier A/B results. The
    /// record stays noisy if any carried section came from a noisy run, and the loadavg
    /// range widens to cover both runs.
    pub fn carry_over(&mut self, old: AutotuneRecord) {
        if !old.matches(&self.machine.fingerprint, &self.model.sha256) {
            return;
        }
        let (lo, hi) = old.loadavg_range();
        // A section the old record had itself carried keeps its original origin.
        let tag = |what: &str| {
            old.carried
                .iter()
                .find(|c| c.starts_with(&format!("{what} from ")))
                .cloned()
                .unwrap_or_else(|| format!("{what} from {} (loadavg {lo:.2}–{hi:.2})", old.created_utc))
        };
        let mut carried = Vec::new();
        macro_rules! keep {
            ($field:ident) => {
                if self.$field.is_none() && old.$field.is_some() {
                    self.$field = old.$field.clone();
                    carried.push(tag(stringify!($field)));
                }
            };
        }
        keep!(threads);
        keep!(batch);
        keep!(kv);
        keep!(repack);
        keep!(lifecycle);
        for g in &old.quality {
            if !self
                .quality
                .iter()
                .any(|n| n.covers(&g.param, &g.candidate_value) && n.baseline_value == g.baseline_value)
            {
                self.quality.push(g.clone());
                carried.push(tag(&format!("quality gate {}={}", g.param, g.candidate_value)));
            }
        }
        if carried.is_empty() {
            return;
        }
        if old.noisy {
            // One reason per carried section (not the old list: it may describe sections
            // this run re-measured, and repeated carries would nest prefixes).
            self.noisy = true;
            self.noisy_reasons.extend(carried.iter().map(|c| format!("carried: {c} was measured on a noisy run")));
        }
        self.loadavg_before[0] = self.loadavg_before[0].min(lo);
        self.loadavg_after[0] = self.loadavg_after[0].max(hi);
        self.carried.extend(carried);
    }
}

/// TD-014 candidate set: {physical, physical + 1, all CPUs in the affinity mask}, plus the
/// thread count in use (so the baseline is always measured).
pub fn td014_candidates(snap: &ResourceSnapshot, current: u32) -> Vec<u32> {
    let phys = snap.default_threads().max(1);
    let all = snap.affinity_cores.max(1);
    let mut c = vec![phys, phys + 1, all, current.max(1)];
    c.sort_unstable();
    c.dedup();
    c
}

/// Outcome of a two-series significance test (higher is better).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AbTest {
    pub delta_rel: f64,
    pub band_rel: f64,
    pub ci95_abs: Option<(f64, f64)>,
    /// B is better than A beyond the noise band with a CI excluding 0.
    pub b_better: bool,
    /// B differs from A (either direction).
    pub differs: bool,
}

/// Same rule as `nano-bench compare` for one metric where higher is better.
pub fn ab_test(a: &Series, b: &Series, cfg: &CompareConfig) -> AbTest {
    let (am, bm) = (a.summary.median, b.summary.median);
    let delta_rel = if am != 0.0 { (bm - am) / am.abs() } else { 0.0 };
    let band_rel = cfg.min_effect.max(cfg.cv_k * a.summary.cv.max(b.summary.cv));
    if a.summary.n < MIN_SAMPLES || b.summary.n < MIN_SAMPLES || am == 0.0 {
        return AbTest { delta_rel, band_rel, ci95_abs: None, b_better: false, differs: false };
    }
    let ci = bootstrap_median_diff_ci(&a.samples, &b.samples, cfg.bootstrap_iters, cfg.seed);
    let excludes_zero = ci.is_some_and(|(lo, hi)| lo > 0.0 || hi < 0.0);
    let differs = delta_rel.abs() > band_rel && excludes_zero;
    AbTest { delta_rel, band_rel, ci95_abs: ci, b_better: differs && delta_rel > 0.0, differs }
}

/// The value to use, measured against `baseline`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub value: u32,
    pub baseline: u32,
    /// Candidate with the best median (may differ from `value`, see [`choose`]).
    pub best_median: u32,
    /// `value` vs `baseline`.
    pub test: Option<AbTest>,
    pub significant: bool,
    pub max_cv: f64,
    pub reason: String,
}

/// Conservative choice: keep `baseline` unless some candidate is significantly better;
/// among the significantly better ones take the **fewest threads** whose median is within
/// the noise band of the best (fewer threads = less contention when the load changes,
/// Phase 0 R-13). `None` when the baseline was not measured.
pub fn choose(series: &[Series], baseline: u32, cfg: &CompareConfig) -> Option<Choice> {
    let base = series.iter().find(|s| s.value == baseline)?;
    let max_cv = series.iter().map(|s| s.summary.cv).fold(0.0, f64::max);
    let best = series.iter().max_by(|a, b| a.summary.median.total_cmp(&b.summary.median))?;
    let better: Vec<&Series> =
        series.iter().filter(|s| s.value != baseline && ab_test(base, s, cfg).b_better).collect();
    if better.is_empty() {
        let reason = if best.value == baseline {
            format!("baseline {baseline} has the best median")
        } else {
            format!(
                "best median at {} is within the noise band of baseline {baseline} ({:+.1} %)",
                best.value,
                ab_test(base, best, cfg).delta_rel * 100.0
            )
        };
        return Some(Choice {
            value: baseline,
            baseline,
            best_median: best.value,
            test: None,
            significant: false,
            max_cv,
            reason,
        });
    }
    let top = better.iter().max_by(|a, b| a.summary.median.total_cmp(&b.summary.median)).copied()?;
    let pick = better
        .iter()
        .filter(|s| s.value == top.value || !ab_test(s, top, cfg).b_better)
        .min_by_key(|s| s.value)
        .copied()
        .unwrap_or(top);
    let test = ab_test(base, pick, cfg);
    let reason = if pick.value == top.value {
        format!("{} is significantly better than baseline {baseline} and has the best median", pick.value)
    } else {
        format!(
            "{} is significantly better than baseline {baseline}; best median {} is within its noise band, fewer \
             threads preferred",
            pick.value, top.value
        )
    };
    Some(Choice {
        value: pick.value,
        baseline,
        best_median: best.value,
        test: Some(test),
        significant: true,
        max_cv,
        reason,
    })
}

pub fn autotune_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("optimize").join("autotune")
}

pub fn record_path(data_dir: &Path, fingerprint: &str, sha256: &str) -> PathBuf {
    autotune_dir(data_dir).join(format!("{fingerprint}-{}.json", &sha256[..sha256.len().min(16)]))
}

pub fn save(data_dir: &Path, rec: &AutotuneRecord) -> NanoResult<PathBuf> {
    let path = record_path(data_dir, &rec.machine.fingerprint, &rec.model.sha256);
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let json = serde_json::to_string_pretty(rec).map_err(|e| NanoError::Internal(e.to_string()))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json + "\n")?;
    std::fs::rename(&tmp, &path)?;
    Ok(path)
}

/// The record for (machine, model), if one exists and parses.
pub fn load(data_dir: &Path, fingerprint: &str, sha256: &str) -> NanoResult<Option<(PathBuf, AutotuneRecord)>> {
    let path = record_path(data_dir, fingerprint, sha256);
    if !path.is_file() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(&path)?;
    let rec: AutotuneRecord =
        serde_json::from_str(&raw).map_err(|e| NanoError::config("<autotune>", format!("{}: {e}", path.display())))?;
    if rec.schema != crate::AUTOTUNE_SCHEMA {
        return Err(NanoError::config("<autotune>", format!("{}: unknown schema `{}`", path.display(), rec.schema)));
    }
    Ok(Some((path, rec)))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Deterministic samples around `median` with relative spread `cv`.
    pub fn series(value: u32, median: f64, cv: f64, n: usize) -> Series {
        let pattern = [0.0, 1.0, -1.0, 0.5, -0.5, 1.5, -1.5, 0.25, -0.25];
        let s = (0..n).map(|i| median * (1.0 + cv * pattern[i % pattern.len()])).collect();
        Series::new(value, s)
    }

    /// Phase 9 smoke M1, Qwen3-0.6B decode medians (t/s) with their measured CVs.
    pub fn smoke_06b_decode() -> Vec<Series> {
        vec![series(2, 44.1, 0.035, 9), series(3, 55.8, 0.016, 9), series(4, 59.8, 0.062, 9)]
    }

    #[test]
    fn keeps_baseline_when_nothing_beats_the_band() {
        let s = vec![series(2, 50.0, 0.03, 9), series(3, 51.0, 0.03, 9), series(4, 49.0, 0.03, 9)];
        let c = choose(&s, 2, &CompareConfig::default()).unwrap();
        assert_eq!(c.value, 2);
        assert!(!c.significant);
        assert_eq!(c.best_median, 3);
    }

    #[test]
    fn prefers_fewer_threads_within_noise_of_best() {
        // 4 is 7 % above 3 but its CV is 6.2 % → band 12.4 %: 3 is chosen.
        let c = choose(&smoke_06b_decode(), 2, &CompareConfig::default()).unwrap();
        assert_eq!(c.value, 3, "{c:?}");
        assert!(c.significant);
        assert_eq!(c.best_median, 4);
        assert!(c.test.unwrap().delta_rel > 0.2);
    }

    #[test]
    fn picks_more_threads_when_clearly_better() {
        // Qwen3.5-0.8B smoke medians: 28.2 / 36.3 / 39.7 with CV ≤ 3.8 %.
        let s = vec![series(2, 28.2, 0.021, 9), series(3, 36.3, 0.038, 9), series(4, 39.7, 0.036, 9)];
        let c = choose(&s, 2, &CompareConfig::default()).unwrap();
        assert!(c.significant);
        assert!(c.value == 4 || c.value == 3, "{c:?}");
    }

    #[test]
    fn too_few_samples_never_count() {
        let s = vec![series(2, 10.0, 0.0, 2), series(4, 20.0, 0.0, 2)];
        let c = choose(&s, 2, &CompareConfig::default()).unwrap();
        assert_eq!(c.value, 2);
        assert!(choose(&s, 3, &CompareConfig::default()).is_none());
    }

    #[test]
    fn candidates_follow_td014() {
        let snap = ResourceSnapshot { logical_cores: 4, physical_cores: 2, affinity_cores: 4, ..Default::default() };
        assert_eq!(td014_candidates(&snap, 2), vec![2, 3, 4]);
        let a = ResourceSnapshot { logical_cores: 2, physical_cores: 2, affinity_cores: 2, ..Default::default() };
        assert_eq!(td014_candidates(&a, 2), vec![2, 3]);
        assert_eq!(td014_candidates(&snap, 1), vec![1, 2, 3, 4]);
    }

    #[test]
    fn memory_threshold() {
        let mut p = PairAnalysis {
            label_a: "a".into(),
            label_b: "b".into(),
            file_a: String::new(),
            file_b: String::new(),
            comparable: true,
            warnings: vec![],
            metrics: vec![],
            anon_a_mib: Some(485.0),
            anon_b_mib: Some(381.0),
            rss_a_mib: None,
            rss_b_mib: None,
            loadavg: (0.0, 0.0),
            noisy: false,
            max_cv: 0.0,
            energy_j: None,
        };
        assert!(p.anon_significant());
        assert_eq!(p.anon_saving_mib(), Some(104.0));
        p.anon_b_mib = Some(475.0);
        assert!(!p.anon_significant());
    }
}
