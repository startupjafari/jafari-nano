//! Evidence behind recommendations (PERFORMANCE_STRATEGY: "a strategy without [M] is
//! unverified until a benchmark confirms it").
//!
//! Two sources:
//! - the built-in [`catalog`] of measurements made by the project (Phase 0 spike, Phase 2/5
//!   reports, Phase 9 smoke). They were taken on the reference host (i5-12400, WSL2, 2C/4T),
//!   so for any other machine they explain a rule but never *verify* it;
//! - dynamic evidence built from an autotune record or from benchmark files of the
//!   machine at hand ([`Evidence::from_ab`]). Only this kind can verify a recommendation.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceKind {
    /// Two configurations measured against each other with repeats (A/B).
    AbMeasurement,
    /// A single measured quantity (no A/B), e.g. a memory size or a default value.
    Measurement,
    /// Literature or documentation, not re-measured by us ([L]).
    Literature,
    /// Budget arithmetic on measured inputs (footprint estimator calibrated in Phase 5).
    Arithmetic,
}

/// One piece of evidence. Recommendations embed full copies so a JSON report is
/// self-contained.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evidence {
    /// Stable id, e.g. `P0-THREADS-LB` or `autotune:threads:<fingerprint>:<sha16>`.
    pub id: String,
    pub kind: EvidenceKind,
    /// Where the numbers are: a document section or a result file path.
    pub source: String,
    pub summary: String,
    /// Machine the numbers come from (fingerprint or description).
    pub machine: Option<String>,
    /// loadavg(1m) range during the measurement.
    pub loadavg: Option<(f64, f64)>,
    /// Largest coefficient of variation among the compared series.
    pub max_cv: Option<f64>,
    /// Host or series noise above threshold: the verdict is a smoke, not an official A/B.
    pub noisy: bool,
    /// For A/B evidence: the difference exceeded the noise band and its CI excluded 0.
    pub significant: Option<bool>,
}

impl Evidence {
    /// Dynamic A/B evidence from a measurement on the machine at hand.
    #[allow(clippy::too_many_arguments)]
    pub fn from_ab(
        id: impl Into<String>,
        source: impl Into<String>,
        summary: impl Into<String>,
        machine: &str,
        loadavg: Option<(f64, f64)>,
        max_cv: Option<f64>,
        noisy: bool,
        significant: bool,
    ) -> Evidence {
        Evidence {
            id: id.into(),
            kind: EvidenceKind::AbMeasurement,
            source: source.into(),
            summary: summary.into(),
            machine: Some(machine.to_string()),
            loadavg,
            max_cv,
            noisy,
            significant: Some(significant),
        }
    }

    /// True if this is a significant A/B measurement on machine `fingerprint`.
    pub fn verifies_on(&self, fingerprint: &str) -> bool {
        self.kind == EvidenceKind::AbMeasurement
            && self.significant == Some(true)
            && self.machine.as_deref() == Some(fingerprint)
    }
}

/// Reference host of the built-in measurements.
pub const REFERENCE_HOST: &str = "ref:i5-12400/WSL2/4vCPU(2C4T)/11.7GiB/llama.cpp-b12859";

/// Ids of the built-in catalog (referenced by the rules in [`crate::recommend`]).
pub mod ids {
    pub const P0_THREADS_LB: &str = "P0-THREADS-LB";
    pub const P0_DIAG_NOREPACK: &str = "P0-DIAG-NOREPACK";
    pub const P0_DIAG_KVQ8: &str = "P0-DIAG-KVQ8";
    pub const P0_CTX_ANON: &str = "P0-CTX-ANON";
    pub const P0_CACHE_RAM_DEFAULT: &str = "P0-CACHE-RAM-DEFAULT";
    pub const P0_PREFIX_CACHE: &str = "P0-PREFIX-CACHE";
    pub const P2_B0_DEV: &str = "P2-B0-DEV";
    pub const P5_FOOTPRINT: &str = "P5-FOOTPRINT";
    pub const LIT_KVQ8_PPL: &str = "LIT-KVQ8-PPL";
    pub const LIT_PARALLEL_SLOTS: &str = "LIT-PARALLEL-SLOTS";
    pub const P9_THREADS_SMOKE: &str = "P9-THREADS-SMOKE";
    pub const P9_KV_SMOKE: &str = "P9-KV-SMOKE";
    pub const P9_REPACK_SMOKE: &str = "P9-REPACK-SMOKE";
    pub const P9_LIFECYCLE_SMOKE: &str = "P9-LIFECYCLE-SMOKE";
    pub const P9_PROFILE_A_KV: &str = "P9-PROFILE-A-KV";
    pub const P9_ENERGY: &str = "P9-ENERGY";
}

fn builtin(
    id: &str,
    kind: EvidenceKind,
    source: &str,
    summary: &str,
    loadavg: Option<(f64, f64)>,
    significant: Option<bool>,
) -> Evidence {
    Evidence {
        id: id.to_string(),
        kind,
        source: source.to_string(),
        summary: summary.to_string(),
        machine: Some(REFERENCE_HOST.to_string()),
        loadavg,
        max_cv: None,
        // Every built-in measurement was taken on a non-isolated WSL2 host (R-15).
        noisy: true,
        significant,
    }
}

/// Built-in measurements. Numbers are copied from the cited documents; nothing here is
/// estimated. Phase 9 smoke entries: `docs/phases/PHASE-9.md` §3.
pub fn catalog() -> Vec<Evidence> {
    use EvidenceKind::*;
    use ids::*;
    vec![
        builtin(
            P0_THREADS_LB,
            AbMeasurement,
            "research/phase0-spike/RESULTS.md, Profile B llama-bench (-r 3, t=1..4)",
            "2C/4T under background load: t=4 worst on 12/12 models (Qwen3-0.6B tg128 27.8 vs 54.8 t/s at t=3; \
             SmolLM2 94.5 vs 183.4); t=3 best on 11/12 for decode and prefill",
            Some((2.08, 6.72)),
            Some(true),
        ),
        builtin(
            P0_DIAG_NOREPACK,
            AbMeasurement,
            "research/phase0-spike/RESULTS.md, Diagnostics (diag.py, 3 reps, median, t=2, ctx 4096)",
            "anon after load repack→no-repack: Qwen3.5-0.8B 322→162 MiB, decode 31.4→32.4 t/s; Qwen3-0.6B 709→504 MiB, \
             decode 47.1→44.8 (−5 %); Qwen3.5-4B 1573→275 MiB, decode 6.5→7.2 (+11 %)",
            Some((3.4, 4.1)),
            Some(true),
        ),
        builtin(
            P0_DIAG_KVQ8,
            AbMeasurement,
            "research/phase0-spike/RESULTS.md, Diagnostics (kv f16 vs q8_0, Profile A, long prompt)",
            "Qwen3-0.6B ctx 2048: anon 485→381 MiB (−104), decode 31.4→34.0 t/s, CPU s/request 9.8→12.7 (+30 %)",
            Some((4.0, 5.1)),
            Some(true),
        ),
        builtin(
            P0_CTX_ANON,
            Measurement,
            "research/phase0-spike/RESULTS.md, Profile A (ctx 2048) vs B (ctx 4096), anon MiB",
            "Qwen3-0.6B anon 514.8 (ctx 2048) vs 738.8 MiB (ctx 4096); Qwen3.5-0.8B 374.1 vs 398.1 (hybrid: KV only in \
             part of the layers)",
            Some((2.08, 6.72)),
            None,
        ),
        builtin(
            P0_CACHE_RAM_DEFAULT,
            Measurement,
            "docs/TECHNICAL_DECISIONS.md TD-015 (Phase 0 finding)",
            "llama-server b12859 defaults to --cache-ram 8192 MiB; the engine must pass it from the budget",
            None,
            None,
        ),
        builtin(
            P0_PREFIX_CACHE,
            Measurement,
            "research/phase0-spike/RESULTS.md, Profile B, long TTFT vs cached TTFT",
            "repeated long prefix: SmolLM2 2803.8 → 15.4 ms; Qwen3.5-0.8B 3604.8 → 69.2 ms; Qwen3-0.6B 3192.8 → 39.8 ms",
            Some((2.08, 6.72)),
            None,
        ),
        builtin(
            P2_B0_DEV,
            AbMeasurement,
            "docs/phases/PHASE-2.md §3.1 (B-0, dev 325 tasks, smoke)",
            "Profile B: Qwen3.5-0.8B 57.5 % [52.1, 62.8], 3.14 CPU-s/correct, VmHWM 712 MiB; Qwen3.5-2B 69.8 % \
             [64.6, 74.6], 5.34 CPU-s/correct, VmHWM 1422 MiB",
            Some((2.63, 4.52)),
            Some(true),
        ),
        builtin(
            P5_FOOTPRINT,
            Arithmetic,
            "docs/phases/PHASE-5.md §1.8 (footprint estimator, calibrated on Phase 0)",
            "estimate ≥ measured and ≤ 1.35× on five Phase 0 cases (ctx 4096); KV = bytes/token × ctx × type factor \
             (q8_0 = 34/64)",
            None,
            None,
        ),
        builtin(
            LIT_KVQ8_PPL,
            Literature,
            "PERFORMANCE_STRATEGY.md R5 [L]",
            "q8_0 KV cache: ~0 perplexity loss in llama.cpp reports; not re-measured by us",
            None,
            None,
        ),
        builtin(
            LIT_PARALLEL_SLOTS,
            Literature,
            "PERFORMANCE_STRATEGY.md C12 [L]",
            "batching helps throughput, not interactive latency; slots cost KV per slot",
            None,
            None,
        ),
        builtin(
            P9_THREADS_SMOKE,
            AbMeasurement,
            "docs/phases/PHASE-9.md §3.1 (llama-bench pp256/tg64, 3 rounds × 3 reps, rotating order, no-repack)",
            "near-quiet start (loadavg 0.61, rising with back-to-back runs): t=4 best for both models. Qwen3.5-0.8B \
             tg 28.2/36.3/39.7 t/s at t=2/3/4 (CV ≤ 3.8 %), pp 205.6/254.7/332.1; Qwen3-0.6B tg 44.1/55.8/59.8 \
             (t=4 CV 6.2 %), pp 273.5/339.2/411.2. Under foreign load (loadavg 2.3–5.9, 2×2 reps) Qwen3-0.6B tg \
             34.6/21.2/10.5 (CV 8/50/94 %): t=4 worst again, as in Phase 0 — the optimum depends on host load",
            Some((0.61, 5.94)),
            Some(true),
        ),
        builtin(
            P9_KV_SMOKE,
            AbMeasurement,
            "docs/phases/PHASE-9.md §3.2 (nano-bench runtime, ctx 2048, t=2, no-repack, 5–7 requests, f16 → q8_0)",
            "Qwen3-0.6B (dense): anon 286.8→182.1 MiB short, 310.7→206.5 long (−104); pp1536 CPU/request \
             18.44→35.59 s (+93 %), pp 200.7→93.8 t/s, TTFT 7655→16369 ms; short prompt and decode: no significant \
             change. Qwen3.5-0.8B (hybrid): anon −10/−9 MiB (below threshold), long CPU +15 %, pp −15 %",
            Some((1.55, 2.24)),
            Some(true),
        ),
        builtin(
            P9_REPACK_SMOKE,
            AbMeasurement,
            "docs/phases/PHASE-9.md §3.3 (nano-bench runtime pp256/tg64, ctx 2048, t=2, 7 requests, repack → no-repack)",
            "Qwen3-0.6B: anon 502.2→297.7 MiB (−204.5), RSS 892.6→689.7, decode 36.57→33.80 t/s (−7.6 %, \
             significant); Qwen3.5-0.8B: anon 342.1→181.3 (−160.8), decode 29.38→28.01 (−4.7 %, within noise)",
            Some((1.99, 2.29)),
            Some(true),
        ),
        builtin(
            P9_PROFILE_A_KV,
            AbMeasurement,
            "docs/phases/PHASE-9.md §3.4 (Docker Profile A: cpuset 0,2, 2 GiB, Qwen3-0.6B pp1536/tg32, 7 requests)",
            "f16 → q8_0: anon 311.3→206.9 MiB, dedicated cgroup memory.peak 326.5→221.8 MiB; CPU/request \
             19.03→42.42 s (+123 %), pp 194.6→72.5 t/s, TTFT 7893→21176 ms; decode within noise (CV 13 %)",
            Some((1.13, 4.53)),
            Some(true),
        ),
        builtin(
            P9_LIFECYCLE_SMOKE,
            Measurement,
            "docs/phases/PHASE-9.md §3.5 (nano-bench cold_start, 3 cold/warm pairs, ctx 2048, t=2; SIGTERM unload ×3)",
            "Qwen3-0.6B: cold ready 1565 ms, warm 390, unload 157 (loadavg 6.2); Qwen3.5-0.8B: cold ready 2031 ms, \
             warm 545, unload 273 (loadavg 5.7). Guest page cache only (WSL2)",
            Some((5.71, 6.2)),
            None,
        ),
        builtin(
            P9_ENERGY,
            Measurement,
            "docs/phases/PHASE-9.md §3.5",
            "WSL2 kernel 6.18: no /sys/class/powercap; perf `power` PMU present without energy-* events → energy not \
             measured",
            None,
            None,
        ),
    ]
}

/// Look up a built-in evidence item.
pub fn get(id: &str) -> Option<Evidence> {
    catalog().into_iter().find(|e| e.id == id)
}

/// Built-in evidence by ids; unknown ids are a programming error caught by tests.
pub fn many(list: &[&str]) -> Vec<Evidence> {
    list.iter().filter_map(|id| get(id)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_ids_are_unique_and_complete() {
        let c = catalog();
        let mut seen = std::collections::BTreeSet::new();
        for e in &c {
            assert!(seen.insert(e.id.clone()), "duplicate {}", e.id);
            assert!(!e.summary.is_empty() && !e.source.is_empty());
            // Built-ins never verify a recommendation on another machine.
            assert!(!e.verifies_on("deadbeef"));
        }
        for id in [
            ids::P0_THREADS_LB,
            ids::P0_DIAG_NOREPACK,
            ids::P0_DIAG_KVQ8,
            ids::P0_CTX_ANON,
            ids::P0_CACHE_RAM_DEFAULT,
            ids::P0_PREFIX_CACHE,
            ids::P2_B0_DEV,
            ids::P5_FOOTPRINT,
            ids::LIT_KVQ8_PPL,
            ids::LIT_PARALLEL_SLOTS,
            ids::P9_THREADS_SMOKE,
            ids::P9_KV_SMOKE,
            ids::P9_REPACK_SMOKE,
            ids::P9_LIFECYCLE_SMOKE,
            ids::P9_PROFILE_A_KV,
            ids::P9_ENERGY,
        ] {
            assert!(get(id).is_some(), "{id}");
        }
    }

    #[test]
    fn dynamic_ab_verifies_only_its_machine() {
        let e = Evidence::from_ab("x", "f.json", "s", "abc", Some((0.1, 0.2)), Some(0.02), false, true);
        assert!(e.verifies_on("abc"));
        assert!(!e.verifies_on("other"));
        let ns = Evidence::from_ab("x", "f.json", "s", "abc", None, None, false, false);
        assert!(!ns.verifies_on("abc"));
    }
}
