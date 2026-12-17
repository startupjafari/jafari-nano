//! Stage 11: the report (ТЗ-3 §27): JSON for machines, Markdown for people.
//!
//! Every number names where it came from: source files with SHA-256, hardware and load,
//! versions, seed, calibration / evaluation / sensitivity text identities, the algorithm per
//! tensor, sizes with **all** bytes counted, quality before and after on held-out text,
//! prefill / decode speed, TTFT, RSS, and the time the optimization took.

use crate::assemble::Precision;
use crate::bench::Speed;
use crate::data::TextId;
use crate::guard::{GuardOutcome, Quality};
use crate::hw::Hardware;
use crate::pipeline::{Built, Prepared, StatsSummary};
use crate::profile::Targets;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageTiming {
    pub stage: String,
    pub seconds: f64,
    pub cpu_seconds: Option<f64>,
    /// Results were taken from the work directory (an earlier run).
    pub resumed: bool,
}

/// How the runtime holds the kept model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeSummary {
    pub native_tensors: usize,
    pub decoded_tensors: usize,
    pub runtime_weight_bytes: u64,
    /// Run-time format → tensor count.
    pub formats: BTreeMap<String, usize>,
}

impl From<&nano_runtime::jng::JngRunReport> for RuntimeSummary {
    fn from(r: &nano_runtime::jng::JngRunReport) -> Self {
        let mut formats = BTreeMap::new();
        for t in &r.tensors {
            *formats.entry(t.runtime.clone()).or_insert(0) += 1;
        }
        Self {
            native_tensors: r.native_tensors,
            decoded_tensors: r.decoded_tensors,
            runtime_weight_bytes: r.runtime_weight_bytes,
            formats,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceInfo {
    pub dir: String,
    pub architecture: String,
    pub files: Vec<nano_license::FileRecord>,
    pub bytes: u64,
    pub total_params: u64,
    pub body_params: u64,
    pub embedding_params: u64,
    pub layers: usize,
    pub hidden: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DataIds {
    pub heldout: TextId,
    pub calibration: Option<TextId>,
    pub sensitivity: Option<TextId>,
    pub ctx: usize,
    pub heldout_tokens_scored: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub status: String,
    pub tool: String,
    pub seed: u64,
    pub source: SourceInfo,
    pub license: String,
    pub license_conditions: Vec<String>,
    pub hardware: Hardware,
    pub targets: Targets,
    pub data: DataIds,
    pub statistics: StatsSummary,
    pub quality_before: Quality,
    pub quality_after: Option<Quality>,
    pub guard: GuardOutcome,
    /// Predicted mean KL of the kept plan (`Σ s_t·D_t`), next to the measured one.
    pub predicted_kl: Option<f64>,
    pub output_bytes: Option<u64>,
    /// All bytes of the `.jng` × 8 / all parameters (embeddings, norms, sections included).
    pub effective_bits_file: Option<f64>,
    /// True stored bits of the decoder linear weights / their parameters.
    pub body_bits: Option<f64>,
    pub bit_exact_tensors: Option<usize>,
    pub tensors: BTreeMap<String, Precision>,
    pub runtime: Option<RuntimeSummary>,
    pub speed_before: Option<Speed>,
    pub speed_after: Option<Speed>,
    pub stages: Vec<StageTiming>,
    pub optimization_seconds: f64,
    pub optimization_cpu_seconds: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
pub fn build(
    p: &Prepared,
    guard: &GuardOutcome,
    kept: Option<&Built>,
    last: Option<&Built>,
    runtime: Option<RuntimeSummary>,
    speed_before: Option<Speed>,
    speed_after: Option<Speed>,
    bit_exact: Option<usize>,
    stages: Vec<StageTiming>,
    seconds: f64,
    cpu: Option<f64>,
) -> Report {
    let shown = kept.or(last);
    let quality_after = guard.kept.map(|i| guard.attempts[i].quality);
    Report {
        status: if guard.kept.is_some() { "passed".into() } else { "failed-quality-guard".into() },
        tool: concat!("nano-pipeline ", env!("CARGO_PKG_VERSION")).into(),
        seed: p.cfg.seed,
        source: SourceInfo {
            dir: p.cfg.model_dir.display().to_string(),
            architecture: p.info.architecture.clone(),
            files: p.source_files.clone(),
            bytes: p.source_files.iter().map(|f| f.size).sum(),
            total_params: p.info.total_params,
            body_params: p.info.body_params,
            embedding_params: p.info.embedding_params,
            layers: p.info.layers,
            hidden: p.info.hidden,
        },
        license: p.license.license.clone(),
        license_conditions: p.license.conditions.clone(),
        hardware: p.hardware.clone(),
        targets: p.targets.clone(),
        data: DataIds {
            heldout: p.heldout_id.clone(),
            calibration: p.calibration_id.clone(),
            sensitivity: p.sensitivity_id.clone(),
            ctx: p.cfg.ctx,
            heldout_tokens_scored: p.reference.scored(),
        },
        statistics: p.stats_summary.clone(),
        quality_before: Quality {
            tokens_scored: p.reference.scored(),
            ppl: p.reference.ppl(),
            ppl_ref: p.reference.ppl(),
            ppl_ratio: 1.0,
            mean_kl: 0.0,
            top1_agreement: 1.0,
            top1_accuracy: p.reference.top1_accuracy(),
            seconds: 0.0,
        },
        quality_after,
        guard: guard.clone(),
        predicted_kl: shown.and_then(|b| b.plan.predicted_kl),
        output_bytes: shown.map(|b| b.file_bytes),
        effective_bits_file: shown.map(|b| b.file_bytes as f64 * 8.0 / p.info.total_params as f64),
        body_bits: shown.map(|b| b.plan.body_bits).filter(|v| v.is_finite()),
        bit_exact_tensors: bit_exact,
        tensors: shown.map(|b| b.precision.clone()).unwrap_or_default(),
        runtime,
        speed_before,
        speed_after,
        stages,
        optimization_seconds: seconds,
        optimization_cpu_seconds: cpu,
    }
}

fn mib(b: u64) -> f64 {
    b as f64 / (1u64 << 20) as f64
}

fn opt<T: std::fmt::Display>(v: Option<T>) -> String {
    v.map_or_else(|| "—".into(), |x| x.to_string())
}

/// Markdown rendering (English, like the rest of the generated artifacts).
pub fn markdown(r: &Report) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "# Jafari Nano Optimization report\n");
    let _ = writeln!(s, "- **Status:** {}", r.status);
    let _ = writeln!(
        s,
        "- **Profile:** {}{}",
        r.targets.profile.name(),
        r.targets.resolved_from.as_ref().map(|x| format!(" → {x}")).unwrap_or_default()
    );
    let _ = writeln!(
        s,
        "- **Source:** `{}` ({}, {} parameters, {:.1} MiB)",
        r.source.dir,
        r.source.architecture,
        r.source.total_params,
        mib(r.source.bytes)
    );
    for f in &r.source.files {
        let _ = writeln!(s, "  - `{}` {} bytes, sha256 `{}`", f.path, f.size, f.sha256);
    }
    let _ = writeln!(
        s,
        "- **License:** {} (conditions: {})",
        r.license,
        if r.license_conditions.is_empty() { "none".into() } else { r.license_conditions.join("; ") }
    );
    let _ = writeln!(s, "- **Tool:** {}; seed {}", r.tool, r.seed);
    let h = &r.hardware;
    let _ = writeln!(
        s,
        "- **Hardware:** {} ({} logical CPUs, {} physical cores, ISA {}), RAM {} MiB, load average at start {} — timings on a shared machine are noisy (TD-040); per-CPU-second rates are the comparable ones",
        opt(h.cpu_model.clone()),
        h.logical_cpus,
        opt(h.physical_cores),
        h.isa,
        opt(h.ram_total_bytes.map(|b| b >> 20)),
        opt(h.load_average.clone())
    );
    let _ = writeln!(
        s,
        "- **Held-out text:** `{}` tokens {}..{} (sha256 `{}`), ctx {}, {} positions scored",
        r.data.heldout.path,
        r.data.heldout.token_start,
        r.data.heldout.token_end,
        r.data.heldout.sha256,
        r.data.ctx,
        r.data.heldout_tokens_scored
    );
    if let Some(c) = &r.data.calibration {
        let _ = writeln!(
            s,
            "- **Calibration text:** `{}` tokens {}..{} (sha256 `{}`)",
            c.path, c.token_start, c.token_end, c.sha256
        );
    }
    if let Some(c) = &r.data.sensitivity {
        let _ = writeln!(s, "- **Sensitivity sample:** `{}` tokens {}..{}", c.path, c.token_start, c.token_end);
    }

    let _ = writeln!(s, "\n## Size\n");
    let _ = writeln!(s, "| | value |\n|---|---|");
    let _ = writeln!(s, "| source bytes | {} ({:.1} MiB) |", r.source.bytes, mib(r.source.bytes));
    let _ = writeln!(s, "| output bytes | {} |", opt(r.output_bytes.map(|b| format!("{b} ({:.1} MiB)", mib(b)))));
    let _ = writeln!(
        s,
        "| effective bits / parameter (all file bytes) | {} |",
        opt(r.effective_bits_file.map(|v| format!("{v:.3}")))
    );
    let _ = writeln!(
        s,
        "| body bits / weight (decoder linears, true stored bytes) | {} |",
        opt(r.body_bits.map(|v| format!("{v:.3}")))
    );
    if let Some(n) = r.bit_exact_tensors {
        let _ = writeln!(s, "| bit-exact tensors (lossless check) | {n} |");
    }

    let _ = writeln!(s, "\n## Quality (held-out)\n");
    let _ =
        writeln!(s, "| | ppl | ppl ratio | mean KL | top-1 agreement | top-1 accuracy |\n|---|---|---|---|---|---|");
    let q = &r.quality_before;
    let _ = writeln!(s, "| source | {:.3} | 1 | 0 | 1 | {:.4} |", q.ppl, q.top1_accuracy);
    for a in &r.guard.attempts {
        let q = &a.quality;
        let _ = writeln!(
            s,
            "| attempt {} ({}, {:.3} body bits){} | {:.3} | {:.4} | {:.4} | {:.4} | {:.4} |",
            a.iteration,
            a.method,
            a.body_bits,
            if a.passed { " ✓" } else { " ✗" },
            q.ppl,
            q.ppl_ratio,
            q.mean_kl,
            q.top1_agreement,
            q.top1_accuracy
        );
    }
    let t = &r.guard.thresholds;
    let _ = writeln!(
        s,
        "\nThresholds: mean KL ≤ {}, ppl ratio ≤ {}, top-1 agreement ≥ {}.",
        t.max_kl, t.max_ppl_ratio, t.min_top1
    );
    if let Some(p) = r.predicted_kl {
        let _ = writeln!(s, "Predicted mean KL of the plan (Σ s·D): {p:.4}.");
    }
    for a in r.guard.attempts.iter().filter(|a| !a.passed) {
        let _ = writeln!(s, "- attempt {} failed: {}", a.iteration, a.failures.join("; "));
    }

    let _ = writeln!(s, "\n## Runtime\n");
    if let Some(rt) = &r.runtime {
        let _ = writeln!(
            s,
            "{} tensors repacked natively (stay compressed, fused kernels), {} decoded; weights in RAM {:.1} MiB; formats: {}.",
            rt.native_tensors,
            rt.decoded_tensors,
            mib(rt.runtime_weight_bytes),
            rt.formats.iter().map(|(k, v)| format!("{k} ×{v}")).collect::<Vec<_>>().join(", ")
        );
    }
    let _ = writeln!(
        s,
        "\n| | threads | prefill tok/s | prefill tok/CPU·s | TTFT s | decode tok/s | decode tok/CPU·s | weights MiB | RSS MiB (in-process) |\n|---|---|---|---|---|---|---|---|---|"
    );
    for (name, sp) in [("source (bf16)", &r.speed_before), ("optimized", &r.speed_after)] {
        if let Some(v) = sp {
            let _ = writeln!(
                s,
                "| {name} | {} | {:.1} | {} | {:.3} | {:.2} | {} | {:.1} | {} |",
                v.threads,
                v.prefill_tokens_per_second,
                opt(v.prefill_tokens_per_cpu_second.map(|x| format!("{x:.1}"))),
                v.ttft_seconds,
                v.decode_tokens_per_second,
                opt(v.decode_tokens_per_cpu_second.map(|x| format!("{x:.2}"))),
                mib(v.weight_bytes),
                opt(v.rss_bytes.map(|b| b >> 20))
            );
        }
    }

    let _ = writeln!(s, "\n## Stages\n\n| stage | wall s | CPU s | resumed |\n|---|---|---|---|");
    for st in &r.stages {
        let _ = writeln!(
            s,
            "| {} | {:.1} | {} | {} |",
            st.stage,
            st.seconds,
            opt(st.cpu_seconds.map(|c| format!("{c:.1}"))),
            st.resumed
        );
    }
    let _ = writeln!(
        s,
        "\nTotal: {:.1} s wall, {} CPU s.",
        r.optimization_seconds,
        opt(r.optimization_cpu_seconds.map(|c| format!("{c:.1}")))
    );

    let _ = writeln!(
        s,
        "\n## Tensors\n\n| tensor | spec | codec | algorithm | bits | out err | native |\n|---|---|---|---|---|---|---|"
    );
    for (name, t) in &r.tensors {
        let _ = writeln!(
            s,
            "| `{name}` | {} | {} | {} | {:.3} | {} | {} |",
            t.spec,
            t.codec,
            opt(t.algorithm.clone()),
            t.bits,
            opt(t.out_err.map(|e| format!("{e:.2e}"))),
            if t.native { "yes" } else { "no" }
        );
    }
    s
}
