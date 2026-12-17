//! `jafari-nano hardware [--watch SECONDS [--count N]]`.

use crate::cli::HardwareArgs;
use crate::commands::info::platform_line;
use crate::context::{Context, profile_label};
use crate::output::{Report, Text, bytes, emit_line, opt, opt_bytes};
use nano_core::{NanoResult, ResourceSnapshot};
use nano_resources::{ProcessMonitor, ResourceReport};
use serde::Serialize;
use std::time::Duration;

#[derive(Debug, Serialize)]
struct Hardware<'a> {
    #[serde(flatten)]
    report: &'a ResourceReport,
    usable_cores: f32,
    default_threads: u32,
    effective_ram_bytes: Option<u64>,
    hardware_profile: nano_core::HardwareProfile,
}

pub fn run(ctx: &Context, args: &HardwareArgs) -> NanoResult<Report> {
    if let Some(cmd) = &args.command {
        let cfg = ctx.config()?.config.clone();
        return super::platform::hardware(ctx, cmd, &cfg);
    }
    if let Some(secs) = args.watch {
        return watch(ctx, Duration::from_secs(secs), args.count);
    }
    let res = ctx.resources();
    let s = &res.snapshot;
    let out = Hardware {
        report: res,
        usable_cores: s.usable_cores(),
        default_threads: s.default_threads(),
        effective_ram_bytes: res.effective_ram_bytes(),
        hardware_profile: res.hardware_profile(),
    };
    Report::new(&out, render(res, s))
}

fn render(res: &ResourceReport, s: &ResourceSnapshot) -> String {
    let mut t = Text::new();
    t.section("Platform").kv("system", platform_line(&res.os));
    t.section("CPU")
        .kv("model", opt(s.cpu.model_name.as_deref(), "unknown"))
        .kv("arch", &s.cpu.arch)
        .kv("SIMD", if s.cpu.features.is_empty() { "none detected".to_string() } else { s.cpu.features.join(" ") })
        .kv("logical CPUs (host)", s.logical_cores)
        .kv(
            "allowed CPUs",
            if res.topology.affinity.is_empty() {
                s.affinity_cores.to_string()
            } else {
                format!("{} {:?}", s.affinity_cores, res.topology.affinity)
            },
        )
        .kv(
            "physical cores",
            format!(
                "{} (via {}{})",
                s.physical_cores,
                res.topology.method,
                if res.topology.smt_in_affinity { ", SMT siblings in the set" } else { "" }
            ),
        )
        .kv("CPU quota", opt(s.cpu_quota_cores.map(|q| format!("{q} cores")), "none"))
        .kv("usable cores", s.usable_cores())
        .kv("default threads", format!("{} (TD-014)", s.default_threads()))
        .kv("load (1 min)", opt(s.load_avg_1m, "unknown"));
    t.section("Memory")
        .kv("host total", if s.host_ram_total_bytes > 0 { bytes(s.host_ram_total_bytes) } else { "unknown".into() })
        .kv("limit (cgroup)", opt_bytes(s.ram_limit_bytes, "none"))
        .kv("available now", bytes(s.ram_available_bytes))
        .kv("hardware profile", profile_label(res.hardware_profile()));
    match &res.cgroup {
        Some(cg) => {
            t.section(&format!("cgroup v{}", cg.version))
                .kv("path", &cg.path)
                .kv("memory.max", opt_bytes(cg.memory_max_bytes, "max"))
                .kv("memory.current", opt_bytes(cg.memory_current_bytes, "n/a"))
                .kv("memory.peak", opt_bytes(cg.memory_peak_bytes, "n/a"))
                .kv("cpu.max", opt(cg.cpu_quota_cores.map(|q| format!("{q} cores")), "max"))
                .kv("cpuset (effective)", opt(cg.cpuset_cpus_effective.as_deref(), "n/a"));
        }
        None => {
            t.section("cgroup").line("  not detected");
        }
    }
    t.section("GPU");
    if s.gpus.is_empty() {
        t.line("  none detected (CPU only)");
    }
    for g in &s.gpus {
        let apis: Vec<String> = g.apis.iter().map(|a| format!("{a:?}").to_lowercase()).collect();
        t.kv(
            &format!("#{}", g.index),
            format!(
                "{} [{:?}] VRAM {} free {} apis: {}",
                g.name,
                g.vendor,
                opt_bytes(g.vram_total_bytes, "n/a"),
                opt_bytes(g.vram_free_bytes, "n/a"),
                if apis.is_empty() { "none found".to_string() } else { apis.join(",") }
            ),
        );
    }
    t.line("  (detection only: a GPU listed here is not a support claim)");
    if !res.unknown.is_empty() {
        t.section("Not detected").line(format!("  {}", res.unknown.join(", ")));
    }
    if !res.notes.is_empty() {
        t.section("Notes");
        for n in &res.notes {
            t.line(format!("  - {n}"));
        }
    }
    t.finish()
}

/// Stream samples of this process and its cgroup. JSON mode prints one object per line.
fn watch(ctx: &Context, every: Duration, count: Option<u64>) -> NanoResult<Report> {
    let monitor = ProcessMonitor::new();
    let mut prev = None;
    let mut n = 0u64;
    loop {
        let sample = monitor.sample()?;
        let cores = prev.as_ref().and_then(|p| sample.cpu_cores_since(p));
        let human = format!(
            "t={:>6}ms rss={} peak={} cpu={} cgroup.current={} cgroup.peak={}",
            sample.elapsed_ms,
            opt_bytes(sample.rss_bytes, "n/a"),
            opt_bytes(sample.rss_peak_bytes, "n/a"),
            opt(cores.map(|c| format!("{c:.3} cores")), "-"),
            opt_bytes(sample.cgroup_memory_current_bytes, "n/a"),
            opt_bytes(sample.cgroup_memory_peak_bytes, "n/a"),
        );
        emit_line(&sample, &human, ctx.json)?;
        prev = Some(sample);
        n += 1;
        if count.is_some_and(|c| n >= c) {
            return Ok(Report::empty());
        }
        std::thread::sleep(every);
    }
}
