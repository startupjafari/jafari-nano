//! `jafari-nano hardware [--watch SECONDS [--count N]]`.

use crate::cli::HardwareArgs;
use crate::commands::info::platform_line;
use crate::context::{Context, profile_label};
use crate::i18n::catalog::{info as m, ui};
use crate::output::{Report, Text, bytes, emit_line, opt, opt_bytes};
use crate::tr;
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
    let na = tr!(ui::NOT_AVAILABLE);
    let cores = |q: f32| tr!(ui::CORES, n = q);
    let mut t = Text::new();
    t.section(&tr!(m::SECTION_PLATFORM)).kv(&tr!(m::SYSTEM), platform_line(&res.os));
    t.section("CPU")
        .kv(&tr!(m::MODEL), opt(s.cpu.model_name.as_deref(), &tr!(ui::UNKNOWN)))
        .kv(&tr!(m::ARCH), &s.cpu.arch)
        .kv("SIMD", if s.cpu.features.is_empty() { tr!(m::NONE_DETECTED) } else { s.cpu.features.join(" ") })
        .kv(&tr!(m::LOGICAL_HOST), s.logical_cores)
        .kv(
            &tr!(m::ALLOWED_CPUS),
            if res.topology.affinity.is_empty() {
                s.affinity_cores.to_string()
            } else {
                format!("{} {:?}", s.affinity_cores, res.topology.affinity)
            },
        )
        .kv(
            &tr!(m::PHYSICAL_CORES),
            if res.topology.smt_in_affinity {
                tr!(m::PHYSICAL_VIA_SMT, n = s.physical_cores, method = res.topology.method)
            } else {
                tr!(m::PHYSICAL_VIA, n = s.physical_cores, method = res.topology.method)
            },
        )
        .kv(&tr!(m::CPU_QUOTA), opt(s.cpu_quota_cores.map(cores), &tr!(ui::NONE)))
        .kv(&tr!(m::USABLE_CORES), s.usable_cores())
        .kv(&tr!(m::DEFAULT_THREADS), format!("{} (TD-014)", s.default_threads()))
        .kv(&tr!(m::LOAD_1M), opt(s.load_avg_1m, &tr!(ui::UNKNOWN)));
    t.section(&tr!(m::SECTION_MEMORY))
        .kv(
            &tr!(m::HOST_TOTAL),
            if s.host_ram_total_bytes > 0 { bytes(s.host_ram_total_bytes) } else { tr!(ui::UNKNOWN) },
        )
        .kv(&tr!(m::LIMIT_CGROUP), opt_bytes(s.ram_limit_bytes, &tr!(ui::NONE)))
        .kv(&tr!(m::AVAILABLE_NOW), bytes(s.ram_available_bytes))
        .kv(&tr!(m::HARDWARE_PROFILE), profile_label(res.hardware_profile()));
    match &res.cgroup {
        Some(cg) => {
            t.section(&format!("cgroup v{}", cg.version))
                .kv(&tr!(m::PATH), &cg.path)
                .kv("memory.max", opt_bytes(cg.memory_max_bytes, "max"))
                .kv("memory.current", opt_bytes(cg.memory_current_bytes, &na))
                .kv("memory.peak", opt_bytes(cg.memory_peak_bytes, &na))
                .kv("cpu.max", opt(cg.cpu_quota_cores.map(cores), "max"))
                .kv(&tr!(m::CPUSET_EFFECTIVE), opt(cg.cpuset_cpus_effective.as_deref(), &na));
        }
        None => {
            t.section("cgroup").line(tr!(m::NOT_DETECTED));
        }
    }
    t.section("GPU");
    if s.gpus.is_empty() {
        t.line(tr!(m::GPU_NONE_DETECTED));
    }
    for g in &s.gpus {
        let apis: Vec<String> = g.apis.iter().map(|a| format!("{a:?}").to_lowercase()).collect();
        t.kv(
            &format!("#{}", g.index),
            tr!(
                m::GPU_LINE,
                name = g.name,
                vendor = format!("{:?}", g.vendor),
                total = opt_bytes(g.vram_total_bytes, &na),
                free = opt_bytes(g.vram_free_bytes, &na),
                apis = if apis.is_empty() { tr!(m::GPU_NO_API) } else { apis.join(",") }
            ),
        );
    }
    t.line(tr!(m::GPU_DISCLAIMER));
    if !res.unknown.is_empty() {
        t.section(&tr!(m::SECTION_NOT_DETECTED)).line(format!("  {}", res.unknown.join(", ")));
    }
    if !res.notes.is_empty() {
        t.section(&tr!(m::SECTION_NOTES));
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
        let na = tr!(ui::NOT_AVAILABLE);
        let human = tr!(
            m::WATCH_LINE,
            t = format!("{:>6}", sample.elapsed_ms),
            rss = opt_bytes(sample.rss_bytes, &na),
            peak = opt_bytes(sample.rss_peak_bytes, &na),
            cpu = opt(cores.map(|c| tr!(ui::CORES, n = format!("{c:.3}"))), "-"),
            current = opt_bytes(sample.cgroup_memory_current_bytes, &na),
            cpeak = opt_bytes(sample.cgroup_memory_peak_bytes, &na)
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
