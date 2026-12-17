//! Smoke run of the Hardware Analyzer on this machine.
//!
//! ```text
//! cargo run --release -p nano-resources --example hardware_report -- [--read-dir DIR] [--read-mib N] [--threads N] [--json]
//! ```
//!
//! Measures memory bandwidth (~1.5 s), optionally the sequential read speed of `DIR`, prints
//! the report and recommendations for a few reference models. Use `--release`: a debug
//! build measures the compiler, not the memory (the report says so).

use nano_resources::{
    HardwareOptions, ModelRequirements, ReadTestOptions, RecommendOptions, detect_hardware, kv_bytes_per_token,
    recommend,
};
use std::path::PathBuf;

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut read_dir, mut read_mib, mut json, mut threads) = (None::<PathBuf>, 512u64, false, None::<u32>);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--read-dir" => read_dir = args.next().map(PathBuf::from),
            "--read-mib" => read_mib = args.next().and_then(|v| v.parse().ok()).unwrap_or(read_mib),
            "--json" => json = true,
            "--threads" => threads = args.next().and_then(|v| v.parse().ok()),
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
    }
    let opts = HardwareOptions {
        measure_memory_bandwidth: true,
        read_test: read_dir
            .clone()
            .map(|d| ReadTestOptions { file_bytes: read_mib * 1024 * 1024, ..ReadTestOptions::new(d) }),
        bandwidth: nano_resources::BandwidthOptions { threads, ..Default::default() },
    };
    let report = detect_hardware(&opts);
    if json {
        println!("{}", serde_json::to_string_pretty(&report).expect("serialisable"));
        return;
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let c = &report.cpu;
    println!(
        "CPU      {} / {} ({})",
        c.vendor.as_deref().unwrap_or("?"),
        c.model_name.as_deref().unwrap_or("?"),
        c.architecture
    );
    println!("cores    {} physical usable, {} logical, sockets {:?}", c.physical_cores, c.logical_threads, c.sockets);
    println!("clock    {:?}", c.frequency);
    for k in &c.caches {
        println!(
            "cache    L{} {:?} {} KiB × {:?} (shared by {:?} CPUs)",
            k.level,
            k.kind,
            k.size_bytes / 1024,
            k.instances,
            k.shared_by_cpus
        );
    }
    println!("ISA      {} (source {})", c.isa.join(" "), c.isa_source);
    println!("NUMA     {} node(s), source {}", report.numa.nodes.len(), report.numa.source);
    let m = &report.memory;
    println!(
        "RAM      total {:.2} GiB, available {:.2} GiB, effective {:.2} GiB",
        gib(m.total_bytes.unwrap_or(0)),
        gib(m.available_bytes.unwrap_or(0)),
        gib(m.effective_bytes.unwrap_or(0))
    );
    if let Some(b) = &m.bandwidth {
        println!(
            "membw    read {:.2} GB/s (median {:.2}), copy {:.2}, triad {:.2}; {} threads, {} MiB, {} reps, {} ms, optimized={}, load {:?}, noisy={}",
            b.read.best_gbps,
            b.read.median_gbps,
            b.copy.best_gbps,
            b.triad.best_gbps,
            b.threads,
            b.working_set_bytes >> 20,
            b.read.repetitions,
            b.duration_ms,
            b.optimized_build,
            b.load_avg_1m_before,
            b.noisy
        );
        for n in &b.notes {
            println!("         note: {n}");
        }
    }
    for v in &report.storage {
        println!(
            "volume   {:<40} {:<6} {:?} dev={:?} model={:?} free {:.1}/{:.1} GiB{}",
            v.mount_point,
            v.fs_type,
            v.kind,
            v.device,
            v.model,
            gib(v.free_bytes.unwrap_or(0)),
            gib(v.total_bytes.unwrap_or(0)),
            v.note.as_deref().map(|n| format!(" — {n}")).unwrap_or_default()
        );
    }
    if let Some(t) = &report.storage_read_test {
        println!(
            "disk     {}: write {:.0} MB/s (with fsync), read {:.0} MB/s, {} MiB, label \"{}\", {}",
            t.dir,
            t.write_mb_per_s,
            t.read_mb_per_s,
            t.file_bytes >> 20,
            t.label,
            t.method
        );
        for n in &t.notes {
            println!("         note: {n}");
        }
    }
    println!("GPU      {:?}", report.accelerators.gpus.iter().map(|g| &g.name).collect::<Vec<_>>());
    println!("NPU      {:?} {:?}", report.accelerators.npu_detection, report.accelerators.npus);
    for n in &report.notes {
        println!("note     {n}");
    }

    let facts = report.facts(read_dir.as_deref().or(Some(std::path::Path::new("/"))));
    let models: [(&str, ModelRequirements); 6] = [
        ("SmolLM2-135M bf16", ModelRequirements::dense(134_515_008, 16.0, kv_bytes_per_token(30, 3, 64, 2.0), 8192)),
        ("Qwen2.5-0.5B bf16", ModelRequirements::dense(494_032_768, 16.0, kv_bytes_per_token(24, 2, 64, 2.0), 32_768)),
        ("Qwen3-0.6B bf16", ModelRequirements::dense(596_049_920, 16.0, kv_bytes_per_token(28, 8, 128, 2.0), 40_960)),
        (
            "Llama-2-7B int4 (4.5 bpw)",
            ModelRequirements::dense(6_738_415_616, 4.5, kv_bytes_per_token(32, 32, 128, 2.0), 4096),
        ),
        (
            "70B bf16 (Llama-3-70B shape)",
            ModelRequirements::dense(70_553_706_496, 16.0, kv_bytes_per_token(80, 8, 128, 2.0), 8192),
        ),
        (
            "30B-A3B MoE int4 (Qwen3 shape)",
            ModelRequirements::moe(30_532_122_624, 3_300_000_000, 4.5, kv_bytes_per_token(48, 4, 128, 2.0), 32_768),
        ),
    ];
    println!();
    for (name, req) in models {
        let r = recommend(&facts, &req, &RecommendOptions::default());
        println!(
            "{name:<32} fit={:?} threads={} ctx={} (max {}) parallel={} precision={:?} profile={:?} mem={:.2} GiB decode≤{}",
            r.fit,
            r.threads,
            r.context,
            r.max_context_that_fits,
            r.parallel_requests,
            r.precision,
            r.profile,
            gib(r.memory.total_bytes),
            r.decode_tps_upper_bound.as_ref().map_or("n/a".to_string(), |e| format!("{:.1} tok/s (estimate)", e.value))
        );
        if let Some(w) = &r.offload_warning {
            println!("{:<32} {w}", "");
        }
        if r.fit == nano_resources::Fit::CannotRun {
            println!("{:<32} {}", "", r.fit_reason);
        }
    }
}
