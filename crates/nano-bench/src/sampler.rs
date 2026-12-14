//! Resource sampler for an external process tree (ARCHITECTURE §6.2, BENCHMARK_PLAN §3).
//!
//! A background thread reads `/proc` every `interval` (10 Hz by default):
//! - RSS summed over the root pid and all live descendants (`VmRSS`, anon/file split);
//! - `VmHWM` per process (kernel-exact peak, catches spikes between samples);
//! - CPU seconds (utime + stime, plus reaped children);
//! - cgroup `memory.current` / `memory.peak` / `cpu.stat`, when the cgroup is *dedicated*
//!   to the measured tree (e.g. inside a profile container). A shared cgroup (the WSL2
//!   host's `/non-systemd`) would charge other processes to us, so it is reported as
//!   not dedicated and its numbers are not used as the measurement.

use crate::procfs::{self, CgroupReading};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const KIB_PER_MIB: f64 = 1024.0;
const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

/// One point of the time series.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    /// Milliseconds since the sampler started.
    pub t_ms: f64,
    pub rss_mib: f64,
    pub anon_mib: f64,
    pub file_mib: f64,
    pub cpu_s: f64,
    pub procs: u32,
    /// cgroup `memory.current` (only when the cgroup is dedicated).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cgroup_current_mib: Option<f64>,
}

/// cgroup part of a report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CgroupReport {
    pub path: String,
    /// True if every process in the cgroup belongs to the measured tree or to the
    /// measuring process itself. Only then are the numbers attributable.
    pub dedicated: bool,
    pub peak_mib: Option<f64>,
    pub avg_current_mib: Option<f64>,
    pub anon_mib_at_peak_sample: Option<f64>,
    pub file_mib_at_peak_sample: Option<f64>,
    pub cpu_s: Option<f64>,
    pub oom_kills: Option<u64>,
}

/// Result of a sampling session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ResourceReport {
    pub root_pid: u32,
    pub interval_ms: f64,
    pub wall_s: f64,
    pub n_samples: usize,
    /// Max over samples of the summed RSS.
    pub peak_rss_mib: f64,
    pub avg_rss_mib: f64,
    /// Sum over processes of their kernel `VmHWM` (upper bound of the true tree peak:
    /// per-process peaks need not coincide).
    pub vm_hwm_sum_mib: f64,
    pub peak_anon_mib: f64,
    pub peak_file_mib: f64,
    /// CPU seconds consumed by the tree during the session.
    pub cpu_s: f64,
    /// cpu_s / wall_s (cores busy on average).
    pub cpu_cores_avg: f64,
    pub cgroup: Option<CgroupReport>,
    /// Possibly downsampled time series (see `ResourceReport::downsample`).
    pub series: Vec<Sample>,
}

impl ResourceReport {
    /// Keep at most `max` points (uniform stride, always keeps the peak-RSS point).
    pub fn downsample(&mut self, max: usize) {
        if max == 0 || self.series.len() <= max {
            return;
        }
        let peak_idx = self
            .series
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.rss_mib.total_cmp(&b.1.rss_mib))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let stride = self.series.len().div_ceil(max);
        let kept: Vec<Sample> = self
            .series
            .iter()
            .enumerate()
            .filter(|(i, _)| i % stride == 0 || *i == peak_idx)
            .map(|(_, s)| *s)
            .collect();
        self.series = kept;
    }
}

/// Instantaneous reading of a tree (also used for per-request CPU deltas).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TreeReading {
    pub procs: u32,
    pub rss_kib: u64,
    pub anon_kib: u64,
    pub file_kib: u64,
    pub cpu_s: f64,
}

/// Read RSS and CPU of `root` and its descendants once. Also returns per-pid VmHWM.
pub fn read_tree(root: u32) -> (TreeReading, Vec<(u32, u64)>) {
    let tree = procfs::process_tree(root);
    let mut r = TreeReading { procs: tree.len() as u32, cpu_s: procfs::tree_cpu_seconds(&tree), ..Default::default() };
    let mut hwm = Vec::with_capacity(tree.len());
    for p in &tree {
        if let Some(m) = procfs::read_mem(p.pid) {
            r.rss_kib += m.vm_rss_kib;
            r.anon_kib += m.rss_anon_kib;
            r.file_kib += m.rss_file_kib + m.rss_shmem_kib;
            hwm.push((p.pid, m.vm_hwm_kib));
        }
    }
    (r, hwm)
}

/// Is every process of the cgroup either in the measured tree or the measurer itself?
fn cgroup_is_dedicated(dir: &std::path::Path, root: u32) -> bool {
    let procs = procfs::cgroup_procs(dir);
    if procs.is_empty() {
        return false;
    }
    let tree: std::collections::HashSet<u32> = procfs::process_tree(root).iter().map(|p| p.pid).collect();
    let me = std::process::id();
    let mine: std::collections::HashSet<u32> = procfs::process_tree(me).iter().map(|p| p.pid).collect();
    procs.iter().all(|p| tree.contains(p) || mine.contains(p) || *p == me)
}

#[derive(Debug)]
struct State {
    samples: Vec<Sample>,
    hwm_kib: HashMap<u32, u64>,
    cg_first: Option<CgroupReading>,
    cg_last: Option<CgroupReading>,
    cg_current_sum: f64,
    cg_current_n: usize,
    peak_sample: Option<(f64, Option<CgroupReading>)>,
}

/// Running sampler. Stop it with [`SamplerHandle::stop`]; dropping it also stops the thread.
#[derive(Debug)]
pub struct SamplerHandle {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<State>>,
    root: u32,
    interval: Duration,
    started: Instant,
    cgroup: Option<(PathBuf, bool)>,
    cpu0: f64,
}

/// Start sampling `root` every `interval`.
pub fn start(root: u32, interval: Duration) -> SamplerHandle {
    let cgroup = procfs::cgroup_dir(root).map(|d| {
        let dedicated = cgroup_is_dedicated(&d, root);
        (d, dedicated)
    });
    let cpu0 = read_tree(root).0.cpu_s;
    let stop = Arc::new(AtomicBool::new(false));
    let started = Instant::now();
    let thread = {
        let stop = stop.clone();
        let cg = cgroup.clone();
        std::thread::Builder::new()
            .name("nano-bench-sampler".into())
            .spawn(move || sample_loop(root, interval, started, cpu0, cg, stop))
            .expect("spawn sampler thread")
    };
    SamplerHandle { stop, thread: Some(thread), root, interval, started, cgroup, cpu0 }
}

fn sample_loop(
    root: u32,
    interval: Duration,
    started: Instant,
    cpu0: f64,
    cgroup: Option<(PathBuf, bool)>,
    stop: Arc<AtomicBool>,
) -> State {
    let mut st = State {
        samples: Vec::new(),
        hwm_kib: HashMap::new(),
        cg_first: None,
        cg_last: None,
        cg_current_sum: 0.0,
        cg_current_n: 0,
        peak_sample: None,
    };
    let mut tick: u32 = 0;
    loop {
        let (r, hwm) = read_tree(root);
        for (pid, h) in hwm {
            let e = st.hwm_kib.entry(pid).or_insert(0);
            *e = (*e).max(h);
        }
        let cg = cgroup.as_ref().filter(|(_, dedicated)| *dedicated).map(|(d, _)| procfs::read_cgroup(d));
        if let Some(c) = cg {
            st.cg_first.get_or_insert(c);
            st.cg_last = Some(c);
            if let Some(cur) = c.memory_current {
                st.cg_current_sum += cur as f64;
                st.cg_current_n += 1;
            }
        }
        let rss_mib = r.rss_kib as f64 / KIB_PER_MIB;
        if r.procs > 0 {
            st.samples.push(Sample {
                t_ms: started.elapsed().as_secs_f64() * 1000.0,
                rss_mib,
                anon_mib: r.anon_kib as f64 / KIB_PER_MIB,
                file_mib: r.file_kib as f64 / KIB_PER_MIB,
                cpu_s: (r.cpu_s - cpu0).max(0.0),
                procs: r.procs,
                cgroup_current_mib: cg.and_then(|c| c.memory_current).map(|b| b as f64 / BYTES_PER_MIB),
            });
            if st.peak_sample.as_ref().is_none_or(|(p, _)| rss_mib > *p) {
                st.peak_sample = Some((rss_mib, cg));
            }
        }
        if stop.load(Ordering::Relaxed) {
            break;
        }
        // Fixed-rate schedule: next tick at started + k·interval, no drift accumulation.
        tick += 1;
        let next = started + interval * tick;
        let now = Instant::now();
        if next > now {
            std::thread::sleep(next - now);
        }
        if stop.load(Ordering::Relaxed) {
            // One final reading after stop is requested (captures the end state).
            let (r, _) = read_tree(root);
            if r.procs > 0 {
                st.samples.push(Sample {
                    t_ms: started.elapsed().as_secs_f64() * 1000.0,
                    rss_mib: r.rss_kib as f64 / KIB_PER_MIB,
                    anon_mib: r.anon_kib as f64 / KIB_PER_MIB,
                    file_mib: r.file_kib as f64 / KIB_PER_MIB,
                    cpu_s: (r.cpu_s - cpu0).max(0.0),
                    procs: r.procs,
                    cgroup_current_mib: None,
                });
            }
            if let Some((d, true)) = cgroup.as_ref() {
                st.cg_last = Some(procfs::read_cgroup(d));
            }
            break;
        }
    }
    st
}

impl SamplerHandle {
    pub fn root(&self) -> u32 {
        self.root
    }

    /// Elapsed time since start.
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// CPU seconds of the tree since the sampler started (direct read, not the series).
    pub fn cpu_s_now(&self) -> f64 {
        (read_tree(self.root).0.cpu_s - self.cpu0).max(0.0)
    }

    /// Stop the thread and build the report.
    pub fn stop(mut self) -> ResourceReport {
        self.stop.store(true, Ordering::Relaxed);
        let st = self.thread.take().and_then(|t| t.join().ok());
        let wall_s = self.started.elapsed().as_secs_f64();
        let Some(st) = st else {
            return ResourceReport { root_pid: self.root, wall_s, ..Default::default() };
        };
        let n = st.samples.len();
        let peak = st.samples.iter().map(|s| s.rss_mib).fold(0.0, f64::max);
        let avg = if n > 0 { st.samples.iter().map(|s| s.rss_mib).sum::<f64>() / n as f64 } else { 0.0 };
        let cpu_s = st.samples.last().map(|s| s.cpu_s).unwrap_or(0.0);
        let cgroup = self.cgroup.as_ref().map(|(dir, dedicated)| {
            let mut rep = CgroupReport { path: dir.display().to_string(), dedicated: *dedicated, ..Default::default() };
            if *dedicated {
                let last = st.cg_last.unwrap_or_default();
                let first = st.cg_first.unwrap_or_default();
                rep.peak_mib = last.memory_peak.map(|b| b as f64 / BYTES_PER_MIB);
                rep.avg_current_mib =
                    (st.cg_current_n > 0).then(|| st.cg_current_sum / st.cg_current_n as f64 / BYTES_PER_MIB);
                if let Some((_, Some(c))) = st.peak_sample {
                    rep.anon_mib_at_peak_sample = c.anon.map(|b| b as f64 / BYTES_PER_MIB);
                    rep.file_mib_at_peak_sample = c.file.map(|b| b as f64 / BYTES_PER_MIB);
                }
                rep.cpu_s = match (first.cpu_usage_usec, last.cpu_usage_usec) {
                    (Some(a), Some(b)) => Some(b.saturating_sub(a) as f64 / 1e6),
                    _ => None,
                };
                rep.oom_kills = last.oom_kill;
            }
            rep
        });
        ResourceReport {
            root_pid: self.root,
            interval_ms: self.interval.as_secs_f64() * 1000.0,
            wall_s,
            n_samples: n,
            peak_rss_mib: peak,
            avg_rss_mib: avg,
            vm_hwm_sum_mib: st.hwm_kib.values().sum::<u64>() as f64 / KIB_PER_MIB,
            peak_anon_mib: st.samples.iter().map(|s| s.anon_mib).fold(0.0, f64::max),
            peak_file_mib: st.samples.iter().map(|s| s.file_mib).fold(0.0, f64::max),
            cpu_s,
            cpu_cores_avg: if wall_s > 0.0 { cpu_s / wall_s } else { 0.0 },
            cgroup,
            series: st.samples,
        }
    }
}

impl Drop for SamplerHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Default sampling interval: 10 Hz (BENCHMARK_PLAN §3 "Avg RAM").
pub const DEFAULT_INTERVAL: Duration = Duration::from_millis(100);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_os = "linux")] // the sampler reads /proc
    fn samples_self_at_10hz() {
        let h = start(std::process::id(), Duration::from_millis(20));
        std::thread::sleep(Duration::from_millis(250));
        let r = h.stop();
        assert!(r.n_samples >= 8, "{} samples", r.n_samples);
        assert!(r.peak_rss_mib > 0.5);
        assert!(r.vm_hwm_sum_mib >= r.peak_rss_mib * 0.9);
    }

    #[test]
    fn downsample_keeps_peak() {
        let mut r = ResourceReport::default();
        for i in 0..1000 {
            r.series.push(Sample {
                t_ms: i as f64,
                rss_mib: if i == 777 { 99.0 } else { 1.0 },
                anon_mib: 0.0,
                file_mib: 0.0,
                cpu_s: 0.0,
                procs: 1,
                cgroup_current_mib: None,
            });
        }
        r.downsample(100);
        assert!(r.series.len() <= 101);
        assert!(r.series.iter().any(|s| s.rss_mib == 99.0));
    }
}
