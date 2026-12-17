//! Memory bandwidth micro-benchmark (STREAM-like), bounded to a short time budget.
//!
//! Why: decoding one token of a dense model reads (almost) every weight once, so the
//! memory read bandwidth is the hard ceiling of CPU decode speed. The recommendation
//! engine divides this number by bytes-per-token to give an *estimated upper bound*.
//!
//! Method (follows STREAM's conventions so numbers are comparable):
//! - each worker thread allocates and first-touches its own arrays (so on NUMA machines
//!   pages land on the worker's node), then all workers run the same kernel between two
//!   barriers; each worker stamps its own start and end, and a repetition lasts from the
//!   earliest start to the latest end. (Timing in the coordinator between the barriers
//!   is wrong on a busy host: a coordinator woken late starts its clock after the workers
//!   and reports impossible rates — seen on the dev host under load 12.)
//! - kernels: `read` (sum of an array, the decode-like access), `copy` (`c = a`, memcpy)
//!   and `triad` (`a = b + s·c`); bytes counted as STREAM does: read 8, copy 16, triad 24
//!   bytes per element — write-allocate traffic is *not* counted;
//! - each array is sized to ≥ 4× the last-level cache when RAM allows (STREAM rule);
//! - kernels run round-robin until the time budget is spent; the best repetition is the
//!   result (STREAM reports best), the median is kept too.
//!
//! Limits: threads are not pinned (that needs `sched_setaffinity`, i.e. unsafe or a new
//! dependency); a debug build measures the compiler, not the memory (flagged in the
//! result); a busy host lowers the numbers (`noisy` per TD-040). `GB/s` = 10⁹ bytes/s.

use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Barrier, Mutex};
use std::time::{Duration, Instant};

const MIB: u64 = 1024 * 1024;
/// Smallest total working set: below this even a small LLC dominates.
const MIN_WORKING_SET: u64 = 96 * MIB;
/// Used when the last-level cache size is unknown.
const ASSUMED_LLC: u64 = 32 * MIB;
const MAX_REPS_PER_KERNEL: usize = 50;

/// What to run. All fields optional: defaults come from the detected hardware.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandwidthOptions {
    /// Worker threads; default = physical cores usable by this process (TD-014).
    pub threads: Option<u32>,
    /// Total bytes of all arrays of all threads; default = 3 arrays × 4 × LLC, at least
    /// 96 MiB, capped by `max_working_set_bytes` and a quarter of the available RAM.
    pub working_set_bytes: Option<u64>,
    pub max_working_set_bytes: u64,
    /// Wall-clock budget for the timed repetitions (allocation excluded).
    pub time_budget_ms: u64,
}

impl Default for BandwidthOptions {
    fn default() -> Self {
        BandwidthOptions {
            threads: None,
            working_set_bytes: None,
            max_working_set_bytes: 1024 * MIB,
            time_budget_ms: 1500,
        }
    }
}

/// Result of one kernel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelResult {
    /// Best repetition, 10⁹ bytes/s.
    pub best_gbps: f64,
    pub median_gbps: f64,
    pub repetitions: u32,
    /// Bytes counted per repetition (all threads, STREAM convention).
    pub bytes_per_repetition: u64,
}

/// A *measured* memory bandwidth with the parameters it was measured with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandwidthMeasurement {
    /// Always `measured`: the value comes from this run, not from a spec sheet.
    pub kind: String,
    pub method: String,
    pub read: KernelResult,
    pub copy: KernelResult,
    pub triad: KernelResult,
    pub threads: u32,
    pub working_set_bytes: u64,
    pub elements_per_array_per_thread: u64,
    pub duration_ms: u64,
    /// `false` for a debug build: the loops are then compute-bound and the numbers are
    /// far below the real bandwidth.
    pub optimized_build: bool,
    pub load_avg_1m_before: Option<f32>,
    /// loadavg(1m) ≥ 0.5 before the run (TD-040): other processes competed for memory.
    pub noisy: bool,
    pub notes: Vec<String>,
}

impl BandwidthMeasurement {
    /// Read bandwidth in bytes/s (best repetition): the decode-relevant figure.
    pub fn read_bytes_per_s(&self) -> f64 {
        self.read.best_gbps * 1e9
    }
}

/// Inputs the defaults are derived from.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BandwidthContext {
    pub default_threads: u32,
    pub llc_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub load_avg_1m: Option<f32>,
}

/// Measure with defaults from a fresh detection (`detect_report` + caches).
pub fn measure_memory_bandwidth(opts: &BandwidthOptions) -> NanoResult<BandwidthMeasurement> {
    let report = crate::detect_report();
    let cpu = crate::hardware::cpu_details_for(&report, &mut Vec::new());
    let ctx = BandwidthContext {
        default_threads: report.snapshot.default_threads(),
        llc_bytes: cpu.last_level_cache_bytes(),
        available_bytes: (report.snapshot.ram_available_bytes > 0).then_some(report.snapshot.ram_available_bytes),
        load_avg_1m: report.snapshot.load_avg_1m,
    };
    measure_with(opts, &ctx)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kernel {
    Read = 1,
    Copy = 2,
    Triad = 3,
}
const STOP: u8 = 0;

pub(crate) fn plan_working_set(
    opts: &BandwidthOptions,
    ctx: &BandwidthContext,
    notes: &mut Vec<String>,
) -> NanoResult<u64> {
    let llc = ctx.llc_bytes.unwrap_or_else(|| {
        notes.push(format!("last-level cache size unknown; assumed {} MiB for sizing", ASSUMED_LLC / MIB));
        ASSUMED_LLC
    });
    let wanted = opts.working_set_bytes.unwrap_or_else(|| (3 * 4 * llc).max(MIN_WORKING_SET));
    let mut cap = opts.max_working_set_bytes;
    if let Some(avail) = ctx.available_bytes {
        cap = cap.min(avail / 4);
    }
    if cap < 8 * MIB {
        return Err(NanoError::ResourceExhausted(format!(
            "memory bandwidth test needs at least 8 MiB of free RAM for its arrays (cap {cap} bytes)"
        )));
    }
    let ws = wanted.min(cap);
    if ws < 3 * 4 * llc {
        notes.push(format!(
            "working set {} MiB is below 3 arrays × 4 × LLC ({} MiB): part of the traffic may hit the cache and \
             inflate the result",
            ws / MIB,
            3 * 4 * llc / MIB
        ));
    }
    Ok(ws)
}

pub(crate) fn measure_with(opts: &BandwidthOptions, ctx: &BandwidthContext) -> NanoResult<BandwidthMeasurement> {
    let mut notes = Vec::new();
    let threads = opts.threads.unwrap_or(ctx.default_threads).clamp(1, 1024) as usize;
    let ws = plan_working_set(opts, ctx, &mut notes)?;
    let n = (ws / (3 * 8 * threads as u64)).max(1024) as usize;
    let budget = Duration::from_millis(opts.time_budget_ms.clamp(10, 60_000));
    let optimized_build = !cfg!(debug_assertions);
    if !optimized_build {
        notes.push("debug build: the kernels are compute-bound, numbers are far below the real bandwidth".into());
    }

    let cmd = AtomicU8::new(STOP);
    let start_gate = Barrier::new(threads + 1);
    let end_gate = Barrier::new(threads + 1);
    let stamps: Mutex<Vec<Option<(Instant, Instant)>>> = Mutex::new(vec![None; threads]);
    let mut samples: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let started = Instant::now();

    std::thread::scope(|s| {
        for id in 0..threads {
            let (cmd, start_gate, end_gate, stamps) = (&cmd, &start_gate, &end_gate, &stamps);
            s.spawn(move || worker(id, n, cmd, start_gate, end_gate, stamps));
        }
        // Gate 0: every worker has allocated and touched its arrays.
        start_gate.wait();
        end_gate.wait();
        let timed = Instant::now();
        let order = [Kernel::Read, Kernel::Copy, Kernel::Triad];
        'outer: loop {
            for (i, k) in order.iter().enumerate() {
                cmd.store(*k as u8, Ordering::SeqCst);
                start_gate.wait();
                end_gate.wait();
                let mut st = stamps.lock().unwrap_or_else(|e| e.into_inner());
                let first = st.iter().flatten().map(|(a, _)| *a).min();
                let last = st.iter().flatten().map(|(_, b)| *b).max();
                if let (Some(a), Some(b)) = (first, last) {
                    samples[i].push(b.duration_since(a).as_secs_f64());
                }
                st.iter_mut().for_each(|x| *x = None);
            }
            let reps = samples[0].len();
            if reps >= MAX_REPS_PER_KERNEL || (timed.elapsed() >= budget && reps >= 1) {
                break 'outer;
            }
        }
        cmd.store(STOP, Ordering::SeqCst);
        start_gate.wait();
    });

    let elems = (n * threads) as u64;
    let result = |secs: &[f64], bytes_per_elem: u64| -> KernelResult {
        let bytes = elems * bytes_per_elem;
        let mut rates: Vec<f64> = secs.iter().filter(|&&t| t > 0.0).map(|&t| bytes as f64 / t / 1e9).collect();
        rates.sort_by(|a, b| a.total_cmp(b));
        KernelResult {
            best_gbps: rates.last().copied().unwrap_or(0.0),
            median_gbps: rates.get(rates.len() / 2).copied().unwrap_or(0.0),
            repetitions: rates.len() as u32,
            bytes_per_repetition: bytes,
        }
    };
    let read = result(&samples[0], 8);
    let copy = result(&samples[1], 16);
    let triad = result(&samples[2], 24);
    if read.repetitions < 3 {
        notes.push(format!("only {} repetition(s) fit into the time budget", read.repetitions));
    }
    let noisy = ctx.load_avg_1m.is_some_and(|l| l >= 0.5);
    if noisy {
        notes.push("host was busy before the run (loadavg ≥ 0.5): the result is a lower bound".into());
    }
    Ok(BandwidthMeasurement {
        kind: "measured".into(),
        method: "stream-like: read (sum), copy (memcpy), triad (a=b+s*c); per-thread first-touch arrays; best of N \
                 repetitions, each from the earliest worker start to the latest worker end; bytes counted without \
                 write-allocate"
            .into(),
        read,
        copy,
        triad,
        threads: threads as u32,
        working_set_bytes: elems * 3 * 8,
        elements_per_array_per_thread: n as u64,
        duration_ms: started.elapsed().as_millis() as u64,
        optimized_build,
        load_avg_1m_before: ctx.load_avg_1m,
        noisy,
        notes,
    })
}

fn worker(
    id: usize,
    n: usize,
    cmd: &AtomicU8,
    start_gate: &Barrier,
    end_gate: &Barrier,
    stamps: &Mutex<Vec<Option<(Instant, Instant)>>>,
) {
    // First touch inside the worker: pages are placed on this thread's NUMA node.
    let mut a: Vec<f64> = (0..n).map(|i| (i % 1024) as f64).collect();
    let b: Vec<f64> = vec![2.0; n];
    let mut c: Vec<f64> = vec![0.5; n];
    let scalar = std::hint::black_box(3.0f64);
    start_gate.wait();
    end_gate.wait();
    loop {
        start_gate.wait();
        let t0 = Instant::now();
        match cmd.load(Ordering::SeqCst) {
            x if x == Kernel::Read as u8 => {
                // Integer sum of the bit patterns: associative, so the compiler vectorises
                // it fully (a float sum would be a serial dependency chain).
                let sum = a.iter().fold(0u64, |s, x| s.wrapping_add(x.to_bits()));
                std::hint::black_box(sum);
            }
            x if x == Kernel::Copy as u8 => {
                c.copy_from_slice(&a);
                std::hint::black_box(&c);
            }
            x if x == Kernel::Triad as u8 => {
                for ((x, y), z) in a.iter_mut().zip(&b).zip(&c) {
                    *x = y + scalar * z;
                }
                std::hint::black_box(&a);
            }
            _ => return,
        }
        let t1 = Instant::now();
        if let Some(slot) = stamps.lock().unwrap_or_else(|e| e.into_inner()).get_mut(id) {
            *slot = Some((t0, t1));
        }
        end_gate.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> BandwidthContext {
        BandwidthContext {
            default_threads: 2,
            llc_bytes: Some(18 * MIB),
            available_bytes: Some(4096 * MIB),
            load_avg_1m: Some(0.1),
        }
    }

    #[test]
    fn working_set_sizing() {
        let mut notes = Vec::new();
        // 3 × 4 × 18 MiB = 216 MiB.
        assert_eq!(plan_working_set(&BandwidthOptions::default(), &ctx(), &mut notes).unwrap(), 216 * MIB);
        assert!(notes.is_empty());
        // Low free RAM caps it (a quarter of available) and says so.
        let low = BandwidthContext { available_bytes: Some(400 * MIB), ..ctx() };
        assert_eq!(plan_working_set(&BandwidthOptions::default(), &low, &mut notes).unwrap(), 100 * MIB);
        assert!(notes.iter().any(|n| n.contains("below")), "{notes:?}");
        // Unknown LLC: assumed, noted.
        let mut notes = Vec::new();
        let unk = BandwidthContext { llc_bytes: None, ..ctx() };
        assert_eq!(plan_working_set(&BandwidthOptions::default(), &unk, &mut notes).unwrap(), 384 * MIB);
        assert!(notes.iter().any(|n| n.contains("unknown")));
        // Nearly no RAM: refuse instead of swapping.
        let none = BandwidthContext { available_bytes: Some(16 * MIB), ..ctx() };
        assert!(matches!(
            plan_working_set(&BandwidthOptions::default(), &none, &mut Vec::new()),
            Err(NanoError::ResourceExhausted(_))
        ));
    }

    #[test]
    fn short_run_is_positive_and_labelled() {
        let opts = BandwidthOptions {
            threads: Some(2),
            working_set_bytes: Some(12 * MIB),
            time_budget_ms: 50,
            ..Default::default()
        };
        let m = measure_with(&opts, &ctx()).unwrap();
        assert_eq!(m.kind, "measured");
        assert_eq!(m.threads, 2);
        for k in [&m.read, &m.copy, &m.triad] {
            assert!(k.best_gbps > 0.0 && k.best_gbps >= k.median_gbps, "{k:?}");
            assert!(k.repetitions >= 1);
        }
        assert_eq!(m.copy.bytes_per_repetition, 2 * m.read.bytes_per_repetition);
        assert_eq!(m.triad.bytes_per_repetition, 3 * m.read.bytes_per_repetition);
        assert_eq!(m.optimized_build, !cfg!(debug_assertions));
        assert!(!m.noisy);
        assert!(m.read_bytes_per_s() > 0.0);
    }
}
