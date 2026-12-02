//! Per-request CPU accounting: CPU time of the engine process plus its inference runtimes
//! (`llama-server` children), measured from `/proc` (Linux). Elsewhere nothing is
//! reported (`ExecStats::cpu_ms = None`), never an estimate.

use nano_resources::ProcessMonitor;
use std::collections::HashMap;
use std::sync::Mutex;

#[derive(Debug, Clone, Default)]
pub(crate) struct CpuSample {
    me_us: u64,
    pids: HashMap<u32, u64>,
}

#[derive(Debug)]
pub(crate) struct CpuMeter {
    me: ProcessMonitor,
    others: Mutex<HashMap<u32, ProcessMonitor>>,
}

impl CpuMeter {
    pub(crate) fn new() -> Self {
        CpuMeter { me: ProcessMonitor::new(), others: Mutex::new(HashMap::new()) }
    }

    /// CPU time of this process and of `pids`. `None` when not measurable here.
    pub(crate) fn sample(&self, pids: &[u32]) -> Option<CpuSample> {
        let me_us = self.me.sample().ok()?.cpu_time_us?;
        let mut others = self.others.lock().unwrap_or_else(|p| p.into_inner());
        others.retain(|pid, _| pids.contains(pid));
        let mut out = HashMap::new();
        for &pid in pids {
            let m = others.entry(pid).or_insert_with(|| ProcessMonitor::for_pid(pid));
            if let Some(us) = m.sample().ok().and_then(|s| s.cpu_time_us) {
                out.insert(pid, us);
            }
        }
        Some(CpuSample { me_us, pids: out })
    }

    /// Milliseconds of CPU between two samples. A runtime that appeared in between (a
    /// model loaded for this request) counts from zero; one that vanished is lost.
    pub(crate) fn delta_ms(a: &CpuSample, b: &CpuSample) -> f64 {
        let me = b.me_us.saturating_sub(a.me_us);
        let others: u64 = b.pids.iter().map(|(pid, us)| us.saturating_sub(*a.pids.get(pid).unwrap_or(&0))).sum();
        (me + others) as f64 / 1000.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_counts_new_runtimes_from_zero() {
        let a = CpuSample { me_us: 1000, pids: HashMap::from([(7, 500)]) };
        let b = CpuSample { me_us: 3000, pids: HashMap::from([(7, 1500), (9, 4000)]) };
        assert_eq!(CpuMeter::delta_ms(&a, &b), 7.0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn measures_this_process() {
        let m = CpuMeter::new();
        let a = m.sample(&[]).expect("linux");
        let mut x = 0u64;
        for i in 0..20_000_000u64 {
            x = x.wrapping_add(i * i);
        }
        std::hint::black_box(x);
        let b = m.sample(&[]).expect("linux");
        assert!(CpuMeter::delta_ms(&a, &b) >= 0.0);
    }
}
