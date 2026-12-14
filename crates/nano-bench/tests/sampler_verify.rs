//! Phase 2 exit criterion: the RAM sampler matches a known allocation within ±5 %.
//!
//! The helper (`nano-bench-alloc-helper`) reports `baseline`, then allocates and touches
//! N MiB on request. The RSS delta between the baseline window and the post-allocation
//! window must equal N MiB ± 5 %. Run with `--nocapture` to see the measured numbers.

// The sampler reads /proc: Linux only.
#![cfg(target_os = "linux")]

use nano_bench::sampler::{self, ResourceReport};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Duration;

struct Helper {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Helper {
    fn spawn() -> Helper {
        let mut child = Command::new(env!("CARGO_BIN_EXE_nano-bench-alloc-helper"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn helper");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let mut h = Helper { child, stdin, stdout };
        h.expect("baseline");
        h
    }

    fn pid(&self) -> u32 {
        self.child.id()
    }

    fn expect(&mut self, want: &str) {
        let mut line = String::new();
        self.stdout.read_line(&mut line).expect("read helper");
        assert_eq!(line.trim(), want, "helper protocol");
    }

    fn cmd(&mut self, c: &str, reply: &str) {
        writeln!(self.stdin, "{c}").unwrap();
        self.stdin.flush().unwrap();
        self.expect(reply);
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "exit");
        let _ = self.child.wait();
    }
}

fn median_rss(rep: &ResourceReport, from_ms: f64, to_ms: f64) -> f64 {
    let v: Vec<f64> = rep.series.iter().filter(|s| s.t_ms >= from_ms && s.t_ms <= to_ms).map(|s| s.rss_mib).collect();
    assert!(v.len() >= 3, "need ≥ 3 samples in [{from_ms}, {to_ms}] ms, got {}", v.len());
    nano_bench::stats::median(&v)
}

/// Measure the RSS delta of `cmd` (which must make the tree grow by `expect_mib`).
fn measure_delta(h: &mut Helper, cmd: &str, reply: &str) -> (f64, ResourceReport) {
    let s = sampler::start(h.pid(), sampler::DEFAULT_INTERVAL);
    std::thread::sleep(Duration::from_millis(600));
    let t_start = s.elapsed().as_secs_f64() * 1000.0;
    h.cmd(cmd, reply);
    let t_done = s.elapsed().as_secs_f64() * 1000.0;
    std::thread::sleep(Duration::from_millis(800));
    let rep = s.stop();
    let before = median_rss(&rep, 0.0, t_start - 1.0);
    let after = median_rss(&rep, t_done + 150.0, f64::INFINITY);
    (after - before, rep)
}

#[test]
fn rss_delta_matches_known_allocation_within_5_percent() {
    const MIB: f64 = 200.0;
    let mut h = Helper::spawn();
    let (delta, rep) = measure_delta(&mut h, "alloc 200", "ready");
    let err = (delta - MIB) / MIB;
    eprintln!(
        "[sampler-verify] single process: allocated {MIB} MiB, measured ΔRSS {delta:.2} MiB, error {:+.2}% \
         ({} samples at {} ms, VmHWM {:.1} MiB, peak {:.1} MiB)",
        err * 100.0,
        rep.n_samples,
        rep.interval_ms,
        rep.vm_hwm_sum_mib,
        rep.peak_rss_mib
    );
    assert!(err.abs() < 0.05, "ΔRSS {delta:.2} MiB vs {MIB} MiB ({:+.2}%)", err * 100.0);
    // Kernel high-water mark must agree with the sampled peak.
    assert!((rep.vm_hwm_sum_mib - rep.peak_rss_mib).abs() / rep.peak_rss_mib < 0.05);
}

#[test]
fn rss_is_summed_over_child_processes() {
    let mut h = Helper::spawn();
    let s = sampler::start(h.pid(), sampler::DEFAULT_INTERVAL);
    std::thread::sleep(Duration::from_millis(600));
    let t_start = s.elapsed().as_secs_f64() * 1000.0;
    h.cmd("child 100", "child-ready");
    h.cmd("child 100", "child-ready");
    let t_done = s.elapsed().as_secs_f64() * 1000.0;
    std::thread::sleep(Duration::from_millis(800));
    let rep = s.stop();
    let before = median_rss(&rep, 0.0, t_start - 1.0);
    let after = median_rss(&rep, t_done + 150.0, f64::INFINITY);
    let delta = after - before;
    let procs = rep.series.last().map(|x| x.procs).unwrap_or(0);
    // Each child also brings its own baseline RSS (binary + libc, ~1–2 MiB).
    let err = (delta - 200.0) / 200.0;
    eprintln!(
        "[sampler-verify] tree: 2 children × 100 MiB, measured ΔRSS {delta:.2} MiB ({:+.2}%), procs {procs}",
        err * 100.0
    );
    assert_eq!(procs, 3);
    assert!(err.abs() < 0.05, "tree ΔRSS {delta:.2} MiB vs 200 MiB");
}

#[test]
fn cpu_seconds_track_a_busy_loop() {
    let mut h = Helper::spawn();
    let s = sampler::start(h.pid(), sampler::DEFAULT_INTERVAL);
    h.cmd("spin 500", "spun");
    let rep = s.stop();
    eprintln!("[sampler-verify] spin 500 ms wall → {:.3} CPU-s (host load affects this)", rep.cpu_s);
    // One busy thread can never use more CPU than wall time (+2 ticks of rounding);
    // on a loaded host it may get less, so the lower bound is loose.
    assert!(rep.cpu_s <= rep.wall_s + 0.02, "cpu {} > wall {}", rep.cpu_s, rep.wall_s);
    assert!(rep.cpu_s >= 0.1, "cpu {}", rep.cpu_s);
}
