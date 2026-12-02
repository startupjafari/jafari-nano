//! Tests against a real `llama-server` and real GGUF models.
//!
//! Run with:
//! ```text
//! NANO_TEST_LLAMA_DIR=~/.cache/jafari-nano/runtimes/llama-b12859/llama-b12859 \
//! NANO_TEST_MODELS_DIR=~/.cache/jafari-nano/models \
//! cargo test -p nano-infer --test llama_real -- --test-threads=1 --nocapture
//! ```
//! Without the env vars every test prints a skip notice and passes.
//! `NANO_TEST_MODEL` overrides the small model (default SmolLM2-135M, then Qwen3-0.6B).

use nano_core::{
    CancellationToken, Capability, GenParams, GenRequest, InferenceBackend, Message, ModelState, NanoError, NeuralTier,
    ProfileLimits,
};
use nano_infer::contract::{ContractCase, run_backend_contract};
use nano_infer::llama::InstancePhase;
use nano_infer::testing::{find_model, host_snapshot, load_avg, real_env, spec_for_file, test_limits};
use nano_infer::{
    BackendEntry, FixedSnapshot, ImportMode, ImportOptions, LlamaServerBackend, LlamaServerConfig, ManagerConfig,
    ModelManager, ModelRegistry, proc_stats,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const SMALL: &[&str] = &["SmolLM2-135M-Instruct-Q4_K_M.gguf", "Qwen3-0.6B-Q4_K_M.gguf"];

fn small_model(models: &Path) -> Option<PathBuf> {
    if let Some(m) = std::env::var_os("NANO_TEST_MODEL") {
        let p = models.join(m);
        return p.is_file().then_some(p);
    }
    find_model(models, SMALL)
}

macro_rules! require_env {
    () => {
        match real_env().and_then(|(l, m)| small_model(&m).map(|s| (l, m, s))) {
            Some(v) => v,
            None => {
                eprintln!("skipped: set NANO_TEST_LLAMA_DIR and NANO_TEST_MODELS_DIR to run real llama-server tests");
                return;
            }
        }
    };
}

fn backend(llama: &Path) -> LlamaServerBackend {
    LlamaServerBackend::new(LlamaServerConfig::new(llama)).expect("usable llama.cpp runtime")
}

fn raw(prompt: &str, n: u32) -> GenRequest {
    GenRequest {
        messages: Vec::new(),
        prompt: Some(prompt.into()),
        params: GenParams { max_tokens: n, temperature: 0.0, seed: Some(1), ..GenParams::default() },
        json_schema: None,
        cache_prompt: false,
    }
}

fn wait_dead(pid: u32, within: Duration) -> bool {
    let end = Instant::now() + within;
    while Instant::now() < end {
        if !proc_stats::is_alive(pid) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    !proc_stats::is_alive(pid)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn contract_llama_server() {
    let (llama, _models, model) = require_env!();
    let b = backend(&llama);
    let spec = spec_for_file(&model);
    let mut case = ContractCase::new(spec, test_limits(2048));
    // The suite cancels mid-stream; generate must return quickly (escalation included).
    case.cancel_return_within = Duration::from_millis(400);
    let report = run_backend_contract(&b, &case).await;
    eprintln!("runtime {} | model {} | loadavg {:?}", b.runtime().label(), model.display(), load_avg());
    for n in &report.notes {
        eprintln!("llama-server: {n}");
    }
    eprintln!("stats: {:?}", b.stats());
    report.assert_ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lifecycle_no_orphans_memory_returned() {
    let (llama, _models, model) = require_env!();
    let spec = spec_for_file(&model);
    let b = backend(&llama);
    let avail_before = host_snapshot().ram_available_bytes;
    let t0 = Instant::now();
    let h = b.load(&spec, &test_limits(2048), CancellationToken::new()).await.unwrap();
    let load_ms = t0.elapsed().as_millis();
    let pid = b.instance_pid(&h).expect("pid");
    assert!(proc_stats::is_alive(pid));
    let mem = proc_stats::tree_mem(pid).expect("rss");
    eprintln!(
        "loaded {} in {load_ms} ms: pid {pid}, RSS {} MiB (anon {} MiB, file {} MiB), port {:?}",
        spec.id,
        mem.rss_bytes >> 20,
        mem.rss_anon_bytes >> 20,
        mem.rss_file_bytes >> 20,
        b.instance_port(&h)
    );
    assert!(mem.rss_bytes > 0);
    // The API key is not on the command line.
    let cmdline = std::fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
    let cmdline = String::from_utf8_lossy(&cmdline).replace('\0', " ");
    assert!(cmdline.contains("--api-key-file") && !cmdline.contains("--api-key "), "{cmdline}");
    assert!(cmdline.contains("--cache-ram 0") && cmdline.contains("-fit off"), "{cmdline}");
    assert!(cmdline.contains("-ngl 0") && cmdline.contains("--device none"), "{cmdline}");
    b.health(&h).await.unwrap();

    b.unload(&h).await.unwrap();
    assert!(wait_dead(pid, Duration::from_secs(3)), "llama-server {pid} still alive after unload");
    let avail_after = host_snapshot().ram_available_bytes;
    eprintln!(
        "after unload: MemAvailable {} MiB → {} MiB (noisy: other processes run on this host)",
        avail_before >> 20,
        avail_after >> 20
    );

    // Dropping the backend without unloading kills the child too.
    let h2 = b.load(&spec, &test_limits(2048), CancellationToken::new()).await.unwrap();
    let pid2 = b.instance_pid(&h2).unwrap();
    drop(b);
    assert!(wait_dead(pid2, Duration::from_secs(3)), "llama-server {pid2} orphaned after drop");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn crash_is_supervised_restarted_and_surfaced() {
    let (llama, _models, model) = require_env!();
    let spec = spec_for_file(&model);
    let b = backend(&llama);
    let h = b.load(&spec, &test_limits(2048), CancellationToken::new()).await.unwrap();
    let pid = b.instance_pid(&h).unwrap();
    // Simulate a runtime crash.
    let _ = std::process::Command::new("kill").args(["-KILL", &pid.to_string()]).status();
    let end = Instant::now() + Duration::from_secs(60);
    loop {
        let phase = b.instance_phase(&h);
        let new_pid = b.instance_pid(&h);
        if phase == Some(InstancePhase::Ready) && new_pid.is_some() && new_pid != Some(pid) {
            break;
        }
        assert!(Instant::now() < end, "not restarted: {phase:?}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let err = b.last_error(&h).unwrap_or_default();
    assert!(err.contains("crashed"), "crash not surfaced: {err}");
    eprintln!("surfaced: {err}");
    let out = b.generate(&h, raw("1, 2, 3,", 4), None, CancellationToken::new()).await.unwrap();
    assert!(out.stats.completion_tokens > 0);
    assert_eq!(b.stats().crashes, 1);
    b.unload(&h).await.unwrap();
}

/// Cancellation must free the CPU: during decode (graceful disconnect or kill) and during
/// prompt processing (where only the kill works). Prints the measurements.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_frees_cpu_in_decode_and_prefill() {
    let (llama, models, small) = require_env!();
    // Prefill must take long enough to cancel in the middle: prefer Qwen3-0.6B.
    let model = find_model(&models, &["Qwen3-0.6B-Q4_K_M.gguf"]).unwrap_or(small);
    let spec = spec_for_file(&model);
    let b = backend(&llama);
    let h = b.load(&spec, &test_limits(4096), CancellationToken::new()).await.unwrap();
    eprintln!("cancel test on {} (loadavg {:?})", spec.id, load_avg());

    for (label, prompt, cancel_after) in [
        ("decode", "1, 2, 3, 4, 5,".to_string(), CancelAt::Tokens(20)),
        (
            "prefill",
            (0..140)
                .map(|i| format!("The quick brown fox jumps over the lazy dog number {i}."))
                .collect::<Vec<_>>()
                .join(" "),
            CancelAt::Millis(400),
        ),
    ] {
        let pid_before = b.instance_pid(&h).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(1024);
        let cancel = CancellationToken::new();
        let c2 = cancel.clone();
        let canceller = tokio::spawn(async move {
            match cancel_after {
                CancelAt::Tokens(n) => {
                    let mut got = 0;
                    while rx.recv().await.is_some() {
                        got += 1;
                        if got == n {
                            break;
                        }
                    }
                }
                CancelAt::Millis(ms) => tokio::time::sleep(Duration::from_millis(ms)).await,
            }
            let at = Instant::now();
            c2.cancel();
            while rx.recv().await.is_some() {}
            at
        });
        let res = b.generate(&h, raw(&prompt, 1000), Some(tx), cancel).await;
        let returned = Instant::now();
        let at = canceller.await.unwrap();
        assert!(matches!(res, Err(NanoError::Cancelled)), "{label}: {res:?}");
        let report = b.last_cancel(&h).expect("cancel report");
        // Independent check: CPU used by the old process during the next 100 ms.
        let c1 = proc_stats::cpu_ns(pid_before);
        tokio::time::sleep(Duration::from_millis(100)).await;
        let c2 = proc_stats::cpu_ns(pid_before);
        let busy_ms = match (c1, c2) {
            (Some(a), Some(b)) => b.saturating_sub(a) as f64 / 1e6,
            _ => 0.0, // process gone (killed and reaped)
        };
        eprintln!(
            "{label}: generate returned {:.1} ms after cancel; report {:?}; old pid CPU in next 100 ms: {busy_ms:.2} ms",
            returned.duration_since(at).as_secs_f64() * 1000.0,
            report
        );
        assert!(report.stopped_after_ms < 100.0, "{label}: computation not stopped within 100 ms: {report:?}");
        if let Some(exit) = report.exited_after_ms {
            assert!(exit < 300.0, "{label}: killed process took too long to exit: {report:?}");
        }
        assert!(busy_ms < 10.0, "{label}: old process still computing ({busy_ms:.1} ms CPU / 100 ms)");
        if label == "prefill" {
            assert!(!report.during_decode);
        }
        // The instance recovers (restart after a kill) and serves the next request.
        let restart_t = Instant::now();
        let out = b.generate(&h, raw("1, 2, 3,", 4), None, CancellationToken::new()).await.unwrap();
        assert!(out.stats.completion_tokens > 0);
        eprintln!(
            "{label}: next request served after {:.0} ms (restart {} )",
            restart_t.elapsed().as_secs_f64() * 1000.0,
            if report.killed { "after kill" } else { "not needed" }
        );
    }
    eprintln!("stats: {:?}", b.stats());
    b.unload(&h).await.unwrap();
}

#[derive(Clone, Copy)]
enum CancelAt {
    Tokens(usize),
    Millis(u64),
}

fn profile(budget_mb: u64) -> ProfileLimits {
    ProfileLimits {
        ram_budget_mb: budget_mb,
        max_loaded_models: 1,
        max_parallel_inference: 2,
        max_context_tokens: 2048,
        queue_capacity: 8,
        max_neural_tier: NeuralTier::Deep,
        runtime_cache_ram_mb: 0,
    }
}

fn manager(llama: &Path, models: &Path, budget_mb: u64) -> (tempfile::TempDir, ModelManager, Arc<LlamaServerBackend>) {
    let tmp = tempfile::tempdir().unwrap();
    let reg = Arc::new(
        ModelRegistry::open(&tmp.path().join("nano.db"), &tmp.path().join("models"), &[models.to_path_buf()]).unwrap(),
    );
    let b = Arc::new(backend(llama));
    let mut cfg = ManagerConfig::new(profile(budget_mb));
    cfg.threads = Some(2);
    cfg.device = nano_core::DevicePreference::Cpu;
    let mgr = ModelManager::builder(cfg, reg)
        .local_backend(BackendEntry::llama(b.clone()))
        .snapshots(Arc::new(FixedSnapshot(host_snapshot())))
        .build();
    (tmp, mgr, b)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn manager_rejects_over_budget_before_start() {
    let (llama, models, model) = require_env!();
    let (_tmp, mgr, b) = manager(&llama, &models, 150);
    let id = mgr
        .registry()
        .add_local(&model, &ImportOptions { mode: ImportMode::InPlace, ..Default::default() })
        .unwrap()
        .spec
        .id;
    let report = mgr.compatibility(&id).unwrap();
    eprintln!(
        "compatibility: compatible={} blockers={:?} required={} MiB",
        report.compatible,
        report.blockers,
        report.required_ram_bytes >> 20
    );
    assert!(!report.compatible);
    let e = mgr.load(&id).await.unwrap_err();
    assert!(matches!(e, NanoError::ResourceExhausted(_)), "{e}");
    eprintln!("rejected: {e}");
    assert_eq!(b.stats().spawns, 0, "no llama-server was started");
    assert_eq!(mgr.state(&id).unwrap(), ModelState::Ready);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn manager_shares_one_instance_and_measures() {
    let (llama, models, model) = require_env!();
    let (_tmp, mgr, b) = manager(&llama, &models, 4000);
    let rec =
        mgr.registry().add_local(&model, &ImportOptions { mode: ImportMode::InPlace, ..Default::default() }).unwrap();
    let id = rec.spec.id.clone();
    assert!(rec.spec.has(Capability::Chat));
    let mut tasks = Vec::new();
    for i in 0..3 {
        let (m, id) = (mgr.clone(), id.clone());
        tasks.push(tokio::spawn(async move {
            let req = GenRequest {
                messages: vec![Message::user(format!("Say a short greeting number {i}."))],
                prompt: None,
                params: GenParams { max_tokens: 12, temperature: 0.0, ..GenParams::default() },
                json_schema: None,
                cache_prompt: true,
            };
            m.generate(&id, req, None, CancellationToken::new()).await
        }));
    }
    for t in tasks {
        let out = t.await.unwrap().unwrap();
        assert!(out.stats.completion_tokens > 0);
    }
    assert_eq!(b.stats().spawns, 1, "one llama-server for all concurrent requests");
    let loaded = mgr.loaded();
    assert_eq!(loaded.len(), 1);
    let pid = loaded[0].pid.unwrap();
    let rec = mgr.registry().get(&id).unwrap();
    let (key, measured) = rec.footprints.first().cloned().expect("measured footprint recorded");
    eprintln!(
        "measured [{key}]: RSS after load {} MiB, anon {} MiB, load {} ms; estimate was {} MiB; slot footprint now {} MiB ({:?})",
        measured.rss_after_load_bytes >> 20,
        measured.anon_after_load_bytes >> 20,
        measured.load_ms,
        b.footprint(&rec.spec, &loaded[0].limits).ram_bytes() >> 20,
        loaded[0].footprint.ram_bytes() >> 20,
        loaded[0].footprint.confidence
    );
    mgr.shutdown().await;
    assert!(wait_dead(pid, Duration::from_secs(3)), "process left after shutdown");
    let peak = mgr.registry().measured_footprint(&id, &key).unwrap().unwrap();
    assert!(peak.peak_rss_bytes >= measured.rss_after_load_bytes);
}

/// Helper for `daemon_sigkill_leaves_no_orphan`: loads a model, prints the child pid and
/// waits to be killed. Runs only when invoked explicitly by that test.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "helper process for daemon_sigkill_leaves_no_orphan"]
async fn helper_load_and_wait() {
    let (llama, _models, model) = require_env!();
    let b = backend(&llama);
    let h = b.load(&spec_for_file(&model), &test_limits(2048), CancellationToken::new()).await.unwrap();
    println!("CHILD_PID={}", b.instance_pid(&h).unwrap());
    use std::io::Write as _;
    let _ = std::io::stdout().flush();
    tokio::time::sleep(Duration::from_secs(60)).await;
}

/// The daemon is killed with SIGKILL (no destructors run): its llama-server must die too
/// (`setpriv --pdeathsig KILL`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn daemon_sigkill_leaves_no_orphan() {
    let (_llama, _models, _model) = require_env!();
    if !nano_infer::llama::setpriv_available() {
        eprintln!("skipped: setpriv not available, parent-death signal not used");
        return;
    }
    use std::io::BufRead as _;
    let exe = std::env::current_exe().unwrap();
    let mut helper = std::process::Command::new(exe)
        .args(["--exact", "helper_load_and_wait", "--ignored", "--nocapture", "--test-threads=1"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let stdout = helper.stdout.take().unwrap();
    let pid = std::thread::spawn(move || {
        std::io::BufReader::new(stdout)
            .lines()
            .map_while(Result::ok)
            // libtest prints "test helper_load_and_wait ... " without a newline before it.
            .find_map(|l| l.split("CHILD_PID=").nth(1).and_then(|p| p.trim().parse::<u32>().ok()))
    })
    .join()
    .unwrap();
    let Some(pid) = pid else {
        let _ = helper.kill();
        panic!("helper did not report a llama-server pid");
    };
    assert!(proc_stats::is_alive(pid));
    assert_eq!(proc_stats::parent_pid(pid), Some(helper.id()), "llama-server is a direct child of the helper");
    helper.kill().unwrap(); // SIGKILL: no Drop, no cleanup in the helper
    let _ = helper.wait();
    let t = Instant::now();
    assert!(wait_dead(pid, Duration::from_secs(3)), "llama-server {pid} orphaned after the daemon was SIGKILLed");
    eprintln!("llama-server {pid} died {:.1} ms after its parent was SIGKILLed", t.elapsed().as_secs_f64() * 1000.0);
}
