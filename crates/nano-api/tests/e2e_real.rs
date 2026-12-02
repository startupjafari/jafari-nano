//! End to end with a real llama.cpp runtime and model (run locally):
//!
//! ```text
//! NANO_TEST_LLAMA_DIR=~/.cache/jafari-nano/runtimes/llama-b12859/llama-b12859 \
//! NANO_TEST_MODELS_DIR=~/.cache/jafari-nano/models \
//! cargo test -p nano-api --test e2e_real -- --nocapture
//! ```
//!
//! Skipped (passes trivially) when the variables are not set. Uses
//! `SmolLM2-135M-Instruct-Q4_K_M.gguf` (~100 MB) with the pinned-model engine.

use nano_api::{ApiServer, ServerOptions, Services, ServicesOptions};
use nano_core::NanoConfig;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn env() -> Option<(PathBuf, PathBuf)> {
    let llama = PathBuf::from(std::env::var_os("NANO_TEST_LLAMA_DIR")?);
    let models = PathBuf::from(std::env::var_os("NANO_TEST_MODELS_DIR")?);
    models.join("SmolLM2-135M-Instruct-Q4_K_M.gguf").exists().then_some((llama, models))
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() as f64 - 1.0) * p).round() as usize]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_model_chat_stream_cancel_and_overhead() {
    let Some((llama, models)) = env() else {
        eprintln!("skipped: NANO_TEST_LLAMA_DIR / NANO_TEST_MODELS_DIR not set");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = NanoConfig::default();
    cfg.engine.data_dir = Some(dir.path().join("data"));
    cfg.inference.runtime_dir = Some(llama);
    cfg.inference.models_dir = Some(models.clone());
    cfg.api.port = 0;
    cfg.api.rate_limit_per_minute = 0;
    let services = Services::open(cfg.clone(), ServicesOptions::default()).unwrap();
    assert!(services.llama.is_some(), "llama-server runtime found: {:?}", services.runtime_note);
    let services = Arc::new(services);
    // The same wiring as `jafari-nano serve`: the Phase 6 orchestrator over the daemon's parts.
    nano_api::attach_orchestrator(&services).unwrap();
    let server = ApiServer::new(services.clone(), ServerOptions::default());
    let listener = ApiServer::bind(&cfg).await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(server.serve(listener, async move {
        let _ = rx.await;
    }));
    let c = nano_client::NanoClient::new(&base, None).unwrap();

    // `auto` + arithmetic: routed to the Algorithmic Engine, no model is loaded.
    let r =
        c.chat(&nano_client::ChatRequest::user("Сколько будет 19 * 13? Ответь только числом."), None).await.unwrap();
    assert_eq!(r.text(), "247");
    assert_eq!(r.nano.as_ref().unwrap()["provenance"]["route"], "algorithmic");
    assert!(services.models.loaded().is_empty());

    let path = models.join("SmolLM2-135M-Instruct-Q4_K_M.gguf");
    let job = c
        .add_model(&nano_client::AddModel {
            path: path.display().to_string(),
            id: Some("smol".into()),
            mode: Some("in_place".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    let job = c.wait_job(&job.id, Duration::from_millis(50), Some(Duration::from_secs(120))).await.unwrap();
    assert!(job.succeeded(), "{job:?}");

    let mut req = nano_client::ChatRequest::user("Reply with one word: hello.").max_tokens(8);
    req.model = "smol".into();
    let t = Instant::now();
    let r = c.chat(&req, None).await.unwrap();
    eprintln!("first call (includes model load): {:.0} ms, text {:?}", t.elapsed().as_secs_f64() * 1000.0, r.text());
    assert!(!r.text().is_empty());
    let nano = r.nano.clone().unwrap();
    assert!(nano["provenance"]["executor"].as_str().unwrap().starts_with("llama"), "{nano}");
    assert_eq!(nano["provenance"]["model"], "smol");
    assert!(nano["provenance"]["decision"].is_object(), "router decision reported");
    assert!(nano["stats"]["completion_tokens"].as_u64().unwrap() > 0);

    // Streaming: several content chunks, a final chunk, [DONE].
    let (text, last) = c.chat_collect(&req).await.unwrap();
    assert!(!text.is_empty());
    assert_eq!(last.unwrap().model, "smol");

    // API overhead: client wall time minus the engine's measured total (same request,
    // model already loaded; 1 output token keeps inference short).
    let mut overhead = Vec::new();
    let mut one = nano_client::ChatRequest::user("Hi").max_tokens(1);
    one.model = "smol".into();
    for _ in 0..20 {
        let t = Instant::now();
        let r = c.chat(&one, None).await.unwrap();
        let wall = t.elapsed().as_secs_f64() * 1000.0;
        let engine = r.nano.unwrap()["stats"]["total_ms"].as_f64().unwrap();
        overhead.push(wall - engine);
    }
    let mut health = Vec::new();
    for _ in 0..200 {
        let t = Instant::now();
        c.health().await.unwrap();
        health.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    eprintln!(
        "API overhead per chat request (wall - engine total, debug build): p50 {:.2} ms, p95 {:.2} ms; GET /health round trip p50 {:.3} ms p95 {:.3} ms",
        pct(&mut overhead.clone(), 0.5),
        pct(&mut overhead, 0.95),
        pct(&mut health.clone(), 0.5),
        pct(&mut health, 0.95)
    );

    // Cancellation by disconnect: a long generation stops when the client goes away.
    // Fast mode streams live (other modes buffer until validation, Phase 6 §2.1).
    let mut long = nano_client::ChatRequest::user("Write a very long story about a lighthouse keeper.")
        .max_tokens(400)
        .mode("fast");
    long.model = "smol".into();
    let before = services.llama.as_ref().unwrap().stats();
    let engine = services.engine().unwrap().clone();
    let pid = services.models.loaded().iter().find_map(|l| l.pid).expect("llama-server pid");
    {
        use futures_util::StreamExt;
        let mut s = c.chat_stream(&long, Some("e2e-cancel")).await.unwrap();
        let mut got = 0;
        while let Some(ev) = s.next().await {
            if ev.unwrap().delta_text().is_some() {
                got += 1;
            }
            if got >= 3 {
                break;
            }
        }
        assert!(got >= 3, "fast mode streams live");
    }
    let t = Instant::now();
    let cancelled = || engine.stats().unwrap()["errors_by_code"]["cancelled"].as_u64() == Some(1);
    assert!(wait_until(cancelled, Duration::from_secs(10)).await, "the engine saw the cancellation");
    let engine_ms = t.elapsed().as_secs_f64() * 1000.0;
    // The runtime really stops computing: llama-server CPU drops below 20 % of a core.
    let idle_ms = wait_cpu_idle(pid, Duration::from_secs(10)).await.expect("llama-server stopped computing");
    let st = services.llama.as_ref().unwrap().stats();
    eprintln!(
        "disconnect → engine cancel {engine_ms:.0} ms, llama-server idle confirmed after another {idle_ms:.0} ms incl. 400 ms observation (backend counters: graceful {} kills {})",
        st.graceful_cancels - before.graceful_cancels,
        st.cancel_kills - before.cancel_kills
    );
    assert!(server_requests_idle(&c).await, "request unregistered");

    // Still serves after a cancel, and shutdown unloads the model.
    assert!(!c.chat(&req, None).await.unwrap().text().is_empty());
    let _ = tx.send(());
    let report = tokio::time::timeout(Duration::from_secs(60), task).await.unwrap().unwrap().unwrap();
    assert!(services.models.loaded().is_empty(), "unloaded on shutdown: {report:?}");
    let stats = services.engine().unwrap().stats().unwrap();
    eprintln!(
        "engine: requests {} by_route {} errors_by_code {}",
        stats["requests"], stats["by_route"], stats["errors_by_code"]
    );
}

async fn wait_until(mut f: impl FnMut() -> bool, timeout: Duration) -> bool {
    let t = Instant::now();
    while t.elapsed() < timeout {
        if f() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    f()
}

/// utime + stime of a process in clock ticks (Linux `/proc/<pid>/stat`).
fn cpu_ticks(pid: u32) -> Option<u64> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let rest = &stat[stat.rfind(')')? + 2..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    Some(f.get(11)?.parse::<u64>().ok()? + f.get(12)?.parse::<u64>().ok()?)
}

/// Milliseconds until two consecutive 200 ms windows used < 20 % of one core (the result
/// includes those 400 ms of observation).
async fn wait_cpu_idle(pid: u32, timeout: Duration) -> Option<f64> {
    let t = Instant::now();
    // An exited process does not compute: the backend may kill a runtime that did not
    // confirm a graceful cancel in time (confirm-then-kill, nano-infer).
    let Some(mut prev) = cpu_ticks(pid) else { return Some(0.0) };
    let mut idle = 0;
    while t.elapsed() < timeout {
        tokio::time::sleep(Duration::from_millis(200)).await;
        let Some(cur) = cpu_ticks(pid) else { return Some(t.elapsed().as_secs_f64() * 1000.0) };
        // 200 ms = 20 ticks at USER_HZ 100; 20 % = 4 ticks.
        idle = if cur.saturating_sub(prev) < 4 { idle + 1 } else { 0 };
        prev = cur;
        if idle >= 2 {
            return Some(t.elapsed().as_secs_f64() * 1000.0);
        }
    }
    None
}

async fn server_requests_idle(c: &nano_client::NanoClient) -> bool {
    for _ in 0..100 {
        if c.system().await.unwrap()["requests_in_flight"] == 0 {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    false
}
