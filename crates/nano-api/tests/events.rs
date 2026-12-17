//! Event streams (SSE) of jobs and downloads: initial snapshot, progress, log lines,
//! terminal event, resume with `Last-Event-ID`, lag recovery and the stream caps.

mod common;

use common::{Harness, Setup};
use nano_core::CancellationToken;
use reqwest::StatusCode;
use serde_json::Value;
use std::time::Duration;

/// One SSE frame.
#[derive(Debug, Clone)]
struct Frame {
    event: Option<String>,
    id: Option<u64>,
    data: Value,
}

fn parse_frames(text: &str) -> Vec<Frame> {
    let mut out = Vec::new();
    for block in text.split("\n\n") {
        let (mut event, mut id, mut data) = (None, None, Vec::new());
        for line in block.lines() {
            if let Some(v) = line.strip_prefix("event:") {
                event = Some(v.trim().to_string());
            } else if let Some(v) = line.strip_prefix("id:") {
                id = v.trim().parse().ok();
            } else if let Some(v) = line.strip_prefix("data:") {
                data.push(v.strip_prefix(' ').unwrap_or(v).to_string());
            }
        }
        if !data.is_empty() {
            out.push(Frame { event, id, data: serde_json::from_str(&data.join("\n")).expect("json data") });
        }
    }
    out
}

/// Incremental reader over a streaming response.
struct Frames {
    resp: reqwest::Response,
    buf: String,
}

impl Frames {
    fn new(resp: reqwest::Response) -> Self {
        Frames { resp, buf: String::new() }
    }

    /// The next frame, or `None` when the stream ended or nothing came within 10 s.
    async fn next(&mut self) -> Option<Frame> {
        loop {
            if let Some(pos) = self.buf.find("\n\n") {
                let block: String = self.buf.drain(..pos + 2).collect();
                if let Some(f) = parse_frames(&block).pop() {
                    return Some(f);
                }
                continue; // keep-alive comment
            }
            let chunk = tokio::time::timeout(Duration::from_secs(10), self.resp.chunk()).await.ok()?.ok()??;
            self.buf.push_str(&String::from_utf8_lossy(&chunk));
        }
    }

    /// Frames until one satisfies `f` (inclusive).
    async fn until(&mut self, f: impl Fn(&Frame) -> bool) -> Vec<Frame> {
        let mut out = Vec::new();
        while let Some(fr) = self.next().await {
            let stop = f(&fr);
            out.push(fr);
            if stop {
                break;
            }
        }
        out
    }
}

async fn open(h: &Harness, path: &str, last_id: Option<u64>) -> reqwest::Response {
    let mut rb = h.http().get(h.url(path)).header("accept", "text/event-stream");
    if let Some(id) = last_id {
        rb = rb.header("last-event-id", id.to_string());
    }
    rb.send().await.expect("send")
}

/// A job that reports, waits for `gate`, reports again and succeeds.
fn gated_job(h: &Harness, gate: CancellationToken) -> String {
    h.server
        .state()
        .jobs
        .spawn("test_job", None, move |ctx| async move {
            ctx.progress(Some(0.25), Some("step one".into()));
            gate.cancelled().await;
            ctx.stage("encode", 1, 2, 0.5, Some("step two".into()));
            ctx.log("detail line");
            Ok(serde_json::json!({ "n": 1 }))
        })
        .expect("spawn")
        .id
        .to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn job_stream_snapshot_progress_log_done_and_resume() {
    let h = Harness::start(Setup::default()).await;
    let gate = CancellationToken::new();
    let id = gated_job(&h, gate.clone());
    let jobs = h.server.state().jobs.clone();
    let id2 = nano_core::JobId::new(id.clone());
    assert!(common::wait_until(|| jobs.get(&id2).is_some_and(|j| j.message.is_some()), Duration::from_secs(5)).await);

    let resp = open(&h, &format!("/api/v1/jobs/{id}/events"), None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(resp.headers()["content-type"].to_str().unwrap().starts_with("text/event-stream"));
    let mut frames = Frames::new(resp);
    let first = frames.next().await.expect("snapshot");
    assert_eq!(first.event.as_deref(), Some("snapshot"));
    assert_eq!(first.data["type"], "snapshot");
    assert_eq!(first.data["job"]["id"], id.as_str());
    assert_eq!(first.data["job"]["state"], "running");
    let snap_id = first.id.expect("snapshot id");
    // The kept status line is replayed after the snapshot (without an id).
    let replay = frames.next().await.expect("replayed log");
    assert_eq!((replay.event.as_deref(), replay.id), (Some("log"), None));
    assert_eq!(replay.data["line"], "step one");
    let step_one_seq = replay.data["seq"].as_u64().unwrap();
    assert!(step_one_seq <= snap_id);

    gate.cancel();
    let rest = frames.until(|f| f.event.as_deref() == Some("done")).await;
    assert!(frames.next().await.is_none(), "the stream ends after `done`");
    let names: Vec<&str> = rest.iter().filter_map(|f| f.event.as_deref()).collect();
    assert_eq!(names.last(), Some(&"done"), "{names:?}");
    let done = rest.last().unwrap();
    assert_eq!(done.data["job"]["state"], "succeeded");
    assert_eq!(done.data["job"]["result"]["n"], 1);
    let ids: Vec<u64> = rest.iter().filter_map(|f| f.id).collect();
    assert!(ids.windows(2).all(|w| w[0] < w[1]) && ids[0] > snap_id, "live ids grow: {ids:?}");
    let lines: Vec<&str> =
        rest.iter().filter(|f| f.data["type"] == "log").filter_map(|f| f.data["line"].as_str()).collect();
    assert!(lines.contains(&"step two") && lines.contains(&"detail line"), "{lines:?}");
    // Progress/stage either arrived as a `progress` event or was coalesced into `done`.
    if let Some(p) = rest.iter().find(|f| f.data["type"] == "progress") {
        assert_eq!(p.data["id"], id.as_str());
    }

    // A finished job: snapshot + (replayed lines newer than Last-Event-ID) + done.
    let resp = open(&h, &format!("/api/v1/jobs/{id}/events"), Some(step_one_seq)).await;
    let all = parse_frames(&resp.text().await.unwrap());
    let names: Vec<&str> = all.iter().filter_map(|f| f.event.as_deref()).collect();
    assert_eq!(names.first(), Some(&"snapshot"));
    assert_eq!(names.last(), Some(&"done"));
    let replayed: Vec<&str> =
        all.iter().filter(|f| f.data["type"] == "log").filter_map(|f| f.data["line"].as_str()).collect();
    assert_eq!(replayed, ["step two", "detail line"], "only lines newer than Last-Event-ID");

    // Unknown job → 404 before any stream.
    let r = open(&h, "/api/v1/jobs/nope/events", None).await;
    assert_eq!(r.status(), StatusCode::NOT_FOUND);
    assert_eq!(r.json::<Value>().await.unwrap()["error"]["code"], "not_found");
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn all_jobs_stream_sees_new_jobs_and_their_end() {
    let h = Harness::start(Setup::default()).await;
    let resp = open(&h, "/api/v1/jobs/events", None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let mut frames = Frames::new(resp);
    let first = frames.next().await.expect("snapshot");
    assert_eq!(first.data["type"], "snapshot");
    assert_eq!(first.data["jobs"].as_array().unwrap().len(), 0);

    let gate = CancellationToken::new();
    let id = gated_job(&h, gate.clone());
    let created = frames.next().await.expect("state");
    assert_eq!((created.data["type"].as_str(), created.data["job"]["id"].as_str()), (Some("state"), Some(id.as_str())));
    assert_eq!(created.data["job"]["state"], "queued");
    gate.cancel();
    let rest = frames.until(|f| f.data["type"] == "done").await;
    let done = rest.last().expect("done");
    assert_eq!(done.data["job"]["id"], id.as_str());
    assert_eq!(done.data["job"]["state"], "succeeded");
    assert!(rest.iter().any(|f| f.data["type"] == "state" && f.data["job"]["state"] == "running"));

    // The stream stays open for the next job.
    let gate2 = CancellationToken::new();
    gate2.cancel();
    let id2 = gated_job(&h, gate2);
    let rest = frames.until(|f| f.data["type"] == "done").await;
    assert_eq!(rest.last().unwrap().data["job"]["id"], id2.as_str());
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slow_client_gets_lagged_and_a_fresh_snapshot() {
    let h = Harness::start(Setup::default()).await;
    let gate = CancellationToken::new();
    let g2 = gate.clone();
    let job = h
        .server
        .state()
        .jobs
        .spawn("chatty", None, move |ctx| async move {
            g2.cancelled().await;
            let line = "x".repeat(900);
            for i in 0..20_000 {
                ctx.log(format!("{i} {line}"));
            }
            Ok(Value::Null)
        })
        .unwrap();
    let resp = open(&h, &format!("/api/v1/jobs/{}/events", job.id), None).await;
    assert_eq!(resp.status(), StatusCode::OK);
    // Do not read while the job floods the channel (> EVENT_BUFFER events behind).
    gate.cancel();
    let jobs = h.server.state().jobs.clone();
    let jid = job.id.clone();
    assert!(common::wait_until(|| jobs.get(&jid).is_some_and(|j| j.state.is_final()), Duration::from_secs(30)).await);
    let frames = parse_frames(&resp.text().await.unwrap());
    let lag = frames.iter().position(|f| f.data["type"] == "lagged").expect("a lagged frame");
    assert!(frames[lag].data["missed"].as_u64().unwrap() > 0);
    assert_eq!(frames[lag + 1].data["type"], "snapshot", "a snapshot follows `lagged`");
    assert_eq!(frames.last().unwrap().data["type"], "done");
    // Bounded: the stream never carries more than the channel plus the kept log.
    let logs = frames.iter().filter(|f| f.data["type"] == "log").count();
    assert!(logs < 20_000, "{logs}");
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn event_streams_are_capped_per_client_and_in_total() {
    let h = Harness::start(Setup::default().config(|c| {
        c.api.max_event_streams = 3;
        c.api.max_event_streams_per_client = 2;
    }))
    .await;
    // Downloads stream: a snapshot first, and it counts against the caps.
    let d = open(&h, "/api/v1/downloads/events", None).await;
    assert_eq!(d.status(), StatusCode::OK);
    let mut dframes = Frames::new(d);
    let snap = dframes.next().await.expect("downloads snapshot");
    assert_eq!(snap.data["type"], "snapshot");
    assert!(snap.data["downloads"].as_array().unwrap().is_empty());
    assert!(snap.data["settings"]["max_concurrent_files"].as_u64().unwrap() > 0);

    let j1 = open(&h, "/api/v1/jobs/events", None).await;
    assert_eq!(j1.status(), StatusCode::OK);
    let refused = open(&h, "/api/v1/jobs/events", None).await;
    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(refused.headers().get("retry-after").is_some());
    assert_eq!(refused.json::<Value>().await.unwrap()["error"]["code"], "resource_exhausted");
    assert_eq!(h.server.state().streams.open(), 2);

    // Ordinary requests are not affected by open streams.
    let r = h.http().get(h.url("/api/v1/jobs")).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::OK);

    // Closing a stream frees its place.
    drop(j1);
    let streams = h.server.state().streams.clone();
    assert!(common::wait_until(|| streams.open() == 1, Duration::from_secs(5)).await, "permit released on disconnect");
    let again = open(&h, "/api/v1/jobs/events", None).await;
    assert_eq!(again.status(), StatusCode::OK);
    drop(dframes);
    drop(again);
    h.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn storage_dirs_lists_the_allowed_roots_with_space() {
    let shared = tempfile::tempdir().unwrap();
    let missing = shared.path().join("not-yet");
    let (a, b) = (shared.path().to_path_buf(), missing.clone());
    let h = Harness::start(Setup::default().config(move |c| c.inference.allowed_dirs = vec![a, b])).await;
    let r = h.http().get(h.url("/api/v1/storage/dirs")).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    let v: Value = r.json().await.unwrap();
    let dirs = v["dirs"].as_array().unwrap();
    assert_eq!(dirs[0]["kind"], "models");
    assert_eq!(dirs[0]["exists"], true);
    assert!(dirs[0]["free_bytes"].as_u64().unwrap() > 0 && dirs[0]["total_bytes"].as_u64().unwrap() > 0);
    // Only the effective roots: an allowed dir missing at start is not a root (the registry
    // canonicalizes them once), so it is not offered.
    let allowed: Vec<&Value> = dirs.iter().filter(|d| d["kind"] == "allowed").collect();
    assert_eq!(allowed.len(), 1, "{dirs:?}");
    assert_eq!(allowed[0]["exists"], true);
    assert!(allowed[0]["free_bytes"].as_u64().is_some());
    assert!(!dirs.iter().any(|d| d["path"].as_str().is_some_and(|p| p.ends_with("not-yet"))), "{dirs:?}");
    h.shutdown().await;

    // Admin only: a tenant key is refused, an admin key is served.
    let h = Harness::start(Setup::default().config(|c| {
        c.api.require_auth = true;
        c.api.rate_limit_per_minute = 0;
    }))
    .await;
    let keys = nano_api::KeyStore::for_config(&h.server.state().services.config);
    let admin = keys.create_with("ops", None, true).unwrap();
    let user = keys.create("app", Some("tenant-a")).unwrap();
    let get = |key: String| h.http().get(h.url("/api/v1/storage/dirs")).bearer_auth(key).send();
    assert_eq!(get(user.key.clone()).await.unwrap().status(), StatusCode::FORBIDDEN);
    assert_eq!(get(admin.key.clone()).await.unwrap().status(), StatusCode::OK);
    h.shutdown().await;
}
