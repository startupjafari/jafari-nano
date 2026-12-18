//! End-to-end tests of the download manager against a local HTTP server.

mod support;

use nano_download::{
    DownloadConfig, DownloadEvent, DownloadManager, DownloadRequest, FileRequest, FileState, JobId, JobRecord,
    JobState, OnComplete, RetryPolicy, Secret, UrlSigner,
};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use support::{Fault, ServedFile, TestServer, data, sha256_hex};

fn cfg() -> DownloadConfig {
    DownloadConfig {
        use_env_proxy: false,
        free_space_margin: 0,
        retry: RetryPolicy {
            max_attempts: 4,
            base_delay: Duration::from_millis(10),
            max_delay: Duration::from_millis(100),
        },
        progress_interval: Duration::from_millis(50),
        checkpoint_interval: Duration::from_millis(50),
        connect_timeout: Duration::from_secs(5),
        read_timeout: Duration::from_secs(10),
        ..DownloadConfig::default()
    }
}

struct Env {
    _tmp: tempfile::TempDir,
    db: PathBuf,
    dest: PathBuf,
    srv: TestServer,
}

async fn env() -> Env {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("nano.db");
    let dest = tmp.path().join("models").join("m");
    let srv = TestServer::start().await;
    Env { _tmp: tmp, db, dest, srv }
}

fn req(dest: &Path, files: Vec<FileRequest>) -> DownloadRequest {
    let mut r = DownloadRequest::new("test model", dest, files);
    r.model_ref = serde_json::json!({"source": "test", "repo": "org/model"});
    r
}

async fn wait_for(mgr: &DownloadManager, id: &JobId, what: &str, pred: impl Fn(&JobRecord) -> bool) -> JobRecord {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let rec = mgr.get(id).unwrap();
        if pred(&rec) {
            // Every error text renders from its code's English template.
            if let Err(e) = nano_download::reasons::check_record(&rec) {
                panic!("{e}: {rec:#?}");
            }
            return rec;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}: {rec:#?}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn wait_state(mgr: &DownloadManager, id: &JobId, state: JobState) -> JobRecord {
    wait_for(mgr, id, state.as_str(), |r| r.state == state).await
}

/// Running with at least `n` bytes on disk.
async fn wait_bytes(mgr: &DownloadManager, id: &JobId, n: u64) -> JobRecord {
    wait_for(mgr, id, "progress", |r| r.state == JobState::Running && r.bytes_done() >= n).await
}

fn partial_root(dest: &Path) -> PathBuf {
    dest.join(".jafari-partial")
}

#[derive(Default)]
struct Hook(Mutex<Vec<JobRecord>>);

impl OnComplete for Hook {
    fn completed(&self, job: &JobRecord) {
        self.0.lock().unwrap().push(job.clone());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn downloads_verifies_and_reports() {
    let e = env().await;
    let a = data(300_000, 1);
    let b = data(70_000, 2);
    e.srv.put("a.bin", ServedFile::new(a.clone()));
    e.srv.put("b.bin", ServedFile::new(b.clone()));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let hook = Arc::new(Hook::default());
    mgr.set_on_complete(hook.clone());
    let mut events = mgr.subscribe();

    let id = mgr
        .enqueue(req(
            &e.dest,
            vec![
                FileRequest::new(e.srv.url("a.bin"), "model.safetensors").size(a.len() as u64).sha256(sha256_hex(&a)),
                FileRequest::new(e.srv.url("b.bin"), "sub/dir/tokenizer.json").sha256(sha256_hex(&b).to_uppercase()),
            ],
        ))
        .unwrap();
    let rec = wait_state(&mgr, &id, JobState::Completed).await;

    assert_eq!(std::fs::read(e.dest.join("model.safetensors")).unwrap(), a);
    assert_eq!(std::fs::read(e.dest.join("sub/dir/tokenizer.json")).unwrap(), b);
    assert!(!partial_root(&e.dest).exists(), "temp dir must be cleaned");
    assert_eq!(rec.bytes_done(), (a.len() + b.len()) as u64);
    assert_eq!(rec.total_bytes(), Some((a.len() + b.len()) as u64));
    assert!(rec.files.iter().all(|f| f.state == FileState::Completed && !f.reused));
    assert_eq!(rec.files[1].sha256.as_deref(), Some(sha256_hex(&b).as_str()));
    assert_eq!(rec.model_ref["repo"], "org/model");

    // The hook ran exactly once, before the Completed event.
    let mut states = Vec::new();
    while let Ok(ev) = events.try_recv() {
        if let DownloadEvent::State { state, .. } = ev {
            states.push(state);
        }
    }
    assert_eq!(states.first(), Some(&JobState::Queued));
    assert!(states.contains(&JobState::Running));
    assert_eq!(states.last(), Some(&JobState::Completed));
    let calls = hook.0.lock().unwrap().clone();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].state, JobState::Completed);
    assert_eq!(calls[0].id, id);

    // Persisted: a reopened manager sees the same completed job.
    mgr.shutdown().await;
    drop(mgr);
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let again = mgr.get(&id).unwrap();
    assert_eq!(again.state, JobState::Completed);
    assert_eq!(again.files.len(), 2);
    assert_eq!(hook.0.lock().unwrap().len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn progress_events_carry_speed_and_eta() {
    let e = env().await;
    let a = data(400_000, 3);
    e.srv.put("a", ServedFile::new(a.clone()).throttle(16 * 1024, Duration::from_millis(15)));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let mut events = mgr.subscribe();
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "a.bin")])).unwrap();
    let mut progress = Vec::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    loop {
        let ev = tokio::time::timeout_at(deadline, events.recv()).await.unwrap().unwrap();
        match ev {
            DownloadEvent::Progress { bytes_done, total, speed_bps, eta_secs, .. } => {
                progress.push((bytes_done, total, speed_bps, eta_secs))
            }
            DownloadEvent::State { state: JobState::Completed, .. } => break,
            DownloadEvent::State { state: JobState::Failed, error, .. } => panic!("failed: {error:?}"),
            _ => {}
        }
    }
    assert!(progress.len() >= 3, "{progress:?}");
    assert!(progress.windows(2).all(|w| w[0].0 <= w[1].0), "bytes are monotonic");
    assert!(progress.iter().any(|p| p.2 > 0.0 && p.3.is_some()), "speed and ETA reported: {progress:?}");
    // The size is unknown until the server answers, then it is the Content-Length.
    assert!(progress.iter().filter_map(|p| p.1).all(|t| t == a.len() as u64));
    assert_eq!(progress.last().unwrap().1, Some(a.len() as u64));
    let _ = mgr.get(&id).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn resumes_after_a_dropped_connection_with_range_and_if_range() {
    let e = env().await;
    let a = data(500_000, 4);
    // A slow body, so the bytes before the drop reach the client.
    e.srv.put(
        "a",
        ServedFile::new(a.clone()).throttle(16 * 1024, Duration::from_millis(2)).fault(Fault::DropAt(200_000)),
    );
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "a.bin").sha256(sha256_hex(&a))])).unwrap();
    wait_state(&mgr, &id, JobState::Completed).await;
    assert_eq!(std::fs::read(e.dest.join("a.bin")).unwrap(), a);
    let seen = e.srv.seen("a");
    assert_eq!(seen.len(), 2, "{seen:?}");
    assert_eq!(seen[0].range, None);
    let offset: u64 =
        seen[1].range.as_deref().unwrap().trim_start_matches("bytes=").trim_end_matches('-').parse().unwrap();
    assert!(offset > 0 && offset <= 200_000, "{offset}");
    assert!(seen[1].if_range.as_deref().is_some_and(|v| v.starts_with('"')), "strong ETag as If-Range");
    assert_eq!(seen[1].status, 206);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retries_5xx_then_succeeds() {
    let e = env().await;
    let a = data(10_000, 5);
    e.srv.put("a", ServedFile::new(a.clone()).fault(Fault::Status(500)).fault(Fault::Status(503)));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "a.bin")])).unwrap();
    wait_state(&mgr, &id, JobState::Completed).await;
    let statuses: Vec<u16> = e.srv.seen("a").iter().map(|s| s.status).collect();
    assert_eq!(statuses, vec![500, 503, 200]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gives_up_after_max_attempts() {
    let e = env().await;
    let mut f = ServedFile::new(data(1000, 6));
    for _ in 0..10 {
        f = f.fault(Fault::Status(502));
    }
    e.srv.put("a", f);
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "a.bin")])).unwrap();
    let rec = wait_state(&mgr, &id, JobState::Failed).await;
    assert!(rec.error.as_deref().unwrap().contains("HTTP 502"), "{rec:?}");
    assert_eq!(e.srv.seen("a").len(), 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auth_and_missing_files_fail_fast() {
    let e = env().await;
    e.srv.put("gated", ServedFile::new(data(1000, 7)).token("s3cret"));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let gated = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("gated"), "g.bin")])).unwrap();
    let rec = wait_state(&mgr, &gated, JobState::Failed).await;
    let err = rec.error.unwrap();
    assert!(err.contains("HTTP 401") && err.contains("requires authentication") && err.contains("gated"), "{err}");
    assert_eq!(e.srv.seen("gated").len(), 1, "no retries on 401");

    let missing = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("nope"), "n.bin")])).unwrap();
    let rec = wait_state(&mgr, &missing, JobState::Failed).await;
    assert!(rec.error.unwrap().contains("HTTP 404"));
    assert_eq!(e.srv.seen("nope").len(), 1, "no retries on 404");
}

/// Presigned URLs carry their signature in the query; reqwest puts the full URL into its
/// error text. Neither may reach the job record (API, SSE, logs, downloads.db).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn errors_never_carry_url_signatures() {
    let e = env().await;
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let missing = format!("{}?X-Amz-Signature=topsecret404", e.srv.url("nope"));
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(missing, "n.bin")])).unwrap();
    let rec = wait_state(&mgr, &id, JobState::Failed).await;
    let err = rec.error.clone().unwrap();
    assert!(err.contains("HTTP 404") && !err.contains("topsecret404"), "{err}");
    assert!(rec.files.iter().all(|f| !f.error.as_deref().unwrap_or("").contains("topsecret404")));

    // Transport error (connection refused): reqwest's message names the URL.
    let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = closed.local_addr().unwrap().port();
    drop(closed);
    let url = format!("http://127.0.0.1:{port}/f/x.bin?sig=topsecretTCP");
    let dest2 = e.dest.with_file_name("m2");
    let id = mgr.enqueue(req(&dest2, vec![FileRequest::new(url, "x.bin")])).unwrap();
    let rec = wait_state(&mgr, &id, JobState::Failed).await;
    let err = rec.error.clone().unwrap();
    assert!(!err.contains("topsecretTCP"), "{err}");
    assert!(rec.files.iter().all(|f| !f.error.as_deref().unwrap_or("").contains("topsecretTCP")), "{rec:#?}");
}

/// The database stores download URLs (presigned ones are credentials): owner-only.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn database_is_private() {
    use std::os::unix::fs::PermissionsExt;
    let e = env().await;
    e.srv.put("a", ServedFile::new(data(100, 1)));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(format!("{}?sig=x", e.srv.url("a")), "a.bin")])).unwrap();
    wait_state(&mgr, &id, JobState::Completed).await;
    for suffix in ["", "-wal", "-shm"] {
        let p = PathBuf::from(format!("{}{suffix}", e.db.display()));
        if p.exists() {
            let mode = std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "{}", p.display());
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bearer_token_is_sent_but_never_persisted() {
    let e = env().await;
    let a = data(20_000, 8);
    let token = "hf_TOPSECRET_token_value_123";
    e.srv.put("gated", ServedFile::new(a.clone()).token(token));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let id = mgr
        .enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("gated"), "g.bin").bearer(Secret::new(token))]))
        .unwrap();
    let rec = wait_state(&mgr, &id, JobState::Completed).await;
    assert!(rec.files[0].needs_auth);
    assert_eq!(e.srv.seen("gated")[0].authorization.as_deref(), Some(format!("Bearer {token}").as_str()));
    assert!(!format!("{rec:?}").contains(token));
    assert!(!serde_json::to_string(&rec).unwrap().contains(token));
    mgr.shutdown().await;
    drop(mgr);
    for entry in std::fs::read_dir(e.db.parent().unwrap()).unwrap() {
        let p = entry.unwrap().path();
        if p.is_file() {
            let bytes = std::fs::read(&p).unwrap();
            assert!(!bytes.windows(token.len()).any(|w| w == token.as_bytes()), "token found in {}", p.display());
        }
    }
    // Plain HTTP to a remote host never carries a token.
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let err = mgr
        .enqueue(req(&e.dest, vec![FileRequest::new("http://example.com/x", "x.bin").bearer(Secret::new("t"))]))
        .unwrap_err();
    assert_eq!(err.code(), "permission_denied");
}

/// Signs URLs of one host with a per-request counter (stands in for S3 presigning).
#[derive(Debug)]
struct CountingSigner {
    host: String,
    n: std::sync::atomic::AtomicU32,
}

impl UrlSigner for CountingSigner {
    fn sign(&self, url: &reqwest::Url) -> Option<reqwest::Url> {
        if url.host_str() != Some(self.host.as_str()) {
            return None;
        }
        let n = self.n.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut u = url.clone();
        u.set_query(Some(&format!("X-Amz-Signature=SIGNED{n:04}")));
        Some(u)
    }
}

/// Every HTTP request of a file is signed again (also the resumed one); the signed URL
/// never reaches the job record or the database.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn signed_urls_are_made_per_request_and_never_stored() {
    let e = env().await;
    let a = data(200_000, 21);
    e.srv.put(
        "s3",
        ServedFile::new(a.clone()).throttle(16 * 1024, Duration::from_millis(2)).fault(Fault::DropAt(100_000)),
    );
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    mgr.set_url_signer(Some(Arc::new(CountingSigner { host: "127.0.0.1".into(), n: Default::default() })));
    let id =
        mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("s3"), "s.bin").sha256(sha256_hex(&a))])).unwrap();
    let rec = wait_state(&mgr, &id, JobState::Completed).await;
    let seen = e.srv.seen("s3");
    assert!(seen.len() >= 2, "dropped once, resumed: {seen:?}");
    let sigs: Vec<&str> = seen.iter().filter_map(|s| s.query.as_deref()).collect();
    assert_eq!(sigs.len(), seen.len(), "every request signed");
    assert!(sigs.windows(2).all(|w| w[0] != w[1]), "a fresh signature per request: {sigs:?}");
    assert!(seen.iter().skip(1).any(|s| s.range.is_some()), "a later request resumes: {seen:?}");
    assert_eq!(rec.files[0].url, e.srv.url("s3"), "the record keeps the unsigned URL");
    assert!(!rec.files[0].needs_auth);
    mgr.shutdown().await;
    drop(mgr);
    for entry in std::fs::read_dir(e.db.parent().unwrap()).unwrap() {
        let p = entry.unwrap().path();
        if p.is_file() {
            let bytes = std::fs::read(&p).unwrap();
            assert!(!bytes.windows(6).any(|w| w == b"SIGNED"), "signed URL stored in {}", p.display());
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn checksum_mismatch_deletes_the_file_and_fails() {
    let e = env().await;
    let a = data(50_000, 9);
    e.srv.put("a", ServedFile::new(a.clone()).fault(Fault::WrongContent));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let expected = sha256_hex(&a);
    let id =
        mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "a.bin").sha256(expected.clone())])).unwrap();
    let rec = wait_state(&mgr, &id, JobState::Failed).await;
    let err = rec.error.clone().unwrap();
    let wrong: Vec<u8> = a.iter().map(|b| b ^ 0x5a).collect();
    assert!(err.contains("SHA-256 mismatch"), "{err}");
    assert!(
        err.contains(&format!("expected {expected}")) && err.contains(&format!("actual {}", sha256_hex(&wrong))),
        "{err}"
    );
    assert_eq!(rec.files[0].state, FileState::Failed);
    assert_eq!(rec.files[0].bytes_done, 0);
    assert!(!e.dest.join("a.bin").exists());
    let part = partial_root(&e.dest).join(id.as_str()).join("a.bin.part");
    assert!(!part.exists());

    // Retrying the failed job downloads the good bytes (the fault was one-shot).
    mgr.resume(&id).unwrap();
    wait_state(&mgr, &id, JobState::Completed).await;
    assert_eq!(std::fs::read(e.dest.join("a.bin")).unwrap(), a);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn size_mismatch_is_detected() {
    let e = env().await;
    e.srv.put("a", ServedFile::new(data(1000, 10)));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "a.bin").size(999)])).unwrap();
    let rec = wait_state(&mgr, &id, JobState::Failed).await;
    assert!(rec.error.unwrap().contains("size mismatch"));
    assert!(!e.dest.join("a.bin").exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn changed_validator_or_ignored_range_restarts_from_zero() {
    let e = env().await;
    let old = data(300_000, 11);
    let new = data(300_000, 12);
    // A slow body so the job can be paused mid-way.
    e.srv.put("a", ServedFile::new(old).throttle(4 * 1024, Duration::from_millis(10)));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let id =
        mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "a.bin").sha256(sha256_hex(&new))])).unwrap();
    wait_bytes(&mgr, &id, 50_000).await;
    mgr.pause(&id).await.unwrap();
    // The file changes upstream (new content, new ETag).
    let replacement = ServedFile::new(new.clone());
    e.srv.edit("a", |f| *f = replacement);
    mgr.resume(&id).unwrap();
    wait_state(&mgr, &id, JobState::Completed).await;
    assert_eq!(std::fs::read(e.dest.join("a.bin")).unwrap(), new);
    let seen = e.srv.seen("a");
    // The resume asked for a range with the old validator and got the full new body. (A
    // transient error right after that would retry from zero without a range: correct.)
    assert!(
        seen.iter().any(|s| s.range.is_some() && s.if_range.is_some() && s.status == 200),
        "If-Range did not match, full body served: {seen:#?}"
    );

    // A server that ignores Range entirely.
    let b = data(200_000, 13);
    let mut f = ServedFile::new(b.clone()).throttle(16 * 1024, Duration::from_millis(2)).fault(Fault::DropAt(80_000));
    f.ignore_range = true;
    e.srv.put("b", f);
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("b"), "b.bin").sha256(sha256_hex(&b))])).unwrap();
    wait_state(&mgr, &id, JobState::Completed).await;
    assert_eq!(std::fs::read(e.dest.join("b.bin")).unwrap(), b);
    let seen = e.srv.seen("b");
    assert_eq!(seen.len(), 2);
    assert!(seen[1].range.as_deref().is_some_and(|r| r != "bytes=0-"), "{seen:?}");
    assert_eq!(seen[1].status, 200);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pause_keeps_the_partial_file_and_resume_continues() {
    let e = env().await;
    let a = data(600_000, 14);
    e.srv.put("a", ServedFile::new(a.clone()).throttle(4 * 1024, Duration::from_millis(10)));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "a.bin").sha256(sha256_hex(&a))])).unwrap();
    wait_bytes(&mgr, &id, 100_000).await;
    mgr.pause(&id).await.unwrap();
    let paused = mgr.get(&id).unwrap();
    assert_eq!(paused.state, JobState::Paused);
    let done = paused.files[0].bytes_done;
    assert!(done >= 100_000 && done < a.len() as u64, "{done}");
    let part = partial_root(&e.dest).join(id.as_str()).join("a.bin.part");
    assert_eq!(std::fs::metadata(&part).unwrap().len(), done, "temp file is durable at bytes_done");
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(mgr.get(&id).unwrap().files[0].bytes_done, done, "nothing moves while paused");
    assert!(!e.dest.join("a.bin").exists());

    mgr.resume(&id).unwrap();
    wait_state(&mgr, &id, JobState::Completed).await;
    assert_eq!(std::fs::read(e.dest.join("a.bin")).unwrap(), a);
    let seen = e.srv.seen("a");
    assert_eq!(seen.last().unwrap().range.as_deref(), Some(format!("bytes={done}-").as_str()));
    assert_eq!(seen.last().unwrap().status, 206);
    assert!(mgr.pause(&id).await.is_err(), "a completed job cannot be paused");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_deletes_temp_files() {
    let e = env().await;
    let a = data(600_000, 15);
    e.srv.put("a", ServedFile::new(a).throttle(4 * 1024, Duration::from_millis(10)));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "a.bin")])).unwrap();
    wait_bytes(&mgr, &id, 50_000).await;
    assert!(partial_root(&e.dest).join(id.as_str()).exists());
    mgr.cancel(&id).await.unwrap();
    let rec = mgr.get(&id).unwrap();
    assert_eq!(rec.state, JobState::Cancelled);
    assert_eq!(rec.bytes_done(), 0);
    assert!(!partial_root(&e.dest).exists(), "temp files deleted");
    assert!(!e.dest.join("a.bin").exists());
    assert!(mgr.resume(&id).is_err(), "cancelled is final");

    // Remove forgets the record.
    mgr.remove(&id).await.unwrap();
    assert_eq!(mgr.get(&id).unwrap_err().code(), "not_found");
    assert!(mgr.list().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restart_recovery_requeues_and_resumes() {
    let e = env().await;
    let a = data(2_000_000, 16);
    e.srv.put("a", ServedFile::new(a.clone()).throttle(8 * 1024, Duration::from_millis(10)));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "a.bin").sha256(sha256_hex(&a))])).unwrap();
    wait_bytes(&mgr, &id, 100_000).await;
    // Simulated crash: workers stop, the job stays `running` in the database.
    mgr.shutdown().await;
    drop(mgr);

    // auto_resume = false: the job waits in Paused with its progress kept.
    let mgr = DownloadManager::open(&e.db, DownloadConfig { auto_resume: false, ..cfg() }).unwrap();
    let rec = mgr.get(&id).unwrap();
    assert_eq!(rec.state, JobState::Paused);
    assert!(rec.error.as_deref().unwrap().contains("restart"));
    let first_crash = rec.files[0].bytes_done;
    assert!(first_crash > 0);
    mgr.resume(&id).unwrap();
    wait_bytes(&mgr, &id, first_crash + 50_000).await;
    // Second crash.
    mgr.shutdown().await;
    let second_crash = mgr.get(&id).unwrap().files[0].bytes_done;
    drop(mgr);

    // auto_resume = true: re-queued and finished without any call.
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    wait_state(&mgr, &id, JobState::Completed).await;
    assert_eq!(std::fs::read(e.dest.join("a.bin")).unwrap(), a);
    let offsets: Vec<u64> = e
        .srv
        .seen("a")
        .iter()
        .filter_map(|s| s.range.as_deref())
        .map(|r| r.trim_start_matches("bytes=").trim_end_matches('-').parse().unwrap())
        .collect();
    assert_eq!(offsets.len(), 2, "{offsets:?}");
    assert!(offsets[0] > 0 && offsets[0] <= first_crash, "{offsets:?} vs {first_crash}");
    assert!(offsets[1] > offsets[0] && offsets[1] <= second_crash, "{offsets:?} vs {second_crash}");
    assert!(!partial_root(&e.dest).exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restart_with_token_waits_for_the_token() {
    let e = env().await;
    let a = data(400_000, 17);
    let token = "tok-123";
    e.srv.put("a", ServedFile::new(a.clone()).token(token).throttle(4 * 1024, Duration::from_millis(10)));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let id =
        mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "a.bin").bearer(Secret::new(token))])).unwrap();
    wait_bytes(&mgr, &id, 50_000).await;
    mgr.shutdown().await;
    drop(mgr);

    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let rec = mgr.get(&id).unwrap();
    assert_eq!(rec.state, JobState::Paused);
    assert!(rec.error.as_deref().unwrap().contains("token required"), "{rec:?}");
    let err = mgr.resume(&id).unwrap_err();
    assert_eq!(err.code(), "permission_denied");
    assert!(err.to_string().contains("token required"));
    assert_eq!(mgr.get(&id).unwrap().state, JobState::Paused);

    mgr.set_token_all(&id, Secret::new(token)).unwrap();
    mgr.resume(&id).unwrap();
    wait_state(&mgr, &id, JobState::Completed).await;
    assert_eq!(std::fs::read(e.dest.join("a.bin")).unwrap(), a);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rate_limit_caps_throughput_and_can_change_at_runtime() {
    let e = env().await;
    let a = data(600_000, 18);
    e.srv.put("a", ServedFile::new(a.clone()));
    let config = DownloadConfig { rate_limit: Some(200_000), checkpoint_interval: Duration::from_secs(1), ..cfg() };
    let mgr = DownloadManager::open(&e.db, config).unwrap();
    let t = Instant::now();
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "a.bin")])).unwrap();
    wait_state(&mgr, &id, JobState::Completed).await;
    let secs = t.elapsed().as_secs_f64();
    let rate = a.len() as f64 / secs;
    println!("rate limit 200000 B/s: {} bytes in {secs:.2} s = {rate:.0} B/s", a.len());
    // 3 s at the cap. The cap is the property; the upper bound only catches a stall (a
    // loaded machine with slow fsync can stay below the cap).
    assert!((2.7..12.0).contains(&secs), "took {secs:.2} s");
    assert!(rate <= 220_000.0, "{rate}");

    // Lifting the limit mid-download speeds it up at once.
    let b = data(2_000_000, 19);
    e.srv.put("b", ServedFile::new(b.clone()));
    mgr.set_rate_limit(Some(50_000)).unwrap();
    assert_eq!(mgr.rate_limit(), Some(50_000));
    let t = Instant::now();
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("b"), "b.bin")])).unwrap();
    wait_bytes(&mgr, &id, 10_000).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let mid = mgr.get(&id).unwrap().bytes_done();
    assert!(mid < 200_000, "capped at 50 kB/s: {mid}");
    mgr.set_rate_limit(None).unwrap();
    wait_state(&mgr, &id, JobState::Completed).await;
    let secs = t.elapsed().as_secs_f64();
    println!("2 MB after lifting the limit: {secs:.2} s total");
    // At 50 kB/s the rest would need ~40 s.
    assert!(secs < 12.0, "unlimited after the change: {secs:.2} s");
    assert!(mgr.set_rate_limit(Some(0)).is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn duplicates_are_refused_and_present_files_reused() {
    let e = env().await;
    let a = data(300_000, 20);
    e.srv.put("a", ServedFile::new(a.clone()).throttle(8 * 1024, Duration::from_millis(5)));
    e.srv.put("a2", ServedFile::new(a.clone()));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let files = || vec![FileRequest::new(e.srv.url("a"), "a.bin").sha256(sha256_hex(&a))];
    let id = mgr.enqueue(req(&e.dest, files())).unwrap();
    wait_bytes(&mgr, &id, 1).await;

    let err = mgr.enqueue(req(&e.dest, files())).unwrap_err();
    assert_eq!(err.code(), "invalid_input");
    assert!(err.to_string().contains("duplicate") && err.to_string().contains(id.as_str()), "{err}");
    // Same target file from another URL: also refused.
    let err = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a2"), "A.BIN")])).unwrap_err();
    assert!(err.to_string().contains("conflict"), "{err}");
    // Same URL into another directory is fine.
    let other = mgr.enqueue(req(&e.dest.with_file_name("other"), files())).unwrap();

    wait_state(&mgr, &id, JobState::Completed).await;
    wait_state(&mgr, &other, JobState::Completed).await;
    let requests = e.srv.seen("a").len();

    // Not active any more: the same job again re-uses the verified file.
    let again = mgr.enqueue(req(&e.dest, files())).unwrap();
    let rec = wait_state(&mgr, &again, JobState::Completed).await;
    assert!(rec.files[0].reused);
    assert_eq!(e.srv.seen("a").len(), requests, "nothing downloaded");

    // A present file with other content is replaced.
    std::fs::write(e.dest.join("a.bin"), b"stale").unwrap();
    let again = mgr.enqueue(req(&e.dest, files())).unwrap();
    let rec = wait_state(&mgr, &again, JobState::Completed).await;
    assert!(!rec.files[0].reused);
    assert_eq!(std::fs::read(e.dest.join("a.bin")).unwrap(), a);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsafe_paths_are_rejected() {
    let e = env().await;
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    for bad in
        ["../evil.bin", "a/../../evil.bin", "/etc/evil", "C:\\Windows\\evil", "..\\evil", "c:evil", ".jafari-partial/x"]
    {
        let err = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), bad)])).unwrap_err();
        assert_eq!(err.code(), "permission_denied", "{bad}: {err}");
    }
    let err = mgr.enqueue(req(Path::new("relative/dir"), vec![FileRequest::new(e.srv.url("a"), "a.bin")])).unwrap_err();
    assert_eq!(err.code(), "invalid_input");
    for url in ["file:///etc/passwd", "ftp://x/y", "https://u:p@host/x", "not a url"] {
        assert!(mgr.enqueue(req(&e.dest, vec![FileRequest::new(url, "a.bin")])).is_err(), "{url}");
    }
    let err = mgr
        .enqueue(req(
            &e.dest,
            vec![FileRequest::new(e.srv.url("a"), "a.bin"), FileRequest::new(e.srv.url("b"), "A.bin")],
        ))
        .unwrap_err();
    assert!(err.to_string().contains("twice"));
    assert!(mgr.list().is_empty());
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn symlink_inside_destination_cannot_redirect_writes() {
    let e = env().await;
    let outside = e._tmp.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::create_dir_all(&e.dest).unwrap();
    std::os::unix::fs::symlink(&outside, e.dest.join("link")).unwrap();
    e.srv.put("a", ServedFile::new(data(1000, 21)));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "link/a.bin")])).unwrap();
    let rec = wait_state(&mgr, &id, JobState::Failed).await;
    assert!(rec.error.unwrap().contains("outside the destination"));
    assert!(std::fs::read_dir(&outside).unwrap().next().is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn priority_then_fifo_with_one_slot() {
    let e = env().await;
    e.srv.put("slow", ServedFile::new(data(200_000, 22)).throttle(8 * 1024, Duration::from_millis(5)));
    for n in ["p0", "p5", "p0b"] {
        e.srv.put(n, ServedFile::new(data(10_000, 23)));
    }
    let mgr = DownloadManager::open(&e.db, DownloadConfig { max_concurrent_files: 1, ..cfg() }).unwrap();
    let mut events = mgr.subscribe();
    let slow = mgr.enqueue(req(&e.dest.join("s"), vec![FileRequest::new(e.srv.url("slow"), "x")])).unwrap();
    wait_bytes(&mgr, &slow, 1).await;
    let mk = |n: &str, prio: i32| {
        let mut r = req(&e.dest.join(n), vec![FileRequest::new(e.srv.url(n), "x")]);
        r.priority = prio;
        r
    };
    let p0 = mgr.enqueue(mk("p0", 0)).unwrap();
    let p5 = mgr.enqueue(mk("p5", 5)).unwrap();
    let p0b = mgr.enqueue(mk("p0b", 0)).unwrap();
    let mut order = Vec::new();
    while order.len() < 4 {
        let ev = tokio::time::timeout(Duration::from_secs(20), events.recv()).await.unwrap().unwrap();
        if let DownloadEvent::State { job, state: JobState::Completed, .. } = ev {
            order.push(job);
        }
    }
    assert_eq!(order, vec![slow, p5, p0, p0b]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn global_and_per_job_limits_hold() {
    let e = env().await;
    for i in 0..4 {
        e.srv.put(
            &format!("f{i}"),
            ServedFile::new(data(100_000, 30 + i)).throttle(8 * 1024, Duration::from_millis(10)),
        );
    }
    let files = |names: &[usize]| {
        names.iter().map(|i| FileRequest::new(e.srv.url(&format!("f{i}")), format!("f{i}"))).collect()
    };
    // One job, four files, per-job limit 2 (global 4).
    let mgr = DownloadManager::open(&e.db, DownloadConfig { max_concurrent_files: 4, max_files_per_job: 2, ..cfg() })
        .unwrap();
    let id = mgr.enqueue(req(&e.dest.join("one"), files(&[0, 1, 2, 3]))).unwrap();
    wait_state(&mgr, &id, JobState::Completed).await;
    assert_eq!(e.srv.max_inflight(), 2);

    // Two jobs of two files, global limit 3 → 3 at once.
    let srv2 = TestServer::start().await;
    for i in 0..4 {
        srv2.put(
            &format!("f{i}"),
            ServedFile::new(data(100_000, 40 + i)).throttle(8 * 1024, Duration::from_millis(10)),
        );
    }
    mgr.set_concurrency(3, 2).unwrap();
    assert_eq!(mgr.concurrency(), (3, 2));
    let f =
        |names: &[usize]| names.iter().map(|i| FileRequest::new(srv2.url(&format!("f{i}")), format!("f{i}"))).collect();
    let a = mgr.enqueue(req(&e.dest.join("two-a"), f(&[0, 1]))).unwrap();
    let b = mgr.enqueue(req(&e.dest.join("two-b"), f(&[2, 3]))).unwrap();
    wait_state(&mgr, &a, JobState::Completed).await;
    wait_state(&mgr, &b, JobState::Completed).await;
    assert_eq!(srv2.max_inflight(), 3);
    assert!(mgr.set_concurrency(0, 1).is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn not_enough_free_space_fails_before_download() {
    let e = env().await;
    e.srv.put("a", ServedFile::new(data(1000, 50)));
    let mgr = DownloadManager::open(&e.db, DownloadConfig { free_space_margin: u64::MAX / 4, ..cfg() }).unwrap();
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "a.bin").size(1000)])).unwrap();
    let rec = wait_state(&mgr, &id, JobState::Failed).await;
    assert!(rec.error.unwrap().contains("not enough free space"));
    assert!(e.srv.seen("a").is_empty(), "nothing requested");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn removed_job_temp_files_are_cleaned_on_open() {
    let e = env().await;
    let a = data(400_000, 51);
    e.srv.put("a", ServedFile::new(a).throttle(4 * 1024, Duration::from_millis(10)));
    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    let id = mgr.enqueue(req(&e.dest, vec![FileRequest::new(e.srv.url("a"), "a.bin")])).unwrap();
    wait_bytes(&mgr, &id, 50_000).await;
    assert!(mgr.remove(&id).await.is_err(), "running jobs cannot be removed");
    mgr.pause(&id).await.unwrap();
    mgr.remove(&id).await.unwrap();
    let job_dir = partial_root(&e.dest).join(id.as_str());
    assert!(job_dir.exists(), "remove touches the record only");
    // A file the user keeps next to the temp dir is never touched.
    std::fs::write(partial_root(&e.dest).join("keep.txt"), b"x").unwrap();
    mgr.shutdown().await;
    drop(mgr);

    let mgr = DownloadManager::open(&e.db, cfg()).unwrap();
    assert!(!job_dir.exists(), "stale temp files deleted on open");
    assert!(partial_root(&e.dest).join("keep.txt").exists());
    assert!(mgr.list().is_empty());
}
