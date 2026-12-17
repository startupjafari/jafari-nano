//! Local HTTP file server for the download tests (127.0.0.1:0, no internet).
//!
//! Supports `Range: bytes=N-`, `If-Range` against ETag / Last-Modified, bearer auth,
//! throttled bodies, and one-shot injected faults per request.

#![allow(dead_code)]

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::Response;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Debug, Clone)]
pub enum Fault {
    /// Answer with this status and an empty body.
    Status(u16),
    /// Abort the connection once the body reaches this absolute file offset.
    DropAt(usize),
    /// Same length, different bytes.
    WrongContent,
}

#[derive(Debug, Clone)]
pub struct ServedFile {
    pub content: Arc<Vec<u8>>,
    pub etag: Option<String>,
    pub last_modified: Option<String>,
    pub chunk: usize,
    pub delay: Duration,
    pub token: Option<String>,
    pub ignore_range: bool,
    pub faults: VecDeque<Fault>,
}

impl ServedFile {
    pub fn new(content: Vec<u8>) -> Self {
        let etag = format!("\"{}\"", &sha256_hex(&content)[..16]);
        ServedFile {
            content: Arc::new(content),
            etag: Some(etag),
            last_modified: Some("Wed, 16 Dec 2026 10:00:00 GMT".into()),
            chunk: 16 * 1024,
            delay: Duration::ZERO,
            token: None,
            ignore_range: false,
            faults: VecDeque::new(),
        }
    }

    pub fn throttle(mut self, chunk: usize, delay: Duration) -> Self {
        self.chunk = chunk;
        self.delay = delay;
        self
    }

    pub fn fault(mut self, f: Fault) -> Self {
        self.faults.push_back(f);
        self
    }

    pub fn token(mut self, t: &str) -> Self {
        self.token = Some(t.into());
        self
    }
}

#[derive(Debug, Clone)]
pub struct Seen {
    pub name: String,
    pub range: Option<String>,
    pub if_range: Option<String>,
    pub authorization: Option<String>,
    /// Raw query string of the request (signed URLs).
    pub query: Option<String>,
    pub status: u16,
}

#[derive(Debug, Default)]
pub struct ServerState {
    files: Mutex<HashMap<String, ServedFile>>,
    seen: Mutex<Vec<Seen>>,
    inflight: AtomicUsize,
    max_inflight: AtomicUsize,
}

#[derive(Debug, Clone)]
pub struct TestServer {
    pub addr: SocketAddr,
    pub state: Arc<ServerState>,
}

impl TestServer {
    pub async fn start() -> Self {
        let state = Arc::new(ServerState::default());
        let app = Router::new().route("/f/{name}", axum::routing::get(serve)).with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        TestServer { addr, state }
    }

    pub fn url(&self, name: &str) -> String {
        format!("http://{}/f/{name}", self.addr)
    }

    pub fn put(&self, name: &str, file: ServedFile) {
        self.state.files.lock().unwrap().insert(name.into(), file);
    }

    pub fn edit(&self, name: &str, f: impl FnOnce(&mut ServedFile)) {
        f(self.state.files.lock().unwrap().get_mut(name).unwrap());
    }

    pub fn seen(&self, name: &str) -> Vec<Seen> {
        self.state.seen.lock().unwrap().iter().filter(|s| s.name == name).cloned().collect()
    }

    pub fn max_inflight(&self) -> usize {
        self.state.max_inflight.load(Ordering::SeqCst)
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

/// Deterministic pseudo-random bytes (xorshift), so a resumed prefix cannot be confused
/// with another offset.
pub fn data(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

struct Inflight(Arc<ServerState>);

impl Inflight {
    fn new(s: Arc<ServerState>) -> Self {
        let now = s.inflight.fetch_add(1, Ordering::SeqCst) + 1;
        s.max_inflight.fetch_max(now, Ordering::SeqCst);
        Inflight(s)
    }
}

impl Drop for Inflight {
    fn drop(&mut self) {
        self.0.inflight.fetch_sub(1, Ordering::SeqCst);
    }
}

struct BodyState {
    data: Arc<Vec<u8>>,
    pos: usize,
    end: usize,
    chunk: usize,
    delay: Duration,
    drop_at: Option<usize>,
    _guard: Inflight,
}

fn header(h: &HeaderMap, name: header::HeaderName) -> Option<String> {
    h.get(name).and_then(|v| v.to_str().ok()).map(str::to_string)
}

fn empty(status: u16) -> Response {
    Response::builder().status(status).body(Body::empty()).unwrap()
}

async fn serve(
    State(s): State<Arc<ServerState>>,
    Path(name): Path<String>,
    axum::extract::RawQuery(query): axum::extract::RawQuery,
    headers: HeaderMap,
) -> Response {
    let range = header(&headers, header::RANGE);
    let if_range = header(&headers, header::IF_RANGE);
    let authorization = header(&headers, header::AUTHORIZATION);
    let (file, fault) = {
        let mut files = s.files.lock().unwrap();
        match files.get_mut(&name) {
            Some(f) => {
                let fault = f.faults.pop_front();
                (Some(f.clone()), fault)
            }
            None => (None, None),
        }
    };
    let record = |status: u16| {
        s.seen.lock().unwrap().push(Seen {
            name: name.clone(),
            range: range.clone(),
            if_range: if_range.clone(),
            authorization: authorization.clone(),
            query: query.clone(),
            status,
        });
    };
    let Some(file) = file else {
        record(404);
        return empty(404);
    };
    if let Some(t) = &file.token
        && authorization.as_deref() != Some(&format!("Bearer {t}"))
    {
        record(401);
        return empty(401);
    }
    let mut drop_at = None;
    let mut content = file.content.clone();
    match fault {
        Some(Fault::Status(code)) => {
            record(code);
            return empty(code);
        }
        Some(Fault::DropAt(n)) => drop_at = Some(n),
        Some(Fault::WrongContent) => content = Arc::new(content.iter().map(|b| b ^ 0x5a).collect()),
        None => {}
    }
    let len = content.len();
    let mut start = 0;
    let mut status = StatusCode::OK;
    if let Some(r) = range.as_deref().and_then(|r| r.strip_prefix("bytes="))
        && !file.ignore_range
    {
        let validator_ok = match &if_range {
            None => true,
            Some(v) => Some(v) == file.etag.as_ref() || Some(v) == file.last_modified.as_ref(),
        };
        if validator_ok {
            let n: usize = r.trim_end_matches('-').parse().unwrap();
            if n >= len {
                record(416);
                return Response::builder()
                    .status(416)
                    .header(header::CONTENT_RANGE, format!("bytes */{len}"))
                    .body(Body::empty())
                    .unwrap();
            }
            start = n;
            status = StatusCode::PARTIAL_CONTENT;
        }
    }
    record(status.as_u16());
    let mut b = Response::builder()
        .status(status)
        .header(header::CONTENT_LENGTH, len - start)
        .header(header::ACCEPT_RANGES, "bytes");
    if let Some(e) = &file.etag {
        b = b.header(header::ETAG, e);
    }
    if let Some(lm) = &file.last_modified {
        b = b.header(header::LAST_MODIFIED, lm);
    }
    if status == StatusCode::PARTIAL_CONTENT {
        b = b.header(header::CONTENT_RANGE, format!("bytes {start}-{}/{len}", len - 1));
    }
    let st = BodyState {
        data: content,
        pos: start,
        end: len,
        chunk: file.chunk.max(1),
        delay: file.delay,
        drop_at,
        _guard: Inflight::new(s.clone()),
    };
    let stream = futures_util::stream::unfold(st, |mut st| async move {
        if st.pos >= st.end {
            return None;
        }
        if st.drop_at.is_some_and(|d| st.pos >= d) {
            st.drop_at = None;
            st.end = st.pos; // end the stream after the error
            return Some((Err(std::io::Error::other("injected connection drop")), st));
        }
        if !st.delay.is_zero() {
            tokio::time::sleep(st.delay).await;
        }
        let mut n = st.chunk.min(st.end - st.pos);
        if let Some(d) = st.drop_at {
            n = n.min(d - st.pos);
        }
        let bytes = Bytes::copy_from_slice(&st.data[st.pos..st.pos + n]);
        st.pos += n;
        Some((Ok::<_, std::io::Error>(bytes), st))
    });
    b.body(Body::from_stream(stream)).unwrap()
}
