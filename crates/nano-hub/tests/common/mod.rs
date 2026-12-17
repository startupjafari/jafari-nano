//! Fixture HTTP server on 127.0.0.1:0: a routing closure answers every request, and every
//! request (method, path, query, `Authorization`) is logged for assertions.

#![allow(dead_code)]

use axum::body::{Body, to_bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::response::Response;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone)]
pub struct Req {
    pub method: Method,
    pub path: String,
    pub query: String,
    pub headers: HeaderMap,
    pub body: Vec<u8>,
}

impl Req {
    pub fn auth(&self) -> Option<String> {
        self.headers.get("authorization").and_then(|v| v.to_str().ok()).map(str::to_string)
    }

    pub fn param(&self, key: &str) -> Vec<String> {
        url_params(&self.query).into_iter().filter(|(k, _)| k == key).map(|(_, v)| v).collect()
    }
}

pub fn url_params(q: &str) -> Vec<(String, String)> {
    reqwest::Url::parse(&format!("http://x/?{q}"))
        .map(|u| u.query_pairs().map(|(k, v)| (k.into_owned(), v.into_owned())).collect())
        .unwrap_or_default()
}

pub struct Resp {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Resp {
    pub fn json(body: &str) -> Self {
        Self { status: 200, headers: vec![("content-type".into(), "application/json".into())], body: body.into() }
    }
    pub fn text(status: u16, body: &str) -> Self {
        Self { status, headers: vec![], body: body.into() }
    }
    pub fn status(status: u16) -> Self {
        Self { status, headers: vec![], body: Vec::new() }
    }
    pub fn header(mut self, k: &str, v: &str) -> Self {
        self.headers.push((k.into(), v.into()));
        self
    }
}

type Router = dyn Fn(&Req) -> Resp + Send + Sync;

struct Srv {
    log: Mutex<Vec<Req>>,
    route: Box<Router>,
}

pub struct Server {
    pub addr: std::net::SocketAddr,
    srv: Arc<Srv>,
}

impl Server {
    pub async fn start(route: impl Fn(&Req) -> Resp + Send + Sync + 'static) -> Self {
        let srv = Arc::new(Srv { log: Mutex::new(Vec::new()), route: Box::new(route) });
        let app = axum::Router::new().fallback(handle).with_state(srv.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self { addr, srv }
    }

    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn requests(&self) -> Vec<Req> {
        self.srv.log.lock().unwrap().clone()
    }

    pub fn count(&self, path_prefix: &str) -> usize {
        self.requests().iter().filter(|r| r.path.starts_with(path_prefix)).count()
    }
}

async fn handle(State(srv): State<Arc<Srv>>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let body = to_bytes(body, 1 << 20).await.map(|b| b.to_vec()).unwrap_or_default();
    let r = Req {
        method: parts.method.clone(),
        path: percent_decode(parts.uri.path()),
        query: parts.uri.query().unwrap_or("").to_string(),
        headers: parts.headers.clone(),
        body,
    };
    srv.log.lock().unwrap().push(r.clone());
    let out = (srv.route)(&r);
    let mut b = Response::builder().status(StatusCode::from_u16(out.status).unwrap());
    for (k, v) in &out.headers {
        b = b.header(k, v);
    }
    let body = if r.method == Method::HEAD { Body::empty() } else { Body::from(out.body) };
    b.body(body).unwrap()
}

fn percent_decode(s: &str) -> String {
    reqwest::Url::parse(&format!("http://x/?p={}", s.replace('+', "%2B")))
        .ok()
        .and_then(|u| u.query_pairs().next().map(|(_, v)| v.into_owned()))
        .unwrap_or_else(|| s.to_string())
}

pub fn fixture(name: &str) -> String {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}
