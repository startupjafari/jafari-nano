//! Web interface (TD-050): the Desktop React build served by the daemon at `/` when
//! `api.web_ui = true`. Everything under `/api` and `/v1` stays the API; any other path
//! is a file of the build or, for client-side routes, `index.html`.
//!
//! Static files carry no data and are served without an API key (the page then talks to
//! the API with the user's key); the API keeps its authentication.

use crate::error::ApiError;
use crate::state::AppState;
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use nano_core::NanoError;
use nano_core::config::NanoConfig;
use std::path::{Component, Path, PathBuf};

/// Files larger than this are not served (a web build has none).
pub const MAX_FILE_BYTES: u64 = 64 << 20;

/// The directory to serve: `api.web_ui_dir`, else `web/` next to the executable, else
/// `desktop/dist` above the executable (or, in debug builds, the working directory).
pub fn web_dir(cfg: &NanoConfig) -> Option<PathBuf> {
    let has_index = |d: &Path| d.join("index.html").is_file();
    if let Some(d) = &cfg.api.web_ui_dir {
        return has_index(d).then(|| d.clone()).and_then(|d| d.canonicalize().ok());
    }
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf));
    if let Some(e) = &exe_dir
        && has_index(&e.join("web"))
    {
        return e.join("web").canonicalize().ok();
    }
    // The working directory is searched only in debug builds (`cargo run` with a
    // relocated target dir). In a release daemon an ancestor of the working directory may
    // be writable by others (`/tmp`): a planted `desktop/dist/index.html` would run its
    // script at the daemon's origin, with the rights of the user's page (admin without
    // keys). Releases serve `api.web_ui_dir`, `web/` next to the binary, or a build
    // above the binary.
    let cwd = if cfg!(debug_assertions) { std::env::current_dir().ok() } else { None };
    let starts = [cwd, exe_dir];
    for start in starts.into_iter().flatten() {
        for a in start.ancestors().take(6) {
            let d = a.join("desktop").join("dist");
            if has_index(&d) {
                return d.canonicalize().ok();
            }
        }
    }
    None
}

/// Paths that belong to the API (never served from the web build).
pub fn is_api_path(path: &str) -> bool {
    path == "/api"
        || path.starts_with("/api/")
        || path == "/v1"
        || path.starts_with("/v1/")
        || matches!(path, "/health" | "/ready" | "/metrics" | "/openapi.json" | "/mcp")
}

fn mime(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("html") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "text/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json" | "map") => "application/json",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("ico") => "image/x-icon",
        Some("woff") => "font/woff",
        Some("woff2") => "font/woff2",
        Some("ttf") => "font/ttf",
        Some("wasm") => "application/wasm",
        Some("txt") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// The file for a request path, if it is a plain relative path inside `root`.
fn resolve(root: &Path, url_path: &str) -> Option<PathBuf> {
    let rel = url_path.trim_start_matches('/');
    let mut p = root.to_path_buf();
    for c in Path::new(rel).components() {
        match c {
            // Dot files (`.env`, `.git/…`, `.vite/…`) are never part of what is served.
            Component::Normal(n) if n.to_string_lossy().starts_with('.') => return None,
            Component::Normal(n) => p.push(n),
            Component::CurDir => {}
            _ => return None,
        }
    }
    let c = p.canonicalize().ok()?;
    (c.starts_with(root) && c.is_file()).then_some(c)
}

fn file_response(path: &Path, cache: bool) -> Response {
    if !std::fs::metadata(path).is_ok_and(|m| m.len() <= MAX_FILE_BYTES) {
        return StatusCode::NOT_FOUND.into_response();
    }
    match std::fs::read(path) {
        Ok(bytes) => {
            let mut r = (StatusCode::OK, bytes).into_response();
            r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static(mime(path)));
            let cc = if cache { "public, max-age=31536000, immutable" } else { "no-cache" };
            r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static(cc));
            let h = r.headers_mut();
            h.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
            // The page acts with the caller's rights (admin on a keyless daemon): no other
            // site may frame it (clickjacking) or learn its URLs through Referer.
            h.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
            h.insert(header::CONTENT_SECURITY_POLICY, HeaderValue::from_static("frame-ancestors 'none'"));
            h.insert(header::REFERRER_POLICY, HeaderValue::from_static("no-referrer"));
            r
        }
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

/// Router fallback: the web build when enabled, otherwise the JSON 404.
pub async fn fallback(State(s): State<AppState>, uri: Uri) -> Response {
    let path = uri.path();
    let Some(root) = s.web_dir.as_deref() else {
        return ApiError::new(NanoError::NotFound { kind: "route", id: path.to_string() }).into_response();
    };
    if is_api_path(path) {
        return ApiError::new(NanoError::NotFound { kind: "route", id: path.to_string() }).into_response();
    }
    let decoded = percent_decode(path);
    if let Some(f) = resolve(root, &decoded) {
        // Hashed asset names (`assets/index-1a2b3c.js`) may be cached for good.
        let cache = decoded.starts_with("/assets/");
        return file_response(&f, cache);
    }
    let looks_like_file = Path::new(&decoded).extension().is_some();
    if looks_like_file {
        return StatusCode::NOT_FOUND.into_response();
    }
    file_response(&root.join("index.html"), false)
}

/// `%XX` decoding of a URL path (invalid sequences are kept as-is).
fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && let (Some(h), Some(l)) = (b.get(i + 1).and_then(|c| hex_val(*c)), b.get(i + 2).and_then(|c| hex_val(*c)))
        {
            out.push(h * 16 + l);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_are_confined_and_decoded() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("assets")).unwrap();
        std::fs::write(root.join("index.html"), "<html>").unwrap();
        std::fs::write(root.join("assets/a b.js"), "x").unwrap();
        assert_eq!(resolve(&root, "/index.html"), Some(root.join("index.html")));
        assert_eq!(resolve(&root, &percent_decode("/assets/a%20b.js")), Some(root.join("assets/a b.js")));
        assert_eq!(resolve(&root, "/../etc/passwd"), None);
        assert_eq!(resolve(&root, "/assets"), None, "directories are not files");
        std::fs::write(root.join(".env"), "SECRET=1").unwrap();
        std::fs::create_dir_all(root.join("assets/.git")).unwrap();
        std::fs::write(root.join("assets/.git/config"), "x").unwrap();
        assert_eq!(resolve(&root, "/.env"), None, "dot files are not served");
        assert_eq!(resolve(&root, "/assets/.git/config"), None);
        assert!(is_api_path("/api/v1/models") && is_api_path("/v1/models") && is_api_path("/health"));
        assert!(!is_api_path("/") && !is_api_path("/models") && !is_api_path("/apix"));
        assert_eq!(mime(Path::new("x.JS")), "text/javascript; charset=utf-8");
        assert_eq!(percent_decode("%zz%4"), "%zz%4");
    }
}
