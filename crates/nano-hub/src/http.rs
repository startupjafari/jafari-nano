//! HTTP plumbing shared by the remote sources: client construction (TLS provider),
//! host-scoped bearer auth, bounded body reads and status → [`NanoError`] mapping.

use crate::secret::{Token, host_key, redact_url};
use nano_core::{NanoError, NanoResult};
use reqwest::header::HeaderMap;
use reqwest::{Method, RequestBuilder, Response, StatusCode, Url};
use serde::de::DeserializeOwned;
use std::time::Duration;

/// Default cap for one JSON API response (HF details of a repo with thousands of files
/// stays well below this).
pub const DEFAULT_MAX_JSON_BYTES: u64 = 32 << 20;

/// Network options common to all remote sources.
#[derive(Debug, Clone)]
pub struct HttpOptions {
    pub connect_timeout: Duration,
    /// Whole-request timeout for API calls (not for downloads — those are A-download's).
    pub timeout: Duration,
    pub user_agent: String,
    pub max_json_bytes: u64,
}

impl Default for HttpOptions {
    fn default() -> Self {
        Self {
            connect_timeout: Duration::from_secs(10),
            timeout: Duration::from_secs(30),
            user_agent: format!("jafari-nano-hub/{}", env!("CARGO_PKG_VERSION")),
            max_json_bytes: DEFAULT_MAX_JSON_BYTES,
        }
    }
}

/// One client per source. The token (if any) is bound to the host of the source's base URL.
pub(crate) struct Http {
    client: reqwest::Client,
    label: &'static str,
    /// `(host key, token)`; attached only to requests whose URL has exactly this host key.
    auth: Option<(String, Token)>,
    max_json: u64,
    timeout_ms: u64,
}

impl std::fmt::Debug for Http {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Http")
            .field("label", &self.label)
            .field("auth_host", &self.auth.as_ref().map(|(h, _)| h))
            .finish_non_exhaustive()
    }
}

impl Http {
    pub(crate) fn new(label: &'static str, base: &Url, token: Option<Token>, opts: &HttpOptions) -> NanoResult<Self> {
        #[cfg(feature = "tls")]
        install_tls_provider();
        let client = reqwest::Client::builder()
            .connect_timeout(opts.connect_timeout)
            .timeout(opts.timeout)
            .user_agent(opts.user_agent.clone())
            // reqwest's default policy follows ≤ 10 redirects and drops `Authorization`
            // when the host, port or scheme changes (CDN redirects get no token).
            .redirect(reqwest::redirect::Policy::limited(10))
            .build()
            .map_err(|e| NanoError::Internal(format!("{label}: cannot build HTTP client: {}", e.without_url())))?;
        let auth = match (token, host_key(base)) {
            (Some(t), Some(h)) if !t.is_empty() => Some((h, t)),
            _ => None,
        };
        Ok(Self {
            client,
            label,
            auth,
            max_json: opts.max_json_bytes,
            timeout_ms: opts.timeout.as_millis().min(u128::from(u64::MAX)) as u64,
        })
    }

    /// Host key the token is bound to.
    pub(crate) fn auth_host(&self) -> Option<&str> {
        self.auth.as_ref().map(|(h, _)| h.as_str())
    }

    pub(crate) fn has_token(&self) -> bool {
        self.auth.is_some()
    }

    /// A request with the bearer token attached only when `url` is on the token's host.
    pub(crate) fn request(&self, method: Method, url: Url) -> RequestBuilder {
        let same_host = self.auth.as_ref().is_some_and(|(h, _)| host_key(&url).as_deref() == Some(h.as_str()));
        let rb = self.client.request(method, url);
        match &self.auth {
            Some((_, t)) if same_host => rb.bearer_auth(t.expose()),
            _ => rb,
        }
    }

    /// Send and map transport errors and non-success statuses. `what` names the object
    /// for `NotFound` (a repo id, never a URL with a query).
    pub(crate) async fn send(&self, rb: RequestBuilder, url: &Url, what: &str) -> NanoResult<Response> {
        let resp = rb.send().await.map_err(|e| self.transport_error(e, url))?;
        self.check_status(resp, url, what).await
    }

    /// GET a JSON document (bounded). Returns the response headers too (`Link`).
    pub(crate) async fn get_json<T: DeserializeOwned>(&self, url: Url, what: &str) -> NanoResult<(T, HeaderMap)> {
        let rb = self.request(Method::GET, url.clone()).header(reqwest::header::ACCEPT, "application/json");
        self.json(rb, &url, what).await
    }

    /// Send any request and parse a bounded JSON body.
    pub(crate) async fn json<T: DeserializeOwned>(
        &self,
        rb: RequestBuilder,
        url: &Url,
        what: &str,
    ) -> NanoResult<(T, HeaderMap)> {
        let resp = self.send(rb, url, what).await?;
        let headers = resp.headers().clone();
        let bytes = read_bounded(resp, self.max_json, self.label).await?;
        let value = serde_json::from_slice(&bytes).map_err(|e| {
            NanoError::Integrity(format!("{}: malformed JSON from {}: {e}", self.label, redact_url(url.as_str())))
        })?;
        Ok((value, headers))
    }

    pub(crate) fn transport_error(&self, e: reqwest::Error, url: &Url) -> NanoError {
        if e.is_timeout() {
            return NanoError::Timeout(self.timeout_ms);
        }
        NanoError::backend(self.label, format!("request to {} failed: {}", redact_url(url.as_str()), e.without_url()))
    }

    async fn check_status(&self, resp: Response, url: &Url, what: &str) -> NanoResult<Response> {
        let status = resp.status();
        if status.is_success() {
            return Ok(resp);
        }
        Err(self.status_error(status, resp, url, what).await)
    }

    pub(crate) async fn status_error(&self, status: StatusCode, resp: Response, url: &Url, what: &str) -> NanoError {
        let label = self.label;
        let at = redact_url(url.as_str());
        match status.as_u16() {
            401 | 403 => NanoError::PermissionDenied(format!(
                "{label}: HTTP {status} for {at}: the repository is gated or private; access requires an \
                 authorized token (access controls are never bypassed)"
            )),
            404 | 410 => NanoError::NotFound { kind: "model", id: format!("{label}:{what}") },
            429 => {
                let secs = resp
                    .headers()
                    .get(reqwest::header::RETRY_AFTER)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .unwrap_or(60);
                NanoError::RateLimited { retry_after_ms: secs.saturating_mul(1000) }
            }
            _ => {
                let mut body = read_prefix(resp, 512).await.unwrap_or_default();
                body.truncate(200);
                let excerpt = String::from_utf8_lossy(&body).replace(['\n', '\r'], " ");
                if status.is_client_error() {
                    NanoError::InvalidInput(format!("{label}: HTTP {status} for {at}: {excerpt}"))
                } else {
                    NanoError::backend(label, format!("HTTP {status} for {at}: {excerpt}"))
                }
            }
        }
    }
}

/// Read a whole body, failing with `ResourceExhausted` beyond `max` bytes.
pub(crate) async fn read_bounded(mut resp: Response, max: u64, label: &str) -> NanoResult<Vec<u8>> {
    if let Some(len) = resp.content_length()
        && len > max
    {
        return Err(NanoError::ResourceExhausted(format!("{label}: response of {len} bytes exceeds {max}")));
    }
    let mut out = Vec::new();
    while let Some(chunk) =
        resp.chunk().await.map_err(|e| NanoError::backend(label, format!("body read failed: {}", e.without_url())))?
    {
        if out.len() as u64 + chunk.len() as u64 > max {
            return Err(NanoError::ResourceExhausted(format!("{label}: response exceeds {max} bytes")));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

/// Read at most `max` bytes of a body and drop the rest (README excerpts).
pub(crate) async fn read_prefix(mut resp: Response, max: usize) -> NanoResult<Vec<u8>> {
    let mut out = Vec::new();
    while out.len() < max {
        match resp.chunk().await {
            Ok(Some(chunk)) => {
                let take = chunk.len().min(max - out.len());
                out.extend_from_slice(&chunk[..take]);
            }
            Ok(None) => break,
            Err(e) => return Err(NanoError::backend("http", format!("body read failed: {}", e.without_url()))),
        }
    }
    Ok(out)
}

/// Parse an RFC 8288 `Link` header and return the target of `rel="next"`.
pub(crate) fn link_next(headers: &HeaderMap) -> Option<String> {
    let link = headers.get(reqwest::header::LINK)?.to_str().ok()?;
    for part in link.split(',') {
        let mut pieces = part.split(';');
        let target = pieces.next()?.trim();
        let is_next = pieces.any(|p| {
            let p = p.trim();
            p == "rel=\"next\"" || p == "rel=next"
        });
        if is_next {
            return Some(target.trim_start_matches('<').trim_end_matches('>').to_string());
        }
    }
    None
}

/// Parse a base URL from configuration; it must be http(s) and end up with a trailing `/`
/// so that `join` keeps its path (mirrors under a sub-path).
pub(crate) fn parse_base(field: &str, base: &str) -> NanoResult<Url> {
    let mut url = Url::parse(base.trim()).map_err(|e| NanoError::config(field, format!("invalid URL: {e}")))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(NanoError::config(field, "only http and https base URLs are supported"));
    }
    if url.query().is_some() || !url.username().is_empty() || url.password().is_some() {
        return Err(NanoError::config(field, "base URL must not carry credentials or a query"));
    }
    if !url.path().ends_with('/') {
        let p = format!("{}/", url.path());
        url.set_path(&p);
    }
    Ok(url)
}

/// `base` + path segments, each percent-encoded (repo ids and file paths never escape the
/// base: `..` and empty segments are rejected).
pub(crate) fn join_segments<'a>(base: &Url, segments: impl IntoIterator<Item = &'a str>) -> NanoResult<Url> {
    let mut url = base.clone();
    {
        let mut segs =
            url.path_segments_mut().map_err(|_| NanoError::InvalidInput("base URL cannot have a path".into()))?;
        segs.pop_if_empty();
        for s in segments {
            check_segment(s)?;
            segs.push(s);
        }
    }
    Ok(url)
}

/// Push a `/`-separated relative path as segments (each checked).
pub(crate) fn path_segments(path: &str) -> NanoResult<Vec<&str>> {
    let segs: Vec<&str> = path.split('/').collect();
    for s in &segs {
        check_segment(s)?;
    }
    Ok(segs)
}

fn check_segment(s: &str) -> NanoResult<()> {
    if s.is_empty() || s == "." || s == ".." || s.contains('\\') || s.chars().any(char::is_control) {
        return Err(NanoError::InvalidInput(format!("invalid path segment {s:?}")));
    }
    Ok(())
}

/// Validate an `owner/name` repository id.
pub(crate) fn split_repo(id: &str) -> NanoResult<(&str, &str)> {
    let (owner, name) =
        id.split_once('/').ok_or_else(|| NanoError::InvalidInput(format!("repository id must be owner/name: {id}")))?;
    check_segment(owner)?;
    check_segment(name)?;
    if name.contains('/') {
        return Err(NanoError::InvalidInput(format!("repository id must be owner/name: {id}")));
    }
    Ok((owner, name))
}

/// rustls needs a process-wide crypto provider when reqwest is built with
/// `rustls-no-provider`. We install `ring` unless the application installed one already.
#[cfg(feature = "tls")]
fn install_tls_provider() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if rustls::crypto::CryptoProvider::get_default().is_none() {
            // Err means another thread installed one first; either way a provider exists.
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_and_join() {
        let b = parse_base("hub.hf", "http://127.0.0.1:9/mirror").unwrap();
        assert_eq!(b.as_str(), "http://127.0.0.1:9/mirror/");
        let u = join_segments(&b, ["api", "models", "a b", "c"]).unwrap();
        assert_eq!(u.as_str(), "http://127.0.0.1:9/mirror/api/models/a%20b/c");
        assert!(join_segments(&b, [".."]).is_err());
        assert!(parse_base("x", "ftp://h/").is_err());
        assert!(parse_base("x", "https://u:p@h/").is_err());
        assert!(path_segments("a/../b").is_err());
        assert!(split_repo("a/b/c").is_err());
        assert_eq!(split_repo("a/b").unwrap(), ("a", "b"));
    }
}
