//! A single file behind a direct HTTP(S) URL, including presigned object-storage URLs.
//!
//! `details` probes the URL with `HEAD` (falling back to `GET` with `Range: bytes=0-0`
//! for servers that refuse `HEAD`) and reports size, `Accept-Ranges` and the file name
//! (`Content-Disposition`, else the last path segment). The repository id in the result
//! is the URL **without** its query, because a presigned query is a credential; the full
//! URL stays only in the file's `download_url`.

use super::{ModelSource, missing_file};
use crate::http::{Http, HttpOptions};
use crate::secret::{Token, host_key, redact_url};
use crate::types::{ModelDetails, RemoteFile, RepoFile, SearchPage, SearchQuery, SourceKind};
use async_trait::async_trait;
use nano_core::{NanoError, NanoResult};
use reqwest::header::{ACCEPT_RANGES, CONTENT_DISPOSITION, CONTENT_LENGTH, CONTENT_RANGE, HeaderMap, RANGE};
use reqwest::{Method, StatusCode, Url};

/// A bearer token for one host (`https://storage.example.com`).
#[derive(Debug, Clone)]
pub struct HostToken {
    pub base_url: String,
    pub token: Token,
}

#[derive(Debug, Clone, Default)]
pub struct UrlSourceConfig {
    /// Tokens by host; a token is sent only to URLs on exactly its host and port.
    pub tokens: Vec<HostToken>,
    pub http: HttpOptions,
}

#[derive(Debug)]
pub struct UrlSource {
    anonymous: Http,
    /// `(host key, client with that host's token)`.
    authed: Vec<(String, Http)>,
}

impl UrlSource {
    pub fn new(cfg: UrlSourceConfig) -> NanoResult<Self> {
        let probe = Url::parse("https://localhost/").map_err(|e| NanoError::Internal(e.to_string()))?;
        let anonymous = Http::new("url", &probe, None, &cfg.http)?;
        let mut authed = Vec::new();
        for t in cfg.tokens {
            let base = crate::http::parse_base("hub.url.tokens.base_url", &t.base_url)?;
            let key = host_key(&base).ok_or_else(|| NanoError::config("hub.url.tokens.base_url", "URL has no host"))?;
            authed.push((key, Http::new("url", &base, Some(t.token), &cfg.http)?));
        }
        Ok(Self { anonymous, authed })
    }

    fn client_for(&self, url: &Url) -> &Http {
        let key = host_key(url);
        self.authed.iter().find(|(h, _)| Some(h) == key.as_ref()).map_or(&self.anonymous, |(_, c)| c)
    }

    fn parse(url: &str) -> NanoResult<Url> {
        let u = Url::parse(url.trim()).map_err(|e| NanoError::InvalidInput(format!("invalid URL: {e}")))?;
        if !matches!(u.scheme(), "http" | "https") {
            return Err(NanoError::InvalidInput("only http and https URLs are supported".into()));
        }
        if !u.username().is_empty() || u.password().is_some() {
            return Err(NanoError::InvalidInput("credentials in the URL are not accepted; use a token".into()));
        }
        Ok(u)
    }
}

/// Probe result.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Probe {
    size: Option<u64>,
    ranges: Option<bool>,
    filename: Option<String>,
}

fn probe_headers(status: StatusCode, h: &HeaderMap) -> Probe {
    let num =
        |name| h.get(name).and_then(|v: &reqwest::header::HeaderValue| v.to_str().ok()?.trim().parse::<u64>().ok());
    let (size, ranges) = if status == StatusCode::PARTIAL_CONTENT {
        // `Content-Range: bytes 0-0/12345`
        let total = h
            .get(CONTENT_RANGE)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.rsplit('/').next())
            .and_then(|t| t.trim().parse().ok());
        (total, Some(true))
    } else {
        let ranges = h.get(ACCEPT_RANGES).and_then(|v| v.to_str().ok()).map(|v| v.trim().eq_ignore_ascii_case("bytes"));
        (num(CONTENT_LENGTH), ranges)
    };
    let filename = h.get(CONTENT_DISPOSITION).and_then(|v| v.to_str().ok()).and_then(disposition_filename);
    Probe { size, ranges, filename }
}

/// File name from `Content-Disposition` (`filename*=UTF-8''…` preferred). Path parts are
/// dropped: a server must not choose where the file lands.
pub(crate) fn disposition_filename(v: &str) -> Option<String> {
    let mut plain = None;
    let mut ext = None;
    for part in v.split(';') {
        let part = part.trim();
        if let Some(rest) = part.strip_prefix("filename*=") {
            let rest = rest.trim_matches('"');
            let encoded = rest.split_once("''").map_or(rest, |(_, e)| e);
            ext = Some(percent_decode(encoded));
        } else if let Some(rest) = part.strip_prefix("filename=") {
            plain = Some(rest.trim().trim_matches('"').to_string());
        }
    }
    let name = ext.or(plain)?;
    let name = name.rsplit(['/', '\\']).next().unwrap_or("").trim().to_string();
    (!name.is_empty() && name != "." && name != ".." && !name.chars().any(char::is_control)).then_some(name)
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let Ok(v) = u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("zz"), 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[async_trait]
impl ModelSource for UrlSource {
    fn kind(&self) -> SourceKind {
        SourceKind::Url
    }

    async fn search(&self, _q: &SearchQuery) -> NanoResult<SearchPage> {
        Err(NanoError::Unsupported("url: a direct URL has nothing to search".into()))
    }

    async fn details(&self, repo: &str, _revision: Option<&str>) -> NanoResult<ModelDetails> {
        let url = Self::parse(repo)?;
        let http = self.client_for(&url);
        let what = redact_url(url.as_str());
        let head = http.request(Method::HEAD, url.clone()).send().await.map_err(|e| http.transport_error(e, &url))?;
        let probe = if head.status().is_success() {
            probe_headers(head.status(), head.headers())
        } else if matches!(head.status().as_u16(), 401 | 403 | 404 | 410 | 429) {
            return Err(http.status_error(head.status(), head, &url, &what).await);
        } else {
            // HEAD not allowed (405) or not implemented: one-byte ranged GET.
            let rb = http.request(Method::GET, url.clone()).header(RANGE, "bytes=0-0");
            let resp = http.send(rb, &url, &what).await?;
            probe_headers(resp.status(), resp.headers())
        };
        let last_segment = url
            .path_segments()
            .and_then(|mut s| s.next_back().map(str::to_string))
            .filter(|s| !s.is_empty())
            .map(|s| percent_decode(&s));
        let filename = probe
            .filename
            .clone()
            .or(last_segment)
            .ok_or_else(|| NanoError::InvalidInput("cannot tell the file name from the URL".into()))?;

        let mut d = ModelDetails::new(SourceKind::Url, what.clone(), "url");
        d.name = filename.clone();
        d.web_url = None;
        d.private = http.has_token();
        d.files = vec![RepoFile {
            path: filename,
            size: probe.size,
            sha256: None,
            lfs: false,
            download_url: Some(url.to_string()),
            accept_ranges: probe.ranges,
        }];
        Ok(d)
    }

    fn remote_file(&self, d: &ModelDetails, path: &str) -> NanoResult<RemoteFile> {
        let f = d.file(path).ok_or_else(|| missing_file(d, path))?;
        let raw = f.download_url.clone().ok_or_else(|| missing_file(d, path))?;
        let url = Self::parse(&raw)?;
        let http = self.client_for(&url);
        Ok(RemoteFile {
            url: raw,
            filename: f.path.clone(),
            size: f.size,
            sha256: None,
            requires_auth: http.has_token(),
            auth_host: http.auth_host().map(str::to_string),
            accept_ranges: f.accept_ranges,
            headers: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_disposition_names() {
        assert_eq!(disposition_filename("attachment; filename=\"a.gguf\"").as_deref(), Some("a.gguf"));
        assert_eq!(
            disposition_filename("inline; filename*=UTF-8''m%C3%B6del.gguf; filename=\"x.gguf\"").as_deref(),
            Some("mödel.gguf")
        );
        assert_eq!(disposition_filename("attachment; filename=\"../../etc/passwd\"").as_deref(), Some("passwd"));
        assert_eq!(disposition_filename("attachment; filename=\"..\""), None);
        assert_eq!(disposition_filename("inline"), None);
    }
}
