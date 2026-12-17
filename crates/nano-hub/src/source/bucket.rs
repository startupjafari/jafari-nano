//! An S3-compatible bucket (AWS S3, MinIO, Jafari Storage, Ceph RGW, a corporate object
//! store) as a model source. Access: anonymous, a bearer token (gateways that accept one),
//! or **AWS SigV4** with an access key, a secret key and an optional session token
//! ([`crate::sigv4`]).
//!
//! A repository is `bucket/prefix`. Addressing is path-style (`{endpoint}/{bucket}/{key}`,
//! MinIO and Jafari Storage default) or virtual-hosted (`{bucket}.{endpoint host}/{key}`,
//! AWS default). `details` lists the prefix with ListObjectsV2 (`?list-type=2&prefix=…`,
//! paginated by continuation token) and reads `config.json` / `README.md` when present;
//! with SigV4 these requests are header-signed.
//!
//! Downloads: [`RemoteFile::url`] is the **unsigned** object URL (it is stored in
//! `downloads.db`). With SigV4 the daemon signs it for every HTTP request through
//! [`S3Signer::presign_get`] (a presigned GET URL with a short expiry, made right before the
//! request and never stored), so the downloader needs no header plumbing and a resumed
//! download is signed again. ETags are not checksums (MD5 or multipart hashes), so files
//! have no SHA-256 here.

use super::{ModelSource, missing_file};
use crate::http::{Http, HttpOptions, parse_base, path_segments, read_bounded, read_prefix};
use crate::readme;
use crate::secret::{Token, host_key};
use crate::sigv4::{S3Credentials, SigV4, encode_query, uri_encode};
use crate::types::{ModelDetails, RemoteFile, RepoFile, SearchPage, SearchQuery, SourceKind, file_name};
use async_trait::async_trait;
use nano_core::{NanoError, NanoResult};
use nano_tensor::HfConfig;
use reqwest::{Method, RequestBuilder, Url};
use std::sync::Arc;
use std::time::Duration;

/// Listing pages followed at most (1000 keys each).
const MAX_LIST_PAGES: usize = 20;
const MAX_LIST_BYTES: u64 = 8 << 20;
/// Default lifetime of a presigned download URL. Every HTTP request of a download gets a
/// fresh one, so it only has to outlive the time to first byte.
pub const DEFAULT_PRESIGN_EXPIRY: Duration = Duration::from_secs(900);

/// How bucket names are put into URLs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Addressing {
    /// `{endpoint}/{bucket}/{key}`.
    #[default]
    Path,
    /// `{scheme}://{bucket}.{endpoint host}/{key}` (bucket names must be DNS labels).
    VirtualHosted,
}

/// SigV4 settings of a bucket source.
#[derive(Debug, Clone)]
pub struct S3Auth {
    pub credentials: S3Credentials,
    /// e.g. `us-east-1` (MinIO and Jafari Storage accept `us-east-1` by default).
    pub region: String,
    /// Lifetime of presigned download URLs (1 s … 7 days).
    pub presign_expiry: Duration,
}

#[derive(Debug, Clone)]
pub struct BucketConfig {
    /// Endpoint root, e.g. `http://127.0.0.1:9000` or `https://s3.eu-central-1.amazonaws.com`.
    pub endpoint: String,
    /// Bearer token (only for gateways that accept one). Exclusive with `s3`.
    pub token: Option<Token>,
    /// SigV4 credentials.
    pub s3: Option<S3Auth>,
    pub addressing: Addressing,
    /// Allow credentials (SigV4 or a token) over plain HTTP to a non-loopback endpoint.
    /// Off by default: a presigned URL or a bearer token on the wire is a credential.
    pub allow_plain_http: bool,
    pub http: HttpOptions,
}

impl BucketConfig {
    /// Anonymous, path-style access to `endpoint`.
    pub fn anonymous(endpoint: impl Into<String>) -> Self {
        BucketConfig {
            endpoint: endpoint.into(),
            token: None,
            s3: None,
            addressing: Addressing::Path,
            allow_plain_http: false,
            http: HttpOptions::default(),
        }
    }
}

/// Signs requests to one S3 endpoint. Shared by the bucket source (its own requests) and
/// the daemon's downloads (presigned GET per HTTP request).
#[derive(Debug)]
pub struct S3Signer {
    sig: SigV4,
    base: Url,
    host: String,
    addressing: Addressing,
    expiry: Duration,
}

fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

impl S3Signer {
    /// Whether `url` is on this endpoint (exactly its host for path-style; the host or a
    /// `bucket.` sub-domain of it for virtual-hosted) under the endpoint's path.
    pub fn covers(&self, url: &Url) -> bool {
        if url.scheme() != self.base.scheme() || !url.path().starts_with(self.base.path()) {
            return false;
        }
        let Some(h) = host_key(url) else { return false };
        match self.addressing {
            Addressing::Path => h == self.host,
            Addressing::VirtualHosted => h == self.host || h.ends_with(&format!(".{}", self.host)),
        }
    }

    /// A presigned GET of `url`, valid for the configured expiry from now; `None` when the
    /// URL is not on this endpoint (it is then fetched as it is).
    pub fn presign_get(&self, url: &Url) -> Option<Url> {
        self.covers(url).then(|| self.sig.presign("GET", url, self.expiry.as_secs().max(1), unix_now()))
    }

    fn sign(&self, rb: RequestBuilder, url: &Url) -> RequestBuilder {
        let mut rb = rb;
        for (k, v) in self.sig.sign_headers("GET", url, unix_now()) {
            rb = rb.header(k, v);
        }
        rb
    }
}

#[derive(Debug)]
pub struct Bucket {
    base: Url,
    http: Http,
    addressing: Addressing,
    signer: Option<Arc<S3Signer>>,
}

/// Credentials may travel over plain HTTP only to this machine, unless allowed.
fn check_transport(base: &Url, allow_plain_http: bool) -> NanoResult<()> {
    if base.scheme() == "https" || allow_plain_http {
        return Ok(());
    }
    let host = base.host_str().unwrap_or_default().trim_start_matches('[').trim_end_matches(']');
    let local =
        host.eq_ignore_ascii_case("localhost") || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
    if local {
        Ok(())
    } else {
        Err(NanoError::config(
            "hub.bucket.endpoint",
            "credentials over plain HTTP to another machine: use https, or set hub.bucket.allow_plain_http = true \
             on a trusted network",
        ))
    }
}

/// A bucket name usable as a DNS label (virtual-hosted addressing).
fn dns_bucket(bucket: &str) -> bool {
    (3..=63).contains(&bucket.len())
        && bucket.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'.')
        && !bucket.starts_with(['-', '.'])
        && !bucket.ends_with(['-', '.'])
}

impl Bucket {
    pub fn new(cfg: BucketConfig) -> NanoResult<Self> {
        let base = parse_base("hub.bucket.endpoint", &cfg.endpoint)?;
        if cfg.token.is_some() && cfg.s3.is_some() {
            return Err(NanoError::config("hub.bucket", "a bearer token and SigV4 credentials are exclusive"));
        }
        if cfg.token.is_some() || cfg.s3.is_some() {
            check_transport(&base, cfg.allow_plain_http)?;
        }
        let signer = match cfg.s3 {
            Some(a) => {
                if a.credentials.access_key_id.trim().is_empty() || a.credentials.secret_access_key.is_empty() {
                    return Err(NanoError::config("hub.bucket", "SigV4 needs an access key id and a secret key"));
                }
                if a.region.trim().is_empty() {
                    return Err(NanoError::config("hub.bucket.region", "must not be empty"));
                }
                let secs = a.presign_expiry.as_secs();
                if !(1..=crate::sigv4::MAX_PRESIGN_SECS).contains(&secs) {
                    return Err(NanoError::config("hub.bucket.presign_expiry_secs", "must be 1 … 604800"));
                }
                Some(Arc::new(S3Signer {
                    sig: SigV4::new(a.credentials, a.region.trim(), "s3"),
                    host: host_key(&base).ok_or_else(|| NanoError::config("hub.bucket.endpoint", "no host"))?,
                    base: base.clone(),
                    addressing: cfg.addressing,
                    expiry: a.presign_expiry,
                }))
            }
            None => None,
        };
        let http = Http::new("bucket", &base, cfg.token, &cfg.http)?;
        Ok(Self { base, http, addressing: cfg.addressing, signer })
    }

    /// The SigV4 signer (downloads presign their requests with it).
    pub fn signer(&self) -> Option<Arc<S3Signer>> {
        self.signer.clone()
    }

    fn split(repo: &str) -> NanoResult<(&str, String)> {
        let repo = repo.trim_matches('/');
        let (bucket, prefix) = repo.split_once('/').unwrap_or((repo, ""));
        if bucket.is_empty() {
            return Err(NanoError::InvalidInput("bucket repository must be bucket[/prefix]".into()));
        }
        path_segments(bucket)?;
        if !prefix.is_empty() {
            path_segments(prefix)?;
        }
        Ok((bucket, if prefix.is_empty() { String::new() } else { format!("{prefix}/") }))
    }

    /// The URL of `bucket` itself (`key_path` empty) or of an object: the endpoint path,
    /// then (path-style) the bucket, then the key segments, each SigV4-encoded so the server
    /// decodes exactly the key that was signed.
    fn url_for(&self, bucket: &str, key: Option<&str>) -> NanoResult<Url> {
        let mut url = self.base.clone();
        let mut path = self.base.path().to_string(); // ends with `/`
        match self.addressing {
            Addressing::Path => {
                path.push_str(&uri_encode(bucket.as_bytes(), false));
                if key.is_some() {
                    path.push('/');
                }
            }
            Addressing::VirtualHosted => {
                if !dns_bucket(bucket) {
                    return Err(NanoError::InvalidInput(format!(
                        "bucket name {bucket:?} cannot be a host name (virtual-hosted addressing); use path-style"
                    )));
                }
                let host = self.base.host_str().unwrap_or_default();
                url.set_host(Some(&format!("{bucket}.{host}")))
                    .map_err(|e| NanoError::InvalidInput(format!("bucket host: {e}")))?;
            }
        }
        if let Some(k) = key {
            let segs = path_segments(k)?;
            path.push_str(&segs.iter().map(|s| uri_encode(s.as_bytes(), false)).collect::<Vec<_>>().join("/"));
        }
        url.set_path(&path);
        Ok(url)
    }

    fn object_url(&self, bucket: &str, key: &str) -> NanoResult<Url> {
        self.url_for(bucket, Some(key))
    }

    /// A GET with the bearer token (same host) or a SigV4 signature.
    fn get(&self, url: &Url) -> RequestBuilder {
        let rb = self.http.request(Method::GET, url.clone());
        match &self.signer {
            Some(s) => s.sign(rb, url),
            None => rb,
        }
    }

    async fn object_prefix(&self, bucket: &str, key: &str, max: usize) -> Option<Vec<u8>> {
        let url = self.object_url(bucket, key).ok()?;
        match self.http.send(self.get(&url), &url, key).await {
            Ok(r) => read_prefix(r, max).await.ok(),
            Err(e) => {
                tracing::debug!(source = "bucket", code = e.code(), "object not readable");
                None
            }
        }
    }
}

/// One `<Contents>` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ListedObject {
    pub key: String,
    pub size: Option<u64>,
}

/// Parse a ListObjectsV2 result: objects, `IsTruncated`, `NextContinuationToken`.
pub(crate) fn parse_list(xml: &str) -> NanoResult<(Vec<ListedObject>, Option<String>)> {
    if !xml.contains("<ListBucketResult") {
        return Err(NanoError::Integrity("bucket: response is not a ListBucketResult".into()));
    }
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find("<Contents>") {
        let after = &rest[start + "<Contents>".len()..];
        let end =
            after.find("</Contents>").ok_or_else(|| NanoError::Integrity("bucket: unterminated <Contents>".into()))?;
        let entry = &after[..end];
        let key = tag(entry, "Key")
            .map(unescape)
            .ok_or_else(|| NanoError::Integrity("bucket: <Contents> without <Key>".into()))?;
        let size = tag(entry, "Size").and_then(|s| s.trim().parse().ok());
        out.push(ListedObject { key, size });
        rest = &after[end..];
    }
    let truncated = tag(xml, "IsTruncated").is_some_and(|v| v.trim() == "true");
    let next = if truncated { tag(xml, "NextContinuationToken").map(unescape) } else { None };
    if truncated && next.is_none() {
        return Err(NanoError::Integrity("bucket: truncated listing without a continuation token".into()));
    }
    Ok((out, next))
}

fn tag<'a>(s: &'a str, name: &str) -> Option<&'a str> {
    let open = format!("<{name}>");
    let close = format!("</{name}>");
    let a = s.find(&open)? + open.len();
    let b = s[a..].find(&close)? + a;
    Some(&s[a..b])
}

fn unescape(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&")
}

#[async_trait]
impl ModelSource for Bucket {
    fn kind(&self) -> SourceKind {
        SourceKind::Bucket
    }

    async fn search(&self, _q: &SearchQuery) -> NanoResult<SearchPage> {
        Err(NanoError::Unsupported("bucket: no search; open bucket/prefix".into()))
    }

    async fn details(&self, repo: &str, _revision: Option<&str>) -> NanoResult<ModelDetails> {
        let (bucket, prefix) = Self::split(repo)?;
        let mut objects = Vec::new();
        let mut token: Option<String> = None;
        for page in 0.. {
            if page == MAX_LIST_PAGES {
                return Err(NanoError::ResourceExhausted(format!(
                    "bucket: more than {} objects under {repo}",
                    MAX_LIST_PAGES * 1000
                )));
            }
            let mut url = self.url_for(bucket, None)?;
            let mut q = vec![("list-type".to_string(), "2".to_string()), ("prefix".to_string(), prefix.clone())];
            if let Some(t) = &token {
                q.push(("continuation-token".to_string(), t.clone()));
            }
            url.set_query(Some(&encode_query(&q)));
            let resp = self.http.send(self.get(&url), &url, repo).await?;
            let body = read_bounded(resp, MAX_LIST_BYTES, "bucket").await?;
            let (mut objs, next) = parse_list(&String::from_utf8_lossy(&body))?;
            objects.append(&mut objs);
            match next {
                Some(t) => token = Some(t),
                None => break,
            }
        }
        if objects.is_empty() {
            return Err(NanoError::NotFound { kind: "model", id: format!("bucket:{repo}") });
        }
        let mut d = ModelDetails::new(SourceKind::Bucket, repo.trim_matches('/'), "latest");
        d.private = self.http.has_token() || self.signer.is_some();
        for o in objects {
            let Some(rel) = o.key.strip_prefix(&prefix) else { continue };
            if rel.is_empty() || rel.ends_with('/') || path_segments(rel).is_err() {
                continue; // folder markers and keys that cannot be a safe relative path
            }
            let mut f = RepoFile::new(rel, o.size, None);
            f.download_url = Some(self.object_url(bucket, &o.key)?.to_string());
            d.files.push(f);
        }
        if d.file("config.json").is_some()
            && let Some(b) = self.object_prefix(bucket, &format!("{prefix}config.json"), 4 << 20).await
        {
            d.config = HfConfig::from_json(&String::from_utf8_lossy(&b)).ok();
        }
        if d.file("README.md").is_some()
            && let Some(b) =
                self.object_prefix(bucket, &format!("{prefix}README.md"), readme::README_PREFIX_BYTES).await
        {
            d.description = readme::first_paragraph(&String::from_utf8_lossy(&b));
        }
        Ok(d)
    }

    fn remote_file(&self, d: &ModelDetails, path: &str) -> NanoResult<RemoteFile> {
        let f = d.file(path).ok_or_else(|| missing_file(d, path))?;
        let url = f.download_url.clone().ok_or_else(|| missing_file(d, path))?;
        // SigV4: the daemon presigns every request of the download (`S3Signer`); no token.
        let requires_auth = self.http.has_token();
        Ok(RemoteFile {
            url,
            filename: file_name(path).to_string(),
            size: f.size,
            sha256: None,
            requires_auth,
            auth_host: requires_auth.then(|| host_key(&self.base)).flatten(),
            accept_ranges: None,
            headers: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_list_objects_v2() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><Name>models</Name><Prefix>tiny/</Prefix>
<KeyCount>2</KeyCount><MaxKeys>1000</MaxKeys><IsTruncated>true</IsTruncated>
<NextContinuationToken>abc&amp;1</NextContinuationToken>
<Contents><Key>tiny/config.json</Key><LastModified>2026-12-01T00:00:00.000Z</LastModified><ETag>&quot;x&quot;</ETag><Size>12</Size></Contents>
<Contents><Key>tiny/a&amp;b.gguf</Key><Size>34</Size></Contents></ListBucketResult>"#;
        let (objs, next) = parse_list(xml).unwrap();
        assert_eq!(objs.len(), 2);
        assert_eq!(objs[1], ListedObject { key: "tiny/a&b.gguf".into(), size: Some(34) });
        assert_eq!(next.as_deref(), Some("abc&1"));
        assert!(parse_list("<html/>").is_err());
        assert!(parse_list("<ListBucketResult><Contents><Key>x</Key>").is_err());
    }

    #[test]
    fn object_urls_path_and_virtual_hosted() {
        let mut cfg = BucketConfig::anonymous("http://127.0.0.1:9100/s3");
        let b = Bucket::new(cfg.clone()).unwrap();
        assert_eq!(
            b.object_url("models", "tiny/a b+c.gguf").unwrap().as_str(),
            "http://127.0.0.1:9100/s3/models/tiny/a%20b%2Bc.gguf"
        );
        assert_eq!(b.url_for("models", None).unwrap().as_str(), "http://127.0.0.1:9100/s3/models");
        cfg.addressing = Addressing::VirtualHosted;
        cfg.endpoint = "https://s3.example.com".into();
        let v = Bucket::new(cfg).unwrap();
        assert_eq!(
            v.object_url("models", "tiny/x.gguf").unwrap().as_str(),
            "https://models.s3.example.com/tiny/x.gguf"
        );
        assert_eq!(v.url_for("models", None).unwrap().as_str(), "https://models.s3.example.com/");
        assert!(v.object_url("Bad_Bucket", "x").is_err());
    }

    #[test]
    fn credentials_need_a_safe_transport() {
        let creds =
            S3Credentials { access_key_id: "AK".into(), secret_access_key: Token::new("SECRET"), session_token: None };
        let auth = S3Auth { credentials: creds, region: "us-east-1".into(), presign_expiry: DEFAULT_PRESIGN_EXPIRY };
        let mut cfg = BucketConfig::anonymous("http://10.0.0.5:9000");
        cfg.s3 = Some(auth.clone());
        assert_eq!(Bucket::new(cfg.clone()).unwrap_err().code(), "config_invalid");
        cfg.allow_plain_http = true;
        assert!(Bucket::new(cfg.clone()).is_ok());
        cfg.allow_plain_http = false;
        cfg.endpoint = "http://localhost:9100".into();
        let b = Bucket::new(cfg.clone()).unwrap();
        let s = b.signer().unwrap();
        let obj = b.object_url("models", "m.gguf").unwrap();
        assert!(s.covers(&obj));
        assert!(!s.covers(&Url::parse("http://localhost:9101/models/m.gguf").unwrap()), "other port");
        let p = s.presign_get(&obj).unwrap();
        assert!(p.query().unwrap().contains("X-Amz-Signature=") && p.path() == obj.path());
        assert!(s.presign_get(&Url::parse("http://evil.example/models/m.gguf").unwrap()).is_none());
        cfg.token = Some(Token::new("t"));
        assert!(Bucket::new(cfg).is_err(), "token and SigV4 are exclusive");
    }

    #[test]
    fn repo_split() {
        assert_eq!(Bucket::split("models/tiny/v1").unwrap(), ("models", "tiny/v1/".to_string()));
        assert_eq!(Bucket::split("models").unwrap(), ("models", String::new()));
        assert!(Bucket::split("models/../etc").is_err());
    }
}
