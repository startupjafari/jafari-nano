//! An S3-compatible bucket (MinIO, Jafari Storage, a corporate object store) reached over
//! plain HTTP(S) with **anonymous access or a bearer token** — no AWS SigV4.
//!
//! A repository is `bucket/prefix` (path-style addressing). `details` lists the prefix with
//! `GET /{bucket}?list-type=2&prefix=…` (S3 ListObjectsV2 XML, paginated by continuation
//! token) and reads `config.json` / `README.md` when present. Objects resolve to
//! `{endpoint}/{bucket}/{key}`.
//!
//! Not supported (documented in docs/platform/nano-hub.md): SigV4-signed requests (access
//! key + secret), virtual-host-style addressing, ETag as checksum (S3 ETags are MD5 or
//! multipart hashes, never SHA-256). For a private S3 object without a bearer-capable
//! gateway, use a presigned URL with the direct-URL source.

use super::{ModelSource, missing_file};
use crate::http::{Http, HttpOptions, join_segments, parse_base, path_segments, read_bounded, read_prefix};
use crate::readme;
use crate::secret::{Token, host_key};
use crate::types::{ModelDetails, RemoteFile, RepoFile, SearchPage, SearchQuery, SourceKind, file_name};
use async_trait::async_trait;
use nano_core::{NanoError, NanoResult};
use nano_tensor::HfConfig;
use reqwest::{Method, Url};

/// Listing pages followed at most (1000 keys each).
const MAX_LIST_PAGES: usize = 20;
const MAX_LIST_BYTES: u64 = 8 << 20;

#[derive(Debug, Clone)]
pub struct BucketConfig {
    /// Endpoint root, e.g. `http://127.0.0.1:9000` (path-style).
    pub endpoint: String,
    /// Bearer token (only for gateways that accept one; S3 SigV4 is not implemented).
    pub token: Option<Token>,
    pub http: HttpOptions,
}

#[derive(Debug)]
pub struct Bucket {
    base: Url,
    http: Http,
}

impl Bucket {
    pub fn new(cfg: BucketConfig) -> NanoResult<Self> {
        let base = parse_base("hub.bucket.endpoint", &cfg.endpoint)?;
        let http = Http::new("bucket", &base, cfg.token, &cfg.http)?;
        Ok(Self { base, http })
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

    fn object_url(&self, bucket: &str, key: &str) -> NanoResult<Url> {
        let mut segs = vec![bucket];
        segs.extend(path_segments(key)?);
        join_segments(&self.base, segs)
    }

    async fn object_prefix(&self, bucket: &str, key: &str, max: usize) -> Option<Vec<u8>> {
        let url = self.object_url(bucket, key).ok()?;
        match self.http.send(self.http.request(Method::GET, url.clone()), &url, key).await {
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
            let mut url = join_segments(&self.base, [bucket])?;
            {
                let mut q = url.query_pairs_mut();
                q.append_pair("list-type", "2").append_pair("prefix", &prefix);
                if let Some(t) = &token {
                    q.append_pair("continuation-token", t);
                }
            }
            let resp = self.http.send(self.http.request(Method::GET, url.clone()), &url, repo).await?;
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
        d.private = self.http.has_token();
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
    fn repo_split() {
        assert_eq!(Bucket::split("models/tiny/v1").unwrap(), ("models", "tiny/v1/".to_string()));
        assert_eq!(Bucket::split("models").unwrap(), ("models", String::new()));
        assert!(Bucket::split("models/../etc").is_err());
    }
}
