//! AWS Signature Version 4 for S3-compatible buckets (AWS S3, MinIO, Jafari Storage, Ceph):
//! header-signed requests for the hub's own calls (ListObjectsV2, `config.json`) and
//! presigned GET URLs (query signing, short expiry) for downloads.
//!
//! Implemented from the AWS specification ("Signature Version 4 signing process",
//! "Authenticating Requests: Using Query Parameters"); checked against the official
//! `aws-sig-v4-test-suite` vectors and the S3 examples of the AWS documentation (tests
//! below). HMAC-SHA256 is RFC 2104 over `sha2` (checked against RFC 4231).
//!
//! Secrets: the secret access key and the session token are [`Token`]s (no `Display`,
//! `Debug` prints `***`). A presigned URL is itself a credential until it expires: it is
//! produced right before a request and never stored (downloads keep the unsigned object
//! URL and sign again for every HTTP request, see `nano-download`'s `UrlSigner`).

use crate::secret::Token;
use reqwest::Url;
use sha2::{Digest, Sha256};

/// `sha256("")`, the payload hash of a GET.
pub const EMPTY_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
/// Payload hash of presigned URLs (S3: the body is not part of the signature).
pub const UNSIGNED_PAYLOAD: &str = "UNSIGNED-PAYLOAD";
const ALGORITHM: &str = "AWS4-HMAC-SHA256";
/// Longest presigned-URL lifetime SigV4 allows (7 days).
pub const MAX_PRESIGN_SECS: u64 = 604_800;

/// Access key, secret key and (for temporary credentials) a session token.
#[derive(Clone)]
pub struct S3Credentials {
    pub access_key_id: String,
    pub secret_access_key: Token,
    pub session_token: Option<Token>,
}

impl std::fmt::Debug for S3Credentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The key id is not a secret, but it identifies the account: show a prefix only.
        let id: String = self.access_key_id.chars().take(4).collect();
        f.debug_struct("S3Credentials")
            .field("access_key_id", &format!("{id}***"))
            .field("secret_access_key", &"***")
            .field("session_token", &self.session_token.as_ref().map(|_| "***"))
            .finish()
    }
}

/// A SigV4 signer for one region and service (`s3`).
#[derive(Debug, Clone)]
pub struct SigV4 {
    creds: S3Credentials,
    region: String,
    service: String,
}

/// Lower-case hex.
pub fn hex(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 15) as usize] as char);
    }
    s
}

pub fn sha256_hex(data: &[u8]) -> String {
    hex(&Sha256::digest(data))
}

/// HMAC-SHA256 (RFC 2104, block size 64).
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner);
    let mut out = [0u8; 32];
    out.copy_from_slice(&outer.finalize());
    out
}

/// SigV4 URI encoding: everything but `A-Z a-z 0-9 - _ . ~` as `%XX` (upper-case) of the
/// UTF-8 bytes; `/` too unless `keep_slash`.
pub fn uri_encode(s: &[u8], keep_slash: bool) -> String {
    let mut out = String::with_capacity(s.len() * 3);
    for &b in s {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') || (keep_slash && b == b'/') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Undo `%XX` escapes (a malformed escape stays as it is; `+` is a plus).
pub fn percent_decode(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(h), Some(l)) = (hex_val(b[i + 1]), hex_val(b[i + 2]))
        {
            out.push(h << 4 | l);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    out
}

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// The canonical URI of `url`: every path segment decoded and encoded again (S3 rule: no
/// double encoding, no dot-segment normalization).
pub fn canonical_uri(url: &Url) -> String {
    let path = url.path();
    if path.is_empty() {
        return "/".into();
    }
    path.split('/').map(|seg| uri_encode(&percent_decode(seg), false)).collect::<Vec<_>>().join("/")
}

/// Decoded `(name, value)` pairs of the URL query, in order.
pub fn query_pairs(url: &Url) -> Vec<(String, String)> {
    let Some(q) = url.query() else { return Vec::new() };
    q.split('&')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, ""));
            (
                String::from_utf8_lossy(&percent_decode(k)).into_owned(),
                String::from_utf8_lossy(&percent_decode(v)).into_owned(),
            )
        })
        .collect()
}

/// Canonical query string: names and values encoded, sorted by name then value.
pub fn canonical_query(pairs: &[(String, String)]) -> String {
    let mut enc: Vec<(String, String)> =
        pairs.iter().map(|(k, v)| (uri_encode(k.as_bytes(), false), uri_encode(v.as_bytes(), false))).collect();
    enc.sort();
    enc.into_iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join("&")
}

/// Query string for a URL built from pairs (SigV4 encoding, so the server decodes exactly
/// what was signed).
pub fn encode_query(pairs: &[(String, String)]) -> String {
    canonical_query(pairs)
}

/// The `Host` header value a client sends for `url` (port only when not the default).
pub fn host_header(url: &Url) -> String {
    let host = url.host_str().unwrap_or_default();
    match url.port() {
        Some(p) => format!("{host}:{p}"),
        None => host.to_string(),
    }
}

/// `YYYYMMDD'T'HHMMSS'Z'` and `YYYYMMDD` of unix seconds (UTC).
pub fn amz_date(secs: u64) -> (String, String) {
    let secs = secs as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    let date = format!("{y:04}{m:02}{d:02}");
    (format!("{date}T{:02}{:02}{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60), date)
}

/// A request reduced to what SigV4 signs.
#[derive(Debug, Clone)]
pub struct CanonicalRequest {
    pub method: String,
    pub uri: String,
    pub query: String,
    /// Lower-case names; values trimmed with inner runs of spaces collapsed.
    pub headers: Vec<(String, String)>,
    pub payload_hash: String,
}

impl CanonicalRequest {
    pub fn new(method: &str, url: &Url, headers: &[(&str, &str)], payload_hash: &str) -> Self {
        Self::with_query(method, url, &query_pairs(url), headers, payload_hash)
    }

    pub fn with_query(
        method: &str,
        url: &Url,
        query: &[(String, String)],
        headers: &[(&str, &str)],
        payload_hash: &str,
    ) -> Self {
        let mut hs: Vec<(String, String)> = headers
            .iter()
            .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.split_whitespace().collect::<Vec<_>>().join(" ")))
            .collect();
        hs.sort();
        CanonicalRequest {
            method: method.to_ascii_uppercase(),
            uri: canonical_uri(url),
            query: canonical_query(query),
            headers: hs,
            payload_hash: payload_hash.to_string(),
        }
    }

    pub fn signed_headers(&self) -> String {
        self.headers.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>().join(";")
    }

    pub fn text(&self) -> String {
        let mut s = format!("{}\n{}\n{}\n", self.method, self.uri, self.query);
        for (k, v) in &self.headers {
            s.push_str(k);
            s.push(':');
            s.push_str(v);
            s.push('\n');
        }
        s.push('\n');
        s.push_str(&self.signed_headers());
        s.push('\n');
        s.push_str(&self.payload_hash);
        s
    }
}

impl SigV4 {
    pub fn new(creds: S3Credentials, region: impl Into<String>, service: impl Into<String>) -> Self {
        SigV4 { creds, region: region.into(), service: service.into() }
    }

    pub fn region(&self) -> &str {
        &self.region
    }

    fn scope(&self, date: &str) -> String {
        format!("{date}/{}/{}/aws4_request", self.region, self.service)
    }

    /// Signature (hex) of a canonical request at `amz_date`.
    pub fn signature(&self, req: &CanonicalRequest, amz_date: &str) -> String {
        let date = &amz_date[..8.min(amz_date.len())];
        let sts = format!("{ALGORITHM}\n{amz_date}\n{}\n{}", self.scope(date), sha256_hex(req.text().as_bytes()));
        let k_secret = format!("AWS4{}", self.creds.secret_access_key.expose());
        let k_date = hmac_sha256(k_secret.as_bytes(), date.as_bytes());
        let k_region = hmac_sha256(&k_date, self.region.as_bytes());
        let k_service = hmac_sha256(&k_region, self.service.as_bytes());
        let k_signing = hmac_sha256(&k_service, b"aws4_request");
        hex(&hmac_sha256(&k_signing, sts.as_bytes()))
    }

    /// Headers to add to a request of `method` to `url` with an empty body (GET): `host`
    /// is signed but not returned (the HTTP client sets it from the URL); returned are
    /// `x-amz-date`, `x-amz-content-sha256`, `x-amz-security-token` (temporary credentials)
    /// and `authorization`.
    pub fn sign_headers(&self, method: &str, url: &Url, now_secs: u64) -> Vec<(&'static str, String)> {
        let (amz, _) = amz_date(now_secs);
        let host = host_header(url);
        let token = self.creds.session_token.as_ref().map(|t| t.expose().to_string());
        let mut hs: Vec<(&str, &str)> =
            vec![("host", &host), ("x-amz-content-sha256", EMPTY_SHA256), ("x-amz-date", amz.as_str())];
        if let Some(t) = &token {
            hs.push(("x-amz-security-token", t));
        }
        let req = CanonicalRequest::new(method, url, &hs, EMPTY_SHA256);
        let sig = self.signature(&req, &amz);
        let auth = format!(
            "{ALGORITHM} Credential={}/{}, SignedHeaders={}, Signature={sig}",
            self.creds.access_key_id,
            self.scope(&amz[..8]),
            req.signed_headers()
        );
        let mut out = vec![("x-amz-date", amz.clone()), ("x-amz-content-sha256", EMPTY_SHA256.to_string())];
        if let Some(t) = token {
            out.push(("x-amz-security-token", t));
        }
        out.push(("authorization", auth));
        out
    }

    /// A presigned URL for `method` on `url`, valid `expires_secs` from `now_secs` (only the
    /// `host` header is signed; the payload is `UNSIGNED-PAYLOAD`).
    pub fn presign(&self, method: &str, url: &Url, expires_secs: u64, now_secs: u64) -> Url {
        let (amz, date) = amz_date(now_secs);
        let mut q = query_pairs(url);
        q.push(("X-Amz-Algorithm".into(), ALGORITHM.into()));
        q.push(("X-Amz-Credential".into(), format!("{}/{}", self.creds.access_key_id, self.scope(&date))));
        q.push(("X-Amz-Date".into(), amz.clone()));
        q.push(("X-Amz-Expires".into(), expires_secs.clamp(1, MAX_PRESIGN_SECS).to_string()));
        if let Some(t) = &self.creds.session_token {
            q.push(("X-Amz-Security-Token".into(), t.expose().to_string()));
        }
        q.push(("X-Amz-SignedHeaders".into(), "host".into()));
        let host = host_header(url);
        let req = CanonicalRequest::with_query(method, url, &q, &[("host", &host)], UNSIGNED_PAYLOAD);
        let sig = self.signature(&req, &amz);
        let mut out = url.clone();
        out.set_query(Some(&format!("{}&X-Amz-Signature={sig}", req.query)));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    #[test]
    fn hmac_rfc4231() {
        // Test case 1.
        assert_eq!(
            hex(&hmac_sha256(&[0x0b; 20], b"Hi There")),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        // Test case 2.
        assert_eq!(
            hex(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        // Test case 6: a key longer than the block is hashed first.
        assert_eq!(
            hex(&hmac_sha256(&[0xaa; 131], b"Test Using Larger Than Block-Size Key - Hash Key First")),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
        assert_eq!(unhex("0aff"), [10, 255]);
    }

    #[test]
    fn dates_and_encoding() {
        assert_eq!(amz_date(1_440_938_160), ("20150830T123600Z".into(), "20150830".into()));
        assert_eq!(amz_date(1_369_353_600), ("20130524T000000Z".into(), "20130524".into()));
        assert_eq!(uri_encode(b"a b/c~", false), "a%20b%2Fc~");
        assert_eq!(uri_encode(b"a b/c", true), "a%20b/c");
        assert_eq!(percent_decode("a%2Fb%zz%4"), b"a/b%zz%4");
        assert_eq!(percent_decode("%e1%88%b4"), "ሴ".as_bytes());
    }

    // --- aws-sig-v4-test-suite (service `service`, us-east-1, 2015-08-30T12:36:00Z).

    fn suite() -> SigV4 {
        SigV4::new(
            S3Credentials {
                access_key_id: "AKIDEXAMPLE".into(),
                secret_access_key: Token::new("wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"),
                session_token: None,
            },
            "us-east-1",
            "service",
        )
    }

    fn suite_sig(path_and_query: &str) -> String {
        let url = Url::parse(&format!("https://example.amazonaws.com{path_and_query}")).unwrap();
        let req = CanonicalRequest::new(
            "GET",
            &url,
            &[("Host", "example.amazonaws.com"), ("X-Amz-Date", "20150830T123600Z")],
            EMPTY_SHA256,
        );
        suite().signature(&req, "20150830T123600Z")
    }

    #[test]
    fn aws_test_suite_vectors() {
        // get-vanilla
        let url = Url::parse("https://example.amazonaws.com/").unwrap();
        let req = CanonicalRequest::new(
            "GET",
            &url,
            &[("Host", "example.amazonaws.com"), ("X-Amz-Date", "20150830T123600Z")],
            EMPTY_SHA256,
        );
        assert_eq!(
            req.text(),
            "GET\n/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\n\
             e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(suite_sig("/"), "5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31");
        // get-vanilla-query-order-key-case
        assert_eq!(
            suite_sig("/?Param2=value2&Param1=value1"),
            "b97d918cfa904a5beff61c982a1b6f458b799221646efd99d3219ec94cdf2500"
        );
        // get-vanilla-query-order-value
        assert_eq!(
            suite_sig("/?Param1=value2&Param1=value1"),
            "5772eed61e12b33fae39ee5e7012498b51d56abc0abb7c60486157bd471c4694"
        );
        // get-vanilla-query-unreserved
        let unreserved = "-._~0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
        assert_eq!(
            suite_sig(&format!("/?{unreserved}={unreserved}")),
            "9c3e54bfcdf0b19771a7f523ee5669cdf59bc7cc0884027167c21bb143a40197"
        );
        // get-utf8
        assert_eq!(suite_sig("/ሴ"), "8318018e0b0f223aa2bbf98705b62bb787dc9c0e678f255a891fd03141be5d85");
        // get-vanilla-utf8-query
        assert_eq!(suite_sig("/?ሴ=bar"), "2cdec8eed098649ff3a119c94853b13c643bcf08f8b0a1d91e12c9027818dd04");
    }

    // --- S3 examples of the AWS documentation (examplebucket, 2013-05-24T00:00:00Z).

    fn s3() -> SigV4 {
        SigV4::new(
            S3Credentials {
                access_key_id: "AKIAIOSFODNN7EXAMPLE".into(),
                secret_access_key: Token::new("wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"),
                session_token: None,
            },
            "us-east-1",
            "s3",
        )
    }

    #[test]
    fn s3_get_object_and_list_objects_headers() {
        // GET Object with a Range header.
        let url = Url::parse("https://examplebucket.s3.amazonaws.com/test.txt").unwrap();
        let req = CanonicalRequest::new(
            "GET",
            &url,
            &[
                ("Host", "examplebucket.s3.amazonaws.com"),
                ("Range", "bytes=0-9"),
                ("x-amz-content-sha256", EMPTY_SHA256),
                ("x-amz-date", "20130524T000000Z"),
            ],
            EMPTY_SHA256,
        );
        assert_eq!(
            s3().signature(&req, "20130524T000000Z"),
            "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
        );
        // GET Bucket (List Objects) with max-keys and prefix.
        let url = Url::parse("https://examplebucket.s3.amazonaws.com/?max-keys=2&prefix=J").unwrap();
        let req = CanonicalRequest::new(
            "GET",
            &url,
            &[
                ("Host", "examplebucket.s3.amazonaws.com"),
                ("x-amz-content-sha256", EMPTY_SHA256),
                ("x-amz-date", "20130524T000000Z"),
            ],
            EMPTY_SHA256,
        );
        assert_eq!(
            s3().signature(&req, "20130524T000000Z"),
            "34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7"
        );
        // `sign_headers` produces the same signature for the same inputs.
        let hs = s3().sign_headers("GET", &url, 1_369_353_600);
        let auth = &hs.iter().find(|(k, _)| *k == "authorization").unwrap().1;
        assert_eq!(
            auth,
            "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, \
             SignedHeaders=host;x-amz-content-sha256;x-amz-date, \
             Signature=34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7"
        );
    }

    #[test]
    fn s3_presigned_get() {
        let url = Url::parse("https://examplebucket.s3.amazonaws.com/test.txt").unwrap();
        let signed = s3().presign("GET", &url, 86_400, 1_369_353_600);
        assert_eq!(
            signed.as_str(),
            "https://examplebucket.s3.amazonaws.com/test.txt?X-Amz-Algorithm=AWS4-HMAC-SHA256\
             &X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20130524%2Fus-east-1%2Fs3%2Faws4_request\
             &X-Amz-Date=20130524T000000Z&X-Amz-Expires=86400&X-Amz-SignedHeaders=host\
             &X-Amz-Signature=aeeed9bbccd4d02ee5c0109b86d86835f995330da4c265957d157751f604d404"
        );
    }

    #[test]
    fn session_token_is_signed_and_secrets_never_print() {
        let mut c = s3().creds.clone();
        c.session_token = Some(Token::new("SESSION/TOKEN+1"));
        let s = SigV4::new(c.clone(), "eu-west-1", "s3");
        let url = Url::parse("http://127.0.0.1:9100/models/a%20b.gguf").unwrap();
        let p = s.presign("GET", &url, 900, 1_700_000_000);
        let q = query_pairs(&p);
        assert!(q.iter().any(|(k, v)| k == "X-Amz-Security-Token" && v == "SESSION/TOKEN+1"));
        assert_eq!(p.path(), "/models/a%20b.gguf");
        let hs = s.sign_headers("GET", &url, 1_700_000_000);
        assert!(hs.iter().any(|(k, _)| *k == "x-amz-security-token"));
        assert!(hs.iter().find(|(k, _)| *k == "authorization").unwrap().1.contains("x-amz-security-token"));
        let dbg = format!("{c:?} {s:?}");
        assert!(!dbg.contains("wJalr") && !dbg.contains("SESSION") && !dbg.contains("IOSFODNN"), "{dbg}");
    }
}
