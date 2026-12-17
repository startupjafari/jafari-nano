//! Credentials and URL redaction.
//!
//! A token is bound to the host of the source it was configured for and is attached only
//! to requests for exactly that `host:port` (scheme-normalized). It never appears in
//! `Debug`, `Display`, errors or logs. URLs are redacted (query and userinfo removed)
//! before they go into errors, because presigned URLs carry their signature in the query.

use reqwest::Url;

/// A bearer token. Opaque on purpose: no `Display`, `Debug` prints `***`, not
/// serializable.
#[derive(Clone, PartialEq, Eq)]
pub struct Token(String);

impl Token {
    /// Wrap a token; surrounding whitespace (copied from a terminal) is trimmed.
    pub fn new(token: impl Into<String>) -> Self {
        Self(token.into().trim().to_string())
    }

    pub(crate) fn expose(&self) -> &str {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl std::fmt::Debug for Token {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Token(***)")
    }
}

/// `host[:port]` of a URL with the scheme's default port omitted, lower-case.
pub fn host_key(url: &Url) -> Option<String> {
    let host = url.host_str()?.to_ascii_lowercase();
    // `Url` already drops a port equal to the scheme's default.
    Some(match url.port() {
        Some(p) => format!("{host}:{p}"),
        None => host,
    })
}

/// The URL without userinfo, query and fragment — safe for errors and logs.
pub fn redact_url(url: &str) -> String {
    match Url::parse(url) {
        Ok(mut u) => {
            let had_query = u.query().is_some();
            u.set_query(None);
            u.set_fragment(None);
            let _ = u.set_username("");
            let _ = u.set_password(None);
            let mut s = u.to_string();
            if had_query {
                s.push_str("?…");
            }
            s
        }
        // Not a URL: keep only what precedes a `?` and cap the length.
        Err(_) => url.split('?').next().unwrap_or("").chars().take(200).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_never_prints() {
        let t = Token::new("  hf_secret123 \n");
        assert_eq!(t.expose(), "hf_secret123");
        assert_eq!(format!("{t:?}"), "Token(***)");
    }

    #[test]
    fn redaction_drops_query_and_userinfo() {
        let r = redact_url("https://user:pw@bucket.example.com/a/b.gguf?X-Amz-Signature=abc#frag");
        assert_eq!(r, "https://bucket.example.com/a/b.gguf?…");
        assert!(!r.contains("abc") && !r.contains("pw"));
        assert_eq!(redact_url("not a url?secret"), "not a url");
    }

    #[test]
    fn host_key_normalizes_default_ports() {
        let a = Url::parse("https://HuggingFace.co:443/x").unwrap();
        let b = Url::parse("https://huggingface.co/y").unwrap();
        let c = Url::parse("http://127.0.0.1:8080/").unwrap();
        assert_eq!(host_key(&a), host_key(&b));
        assert_eq!(host_key(&c).as_deref(), Some("127.0.0.1:8080"));
    }
}
