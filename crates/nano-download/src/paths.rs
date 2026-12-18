//! Validation of everything a caller (ultimately: a remote catalogue) can put into a
//! request, and the layout of temp files.
//!
//! File names come from model hubs, i.e. from the network. A name like `../../.bashrc`
//! or `C:\Windows\x` must never leave the destination directory, on any OS.

use nano_core::{JobId, NanoError, NanoResult};
use std::path::{Component, Path, PathBuf};

/// Directory (inside the destination) that holds temp files of unfinished jobs.
pub const PARTIAL_DIR: &str = ".jafari-partial";
/// Suffix of a temp file.
pub const PART_SUFFIX: &str = ".part";

const MAX_REL_PATH: usize = 1024;
const MAX_COMPONENT: usize = 255;
const MAX_URL: usize = 8192;
/// Windows device names: a file called `nul.txt` cannot be created there.
const WINDOWS_RESERVED: &[&str] = &[
    "con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8", "com9", "lpt1", "lpt2",
    "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
];

/// Check a destination-relative path and return its components.
///
/// Accepted: `a/b/c.bin`. Rejected: empty, absolute (`/x`, `\x`), drive or stream
/// prefixes (`C:x`, `a:b`), `.`/`..`, empty components (`a//b`), control characters,
/// Windows device names and trailing dots/spaces, and the reserved temp directory name.
/// Both `/` and `\` separate components, so a path means the same on every OS.
pub fn validate_rel_path(raw: &str) -> NanoResult<Vec<String>> {
    let bad = |why: &str| NanoError::PermissionDenied(format!("unsafe file path `{}`: {why}", escape(raw)));
    if raw.is_empty() {
        return Err(bad("empty"));
    }
    if raw.len() > MAX_REL_PATH {
        return Err(bad("too long"));
    }
    if raw.starts_with('/') || raw.starts_with('\\') {
        return Err(bad("absolute paths are not allowed"));
    }
    let mut out = Vec::new();
    for comp in raw.split(['/', '\\']) {
        if comp.is_empty() {
            return Err(bad("empty path component"));
        }
        if comp == "." || comp == ".." {
            return Err(bad("`.` and `..` are not allowed"));
        }
        if comp.len() > MAX_COMPONENT {
            return Err(bad("path component too long"));
        }
        if comp.contains(':') {
            return Err(bad("drive prefixes and `:` are not allowed"));
        }
        if comp.chars().any(|c| c.is_control() || matches!(c, '<' | '>' | '"' | '|' | '?' | '*')) {
            return Err(bad("forbidden character"));
        }
        if comp.ends_with('.') || comp.ends_with(' ') {
            return Err(bad("component ends with a dot or a space"));
        }
        let stem = comp.split('.').next().unwrap_or(comp).trim_end().to_ascii_lowercase();
        if WINDOWS_RESERVED.contains(&stem.as_str()) {
            return Err(bad("reserved device name"));
        }
        out.push(comp.to_string());
    }
    if out[0].eq_ignore_ascii_case(PARTIAL_DIR) {
        return Err(bad("reserved directory name"));
    }
    // Belt and braces: what std sees must be plain normal components too.
    let joined: PathBuf = out.iter().collect();
    if !joined.components().all(|c| matches!(c, Component::Normal(_))) {
        return Err(bad("not a plain relative path"));
    }
    Ok(out)
}

/// Normalised key of a relative path for duplicate checks (case-insensitive file
/// systems on Windows and macOS treat `A.bin` and `a.bin` as one file).
pub fn path_key(raw: &str) -> String {
    raw.replace('\\', "/").to_lowercase()
}

/// `<dest>/<rel>`.
pub fn final_path(dest: &Path, rel: &str) -> NanoResult<PathBuf> {
    let mut p = dest.to_path_buf();
    for c in validate_rel_path(rel)? {
        p.push(c);
    }
    Ok(p)
}

/// `<dest>/.jafari-partial/<job>`.
pub fn job_partial_dir(dest: &Path, job: &JobId) -> PathBuf {
    dest.join(PARTIAL_DIR).join(job.as_str())
}

/// `<dest>/.jafari-partial/<job>/<rel>.part`.
pub fn part_path(dest: &Path, job: &JobId, rel: &str) -> NanoResult<PathBuf> {
    let comps = validate_rel_path(rel)?;
    let mut p = job_partial_dir(dest, job);
    let (last, dirs) = comps.split_last().ok_or_else(|| NanoError::Internal("empty path".into()))?;
    for c in dirs {
        p.push(c);
    }
    p.push(format!("{last}{PART_SUFFIX}"));
    Ok(p)
}

/// Whether `dir` is exactly a job temp directory this crate creates:
/// `…/.jafari-partial/<uuid>`. Guards every recursive delete.
pub fn is_job_partial_dir(dir: &Path) -> bool {
    let name_ok = dir.file_name().and_then(|n| n.to_str()).is_some_and(|n| uuid::Uuid::parse_str(n).is_ok());
    let parent_ok = dir.parent().and_then(Path::file_name).is_some_and(|n| n == PARTIAL_DIR);
    name_ok && parent_ok && dir.is_absolute()
}

/// Validate a download URL: http(s), no embedded credentials, bounded length.
pub fn validate_url(raw: &str) -> NanoResult<reqwest::Url> {
    if raw.len() > MAX_URL {
        return Err(NanoError::InvalidInput("URL too long".into()));
    }
    let url = reqwest::Url::parse(raw).map_err(|e| NanoError::InvalidInput(format!("invalid URL: {e}")))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(NanoError::InvalidInput(format!("unsupported URL scheme `{}` (http/https only)", url.scheme())));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(NanoError::InvalidInput(
            "credentials in URLs are not allowed (they would be stored); use a bearer token".into(),
        ));
    }
    if url.host_str().is_none() {
        return Err(NanoError::InvalidInput("URL has no host".into()));
    }
    Ok(url)
}

/// A bearer token may travel over plain HTTP only to this machine.
pub fn check_token_transport(url: &reqwest::Url) -> NanoResult<()> {
    if url.scheme() == "https" || is_loopback(url) {
        return Ok(());
    }
    Err(NanoError::PermissionDenied(format!(
        "refusing to send an access token over plain HTTP to {}",
        url.host_str().unwrap_or("?")
    )))
}

fn is_loopback(url: &reqwest::Url) -> bool {
    let Some(host) = url.host_str() else { return false };
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.trim_start_matches('[').trim_end_matches(']').parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// A URL safe for errors, logs and the job record: no userinfo, query or fragment
/// (presigned object-store URLs and CDN redirects carry their signature in the query).
pub fn redact_url(url: &reqwest::Url) -> String {
    let mut u = url.clone();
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

/// Normalise a hex SHA-256 to lower case; reject anything else.
pub fn normalize_sha256(raw: &str) -> NanoResult<String> {
    let s = raw.trim();
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(NanoError::InvalidInput(format!("invalid SHA-256 `{}` (64 hex digits expected)", escape(s))));
    }
    Ok(s.to_ascii_lowercase())
}

/// Bounded, printable rendering of untrusted text for error messages.
pub fn escape(s: &str) -> String {
    let mut out: String = s.chars().take(200).flat_map(char::escape_debug).collect();
    if s.chars().count() > 200 {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_plain_relative_paths() {
        for p in ["model.safetensors", "onnx/model.onnx", "a\\b.bin", "deep/er/x.gguf", ".gitattributes", "név.bin"] {
            assert!(validate_rel_path(p).is_ok(), "{p}");
        }
    }

    #[test]
    fn rejects_traversal_and_absolute_paths() {
        for p in [
            "",
            "../x",
            "a/../../x",
            "..",
            ".",
            "./x",
            "/etc/passwd",
            "\\\\server\\share\\x",
            "\\x",
            "C:\\Windows\\x",
            "C:x",
            "a/b:stream",
            "a//b",
            "a/",
            "nul",
            "con.txt",
            "a/LPT1.bin",
            "x.",
            "x ",
            "a\0b",
            "a\nb",
            ".jafari-partial/x",
            ".JAFARI-PARTIAL/x",
            "a/*.bin",
        ] {
            assert!(validate_rel_path(p).is_err(), "{p:?} must be rejected");
        }
        assert!(validate_rel_path(&"a".repeat(2000)).is_err());
    }

    #[test]
    fn part_path_stays_inside_the_job_dir() {
        // An absolute path on every OS ("/data/..." is not absolute on Windows).
        let root = std::env::temp_dir();
        let dest = root.join("models").join("x");
        let dest = dest.as_path();
        let job = JobId::new(uuid::Uuid::new_v4().to_string());
        let p = part_path(dest, &job, "onnx\\model.onnx").unwrap();
        assert!(p.starts_with(job_partial_dir(dest, &job)));
        assert!(p.to_string_lossy().ends_with("model.onnx.part"));
        assert!(is_job_partial_dir(&job_partial_dir(dest, &job)));
        assert!(!is_job_partial_dir(dest));
        assert!(!is_job_partial_dir(&root.join(PARTIAL_DIR).join("not-a-uuid")));
    }

    #[test]
    fn urls_and_tokens() {
        assert!(validate_url("https://huggingface.co/a/b/resolve/main/x.gguf").is_ok());
        assert!(validate_url("ftp://x/y").is_err());
        assert!(validate_url("file:///etc/passwd").is_err());
        assert!(validate_url("https://user:pw@host/x").is_err());
        let plain = validate_url("http://example.com/x").unwrap();
        assert!(check_token_transport(&plain).is_err());
        assert!(check_token_transport(&validate_url("http://127.0.0.1:9/x").unwrap()).is_ok());
        assert!(check_token_transport(&validate_url("http://[::1]:9/x").unwrap()).is_ok());
        assert!(check_token_transport(&validate_url("https://example.com/x").unwrap()).is_ok());
    }

    #[test]
    fn redaction_drops_signatures() {
        let u = reqwest::Url::parse("https://b.example/x.gguf?X-Amz-Signature=sig#f").unwrap();
        assert_eq!(redact_url(&u), "https://b.example/x.gguf?…");
        let plain = reqwest::Url::parse("https://b.example/x.gguf").unwrap();
        assert_eq!(redact_url(&plain), "https://b.example/x.gguf");
    }

    #[test]
    fn sha_normalisation() {
        let h = "AB".repeat(32);
        assert_eq!(normalize_sha256(&h).unwrap(), "ab".repeat(32));
        assert!(normalize_sha256("abc").is_err());
        assert!(normalize_sha256(&"zz".repeat(32)).is_err());
    }
}
