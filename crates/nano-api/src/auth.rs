//! API keys (ARCHITECTURE §10, ТЗ §12).
//!
//! - A key is `jnk_<id>_<secret>`: `id` is 8 hex chars (not secret, used for lookup and
//!   revocation), `secret` is 64 hex chars from two UUID v4 draws (244 random bits from
//!   the OS CSPRNG via `getrandom`, no extra dependency).
//! - Only `sha256(salt || secret)` with a per-key 16-byte salt is stored, in
//!   `api.api_keys_file` (default `<data_dir>/api_keys.json`), file mode `0600`, written
//!   atomically (temp file + rename). The plain key is shown once, at creation.
//! - Verification compares digests in constant time.
//! - The daemon re-reads the file when its size or mtime changes, so `api-keys revoke`
//!   takes effect without a restart.
//! - **Admin keys** (`api-keys create --admin`, `POST /api/v1/keys {"admin": true}`) may
//!   manage keys and read logs, the effective config and optimization advice. With
//!   `api.require_auth = false` an unauthenticated (loopback) caller is admin, like the CLI
//!   that can read the data dir anyway.
//! - `last_used_at` is kept in memory by the daemon (not written per request).

use nano_core::{NanoError, NanoResult, TenantId};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

const PREFIX: &str = "jnk_";
const FILE_VERSION: u32 = 1;
/// Longest accepted `Authorization` value (a key is 77 chars).
const MAX_TOKEN_LEN: usize = 256;

/// One stored key (never contains the secret).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyRecord {
    pub id: String,
    pub name: String,
    /// Data owner for this key (memory, knowledge, cache isolation). Default `local`.
    pub tenant: String,
    /// Hex of the 16-byte salt.
    pub salt: String,
    /// Hex of sha256(salt || secret).
    pub sha256: String,
    pub created_at: i64,
    #[serde(default)]
    pub revoked_at: Option<i64>,
    /// May manage keys and read logs/config (see the module docs).
    #[serde(default)]
    pub admin: bool,
}

/// Public view of a key (`api-keys list`, `GET /api/v1/keys`). Never contains the secret.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct KeyInfo {
    pub id: String,
    /// Non-secret beginning of the key (`jnk_<id>_`), to recognise it in a client config.
    pub prefix: String,
    pub name: String,
    pub tenant: String,
    pub admin: bool,
    pub created_at: i64,
    pub revoked_at: Option<i64>,
    /// Last successful authentication seen by this process (daemon), unix seconds.
    pub last_used_at: Option<i64>,
}

impl From<&KeyRecord> for KeyInfo {
    fn from(r: &KeyRecord) -> Self {
        KeyInfo {
            id: r.id.clone(),
            prefix: format!("{PREFIX}{}_", r.id),
            name: r.name.clone(),
            tenant: r.tenant.clone(),
            admin: r.admin,
            created_at: r.created_at,
            revoked_at: r.revoked_at,
            last_used_at: None,
        }
    }
}

/// A freshly created key. `key` is the only copy of the secret.
#[derive(Debug, Clone, Serialize)]
pub struct CreatedKey {
    pub key: String,
    pub info: KeyInfo,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct KeyFile {
    version: u32,
    keys: Vec<KeyRecord>,
}

/// Who is calling (inserted into request extensions by the auth middleware).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Caller {
    pub tenant: TenantId,
    /// `None` for unauthenticated local access (`api.require_auth = false`).
    pub key_id: Option<String>,
    /// Admin key, or unauthenticated local access (see the module docs).
    pub admin: bool,
}

impl Caller {
    pub fn local() -> Self {
        Caller { tenant: TenantId::local(), key_id: None, admin: true }
    }
}

fn now_secs() -> i64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

fn random_bytes(n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n + 16);
    while out.len() < n {
        out.extend_from_slice(uuid::Uuid::new_v4().as_bytes());
    }
    out.truncate(n);
    out
}

fn digest(salt: &[u8], secret: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(salt);
    h.update(secret.as_bytes());
    h.finalize().into()
}

/// Constant-time equality of two digests (no early exit on the first difference).
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
}

/// Split `jnk_<id>_<secret>` into `(id, secret)`.
fn parse_token(token: &str) -> Option<(&str, &str)> {
    let rest = token.strip_prefix(PREFIX)?;
    let (id, secret) = rest.split_once('_')?;
    let ok = id.len() == 8
        && secret.len() == 64
        && id.bytes().all(|b| b.is_ascii_hexdigit())
        && secret.bytes().all(|b| b.is_ascii_hexdigit());
    ok.then_some((id, secret))
}

fn validate_name(field: &str, v: &str) -> NanoResult<()> {
    let ok = !v.is_empty()
        && v.chars().count() <= 64
        && v.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | ' '));
    if ok {
        Ok(())
    } else {
        Err(NanoError::InvalidInput(format!("{field} must be 1-64 letters, digits, spaces or `_-.`")))
    }
}

/// The key file. All operations re-read it, so several processes (daemon + CLI) agree.
#[derive(Debug)]
pub struct KeyStore {
    path: PathBuf,
    cache: Mutex<Cached>,
    last_used: Mutex<std::collections::HashMap<String, i64>>,
}

#[derive(Debug, Default)]
struct Cached {
    stamp: Option<FileStamp>,
    keys: Vec<KeyRecord>,
}

/// Identity of the key file version: writes go through temp file + rename, so the inode
/// changes on every write even when size and mtime would not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    len: u64,
    mtime: Option<SystemTime>,
    inode: u64,
}

impl FileStamp {
    fn of(path: &Path) -> Option<FileStamp> {
        let m = std::fs::metadata(path).ok()?;
        #[cfg(unix)]
        let inode = {
            use std::os::unix::fs::MetadataExt;
            m.ino()
        };
        #[cfg(not(unix))]
        let inode = 0;
        Some(FileStamp { len: m.len(), mtime: m.modified().ok(), inode })
    }
}

impl KeyStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        KeyStore { path: path.into(), cache: Mutex::new(Cached::default()), last_used: Mutex::default() }
    }

    /// `api.api_keys_file` or `<data_dir>/api_keys.json`.
    pub fn for_config(cfg: &nano_core::NanoConfig) -> Self {
        KeyStore::new(cfg.api.api_keys_file.clone().unwrap_or_else(|| cfg.data_dir().join("api_keys.json")))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn read_file(&self) -> NanoResult<KeyFile> {
        match std::fs::read(&self.path) {
            Ok(raw) => {
                let f: KeyFile = serde_json::from_slice(&raw).map_err(|e| {
                    NanoError::config("api.api_keys_file", format!("{}: {e}", self.path.display()))
                })?;
                if f.version != FILE_VERSION {
                    return Err(NanoError::config(
                        "api.api_keys_file",
                        format!("{}: unsupported version {}", self.path.display(), f.version),
                    ));
                }
                Ok(f)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(KeyFile { version: FILE_VERSION, keys: vec![] }),
            Err(e) => Err(e.into()),
        }
    }

    fn write_file(&self, f: &KeyFile) -> NanoResult<()> {
        if let Some(dir) = self.path.parent()
            && !dir.as_os_str().is_empty()
        {
            std::fs::create_dir_all(dir)?;
        }
        let body = serde_json::to_vec_pretty(f).map_err(|e| NanoError::Internal(e.to_string()))?;
        let tmp = self.path.with_extension(format!("tmp.{}", std::process::id()));
        write_private(&tmp, &body)?;
        std::fs::rename(&tmp, &self.path).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })?;
        Ok(())
    }

    /// Create a (non-admin) key. The returned `key` is not stored anywhere.
    pub fn create(&self, name: &str, tenant: Option<&str>) -> NanoResult<CreatedKey> {
        self.create_with(name, tenant, false)
    }

    /// Create a key, optionally with admin rights.
    pub fn create_with(&self, name: &str, tenant: Option<&str>, admin: bool) -> NanoResult<CreatedKey> {
        validate_name("name", name)?;
        let tenant = tenant.unwrap_or("local");
        validate_name("tenant", tenant)?;
        let mut f = self.read_file()?;
        let id = loop {
            let candidate = hex(&random_bytes(4));
            if !f.keys.iter().any(|k| k.id == candidate) {
                break candidate;
            }
        };
        let secret = hex(&random_bytes(32));
        let salt = random_bytes(16);
        let rec = KeyRecord {
            id: id.clone(),
            name: name.to_string(),
            tenant: tenant.to_string(),
            salt: hex(&salt),
            sha256: hex(&digest(&salt, &secret)),
            created_at: now_secs(),
            revoked_at: None,
            admin,
        };
        let info = KeyInfo::from(&rec);
        f.version = FILE_VERSION;
        f.keys.push(rec);
        self.write_file(&f)?;
        Ok(CreatedKey { key: format!("{PREFIX}{id}_{secret}"), info })
    }

    pub fn list(&self) -> NanoResult<Vec<KeyInfo>> {
        let used = self.last_used.lock().unwrap_or_else(|e| e.into_inner());
        Ok(self
            .read_file()?
            .keys
            .iter()
            .map(|r| KeyInfo { last_used_at: used.get(&r.id).copied(), ..KeyInfo::from(r) })
            .collect())
    }

    /// Revoke by id. Revoked keys stay in the file (audit) and never authenticate again.
    pub fn revoke(&self, id: &str) -> NanoResult<KeyInfo> {
        let mut f = self.read_file()?;
        let k = f.keys.iter_mut().find(|k| k.id == id).ok_or_else(|| NanoError::NotFound {
            kind: "api key",
            id: id.to_string(),
        })?;
        if k.revoked_at.is_none() {
            k.revoked_at = Some(now_secs());
        }
        let info = KeyInfo::from(&*k);
        self.write_file(&f)?;
        Ok(info)
    }

    /// Number of keys that can authenticate.
    pub fn active_count(&self) -> usize {
        self.current().map(|k| k.iter().filter(|k| k.revoked_at.is_none()).count()).unwrap_or(0)
    }

    /// Keys as of the file's current size/mtime (re-read on change).
    fn current(&self) -> NanoResult<Vec<KeyRecord>> {
        let stamp = FileStamp::of(&self.path);
        let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if c.stamp != stamp || stamp.is_none() {
            c.keys = self.read_file()?.keys;
            c.stamp = stamp;
        }
        Ok(c.keys.clone())
    }

    /// Check a bearer token. `Err(PermissionDenied)` for unknown, malformed or revoked keys.
    pub fn verify(&self, token: &str) -> NanoResult<Caller> {
        let denied = || NanoError::PermissionDenied("invalid or revoked API key".into());
        if token.len() > MAX_TOKEN_LEN {
            return Err(denied());
        }
        let (id, secret) = parse_token(token).ok_or_else(denied)?;
        let keys = self.current()?;
        let rec = keys.iter().find(|k| k.id == id).ok_or_else(denied)?;
        let salt = unhex(&rec.salt).ok_or_else(denied)?;
        let stored = unhex(&rec.sha256).ok_or_else(denied)?;
        let ok = ct_eq(&digest(&salt, secret), &stored);
        if !ok || rec.revoked_at.is_some() {
            return Err(denied());
        }
        if let Ok(mut used) = self.last_used.lock() {
            used.insert(rec.id.clone(), now_secs());
        }
        Ok(Caller { tenant: TenantId::new(rec.tenant.clone()), key_id: Some(rec.id.clone()), admin: rec.admin })
    }
}

/// Create/truncate a file readable only by the owner (`0600` on Unix).
pub fn write_private(path: &Path, body: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path)?;
    // `mode` applies only on creation; tighten an existing file too.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    f.write_all(body)?;
    f.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_verify_revoke() {
        let dir = tempfile::tempdir().unwrap();
        let store = KeyStore::new(dir.path().join("keys.json"));
        let created = store.create("desktop", None).unwrap();
        assert!(created.key.starts_with("jnk_"));
        assert_eq!(created.key.len(), 4 + 8 + 1 + 64);
        let caller = store.verify(&created.key).unwrap();
        assert_eq!(caller.tenant, TenantId::local());
        assert_eq!(caller.key_id.as_deref(), Some(created.info.id.as_str()));

        // The secret is not in the file.
        let raw = std::fs::read_to_string(store.path()).unwrap();
        let secret = created.key.rsplit('_').next().unwrap();
        assert!(!raw.contains(secret));

        // Wrong secret, malformed, unknown id.
        let mut wrong = created.key.clone();
        let last = wrong.pop().unwrap();
        wrong.push(if last == '0' { '1' } else { '0' });
        assert!(store.verify(&wrong).is_err());
        assert!(store.verify("Bearer x").is_err());
        assert!(store.verify("jnk_00000000_".to_string().as_str()).is_err());

        store.revoke(&created.info.id).unwrap();
        assert!(store.verify(&created.key).is_err());
        assert_eq!(store.active_count(), 0);
        assert!(matches!(store.revoke("ffffffff"), Err(NanoError::NotFound { .. })));
    }

    #[cfg(unix)]
    #[test]
    fn key_file_is_private() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let store = KeyStore::new(dir.path().join("keys.json"));
        store.create("a", Some("team-1")).unwrap();
        let mode = std::fs::metadata(store.path()).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[test]
    fn reload_on_change_from_another_handle() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys.json");
        let daemon = KeyStore::new(&path);
        let cli = KeyStore::new(&path);
        let k = cli.create("a", None).unwrap();
        assert!(daemon.verify(&k.key).is_ok());
        cli.revoke(&k.info.id).unwrap();
        assert!(daemon.verify(&k.key).is_err(), "revocation is seen without restart");
    }

    #[test]
    fn constant_time_eq() {
        assert!(ct_eq(b"abc", b"abc"));
        assert!(!ct_eq(b"abc", b"abd"));
        assert!(!ct_eq(b"abc", b"ab"));
    }

    #[test]
    fn names_are_validated() {
        let dir = tempfile::tempdir().unwrap();
        let store = KeyStore::new(dir.path().join("keys.json"));
        assert!(store.create("", None).is_err());
        assert!(store.create("a/b", None).is_err());
        assert!(store.create("ok", Some("bad\ntenant")).is_err());
    }
}
