//! SQLite persistence in the shared `nano.db` (TD-006). This crate owns the tables
//! prefixed `mem_` and `cache_` (TD-021) and nothing else in the file.
//!
//! One [`Storage`] = one connection behind a mutex. Every operation is a short statement or
//! transaction; the lock is never held across `.await`. Memory and cache may share one
//! `Storage` or open one each (WAL allows concurrent readers and one writer).

use nano_core::{NanoError, NanoResult};
use rusqlite::Connection;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Schema version of the `mem_*` / `cache_*` tables (stored in `mem_meta`).
pub const SCHEMA_VERSION: i64 = 1;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS mem_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS mem_sessions (
    tenant            TEXT    NOT NULL,
    session           TEXT    NOT NULL,
    created_ms        INTEGER NOT NULL,
    last_active_ms    INTEGER NOT NULL,
    next_seq          INTEGER NOT NULL DEFAULT 0,
    summary           TEXT,
    summary_tokens    INTEGER NOT NULL DEFAULT 0,
    summary_until_seq INTEGER NOT NULL DEFAULT -1,
    summary_kind      TEXT,
    summary_version   INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant, session)
);
CREATE INDEX IF NOT EXISTS mem_sessions_active ON mem_sessions(last_active_ms);
CREATE TABLE IF NOT EXISTS mem_messages (
    tenant     TEXT    NOT NULL,
    session    TEXT    NOT NULL,
    seq        INTEGER NOT NULL,
    role       TEXT    NOT NULL,
    content    TEXT    NOT NULL,
    tokens     INTEGER NOT NULL,
    bytes      INTEGER NOT NULL,
    created_ms INTEGER NOT NULL,
    PRIMARY KEY (tenant, session, seq)
);
CREATE TABLE IF NOT EXISTS mem_facts (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant         TEXT    NOT NULL,
    key_hash       TEXT    NOT NULL,
    text           TEXT    NOT NULL,
    importance     REAL    NOT NULL,
    access_count   INTEGER NOT NULL,
    created_ms     INTEGER NOT NULL,
    last_access_ms INTEGER NOT NULL,
    source_session TEXT,
    bytes          INTEGER NOT NULL,
    UNIQUE (tenant, key_hash)
);
CREATE INDEX IF NOT EXISTS mem_facts_access ON mem_facts(last_access_ms);
CREATE TABLE IF NOT EXISTS mem_knowledge_refs (
    tenant       TEXT    NOT NULL,
    session      TEXT    NOT NULL,
    document_id  TEXT    NOT NULL,
    chunk_id     TEXT    NOT NULL,
    collection   TEXT,
    source       TEXT,
    created_ms   INTEGER NOT NULL,
    last_used_ms INTEGER NOT NULL,
    uses         INTEGER NOT NULL,
    PRIMARY KEY (tenant, session, document_id, chunk_id)
);
CREATE TABLE IF NOT EXISTS cache_exact (
    key            BLOB PRIMARY KEY,
    scope          TEXT,
    class          TEXT,
    payload        BLOB    NOT NULL,
    bytes          INTEGER NOT NULL,
    created_ms     INTEGER NOT NULL,
    expires_ms     INTEGER NOT NULL,
    last_access_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS cache_exact_access ON cache_exact(last_access_ms);
CREATE TABLE IF NOT EXISTS cache_semantic (
    id             BLOB PRIMARY KEY,
    partition      BLOB    NOT NULL,
    scope          TEXT,
    class          TEXT    NOT NULL,
    embedder       TEXT    NOT NULL,
    dim            INTEGER NOT NULL,
    embedding      BLOB    NOT NULL,
    query          TEXT    NOT NULL,
    payload        BLOB    NOT NULL,
    bytes          INTEGER NOT NULL,
    created_ms     INTEGER NOT NULL,
    expires_ms     INTEGER NOT NULL,
    last_access_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS cache_semantic_access ON cache_semantic(last_access_ms);
";

/// A connection to the database holding the `mem_*` / `cache_*` tables.
#[derive(Clone)]
pub struct Storage {
    conn: Arc<Mutex<Connection>>,
    path: Option<PathBuf>,
}

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Storage").field("path", &self.path).finish()
    }
}

pub(crate) fn sql_err(e: rusqlite::Error) -> NanoError {
    NanoError::Io(std::io::Error::other(format!("sqlite: {e}")))
}

/// Unix ms → SQLite INTEGER (saturating; `u64::MAX` = "never").
pub(crate) fn ms_to_sql(ms: u64) -> i64 {
    i64::try_from(ms).unwrap_or(i64::MAX)
}

pub(crate) fn ms_from_sql(v: i64) -> u64 {
    if v == i64::MAX { u64::MAX } else { v.max(0) as u64 }
}

impl Storage {
    /// Open (or create) a database file: WAL, `synchronous = NORMAL`, 5 s busy timeout,
    /// schema created if missing.
    pub fn open(path: &Path) -> NanoResult<Storage> {
        if let Some(dir) = path.parent()
            && !dir.as_os_str().is_empty()
        {
            std::fs::create_dir_all(dir)?;
        }
        let conn = Connection::open(path).map_err(sql_err)?;
        conn.busy_timeout(std::time::Duration::from_secs(5)).map_err(sql_err)?;
        conn.pragma_update(None, "journal_mode", "WAL").map_err(sql_err)?;
        conn.pragma_update(None, "synchronous", "NORMAL").map_err(sql_err)?;
        Self::init(conn, Some(path.to_path_buf()))
    }

    /// A private in-memory database (tests, `memory.enabled` without a data dir).
    pub fn in_memory() -> NanoResult<Storage> {
        let conn = Connection::open_in_memory().map_err(sql_err)?;
        Self::init(conn, None)
    }

    fn init(conn: Connection, path: Option<PathBuf>) -> NanoResult<Storage> {
        conn.execute_batch(SCHEMA).map_err(sql_err)?;
        let found: Option<String> =
            conn.query_row("SELECT value FROM mem_meta WHERE key = 'schema_version'", [], |r| r.get(0)).ok();
        match found.as_deref().map(str::parse::<i64>) {
            None => {
                conn.execute(
                    "INSERT INTO mem_meta(key, value) VALUES ('schema_version', ?1)",
                    [SCHEMA_VERSION.to_string()],
                )
                .map_err(sql_err)?;
            }
            Some(Ok(v)) if v == SCHEMA_VERSION => {}
            Some(other) => {
                return Err(NanoError::Integrity(format!(
                    "nano-memory schema version {other:?} in the database, this build expects {SCHEMA_VERSION}"
                )));
            }
        }
        Ok(Storage { conn: Arc::new(Mutex::new(conn)), path })
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Run `f` with the connection locked. Keep `f` short and synchronous.
    pub(crate) fn with<T>(&self, f: impl FnOnce(&mut Connection) -> rusqlite::Result<T>) -> NanoResult<T> {
        let mut guard = self.conn.lock().map_err(|_| NanoError::Internal("storage mutex poisoned".into()))?;
        f(&mut guard).map_err(sql_err)
    }

    /// Bytes of payload held in this crate's tables (logical size, what the limits bound).
    pub fn logical_bytes(&self) -> NanoResult<StorageBytes> {
        self.with(|c| {
            let q =
                |sql: &str| c.query_row(sql, [], |r| r.get::<_, Option<i64>>(0)).map(|v| v.unwrap_or(0).max(0) as u64);
            Ok(StorageBytes {
                memory: q("SELECT SUM(bytes) FROM mem_messages")?
                    + q("SELECT SUM(bytes) FROM mem_facts")?
                    + q("SELECT SUM(LENGTH(CAST(summary AS BLOB))) FROM mem_sessions")?
                    + q("SELECT SUM(LENGTH(document_id) + LENGTH(chunk_id) + 64) FROM mem_knowledge_refs")?,
                cache_exact: q("SELECT SUM(bytes) FROM cache_exact")?,
                cache_semantic: q("SELECT SUM(bytes) FROM cache_semantic")?,
            })
        })
    }
}

/// Logical payload bytes per area.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
pub struct StorageBytes {
    pub memory: u64,
    pub cache_exact: u64,
    pub cache_semantic: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opens_file_and_memory_and_checks_version() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sub/nano.db");
        let s = Storage::open(&path).unwrap();
        assert_eq!(s.path(), Some(path.as_path()));
        drop(s);
        // Reopen: schema already there.
        let s = Storage::open(&path).unwrap();
        s.with(|c| c.execute("UPDATE mem_meta SET value = '99' WHERE key = 'schema_version'", [])).unwrap();
        drop(s);
        assert!(matches!(Storage::open(&path), Err(NanoError::Integrity(_))));
        let m = Storage::in_memory().unwrap();
        assert_eq!(m.logical_bytes().unwrap(), StorageBytes::default());
    }

    #[test]
    fn ms_roundtrip() {
        assert_eq!(ms_from_sql(ms_to_sql(u64::MAX)), u64::MAX);
        assert_eq!(ms_from_sql(ms_to_sql(1234)), 1234);
    }
}
