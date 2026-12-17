//! SQLite persistence (`dl_*` tables in the shared `nano.db`).
//!
//! The database is the durable truth; the manager keeps an in-memory copy and writes
//! through on every change. Tokens are never written here.

use crate::types::{FileRecord, FileState, JobRecord, JobState};
use nano_core::{JobId, NanoError, NanoResult, ReasonParams};
use rusqlite::{Connection, OptionalExtension, Row, params};
use std::path::{Path, PathBuf};

const SCHEMA_VERSION: i64 = 1;
/// Upper bound for the opaque `model_ref` JSON (it is the caller's reference, not data).
pub const MAX_MODEL_REF_BYTES: usize = 1 << 20;
/// Upper bound for the stored error code + params JSON.
const MAX_ERROR_REASON_BYTES: usize = 64 << 10;

/// `error_code` + `error_params` of a record, stored as one JSON column (`error_reason`,
/// added to schema 1 without a version bump: older builds ignore the column).
#[derive(serde::Serialize, serde::Deserialize)]
struct StoredReason {
    code: String,
    #[serde(default)]
    params: ReasonParams,
}

fn reason_to_db(code: &Option<String>, params: &ReasonParams) -> Option<String> {
    let code = code.clone()?;
    serde_json::to_string(&StoredReason { code, params: params.clone() }).ok()
}

fn reason_from_db(v: Option<String>) -> NanoResult<(Option<String>, ReasonParams)> {
    match v {
        None => Ok((None, ReasonParams::new())),
        Some(j) if j.len() > MAX_ERROR_REASON_BYTES => Err(corrupt("error reason")),
        Some(j) => {
            let r: StoredReason = serde_json::from_str(&j).map_err(|_| corrupt("error reason"))?;
            Ok((Some(r.code), r.params))
        }
    }
}

/// Add a nullable column unless the table already has it (forward-compatible upgrade).
fn add_column(conn: &Connection, table: &str, column: &str) -> NanoResult<()> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})")).map_err(db_err)?;
    let names = stmt.query_map([], |r| r.get::<_, String>(1)).map_err(db_err)?;
    for n in names {
        if n.map_err(db_err)? == column {
            return Ok(());
        }
    }
    conn.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN {column} TEXT")).map_err(db_err)
}

fn db_err(e: rusqlite::Error) -> NanoError {
    NanoError::Internal(format!("download database: {e}"))
}

fn corrupt(what: &str) -> NanoError {
    NanoError::Integrity(format!("download database: invalid {what}"))
}

pub(crate) fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

/// The database holds download URLs, and presigned object-store URLs are credentials
/// until they expire: owner-only (`0600`) like `api_keys.json`. SQLite gives the `-wal`
/// and `-shm` files the main file's mode; existing ones are tightened too.
fn make_private(db_path: &Path) -> NanoResult<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        if db_path.as_os_str() == ":memory:" {
            return Ok(());
        }
        std::fs::OpenOptions::new().write(true).create(true).truncate(false).mode(0o600).open(db_path)?;
        for suffix in ["", "-wal", "-shm"] {
            let mut p = db_path.as_os_str().to_owned();
            p.push(suffix);
            let p = std::path::PathBuf::from(p);
            if p.exists() {
                std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600))?;
            }
        }
    }
    #[cfg(not(unix))]
    let _ = db_path;
    Ok(())
}

pub(crate) fn open(db_path: &Path) -> NanoResult<Connection> {
    if let Some(parent) = db_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    make_private(db_path)?;
    let conn = Connection::open(db_path).map_err(db_err)?;
    conn.busy_timeout(std::time::Duration::from_secs(5)).map_err(db_err)?;
    // WAL is the database-wide mode of nano.db; in-memory databases ignore it.
    let _: Option<String> = conn.query_row("PRAGMA journal_mode=WAL", [], |r| r.get(0)).optional().map_err(db_err)?;
    // NORMAL is crash-safe in WAL mode and skips an fsync per commit; a power loss may
    // roll back the last progress checkpoints, which only means re-downloading a little
    // (the `.part` file is truncated to the recorded length) or re-running the completion
    // hook (at-least-once by design).
    conn.execute_batch("PRAGMA synchronous = NORMAL;").map_err(db_err)?;
    conn.execute_batch(
        "PRAGMA foreign_keys = ON;
         CREATE TABLE IF NOT EXISTS dl_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
         CREATE TABLE IF NOT EXISTS dl_jobs (
             id TEXT PRIMARY KEY,
             seq INTEGER NOT NULL,
             name TEXT NOT NULL,
             model_ref TEXT NOT NULL,
             dest_dir TEXT NOT NULL,
             priority INTEGER NOT NULL,
             state TEXT NOT NULL,
             error TEXT,
             created_at INTEGER NOT NULL,
             updated_at INTEGER NOT NULL
         );
         CREATE TABLE IF NOT EXISTS dl_files (
             job_id TEXT NOT NULL REFERENCES dl_jobs(id) ON DELETE CASCADE,
             idx INTEGER NOT NULL,
             url TEXT NOT NULL,
             rel_path TEXT NOT NULL,
             expected_size INTEGER,
             expected_sha256 TEXT,
             total_size INTEGER,
             bytes_done INTEGER NOT NULL,
             etag TEXT,
             last_modified TEXT,
             state TEXT NOT NULL,
             needs_auth INTEGER NOT NULL,
             reused INTEGER NOT NULL,
             sha256 TEXT,
             error TEXT,
             PRIMARY KEY (job_id, idx)
         );
         -- Temp directories of removed jobs, deleted on the next open.
         CREATE TABLE IF NOT EXISTS dl_stale_partials (path TEXT PRIMARY KEY);",
    )
    .map_err(db_err)?;
    let version: Option<String> = conn
        .query_row("SELECT value FROM dl_meta WHERE key = 'schema_version'", [], |r| r.get(0))
        .optional()
        .map_err(db_err)?;
    match version {
        None => {
            conn.execute(
                "INSERT INTO dl_meta (key, value) VALUES ('schema_version', ?1)",
                [SCHEMA_VERSION.to_string()],
            )
            .map_err(db_err)?;
        }
        Some(v) if v == SCHEMA_VERSION.to_string() => {}
        Some(v) => {
            return Err(NanoError::Unsupported(format!(
                "download database schema {v} is newer than this build ({SCHEMA_VERSION})"
            )));
        }
    }
    add_column(&conn, "dl_jobs", "error_reason")?;
    add_column(&conn, "dl_files", "error_reason")?;
    Ok(conn)
}

fn opt_u64(v: Option<i64>, what: &str) -> NanoResult<Option<u64>> {
    v.map(|x| u64::try_from(x).map_err(|_| corrupt(what))).transpose()
}

fn to_i64(v: u64) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

/// Raw job row before files are attached.
struct JobRow {
    rec: JobRecord,
    seq: i64,
}

/// `dl_jobs` columns in `SELECT` order.
type RawJobRow = (String, i64, String, String, String, i32, String, Option<String>, i64, i64, Option<String>);

fn job_row(r: &Row<'_>) -> rusqlite::Result<RawJobRow> {
    Ok((
        r.get(0)?,
        r.get(1)?,
        r.get(2)?,
        r.get(3)?,
        r.get(4)?,
        r.get(5)?,
        r.get(6)?,
        r.get(7)?,
        r.get(8)?,
        r.get(9)?,
        r.get(10)?,
    ))
}

/// `dl_files` columns in `SELECT` order.
type FileRow = (
    String,
    i64,
    String,
    String,
    Option<i64>,
    Option<String>,
    Option<i64>,
    i64,
    Option<String>,
    Option<String>,
    String,
    bool,
    bool,
    Option<String>,
    Option<String>,
    Option<String>,
);

fn file_row(r: &Row<'_>) -> rusqlite::Result<FileRow> {
    Ok((
        r.get(0)?,
        r.get(1)?,
        r.get(2)?,
        r.get(3)?,
        r.get(4)?,
        r.get(5)?,
        r.get(6)?,
        r.get(7)?,
        r.get(8)?,
        r.get(9)?,
        r.get(10)?,
        r.get(11)?,
        r.get(12)?,
        r.get(13)?,
        r.get(14)?,
        r.get(15)?,
    ))
}

/// Load every job with its files, ordered by queue position. Corrupt rows are an
/// `Integrity` error rather than a panic.
pub(crate) fn load_all(conn: &Connection) -> NanoResult<Vec<(JobRecord, i64)>> {
    let mut stmt = conn
        .prepare(
            "SELECT id, seq, name, model_ref, dest_dir, priority, state, error, created_at, updated_at, error_reason
             FROM dl_jobs ORDER BY seq",
        )
        .map_err(db_err)?;
    let rows = stmt.query_map([], job_row).map_err(db_err)?;
    let mut jobs = Vec::new();
    for row in rows {
        let (id, seq, name, model_ref, dest, priority, state, error, created, updated, reason) = row.map_err(db_err)?;
        let (error_code, error_params) = reason_from_db(reason)?;
        if model_ref.len() > MAX_MODEL_REF_BYTES {
            return Err(corrupt("model_ref"));
        }
        let model_ref = serde_json::from_str(&model_ref).map_err(|_| corrupt("model_ref"))?;
        let state = JobState::parse(&state).ok_or_else(|| corrupt("job state"))?;
        jobs.push(JobRow {
            rec: JobRecord {
                id: JobId::new(id),
                name,
                model_ref,
                dest_dir: PathBuf::from(dest),
                priority,
                state,
                error,
                error_code,
                error_params,
                created_at_ms: created,
                updated_at_ms: updated,
                files: Vec::new(),
                speed_bps: None,
                eta_secs: None,
            },
            seq,
        });
    }
    drop(stmt);

    let mut stmt = conn
        .prepare(
            "SELECT job_id, idx, url, rel_path, expected_size, expected_sha256, total_size, bytes_done, etag,
                    last_modified, state, needs_auth, reused, sha256, error, error_reason
             FROM dl_files ORDER BY job_id, idx",
        )
        .map_err(db_err)?;
    let rows = stmt.query_map([], file_row).map_err(db_err)?;
    let mut by_job: std::collections::HashMap<String, Vec<FileRecord>> = std::collections::HashMap::new();
    for row in rows {
        let (
            job,
            idx,
            url,
            rel,
            exp_size,
            exp_sha,
            total,
            done,
            etag,
            lm,
            state,
            needs_auth,
            reused,
            sha,
            error,
            reason,
        ) = row.map_err(db_err)?;
        let (error_code, error_params) = reason_from_db(reason)?;
        let rec = FileRecord {
            index: u32::try_from(idx).map_err(|_| corrupt("file index"))?,
            url,
            rel_path: rel,
            expected_size: opt_u64(exp_size, "expected size")?,
            expected_sha256: exp_sha,
            total_size: opt_u64(total, "total size")?,
            bytes_done: u64::try_from(done).map_err(|_| corrupt("bytes_done"))?,
            etag,
            last_modified: lm,
            state: FileState::parse(&state).ok_or_else(|| corrupt("file state"))?,
            needs_auth,
            reused,
            sha256: sha,
            error,
            error_code,
            error_params,
        };
        by_job.entry(job).or_default().push(rec);
    }
    Ok(jobs
        .into_iter()
        .map(|mut j| {
            j.rec.files = by_job.remove(j.rec.id.as_str()).unwrap_or_default();
            (j.rec, j.seq)
        })
        .collect())
}

pub(crate) fn next_seq(conn: &Connection) -> NanoResult<i64> {
    let max: Option<i64> = conn.query_row("SELECT MAX(seq) FROM dl_jobs", [], |r| r.get(0)).map_err(db_err)?;
    Ok(max.unwrap_or(0) + 1)
}

pub(crate) fn insert_job(conn: &mut Connection, job: &JobRecord, seq: i64) -> NanoResult<()> {
    let model_ref = serde_json::to_string(&job.model_ref).map_err(|e| NanoError::InvalidInput(e.to_string()))?;
    if model_ref.len() > MAX_MODEL_REF_BYTES {
        return Err(NanoError::InvalidInput("model_ref is larger than 1 MiB".into()));
    }
    let tx = conn.transaction().map_err(db_err)?;
    tx.execute(
        "INSERT INTO dl_jobs (id, seq, name, model_ref, dest_dir, priority, state, error, created_at, updated_at,
                              error_reason)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        params![
            job.id.as_str(),
            seq,
            job.name,
            model_ref,
            job.dest_dir.to_string_lossy(),
            job.priority,
            job.state.as_str(),
            job.error,
            job.created_at_ms,
            job.updated_at_ms,
            reason_to_db(&job.error_code, &job.error_params)
        ],
    )
    .map_err(db_err)?;
    for f in &job.files {
        insert_file(&tx, &job.id, f)?;
    }
    tx.commit().map_err(db_err)
}

fn insert_file(conn: &Connection, job: &JobId, f: &FileRecord) -> NanoResult<()> {
    conn.execute(
        "INSERT INTO dl_files (job_id, idx, url, rel_path, expected_size, expected_sha256, total_size, bytes_done,
                               etag, last_modified, state, needs_auth, reused, sha256, error, error_reason)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
        params![
            job.as_str(),
            f.index,
            f.url,
            f.rel_path,
            f.expected_size.map(to_i64),
            f.expected_sha256,
            f.total_size.map(to_i64),
            to_i64(f.bytes_done),
            f.etag,
            f.last_modified,
            f.state.as_str(),
            f.needs_auth,
            f.reused,
            f.sha256,
            f.error,
            reason_to_db(&f.error_code, &f.error_params)
        ],
    )
    .map_err(db_err)?;
    Ok(())
}

pub(crate) fn update_job(conn: &Connection, job: &JobRecord) -> NanoResult<()> {
    conn.execute(
        "UPDATE dl_jobs SET state = ?2, error = ?3, updated_at = ?4, error_reason = ?5 WHERE id = ?1",
        params![
            job.id.as_str(),
            job.state.as_str(),
            job.error,
            job.updated_at_ms,
            reason_to_db(&job.error_code, &job.error_params)
        ],
    )
    .map_err(db_err)?;
    Ok(())
}

pub(crate) fn update_file(conn: &Connection, job: &JobId, f: &FileRecord) -> NanoResult<()> {
    conn.execute(
        "UPDATE dl_files SET total_size = ?3, bytes_done = ?4, etag = ?5, last_modified = ?6, state = ?7,
                             needs_auth = ?8, reused = ?9, sha256 = ?10, error = ?11, error_reason = ?12
         WHERE job_id = ?1 AND idx = ?2",
        params![
            job.as_str(),
            f.index,
            f.total_size.map(to_i64),
            to_i64(f.bytes_done),
            f.etag,
            f.last_modified,
            f.state.as_str(),
            f.needs_auth,
            f.reused,
            f.sha256,
            f.error,
            reason_to_db(&f.error_code, &f.error_params)
        ],
    )
    .map_err(db_err)?;
    Ok(())
}

/// Delete a job record; its temp directory (if any) is remembered for cleanup.
pub(crate) fn delete_job(conn: &mut Connection, job: &JobId, stale_partial: Option<&Path>) -> NanoResult<()> {
    let tx = conn.transaction().map_err(db_err)?;
    tx.execute("DELETE FROM dl_files WHERE job_id = ?1", [job.as_str()]).map_err(db_err)?;
    tx.execute("DELETE FROM dl_jobs WHERE id = ?1", [job.as_str()]).map_err(db_err)?;
    if let Some(p) = stale_partial {
        tx.execute("INSERT OR IGNORE INTO dl_stale_partials (path) VALUES (?1)", [p.to_string_lossy()])
            .map_err(db_err)?;
    }
    tx.commit().map_err(db_err)
}

pub(crate) fn stale_partials(conn: &Connection) -> NanoResult<Vec<PathBuf>> {
    let mut stmt = conn.prepare("SELECT path FROM dl_stale_partials").map_err(db_err)?;
    let rows = stmt.query_map([], |r| r.get::<_, String>(0)).map_err(db_err)?;
    rows.map(|r| r.map(PathBuf::from).map_err(db_err)).collect()
}

pub(crate) fn forget_stale_partial(conn: &Connection, path: &Path) -> NanoResult<()> {
    conn.execute("DELETE FROM dl_stale_partials WHERE path = ?1", [path.to_string_lossy()]).map_err(db_err)?;
    Ok(())
}
