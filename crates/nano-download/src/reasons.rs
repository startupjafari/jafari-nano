//! English catalog of the download error codes (`FileRecord::error_code`,
//! `JobRecord::error_code`, the `error_code` of `state` / `file_state` events). Clients
//! translate by code; the template rendered with `error_params` gives the English `error`.
//! `error.<NanoError code>` codes carry the whole error text in `detail`.
//!
//! A job that failed because of a file carries that file's code and params plus
//! `rel_path`; its text is `<rel_path>: <file text>` (template `{rel_path}: ` + the file
//! template). `cause` params (`download.gave_up_*`) hold the English text of the transient
//! or restart reason that was retried.

use crate::types::JobRecord;
use nano_core::ReasonParams;
use nano_core::reason::{render_template, template_params};

/// Template for every `error.*` code.
pub const ERROR_TEMPLATE: &str = "{detail}";

/// code → English template.
pub const TEMPLATES: &[(&str, &str)] = &[
    ("download.interrupted_by_restart", "interrupted by a restart"),
    ("download.token_required", "token required: supply the access token again and resume"),
    ("download.token_required_files", "token required for {files}: supply the access token again and resume"),
    (
        "download.no_space",
        "resource limit: not enough free space in {dir}: need {need} (remaining {remaining} + margin {margin}), available {available}",
    ),
    ("download.cannot_create", "cannot create {path}: {error}"),
    ("download.cannot_prepare", "cannot prepare {path}: {error}"),
    ("download.cannot_truncate", "cannot truncate {path}: {error}"),
    ("download.cannot_open", "cannot open {path}: {error}"),
    ("download.cannot_write", "cannot write {path}: {error}"),
    ("download.cannot_move", "cannot move the file into {path}: {error}"),
    ("download.cannot_resolve", "cannot resolve {path}: {error}"),
    ("download.no_parent", "{path} has no parent directory"),
    ("download.outside_destination", "{path} resolves outside the destination directory (symlink?)"),
    ("download.symlink", "{path} is a symbolic link"),
    ("download.gave_up_restarts", "{cause}; gave up after {restarts} restarts"),
    ("download.gave_up_attempts", "{cause} (gave up after {attempts} attempts)"),
    ("download.size_mismatch", "size mismatch for {file}: expected {expected} bytes, got {actual}"),
    ("download.size_mismatch_server", "size mismatch for {file}: expected {expected} bytes, server reports {reported}"),
    ("download.hash_mismatch", "SHA-256 mismatch for {file}: expected {expected}, actual {actual}"),
    ("download.too_large", "server sent more than the expected {limit} bytes for {file}"),
    ("download.bad_content_range", "206 response without a valid Content-Range"),
    ("download.wrong_resume_offset", "server resumed at byte {got} instead of {expected}"),
    ("download.changed_on_server", "the file changed on the server"),
    ("download.range_not_satisfiable", "range not satisfiable"),
    (
        "download.access_denied",
        "HTTP {status}: access denied — the file requires authentication or the model is gated (supply a valid access token and accept the model's terms on the hub)",
    ),
    ("download.not_found", "HTTP {status}: file not found at {url}"),
    ("download.http_status", "HTTP {status}"),
    ("download.unexpected_status", "unexpected HTTP status {status}"),
    ("download.interrupted", "download interrupted: {detail}"),
    ("download.connection_closed", "connection closed at {offset} of {total} bytes"),
    ("download.disk_filling", "the server sent a body of unknown size and the disk is filling up: {detail}"),
    ("download.network", "{detail}"),
];

/// The English template of `code`, if the catalog has one.
pub fn template(code: &str) -> Option<&'static str> {
    if code.starts_with("error.") {
        return Some(ERROR_TEMPLATE);
    }
    TEMPLATES.iter().find(|(c, _)| *c == code).map(|(_, t)| *t)
}

/// `Ok` when `text` renders from the template of `code` with exactly `params`; a job
/// error with `rel_path` is checked as `{rel_path}: ` + the file template.
pub fn check(text: &str, code: &str, params: &ReasonParams) -> Result<(), String> {
    let base = template(code).ok_or_else(|| format!("no template for {code}"))?;
    let t = if params.contains_key("rel_path") { format!("{{rel_path}}: {base}") } else { base.to_string() };
    let have: Vec<String> = params.keys().cloned().collect();
    if template_params(&t) != have {
        return Err(format!("{code}: template needs {:?}, params are {have:?}", template_params(&t)));
    }
    let rendered = render_template(&t, params);
    if rendered != text {
        return Err(format!("{code}: rendered {rendered:?} ≠ {text:?}"));
    }
    Ok(())
}

/// Check the job's and every file's error (an error without a code is accepted only when
/// it has no params either).
pub fn check_record(rec: &JobRecord) -> Result<(), String> {
    let one = |error: &Option<String>, code: &Option<String>, params: &ReasonParams| match (error, code) {
        (Some(e), Some(c)) => check(e, c, params),
        (None, None) if params.is_empty() => Ok(()),
        (Some(_), None) if params.is_empty() => Err(format!("error without a code: {error:?}")),
        _ => Err(format!("inconsistent error fields: {error:?} {code:?} {params:?}")),
    };
    one(&rec.error, &rec.error_code, &rec.error_params)?;
    for f in &rec.files {
        one(&f.error, &f.error_code, &f.error_params)?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn assert_reason(r: &nano_core::ReasonDetail) {
    if let Err(e) = check(&r.message, &r.code, &r.params) {
        panic!("{e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store;
    use crate::types::{FileRecord, FileState, JobState};
    use nano_core::{JobId, ReasonDetail};

    fn job(error: Option<ReasonDetail>, file_error: Option<ReasonDetail>) -> JobRecord {
        let mut f = FileRecord {
            index: 0,
            url: "https://example.invalid/a".into(),
            rel_path: "a.bin".into(),
            expected_size: None,
            expected_sha256: None,
            total_size: None,
            bytes_done: 0,
            etag: None,
            last_modified: None,
            state: FileState::Failed,
            needs_auth: false,
            reused: false,
            sha256: None,
            error: None,
            error_code: None,
            error_params: ReasonParams::new(),
        };
        f.set_error(file_error);
        let mut j = JobRecord {
            id: JobId::new("j1"),
            name: "m".into(),
            model_ref: serde_json::json!({}),
            dest_dir: "/tmp/d".into(),
            priority: 0,
            state: JobState::Failed,
            error: None,
            error_code: None,
            error_params: ReasonParams::new(),
            created_at_ms: 1,
            updated_at_ms: 1,
            files: vec![f],
            speed_bps: None,
            eta_secs: None,
        };
        j.set_error(error);
        j
    }

    #[test]
    fn codes_and_params_survive_the_database() {
        let dir = tempfile::tempdir().unwrap();
        let mut conn = store::open(&dir.path().join("nano.db")).unwrap();
        let file = ReasonDetail::new("download.http_status", "HTTP 503").with("status", 503);
        let mut job_reason = file.clone().with("rel_path", "a.bin");
        job_reason.message = "a.bin: HTTP 503".into();
        let rec = job(Some(job_reason), Some(file));
        check_record(&rec).unwrap();
        store::insert_job(&mut conn, &rec, 1).unwrap();
        let loaded = store::load_all(&conn).unwrap();
        let back = &loaded[0].0;
        assert_eq!(back.error_code.as_deref(), Some("download.http_status"));
        assert_eq!(back.error_params.get("rel_path").map(String::as_str), Some("a.bin"));
        assert_eq!(back.files[0].error_code, rec.files[0].error_code);
        assert_eq!(back.files[0].error_params, rec.files[0].error_params);
        // Clearing the error clears the code.
        let mut cleared = back.clone();
        cleared.set_error(None);
        store::update_job(&conn, &cleared).unwrap();
        cleared.files[0].set_error(None);
        store::update_file(&conn, &cleared.id, &cleared.files[0]).unwrap();
        let again = &store::load_all(&conn).unwrap()[0].0;
        assert!(again.error_code.is_none() && again.error_params.is_empty() && again.files[0].error_code.is_none());
    }

    #[test]
    fn a_database_without_the_reason_column_is_upgraded() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nano.db");
        {
            let c = rusqlite::Connection::open(&path).unwrap();
            c.execute_batch(
                "CREATE TABLE dl_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                 INSERT INTO dl_meta VALUES ('schema_version', '1');
                 CREATE TABLE dl_jobs (id TEXT PRIMARY KEY, seq INTEGER NOT NULL, name TEXT NOT NULL,
                     model_ref TEXT NOT NULL, dest_dir TEXT NOT NULL, priority INTEGER NOT NULL,
                     state TEXT NOT NULL, error TEXT, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
                 CREATE TABLE dl_files (job_id TEXT NOT NULL REFERENCES dl_jobs(id) ON DELETE CASCADE,
                     idx INTEGER NOT NULL, url TEXT NOT NULL, rel_path TEXT NOT NULL, expected_size INTEGER,
                     expected_sha256 TEXT, total_size INTEGER, bytes_done INTEGER NOT NULL, etag TEXT,
                     last_modified TEXT, state TEXT NOT NULL, needs_auth INTEGER NOT NULL, reused INTEGER NOT NULL,
                     sha256 TEXT, error TEXT, PRIMARY KEY (job_id, idx));
                 INSERT INTO dl_jobs VALUES ('old', 1, 'm', '{}', '/tmp/d', 0, 'failed', 'a.bin: HTTP 404', 1, 1);
                 INSERT INTO dl_files VALUES ('old', 0, 'https://x.invalid/a', 'a.bin', NULL, NULL, NULL, 0,
                     NULL, NULL, 'failed', 0, 0, NULL, 'HTTP 404');",
            )
            .unwrap();
        }
        let conn = store::open(&path).unwrap();
        let rec = &store::load_all(&conn).unwrap()[0].0;
        assert_eq!(rec.error.as_deref(), Some("a.bin: HTTP 404"));
        assert!(rec.error_code.is_none() && rec.files[0].error_code.is_none());
        // Opening twice does not add the column twice.
        drop(conn);
        store::open(&path).unwrap();
        // A corrupt stored reason is an integrity error, not a panic.
        let c = rusqlite::Connection::open(&path).unwrap();
        c.execute("UPDATE dl_jobs SET error_reason = 'not json'", []).unwrap();
        let err = store::load_all(&c).unwrap_err();
        assert_eq!(err.code(), "integrity_failed");
    }

    #[test]
    fn catalog_is_consistent() {
        let mut seen = std::collections::BTreeSet::new();
        for (c, t) in TEMPLATES {
            assert!(seen.insert(*c), "duplicate {c}");
            assert!(c.starts_with("download."), "{c}");
            assert!(!t.is_empty());
        }
        assert!(check("x", "download.unknown_code", &ReasonParams::new()).is_err());
    }
}
