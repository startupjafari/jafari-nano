//! Overlay file, backups and the change journal (`<data_dir>/optimize/`).
//!
//! ```text
//! optimize/overrides.toml            the overlay nano-core loads (file → overlay → env)
//! optimize/journal.jsonl             one hash-chained entry per apply / rollback
//! optimize/history/<seq>-before.toml the overlay as it was before entry <seq>
//! optimize/autotune/…                autotune records (see crate::autotune)
//! ```
//!
//! - Every write of the overlay is atomic (temp file + rename) and validated first with
//!   [`crate::overlay::apply_overlay`].
//! - Journal entries are chained: `hash = sha256(prev_hash ‖ entry-without-hash)`, so an
//!   edited or truncated journal is detected ([`Store::verify`]).
//! - `rollback` restores the overlay saved before the last effective apply (a stack:
//!   repeated rollbacks walk back through history) and is itself journaled.

use crate::overlay::{self, Overlay};
use crate::recommend::{Effect, Recommendation, Status};
use nano_core::{NanoConfig, NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};

pub const GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JournalAction {
    Apply,
    Rollback,
}

/// One changed key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Change {
    pub key: String,
    pub recommendation: String,
    /// Effective value before (config file + overlay + env), `null` if unset.
    pub before: Value,
    pub after: Value,
    pub expected: Vec<Effect>,
    /// Evidence ids and their sources.
    pub evidence: Vec<String>,
    pub status: Status,
    pub quality_gate_passed: Option<bool>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JournalEntry {
    pub seq: u64,
    pub ts_utc: String,
    pub action: JournalAction,
    /// Machine fingerprint the change was decided on.
    pub machine: String,
    pub changes: Vec<Change>,
    pub overlay_before_sha256: Option<String>,
    pub overlay_after_sha256: Option<String>,
    /// History file holding the overlay before this entry (relative to `optimize/`).
    pub backup: Option<String>,
    /// For a rollback: the apply entry it reverts.
    pub reverts: Option<u64>,
    pub note: Option<String>,
    pub prev_hash: String,
    pub hash: String,
}

impl JournalEntry {
    fn compute_hash(&self) -> String {
        let mut e = self.clone();
        e.hash = String::new();
        let body = serde_json::to_string(&e).unwrap_or_default();
        crate::sha256_hex(format!("{}\n{body}", self.prev_hash).as_bytes())
    }
}

/// Result of [`Store::verify`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JournalCheck {
    pub ok: bool,
    pub entries: usize,
    pub problems: Vec<String>,
    /// sha256 of the overlay file now, `None` if absent.
    pub overlay_sha256: Option<String>,
    /// What the journal says the overlay should be.
    pub expected_overlay_sha256: Option<String>,
    /// Apply entries that a rollback would revert, newest last.
    pub rollback_stack: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct Store {
    root: PathBuf,
    overlay: PathBuf,
}

impl Store {
    pub fn new(data_dir: &Path) -> Store {
        let overlay = nano_core::config::overlay_path_for(data_dir);
        let root = overlay.parent().map(Path::to_path_buf).unwrap_or_else(|| data_dir.join("optimize"));
        Store { root, overlay }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn overlay_path(&self) -> &Path {
        &self.overlay
    }

    pub fn journal_path(&self) -> PathBuf {
        self.root.join("journal.jsonl")
    }

    /// Raw text of the overlay, if it exists.
    pub fn read_overlay_raw(&self) -> NanoResult<Option<String>> {
        match std::fs::read_to_string(&self.overlay) {
            Ok(s) => Ok(Some(s)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub fn read_overlay(&self) -> NanoResult<Overlay> {
        self.read_overlay_raw()?.map_or(Ok(Overlay::new()), |s| overlay::parse(&s))
    }

    pub fn journal(&self) -> NanoResult<Vec<JournalEntry>> {
        let raw = match std::fs::read_to_string(self.journal_path()) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        };
        raw.lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty())
            .map(|(i, l)| {
                serde_json::from_str(l).map_err(|e| NanoError::config("<journal>", format!("line {}: {e}", i + 1)))
            })
            .collect()
    }

    /// Check the hash chain, sequence numbers and that the overlay on disk is the one the
    /// journal expects.
    pub fn verify(&self) -> JournalCheck {
        let mut problems = Vec::new();
        let entries = match self.journal() {
            Ok(e) => e,
            Err(e) => {
                return JournalCheck {
                    ok: false,
                    entries: 0,
                    problems: vec![e.to_string()],
                    overlay_sha256: None,
                    expected_overlay_sha256: None,
                    rollback_stack: vec![],
                };
            }
        };
        let mut prev = GENESIS.to_string();
        for (i, e) in entries.iter().enumerate() {
            if e.seq != i as u64 + 1 {
                problems.push(format!("entry {}: seq {} (expected {})", i + 1, e.seq, i + 1));
            }
            if e.prev_hash != prev {
                problems.push(format!("entry {}: prev_hash does not match the previous entry", e.seq));
            }
            if e.hash != e.compute_hash() {
                problems.push(format!("entry {}: hash mismatch (entry was modified)", e.seq));
            }
            prev = e.hash.clone();
        }
        let stack = match rollback_stack(&entries) {
            Ok(s) => s,
            Err(p) => {
                problems.push(p);
                vec![]
            }
        };
        let overlay_sha = self.read_overlay_raw().ok().flatten().map(|s| crate::sha256_hex(s.as_bytes()));
        let expected = entries.last().and_then(|e| e.overlay_after_sha256.clone());
        if !entries.is_empty() && overlay_sha != expected {
            problems.push("overlay file differs from the last journal entry (edited outside `optimize`)".into());
        }
        JournalCheck {
            ok: problems.is_empty(),
            entries: entries.len(),
            problems,
            overlay_sha256: overlay_sha,
            expected_overlay_sha256: expected,
            rollback_stack: stack,
        }
    }

    /// Write `accepted` into the overlay. `config` is the effective config (for "before"
    /// values and validation). Refuses on a broken journal chain.
    pub fn apply(
        &self,
        accepted: &[Recommendation],
        config: &NanoConfig,
        machine: &str,
        note: Option<String>,
    ) -> NanoResult<JournalEntry> {
        if accepted.is_empty() {
            return Err(NanoError::InvalidInput("nothing to apply".into()));
        }
        let _lock = Lock::acquire(&self.root)?;
        let check = self.verify();
        if check.problems.iter().any(|p| !p.starts_with("overlay file differs")) {
            return Err(NanoError::Integrity(format!("journal check failed: {}", check.problems.join("; "))));
        }
        let mut note = note;
        if check.problems.iter().any(|p| p.starts_with("overlay file differs"))
            || (check.entries == 0 && check.overlay_sha256.is_some())
        {
            let msg = "overlay was changed outside `optimize`; its previous content is backed up".to_string();
            note = Some(note.map_or(msg.clone(), |n| format!("{n}; {msg}")));
        }
        let before_raw = self.read_overlay_raw()?;
        let mut ov = before_raw.as_deref().map_or(Ok(Overlay::new()), overlay::parse)?;
        let mut changes = Vec::new();
        for r in accepted {
            let key =
                r.config_key.as_deref().ok_or_else(|| NanoError::InvalidInput(format!("{}: no config key", r.id)))?;
            overlay::set_key(&mut ov, key, overlay::json_to_toml(&r.proposed)?)?;
            changes.push(Change {
                key: key.to_string(),
                recommendation: r.id.clone(),
                before: overlay::config_value(config, key).unwrap_or(Value::Null),
                after: r.proposed.clone(),
                expected: r.expected.clone(),
                evidence: r.evidence.iter().map(|e| format!("{} ({})", e.id, e.source)).collect(),
                status: r.status,
                quality_gate_passed: r.quality_gate.as_ref().map(|g| g.passed),
                warnings: r.warnings.clone(),
            });
        }
        overlay::apply_overlay(config, &ov)?; // validate before touching disk
        let text = overlay::render(&ov)?;
        let entries = self.journal()?;
        let seq = entries.len() as u64 + 1;
        let backup = self.backup(seq, before_raw.as_deref())?;
        atomic_write(&self.overlay, &text)?;
        self.append(JournalEntry {
            seq,
            ts_utc: crate::utc_now(),
            action: JournalAction::Apply,
            machine: machine.to_string(),
            changes,
            overlay_before_sha256: before_raw.as_deref().map(|s| crate::sha256_hex(s.as_bytes())),
            overlay_after_sha256: Some(crate::sha256_hex(text.as_bytes())),
            backup,
            reverts: None,
            note,
            prev_hash: entries.last().map_or(GENESIS.to_string(), |e| e.hash.clone()),
            hash: String::new(),
        })
    }

    /// Restore the overlay as it was before the last effective apply. With `force`, a
    /// hand-edited overlay is replaced too (its content is backed up first).
    pub fn rollback(&self, machine: &str, force: bool) -> NanoResult<JournalEntry> {
        let _lock = Lock::acquire(&self.root)?;
        let check = self.verify();
        let edited = check.problems.iter().any(|p| p.starts_with("overlay file differs"));
        if check.problems.iter().any(|p| !p.starts_with("overlay file differs")) {
            return Err(NanoError::Integrity(format!("journal check failed: {}", check.problems.join("; "))));
        }
        if edited && !force {
            return Err(NanoError::InvalidInput(
                "the overlay was edited after the last apply; `rollback --force` replaces it (a backup is kept)".into(),
            ));
        }
        let entries = self.journal()?;
        let Some(&target) = check.rollback_stack.last() else {
            return Err(NanoError::InvalidInput("nothing to roll back".into()));
        };
        let apply = &entries[(target - 1) as usize];
        let current_raw = self.read_overlay_raw()?;
        let restore: Option<String> = match &apply.backup {
            Some(rel) => Some(std::fs::read_to_string(self.root.join(rel))?),
            None => None,
        };
        if let Some(text) = &restore
            && Some(crate::sha256_hex(text.as_bytes())) != apply.overlay_before_sha256
        {
            return Err(NanoError::Integrity(format!(
                "backup {} does not match the journal",
                apply.backup.clone().unwrap_or_default()
            )));
        }
        let seq = entries.len() as u64 + 1;
        let backup = self.backup(seq, current_raw.as_deref())?;
        match &restore {
            Some(text) => atomic_write(&self.overlay, text)?,
            None => match std::fs::remove_file(&self.overlay) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            },
        }
        let changes = apply
            .changes
            .iter()
            .map(|c| Change {
                key: c.key.clone(),
                recommendation: c.recommendation.clone(),
                before: c.after.clone(),
                after: c.before.clone(),
                expected: vec![],
                evidence: vec![format!("rollback of journal entry {target}")],
                status: c.status,
                quality_gate_passed: None,
                warnings: vec![],
            })
            .collect();
        self.append(JournalEntry {
            seq,
            ts_utc: crate::utc_now(),
            action: JournalAction::Rollback,
            machine: machine.to_string(),
            changes,
            overlay_before_sha256: current_raw.as_deref().map(|s| crate::sha256_hex(s.as_bytes())),
            overlay_after_sha256: restore.as_deref().map(|s| crate::sha256_hex(s.as_bytes())),
            backup,
            reverts: Some(target),
            note: edited.then(|| "forced over a hand-edited overlay (backed up)".to_string()),
            prev_hash: entries.last().map_or(GENESIS.to_string(), |e| e.hash.clone()),
            hash: String::new(),
        })
    }

    fn backup(&self, seq: u64, content: Option<&str>) -> NanoResult<Option<String>> {
        let Some(text) = content else { return Ok(None) };
        let rel = format!("history/{seq:06}-before.toml");
        let path = self.root.join(&rel);
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        atomic_write(&path, text)?;
        Ok(Some(rel))
    }

    fn append(&self, mut entry: JournalEntry) -> NanoResult<JournalEntry> {
        entry.hash = entry.compute_hash();
        std::fs::create_dir_all(&self.root)?;
        let line = serde_json::to_string(&entry).map_err(|e| NanoError::Internal(e.to_string()))?;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(self.journal_path())?;
        f.write_all(format!("{line}\n").as_bytes())?;
        f.sync_all()?;
        Ok(entry)
    }
}

/// Apply entries not yet reverted, oldest first. Errors on an inconsistent history.
fn rollback_stack(entries: &[JournalEntry]) -> Result<Vec<u64>, String> {
    let mut stack = Vec::new();
    for e in entries {
        match e.action {
            JournalAction::Apply => stack.push(e.seq),
            JournalAction::Rollback => {
                let top = stack.pop();
                if top != e.reverts {
                    return Err(format!(
                        "entry {}: reverts {:?} but the last open apply is {:?}",
                        e.seq, e.reverts, top
                    ));
                }
            }
        }
    }
    Ok(stack)
}

fn atomic_write(path: &Path, text: &str) -> NanoResult<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Exclusive lock file `optimize/.lock` holding the owner pid; a lock whose pid is gone
/// (Linux `/proc`) is stale and taken over.
#[derive(Debug)]
struct Lock(PathBuf);

impl Lock {
    fn acquire(root: &Path) -> NanoResult<Lock> {
        std::fs::create_dir_all(root)?;
        let path = root.join(".lock");
        for _ in 0..2 {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut f) => {
                    let _ = write!(f, "{}", std::process::id());
                    return Ok(Lock(path));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let owner = std::fs::read_to_string(&path).ok().and_then(|s| s.trim().parse::<u32>().ok());
                    let alive = owner.is_some_and(|p| Path::new(&format!("/proc/{p}")).exists());
                    if alive || !Path::new("/proc/self").exists() {
                        return Err(NanoError::NotReady(format!(
                            "another `optimize` run holds {} (pid {owner:?}); remove the file if that process is gone",
                            path.display()
                        )));
                    }
                    let _ = std::fs::remove_file(&path);
                }
                Err(e) => return Err(e.into()),
            }
        }
        Err(NanoError::NotReady(format!("cannot take {}", path.display())))
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::apply::tests::rec;
    use crate::recommend::Param;
    use serde_json::json;

    fn store() -> (tempfile::TempDir, Store) {
        let d = tempfile::tempdir().unwrap();
        let s = Store::new(d.path());
        (d, s)
    }

    #[test]
    fn apply_and_rollback_round_trip() {
        let (dir, s) = store();
        let cfg = NanoConfig::default();
        assert!(s.read_overlay_raw().unwrap().is_none());

        let e1 = s
            .apply(&[rec("threads", Param::Threads, "resources.threads", json!(2), json!(3))], &cfg, "fp", None)
            .unwrap();
        assert_eq!(e1.seq, 1);
        assert_eq!(e1.changes[0].before, Value::Null); // threads unset = TD-014 default
        assert!(e1.backup.is_none() && e1.overlay_before_sha256.is_none());
        let after1 = s.read_overlay_raw().unwrap().unwrap();
        // nano-core really loads it.
        let cfg_path = dir.path().join("c.toml");
        std::fs::write(&cfg_path, format!("[engine]\ndata_dir = {:?}\n", dir.path().display().to_string())).unwrap();
        let loaded = NanoConfig::load_with_env(Some(&cfg_path), Vec::<(String, String)>::new()).unwrap();
        assert_eq!(loaded.config.resources.threads, Some(3));

        let cfg2 = loaded.config.clone();
        let e2 = s
            .apply(
                &[rec("no_repack", Param::NoRepack, "inference.no_repack", json!(true), json!(false))],
                &cfg2,
                "fp",
                None,
            )
            .unwrap();
        assert_eq!(e2.changes[0].before, json!(true));
        assert_eq!(e2.backup.as_deref(), Some("history/000002-before.toml"));
        let ov = s.read_overlay().unwrap();
        assert_eq!(overlay::get_key(&ov, "resources.threads"), Some(&toml::Value::Integer(3)));
        assert_eq!(overlay::get_key(&ov, "inference.no_repack"), Some(&toml::Value::Boolean(false)));
        assert_eq!(s.verify().rollback_stack, vec![1, 2]);

        // Rollback 1: back to the overlay after entry 1, byte for byte.
        let r1 = s.rollback("fp", false).unwrap();
        assert_eq!((r1.action, r1.reverts), (JournalAction::Rollback, Some(2)));
        assert_eq!(s.read_overlay_raw().unwrap().unwrap(), after1);
        // Rollback 2: no overlay at all, like before the first apply.
        let r2 = s.rollback("fp", false).unwrap();
        assert_eq!(r2.reverts, Some(1));
        assert!(s.read_overlay_raw().unwrap().is_none());
        assert!(matches!(s.rollback("fp", false), Err(NanoError::InvalidInput(_))));
        let v = s.verify();
        assert!(v.ok, "{:?}", v.problems);
        assert_eq!(v.entries, 4);
        assert!(v.rollback_stack.is_empty());
        assert!(!s.root().join(".lock").exists());
    }

    #[test]
    fn journal_tampering_is_detected_and_blocks_writes() {
        let (_d, s) = store();
        let cfg = NanoConfig::default();
        s.apply(
            &[rec("threads", Param::Threads, "resources.threads", json!(2), json!(3))],
            &cfg,
            "fp",
            Some("n".into()),
        )
        .unwrap();
        s.apply(&[rec("threads", Param::Threads, "resources.threads", json!(3), json!(4))], &cfg, "fp", None).unwrap();
        assert!(s.verify().ok);
        let raw = std::fs::read_to_string(s.journal_path()).unwrap();
        std::fs::write(s.journal_path(), raw.replace("\"after\":3", "\"after\":5")).unwrap();
        let v = s.verify();
        assert!(!v.ok && v.problems.iter().any(|p| p.contains("hash mismatch")), "{:?}", v.problems);
        assert!(matches!(
            s.apply(&[rec("threads", Param::Threads, "resources.threads", json!(4), json!(2))], &cfg, "fp", None),
            Err(NanoError::Integrity(_))
        ));
        assert!(matches!(s.rollback("fp", true), Err(NanoError::Integrity(_))));
        // Dropping a line breaks the chain as well.
        let lines: Vec<&str> = raw.lines().collect();
        std::fs::write(s.journal_path(), format!("{}\n", lines[1])).unwrap();
        assert!(!s.verify().ok);
    }

    #[test]
    fn hand_edited_overlay_needs_force_to_roll_back() {
        let (_d, s) = store();
        let cfg = NanoConfig::default();
        s.apply(&[rec("threads", Param::Threads, "resources.threads", json!(2), json!(3))], &cfg, "fp", None).unwrap();
        std::fs::write(s.overlay_path(), "[resources]\nthreads = 1\n").unwrap();
        let v = s.verify();
        assert!(!v.ok && v.problems[0].contains("edited outside"));
        assert!(matches!(s.rollback("fp", false), Err(NanoError::InvalidInput(_))));
        let r = s.rollback("fp", true).unwrap();
        assert!(r.note.is_some());
        assert_eq!(r.backup.as_deref(), Some("history/000002-before.toml"));
        assert_eq!(
            std::fs::read_to_string(s.root().join("history/000002-before.toml")).unwrap(),
            "[resources]\nthreads = 1\n"
        );
        assert!(s.read_overlay_raw().unwrap().is_none());
        assert!(s.verify().ok);
    }

    #[test]
    fn invalid_overlay_values_are_never_written() {
        let (_d, s) = store();
        let cfg = NanoConfig::default();
        let bad = rec("kv", Param::KvCacheType, "inference.kv_cache_type", json!("f16"), json!("q4_0"));
        assert!(s.apply(&[bad], &cfg, "fp", None).is_err());
        assert!(s.read_overlay_raw().unwrap().is_none());
        assert!(s.journal().unwrap().is_empty());
        assert!(s.apply(&[], &cfg, "fp", None).is_err());
    }

    #[test]
    fn stale_lock_is_taken_over_live_lock_is_not() {
        let (_d, s) = store();
        std::fs::create_dir_all(s.root()).unwrap();
        std::fs::write(s.root().join(".lock"), "999999999").unwrap();
        let cfg = NanoConfig::default();
        let applied =
            s.apply(&[rec("threads", Param::Threads, "resources.threads", json!(2), json!(3))], &cfg, "fp", None);
        if cfg!(target_os = "linux") {
            applied.unwrap();
        } else {
            // Without /proc the owner's liveness is unknown: a lock is never assumed stale.
            assert!(matches!(applied, Err(NanoError::NotReady(_))), "{applied:?}");
        }
        std::fs::write(s.root().join(".lock"), std::process::id().to_string()).unwrap();
        assert!(matches!(s.rollback("fp", false), Err(NanoError::NotReady(_))));
        std::fs::remove_file(s.root().join(".lock")).unwrap();
    }
}
