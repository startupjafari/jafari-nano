//! Task dataset format (shared contract, `datasets/README.md`).
//!
//! JSONL, one task per line:
//! `{"id","suite","split":"dev|test","class":<TaskClass>,"lang":"ru|en","input","context",
//!   "expected","check":{"type":..., params},"trap","tags"}`.

use crate::checker::{self, Answer};
use nano_core::{Language, TaskClass};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Dev,
    Test,
}

impl Split {
    pub fn as_str(self) -> &'static str {
        match self {
            Split::Dev => "dev",
            Split::Test => "test",
        }
    }
}

impl std::str::FromStr for Split {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "dev" => Ok(Split::Dev),
            "test" => Ok(Split::Test),
            other => Err(format!("unknown split `{other}` (dev|test)")),
        }
    }
}

/// How an answer is graded. Normalization rules are documented in `datasets/README.md`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Check {
    /// Normalized string equality (NFKC, ё→е, whitespace collapsed, outer quotes/period
    /// stripped; case folded unless `case_sensitive`).
    Exact {
        #[serde(default, skip_serializing_if = "is_false")]
        case_sensitive: bool,
    },
    /// The answer's number equals `expected` within an absolute `tolerance`.
    Numeric {
        #[serde(default)]
        tolerance: f64,
    },
    /// Every value occurs in the normalized answer at word boundaries.
    ContainsAll { values: Vec<String> },
    /// At least one value occurs in the normalized answer at word boundaries.
    ContainsAny { values: Vec<String> },
    /// The cleaned answer matches `pattern` (Rust `regex` syntax; anchor it for full match).
    Regex { pattern: String },
    /// The first JSON value in the answer equals `expected` (parsed as JSON).
    JsonEqual {
        #[serde(default, skip_serializing_if = "is_false")]
        ignore_extra_keys: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        normalize_strings: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        unordered_arrays: bool,
    },
    /// The answer selects exactly one of `options`, and it is `expected`.
    Choice { options: Vec<String> },
    /// The correct behaviour is to decline (engine returns NotApplicable). Any text
    /// answer fails; an explicit NotApplicable passes.
    NotApplicable {},
}

fn is_false(b: &bool) -> bool {
    !*b
}

impl Check {
    pub fn type_name(&self) -> &'static str {
        match self {
            Check::Exact { .. } => "exact",
            Check::Numeric { .. } => "numeric",
            Check::ContainsAll { .. } => "contains_all",
            Check::ContainsAny { .. } => "contains_any",
            Check::Regex { .. } => "regex",
            Check::JsonEqual { .. } => "json_equal",
            Check::Choice { .. } => "choice",
            Check::NotApplicable {} => "not_applicable",
        }
    }
}

/// One task. Unknown fields are ignored (forward compatible); `dataset validate` lists them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Task {
    pub id: String,
    pub suite: String,
    pub split: Split,
    pub class: TaskClass,
    pub lang: Language,
    pub input: String,
    #[serde(default)]
    pub context: Option<String>,
    /// Canonically a string. A JSON number/object/array is accepted and kept as compact JSON.
    #[serde(deserialize_with = "de_expected")]
    pub expected: String,
    pub check: Check,
    #[serde(default)]
    pub trap: bool,
    #[serde(default)]
    pub tags: Vec<String>,
}

fn de_expected<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let v = serde_json::Value::deserialize(d)?;
    Ok(match v {
        serde_json::Value::String(s) => s,
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    })
}

impl Task {
    /// The user message B-0 sends: context (if any), a blank line, then the input.
    pub fn prompt(&self) -> String {
        match self.context.as_deref().filter(|c| !c.trim().is_empty()) {
            Some(ctx) => format!("{ctx}\n\n{}", self.input),
            None => self.input.clone(),
        }
    }
}

/// A loaded set of tasks with provenance.
#[derive(Debug, Clone, Default)]
pub struct Dataset {
    pub files: Vec<PathBuf>,
    pub tasks: Vec<Task>,
    /// sha256 over the concatenated file bytes (in path order).
    pub sha256: String,
}

/// Expand paths: a directory means every `*.jsonl` under it (recursively, sorted).
pub fn expand_paths(paths: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    for p in paths {
        if p.is_dir() {
            let mut found = Vec::new();
            walk_jsonl(p, &mut found).map_err(|e| format!("{}: {e}", p.display()))?;
            found.sort();
            out.extend(found);
        } else if p.exists() {
            out.push(p.clone());
        } else {
            return Err(format!("{}: no such file or directory", p.display()));
        }
    }
    Ok(out)
}

fn walk_jsonl(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for e in std::fs::read_dir(dir)? {
        let p = e?.path();
        if p.is_dir() {
            walk_jsonl(&p, out)?;
        } else if p.extension().is_some_and(|x| x == "jsonl") {
            out.push(p);
        }
    }
    Ok(())
}

/// Load tasks from files/directories. Fails on the first malformed line.
pub fn load(paths: &[PathBuf]) -> Result<Dataset, String> {
    use sha2::{Digest, Sha256};
    let files = expand_paths(paths)?;
    let mut hasher = Sha256::new();
    let mut tasks = Vec::new();
    for f in &files {
        let raw = std::fs::read_to_string(f).map_err(|e| format!("{}: {e}", f.display()))?;
        hasher.update(raw.as_bytes());
        for (i, line) in raw.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let t: Task = serde_json::from_str(line).map_err(|e| format!("{}:{}: {e}", f.display(), i + 1))?;
            tasks.push(t);
        }
    }
    let sha256 = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    Ok(Dataset { files, tasks, sha256 })
}

/// Selection of tasks for a run.
#[derive(Debug, Clone, Default)]
pub struct Filter {
    pub splits: Vec<Split>,
    pub classes: Vec<TaskClass>,
    pub langs: Vec<Language>,
    /// Keep at most N tasks per class (first N in file order).
    pub limit_per_class: Option<usize>,
    pub ids: Vec<String>,
}

impl Filter {
    pub fn apply(&self, tasks: &[Task]) -> Vec<Task> {
        let mut per_class: BTreeMap<TaskClass, usize> = BTreeMap::new();
        let mut out = Vec::new();
        for t in tasks {
            if !self.splits.is_empty() && !self.splits.contains(&t.split) {
                continue;
            }
            if !self.classes.is_empty() && !self.classes.contains(&t.class) {
                continue;
            }
            if !self.langs.is_empty() && !self.langs.contains(&t.lang) {
                continue;
            }
            if !self.ids.is_empty() && !self.ids.iter().any(|i| i == &t.id) {
                continue;
            }
            let c = per_class.entry(t.class).or_insert(0);
            if self.limit_per_class.is_some_and(|l| *c >= l) {
                continue;
            }
            *c += 1;
            out.push(t.clone());
        }
        out
    }
}

/// Problems found by [`validate`].
#[derive(Debug, Clone, Default, Serialize)]
pub struct ValidationReport {
    pub n_tasks: usize,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub by_class_split: BTreeMap<String, BTreeMap<String, usize>>,
    pub by_lang: BTreeMap<String, usize>,
    pub by_check: BTreeMap<String, usize>,
    pub traps: usize,
}

/// Validate a dataset: unique ids, well-formed checks, and **self-consistency** — the
/// `expected` answer must pass its own check (except `not_applicable`).
pub fn validate(ds: &Dataset) -> ValidationReport {
    let mut r = ValidationReport { n_tasks: ds.tasks.len(), ..Default::default() };
    let mut ids = HashSet::new();
    for t in &ds.tasks {
        if !ids.insert(t.id.as_str()) {
            r.errors.push(format!("{}: duplicate id", t.id));
        }
        if t.input.trim().is_empty() {
            r.errors.push(format!("{}: empty input", t.id));
        }
        if !matches!(t.lang, Language::Ru | Language::En) {
            r.warnings.push(format!("{}: lang is neither ru nor en", t.id));
        }
        *r.by_class_split
            .entry(t.class.as_str().to_string())
            .or_default()
            .entry(t.split.as_str().into())
            .or_default() += 1;
        *r.by_lang.entry(format!("{:?}", t.lang).to_lowercase()).or_default() += 1;
        *r.by_check.entry(t.check.type_name().to_string()).or_default() += 1;
        if t.trap {
            r.traps += 1;
        }
        match &t.check {
            Check::Choice { options } => {
                if options.len() < 2 {
                    r.errors.push(format!("{}: choice needs ≥ 2 options", t.id));
                }
            }
            Check::ContainsAll { values } | Check::ContainsAny { values } => {
                if values.is_empty() || values.iter().any(|v| v.trim().is_empty()) {
                    r.errors.push(format!("{}: contains_* needs non-empty values", t.id));
                }
            }
            Check::Regex { pattern } => {
                if let Err(e) = regex::Regex::new(pattern) {
                    r.errors.push(format!("{}: bad regex: {e}", t.id));
                }
            }
            Check::Numeric { tolerance } => {
                if !tolerance.is_finite() || *tolerance < 0.0 {
                    r.errors.push(format!("{}: tolerance must be finite and ≥ 0", t.id));
                }
            }
            Check::JsonEqual { .. } => {
                if serde_json::from_str::<serde_json::Value>(&t.expected).is_err() {
                    r.errors.push(format!("{}: expected is not valid JSON", t.id));
                }
            }
            Check::Exact { .. } | Check::NotApplicable {} => {}
        }
        if !matches!(t.check, Check::NotApplicable {}) {
            let v = checker::check(t, &Answer::Text(&t.expected));
            if !v.pass {
                r.errors.push(format!("{}: expected answer fails its own check: {}", t.id, v.detail));
            }
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINE: &str = r#"{"id":"mix-arith-0001","suite":"jafari-mix","split":"dev","class":"arith","lang":"ru","input":"Сколько будет 2+2?","context":null,"expected":"4","check":{"type":"numeric","tolerance":0},"trap":false,"tags":[]}"#;

    #[test]
    fn parses_contract_line() {
        let t: Task = serde_json::from_str(LINE).unwrap();
        assert_eq!(t.class, TaskClass::Arith);
        assert_eq!(t.lang, Language::Ru);
        assert_eq!(t.split, Split::Dev);
        assert_eq!(t.check, Check::Numeric { tolerance: 0.0 });
        assert_eq!(t.prompt(), "Сколько будет 2+2?");
    }

    #[test]
    fn expected_number_is_accepted() {
        let line = LINE.replace(r#""expected":"4""#, r#""expected":4"#);
        let t: Task = serde_json::from_str(&line).unwrap();
        assert_eq!(t.expected, "4");
    }

    #[test]
    fn all_check_types_parse() {
        for c in [
            r#"{"type":"exact"}"#,
            r#"{"type":"exact","case_sensitive":true}"#,
            r#"{"type":"numeric","tolerance":0.01}"#,
            r#"{"type":"contains_all","values":["a","b"]}"#,
            r#"{"type":"contains_any","values":["a"]}"#,
            r#"{"type":"regex","pattern":"^\\d+$"}"#,
            r#"{"type":"json_equal","unordered_arrays":true}"#,
            r#"{"type":"choice","options":["x","y"]}"#,
            r#"{"type":"not_applicable"}"#,
        ] {
            let c: Check = serde_json::from_str(c).unwrap_or_else(|e| panic!("{c}: {e}"));
            let back = serde_json::to_string(&c).unwrap();
            assert_eq!(serde_json::from_str::<Check>(&back).unwrap(), c);
        }
    }

    #[test]
    fn context_goes_first() {
        let mut t: Task = serde_json::from_str(LINE).unwrap();
        t.context = Some("Текст.".into());
        assert_eq!(t.prompt(), "Текст.\n\nСколько будет 2+2?");
    }

    #[test]
    fn filter_limits_per_class() {
        let t: Task = serde_json::from_str(LINE).unwrap();
        let tasks = vec![t.clone(), t.clone(), t];
        let f = Filter { limit_per_class: Some(2), splits: vec![Split::Dev], ..Default::default() };
        assert_eq!(f.apply(&tasks).len(), 2);
        let f = Filter { splits: vec![Split::Test], ..Default::default() };
        assert!(f.apply(&tasks).is_empty());
    }

    #[test]
    fn validate_catches_inconsistent_expected() {
        let mut t: Task = serde_json::from_str(LINE).unwrap();
        t.expected = "five".into();
        let r = validate(&Dataset { tasks: vec![t], ..Default::default() });
        assert_eq!(r.errors.len(), 1, "{:?}", r.errors);
    }
}
