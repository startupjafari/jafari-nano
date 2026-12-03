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
    /// Trap set of the Algorithmic Engine (`datasets/algo/traps.jsonl`): only a correct
    /// answer or a structural refusal (NotApplicable) passes (Phase 3).
    Traps,
}

impl Split {
    pub fn as_str(self) -> &'static str {
        match self {
            Split::Dev => "dev",
            Split::Test => "test",
            Split::Traps => "traps",
        }
    }
}

impl std::str::FromStr for Split {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "dev" => Ok(Split::Dev),
            "test" => Ok(Split::Test),
            "traps" => Ok(Split::Traps),
            other => Err(format!("unknown split `{other}` (dev|test|traps)")),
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
    /// Every sub-check passes (e.g. required facts + length + language). Sub-checks that
    /// need a reference (`exact`, `numeric`, `json_equal`, `choice`) use the task's `expected`.
    AllOf { checks: Vec<Check> },
    /// At least one sub-check passes (alternative acceptable answer shapes).
    AnyOf { checks: Vec<Check> },
    /// None of the values occurs in the answer (same matching as `contains_*`): forbidden
    /// content such as an unconfirmed number or an untranslated source word.
    NotContains { values: Vec<String> },
    /// Answer length within `[min, max]` (inclusive; either bound optional).
    Length {
        unit: LengthUnit,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max: Option<u32>,
    },
    /// The answer is written in `lang` (share of Cyrillic among letters, see checker).
    Lang { lang: Language },
    /// Python code in the answer passes the `tests` (assert statements) when run in a
    /// sandbox (bubblewrap: no network, read-only system, no home; time and memory limits).
    CodeTests {
        tests: String,
        #[serde(default = "default_code_timeout", skip_serializing_if = "is_default_code_timeout")]
        timeout_s: f64,
    },
}

/// Unit of a [`Check::Length`] bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LengthUnit {
    /// Whitespace-separated tokens containing at least one letter or digit.
    Words,
    /// Unicode scalar values of the cleaned answer.
    Chars,
    /// Sentences: runs ending with `.`, `!`, `?` or `…` (a trailing run without one counts).
    Sentences,
    /// Non-empty lines.
    Lines,
}

impl LengthUnit {
    pub fn as_str(self) -> &'static str {
        match self {
            LengthUnit::Words => "words",
            LengthUnit::Chars => "chars",
            LengthUnit::Sentences => "sentences",
            LengthUnit::Lines => "lines",
        }
    }
}

pub const DEFAULT_CODE_TIMEOUT_S: f64 = 10.0;

fn default_code_timeout() -> f64 {
    DEFAULT_CODE_TIMEOUT_S
}

fn is_default_code_timeout(t: &f64) -> bool {
    *t == DEFAULT_CODE_TIMEOUT_S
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
            Check::AllOf { .. } => "all_of",
            Check::AnyOf { .. } => "any_of",
            Check::NotContains { .. } => "not_contains",
            Check::Length { .. } => "length",
            Check::Lang { .. } => "lang",
            Check::CodeTests { .. } => "code_tests",
        }
    }

    /// This check and all nested sub-checks (pre-order).
    pub fn flatten(&self) -> Vec<&Check> {
        let mut out = vec![self];
        if let Check::AllOf { checks } | Check::AnyOf { checks } = self {
            for c in checks {
                out.extend(c.flatten());
            }
        }
        out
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
    /// Knowledge collection the task is about, as a path under `datasets/` (e.g.
    /// `knowledge/corpus`). B-0 inserts the first N KB of it when `context` is empty
    /// (BENCHMARK_PLAN §7); the Nano pipeline searches it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collection: Option<String>,
    /// Documents of the collection that contain the answer (file names).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<String>,
    /// Reference answer for the LLM judge when `expected` is not a natural-language answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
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

    /// Reference answer for the judge: `reference`, else `expected`.
    pub fn reference_answer(&self) -> &str {
        self.reference.as_deref().unwrap_or(&self.expected)
    }

    /// True when the task needs the knowledge collection and carries no context of its own.
    pub fn needs_collection(&self) -> bool {
        self.collection.is_some() && self.context.as_deref().is_none_or(|c| c.trim().is_empty())
    }

    /// The B-0 prompt: [`Task::prompt`], or for a collection task without context the naive
    /// collection context (see [`naive_contexts`]), a blank line, then the input.
    pub fn prompt_with(&self, naive: &NaiveContexts) -> String {
        if self.needs_collection()
            && let Some(ctx) = self.collection.as_ref().and_then(|c| naive.get(c))
        {
            return format!("{ctx}\n\n{}", self.input);
        }
        self.prompt()
    }
}

/// Naive B-0 context per collection name.
pub type NaiveContexts = std::collections::BTreeMap<String, String>;

/// Build the naive context of every collection that `tasks` need (collections are paths
/// relative to `root`, normally `datasets/`).
pub fn naive_contexts(tasks: &[Task], root: &Path, max_bytes: usize) -> Result<NaiveContexts, String> {
    let mut m = NaiveContexts::new();
    for t in tasks.iter().filter(|t| t.needs_collection()) {
        let Some(c) = t.collection.as_deref() else { continue };
        if !m.contains_key(c) {
            m.insert(c.to_string(), naive_collection_context(&root.join(c), max_bytes)?);
        }
    }
    Ok(m)
}

/// Naive B-0 context for collection tasks (BENCHMARK_PLAN §7): the files of the collection
/// in name order, each headed by `### <file name>`, concatenated and cut to the first
/// `max_bytes` (at a char boundary). No retrieval, no cleaning.
pub fn naive_collection_context(dir: &Path, max_bytes: usize) -> Result<String, String> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    let mut out = String::new();
    for f in files {
        let body = std::fs::read_to_string(&f).map_err(|e| format!("{}: {e}", f.display()))?;
        let name = f.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        out.push_str(&format!("### {name}\n{}\n\n", body.trim()));
        if out.len() >= max_bytes {
            break;
        }
    }
    if out.len() > max_bytes {
        let mut cut = max_bytes;
        while !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
    }
    Ok(out.trim_end().to_string())
}

/// File name of the frozen-split manifest (R-06).
pub const MANIFEST_NAME: &str = "MANIFEST.sha256";

/// `sha256sum`-compatible manifest (`<hex>  <name>` per line, sorted by name) of every
/// `*.jsonl` file directly inside `dir`. `sha256sum -c MANIFEST.sha256` run in `dir`
/// verifies it without nano-bench.
pub fn manifest(dir: &Path) -> Result<String, String> {
    let mut out = String::new();
    for (name, path) in jsonl_in(dir)? {
        let h = crate::llama::sha256_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        out.push_str(&format!("{h}  {name}\n"));
    }
    if out.is_empty() {
        return Err(format!("{}: no *.jsonl files", dir.display()));
    }
    Ok(out)
}

fn jsonl_in(dir: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    let mut v: Vec<(String, PathBuf)> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x == "jsonl"))
        .map(|p| (p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(), p))
        .collect();
    v.sort();
    Ok(v)
}

/// Result of comparing a directory with its manifest.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ManifestCheck {
    pub ok: Vec<String>,
    /// Listed files whose hash differs (tampering or an unrecorded regeneration).
    pub changed: Vec<String>,
    /// Listed files that are gone.
    pub missing: Vec<String>,
    /// `*.jsonl` files present but not listed.
    pub extra: Vec<String>,
}

impl ManifestCheck {
    pub fn passed(&self) -> bool {
        self.changed.is_empty() && self.missing.is_empty() && self.extra.is_empty() && !self.ok.is_empty()
    }
}

/// Compare `dir` with `dir/MANIFEST.sha256`.
pub fn verify_manifest(dir: &Path) -> Result<ManifestCheck, String> {
    let mpath = dir.join(MANIFEST_NAME);
    let text = std::fs::read_to_string(&mpath).map_err(|e| format!("{}: {e}", mpath.display()))?;
    let mut listed = BTreeMap::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let (hash, name) = line
            .split_once("  ")
            .ok_or_else(|| format!("{}:{}: expected `<sha256>  <file>`", mpath.display(), n + 1))?;
        listed.insert(name.trim().to_string(), hash.trim().to_lowercase());
    }
    let mut r = ManifestCheck::default();
    let present: BTreeMap<String, PathBuf> = jsonl_in(dir)?.into_iter().collect();
    for (name, hash) in &listed {
        match present.get(name) {
            None => r.missing.push(name.clone()),
            Some(p) => {
                let h = crate::llama::sha256_file(p).map_err(|e| format!("{}: {e}", p.display()))?;
                if &h == hash { r.ok.push(name.clone()) } else { r.changed.push(name.clone()) }
            }
        }
    }
    r.extra = present.keys().filter(|n| !listed.contains_key(*n)).cloned().collect();
    Ok(r)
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
    /// Keep at most N tasks per class: languages are taken round-robin (first tasks of each
    /// language in file order), so a limited run stays RU/EN balanced.
    pub limit_per_class: Option<usize>,
    pub ids: Vec<String>,
}

impl Filter {
    pub fn apply(&self, tasks: &[Task]) -> Vec<Task> {
        let matched: Vec<usize> = (0..tasks.len())
            .filter(|&i| {
                let t = &tasks[i];
                (self.splits.is_empty() || self.splits.contains(&t.split))
                    && (self.classes.is_empty() || self.classes.contains(&t.class))
                    && (self.langs.is_empty() || self.langs.contains(&t.lang))
                    && (self.ids.is_empty() || self.ids.iter().any(|x| x == &t.id))
            })
            .collect();
        let Some(limit) = self.limit_per_class else {
            return matched.into_iter().map(|i| tasks[i].clone()).collect();
        };
        // class → language → indexes in file order
        let mut groups: BTreeMap<TaskClass, BTreeMap<String, std::collections::VecDeque<usize>>> = BTreeMap::new();
        for &i in &matched {
            let lang = serde_json::to_string(&tasks[i].lang).unwrap_or_default();
            groups.entry(tasks[i].class).or_default().entry(lang).or_default().push_back(i);
        }
        let mut keep = std::collections::BTreeSet::new();
        for by_lang in groups.values_mut() {
            let mut taken = 0;
            while taken < limit && by_lang.values().any(|q| !q.is_empty()) {
                for q in by_lang.values_mut() {
                    if taken < limit
                        && let Some(i) = q.pop_front()
                    {
                        keep.insert(i);
                        taken += 1;
                    }
                }
            }
        }
        matched.into_iter().filter(|i| keep.contains(i)).map(|i| tasks[i].clone()).collect()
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

/// Parameter sanity of one (sub-)check.
fn check_params(c: &Check, t: &Task) -> Result<(), String> {
    match c {
        Check::Choice { options } if options.len() < 2 => Err("choice needs ≥ 2 options".into()),
        Check::ContainsAll { values } | Check::ContainsAny { values } | Check::NotContains { values }
            if values.is_empty() || values.iter().any(|v| v.trim().is_empty()) =>
        {
            Err(format!("{} needs non-empty values", c.type_name()))
        }
        Check::Regex { pattern } => regex::Regex::new(pattern).map(|_| ()).map_err(|e| format!("bad regex: {e}")),
        Check::Numeric { tolerance } if !tolerance.is_finite() || *tolerance < 0.0 => {
            Err("tolerance must be finite and ≥ 0".into())
        }
        Check::JsonEqual { .. } if serde_json::from_str::<serde_json::Value>(&t.expected).is_err() => {
            Err("expected is not valid JSON".into())
        }
        Check::AllOf { checks } | Check::AnyOf { checks } if checks.is_empty() => {
            Err(format!("{} needs ≥ 1 sub-check", c.type_name()))
        }
        Check::AllOf { checks } | Check::AnyOf { checks }
            if checks.iter().any(|s| matches!(s, Check::NotApplicable {})) =>
        {
            Err("not_applicable cannot be nested".into())
        }
        Check::Length { min, max, .. } => match (min, max) {
            (None, None) => Err("length needs min or max".into()),
            (Some(a), Some(b)) if a > b => Err(format!("length min {a} > max {b}")),
            _ => Ok(()),
        },
        Check::Lang { lang } if !matches!(lang, Language::Ru | Language::En) => Err("lang must be ru or en".into()),
        Check::CodeTests { tests, timeout_s } => {
            if tests.trim().is_empty() {
                Err("code_tests needs tests".into())
            } else if !timeout_s.is_finite() || *timeout_s <= 0.0 || *timeout_s > 120.0 {
                Err("code_tests timeout_s must be in (0, 120]".into())
            } else {
                Ok(())
            }
        }
        _ => Ok(()),
    }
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
        for c in t.check.flatten() {
            if let Err(e) = check_params(c, t) {
                r.errors.push(format!("{}: {e}", t.id));
            }
        }
        if !matches!(t.check, Check::NotApplicable {}) {
            let v = checker::check(t, &Answer::Text(&t.expected));
            if v.ungraded {
                r.warnings.push(format!("{}: self-check not run: {}", t.id, v.detail));
            } else if !v.pass {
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
            r#"{"type":"all_of","checks":[{"type":"contains_any","values":["a"]},{"type":"length","unit":"words","max":5}]}"#,
            r#"{"type":"any_of","checks":[{"type":"numeric","tolerance":0}]}"#,
            r#"{"type":"not_contains","values":["x"]}"#,
            r#"{"type":"length","unit":"sentences","min":1,"max":2}"#,
            r#"{"type":"lang","lang":"en"}"#,
            r#"{"type":"code_tests","tests":"assert f() == 1"}"#,
            r#"{"type":"code_tests","tests":"assert f() == 1","timeout_s":3.0}"#,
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
    fn traps_split_and_optional_fields() {
        let line = LINE.replace(r#""split":"dev""#, r#""split":"traps""#).replace(
            r#""tags":[]"#,
            r#""tags":[],"collection":"knowledge/corpus","sources":["ru_otpusk.md"],"reference":"4""#,
        );
        let t: Task = serde_json::from_str(&line).unwrap();
        assert_eq!(t.split, Split::Traps);
        assert_eq!("traps".parse::<Split>().unwrap(), Split::Traps);
        assert_eq!(t.collection.as_deref(), Some("knowledge/corpus"));
        assert!(t.needs_collection());
        assert_eq!(t.reference_answer(), "4");
        // Optional fields are not written when empty, so v1 lines stay byte-identical.
        let plain: Task = serde_json::from_str(LINE).unwrap();
        let back = serde_json::to_string(&plain).unwrap();
        assert!(!back.contains("collection") && !back.contains("reference"), "{back}");
    }

    #[test]
    fn nested_params_are_validated() {
        let bad = LINE.replace(
            r#"{"type":"numeric","tolerance":0}"#,
            r#"{"type":"all_of","checks":[{"type":"numeric","tolerance":0},{"type":"length","unit":"words","min":5,"max":2}]}"#,
        );
        let t: Task = serde_json::from_str(&bad).unwrap();
        let r = validate(&Dataset { tasks: vec![t], ..Default::default() });
        assert!(r.errors.iter().any(|e| e.contains("min 5 > max 2")), "{:?}", r.errors);
    }

    #[test]
    fn manifest_detects_changes_missing_and_extra_files() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("a.jsonl"), "{}\n").unwrap();
        std::fs::write(d.path().join("b.jsonl"), "{}\n").unwrap();
        let m = manifest(d.path()).unwrap();
        assert_eq!(m.lines().count(), 2);
        assert!(m.lines().next().unwrap().ends_with("  a.jsonl"));
        std::fs::write(d.path().join(MANIFEST_NAME), &m).unwrap();
        assert!(verify_manifest(d.path()).unwrap().passed());
        std::fs::write(d.path().join("a.jsonl"), "{\"x\":1}\n").unwrap();
        std::fs::remove_file(d.path().join("b.jsonl")).unwrap();
        std::fs::write(d.path().join("c.jsonl"), "{}\n").unwrap();
        let r = verify_manifest(d.path()).unwrap();
        assert!(!r.passed());
        assert_eq!(
            (r.changed, r.missing, r.extra),
            (vec!["a.jsonl".into()], vec!["b.jsonl".into()], vec!["c.jsonl".into()])
        );
    }

    #[test]
    fn limit_per_class_alternates_languages() {
        let mk = |id: &str, lang: &str| -> Task {
            serde_json::from_value(serde_json::json!({"id": id, "suite": "s", "split": "dev", "class": "arith",
                "lang": lang, "input": "1+1", "expected": "2", "check": {"type": "numeric"}}))
            .unwrap()
        };
        let tasks = vec![mk("a", "ru"), mk("b", "ru"), mk("c", "ru"), mk("d", "en"), mk("e", "en")];
        let f = Filter { limit_per_class: Some(3), ..Default::default() };
        let ids: Vec<String> = f.apply(&tasks).into_iter().map(|t| t.id).collect();
        // Languages in name order (en, ru), one task each per round: 2 EN + 1 RU.
        assert_eq!(ids, ["a", "d", "e"]);
    }

    #[test]
    fn naive_context_is_cut_at_a_char_boundary() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("b.md"), "второй").unwrap();
        std::fs::write(dir.path().join("a.md"), "первый документ").unwrap();
        let all = naive_collection_context(dir.path(), 10_000).unwrap();
        assert!(all.starts_with("### a.md\nпервый документ") && all.contains("### b.md\nвторой"), "{all}");
        let cut = naive_collection_context(dir.path(), 15).unwrap();
        assert!(cut.len() <= 15 && cut.starts_with("### a.md"), "{cut}");
    }

    #[test]
    fn validate_catches_inconsistent_expected() {
        let mut t: Task = serde_json::from_str(LINE).unwrap();
        t.expected = "five".into();
        let r = validate(&Dataset { tasks: vec![t], ..Default::default() });
        assert_eq!(r.errors.len(), 1, "{:?}", r.errors);
    }
}
