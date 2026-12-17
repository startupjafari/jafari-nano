//! Provenance: where a model came from and what was done to it.
//!
//! The record is embedded in the `.jng` License Manifest and the model library, and it
//! travels with derived models (a merge has one parent per input), so the licenses of
//! every ancestor stay known. Parsing is bounded: size, depth, node count, file count and
//! license-text size are capped, and any violation is `NanoError::Integrity`.

use crate::identify::Identified;
use crate::matrix::terms;
use crate::verdict::{LicenseId, Operation};
use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};

/// Largest serialized provenance accepted.
pub const MAX_JSON_BYTES: usize = 32 * 1024 * 1024;
/// Deepest lineage accepted (merge of merges of ...).
pub const MAX_DEPTH: usize = 24;
/// Most provenance nodes in one tree.
pub const MAX_NODES: usize = 4096;
/// Most files listed per node.
pub const MAX_FILES: usize = 100_000;
/// Largest license text kept per node.
pub const MAX_LICENSE_TEXT_BYTES: usize = 1024 * 1024;
/// Most operations recorded per node.
pub const MAX_OPERATIONS: usize = 10_000;

/// Where the model came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Source {
    /// A model hub (`huggingface`, `modelscope`, ...).
    Hub { hub: String },
    /// A direct URL.
    Url { url: String },
    /// A local file or directory.
    Local { path: String },
    /// Produced on this machine by Jafari Nano (the operations say how).
    Derived,
}

/// One file of the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRecord {
    pub path: String,
    /// Lowercase hex SHA-256.
    pub sha256: String,
    pub size: u64,
}

/// The license as found at the source.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LicenseRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<LicenseId>,
    /// Display name (identified name, or the raw unknown value).
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spdx: Option<String>,
    /// SHA-256 of the original license text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// The original text, kept verbatim by the caller (the NOTICE and redistribution need it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

impl LicenseRecord {
    /// Build from an identification and (optionally) the original text.
    pub fn from_identified(identified: &Identified, text: Option<String>) -> Self {
        let id = identified.license();
        Self {
            id,
            name: identified.display_name(),
            spdx: id.and_then(|i| terms(i).spdx).map(str::to_string),
            sha256: identified.text_sha256.clone(),
            text,
        }
    }
}

/// One operation applied to produce this model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OperationRecord {
    pub kind: Operation,
    /// Version of the tool that did it (e.g. `jafari-nano 0.1.0`).
    pub tool_version: String,
    /// Parameters as JSON (codec, bits, merge method and weights, ...).
    #[serde(default)]
    pub params_json: serde_json::Value,
    /// Unix seconds.
    pub at: u64,
}

/// Provenance of one model, with its parents.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    pub source: Source,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(default)]
    pub files: Vec<FileRecord>,
    pub license: LicenseRecord,
    #[serde(default)]
    pub parents: Vec<Provenance>,
    #[serde(default)]
    pub operations: Vec<OperationRecord>,
}

impl Provenance {
    /// Serialize to pretty JSON.
    pub fn to_json(&self) -> NanoResult<String> {
        serde_json::to_string_pretty(self).map_err(|e| NanoError::Internal(format!("provenance serialization: {e}")))
    }

    /// Parse and validate. Anything malformed or over a limit is `Integrity`.
    pub fn from_json(bytes: &[u8]) -> NanoResult<Self> {
        if bytes.len() > MAX_JSON_BYTES {
            return Err(NanoError::Integrity(format!("provenance is {} bytes, limit {MAX_JSON_BYTES}", bytes.len())));
        }
        // serde_json's recursion limit (128) bounds the stack before our depth check runs.
        let p: Provenance =
            serde_json::from_slice(bytes).map_err(|e| NanoError::Integrity(format!("provenance JSON: {e}")))?;
        p.validate()?;
        Ok(p)
    }

    /// Check structural limits and hash formats.
    pub fn validate(&self) -> NanoResult<()> {
        let mut nodes = 0usize;
        self.validate_node(1, &mut nodes)
    }

    fn validate_node(&self, depth: usize, nodes: &mut usize) -> NanoResult<()> {
        if depth > MAX_DEPTH {
            return Err(NanoError::Integrity(format!("provenance deeper than {MAX_DEPTH}")));
        }
        *nodes += 1;
        if *nodes > MAX_NODES {
            return Err(NanoError::Integrity(format!("provenance has more than {MAX_NODES} nodes")));
        }
        if self.files.len() > MAX_FILES {
            return Err(NanoError::Integrity(format!("provenance lists more than {MAX_FILES} files")));
        }
        if self.operations.len() > MAX_OPERATIONS {
            return Err(NanoError::Integrity(format!("provenance has more than {MAX_OPERATIONS} operations")));
        }
        for f in &self.files {
            if !is_sha256_hex(&f.sha256) {
                return Err(NanoError::Integrity(format!("file `{}` has a malformed sha256", f.path)));
            }
            if f.path.is_empty() {
                return Err(NanoError::Integrity("file record with an empty path".into()));
            }
        }
        if let Some(h) = &self.license.sha256
            && !is_sha256_hex(h)
        {
            return Err(NanoError::Integrity("license sha256 is malformed".into()));
        }
        if let Some(text) = &self.license.text {
            if text.len() > MAX_LICENSE_TEXT_BYTES {
                return Err(NanoError::Integrity(format!(
                    "license text is {} bytes, limit {MAX_LICENSE_TEXT_BYTES}",
                    text.len()
                )));
            }
            // The stored hash must describe the stored text, or the decision key lies.
            if let Some(h) = &self.license.sha256
                && *h != crate::identify::sha256_hex(text.as_bytes())
            {
                return Err(NanoError::Integrity("license text does not match its sha256".into()));
            }
        }
        for parent in &self.parents {
            parent.validate_node(depth + 1, nodes)?;
        }
        Ok(())
    }

    /// The licenses of this model and all ancestors, each distinct record once (by text
    /// hash, else by id/name). A derived model is bound by every one of them.
    pub fn lineage_licenses(&self) -> Vec<&LicenseRecord> {
        let mut out: Vec<&LicenseRecord> = Vec::new();
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            let l = &node.license;
            let dup = out.iter().any(|o| match (&o.sha256, &l.sha256) {
                (Some(a), Some(b)) => a == b,
                _ => o.id == l.id && o.name == l.name,
            });
            if !dup {
                out.push(l);
            }
            stack.extend(node.parents.iter().rev());
        }
        out
    }
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identify::{LicenseEvidence, identify, sha256_hex};

    const APACHE: &str = include_str!("../tests/fixtures/apache-2.0.txt");

    fn leaf(repo: &str, text: &str, tag: &str) -> Provenance {
        let ident = identify(&LicenseEvidence { tag: Some(tag), text: Some(text), ..Default::default() });
        Provenance {
            source: Source::Hub { hub: "huggingface".into() },
            repo: Some(repo.into()),
            revision: Some("0123abcd".into()),
            files: vec![FileRecord { path: "model.safetensors".into(), sha256: sha256_hex(b"weights"), size: 7 }],
            license: LicenseRecord::from_identified(&ident, Some(text.into())),
            parents: vec![],
            operations: vec![],
        }
    }

    fn merged() -> Provenance {
        let a = leaf("acme/a", APACHE, "apache-2.0");
        let b = leaf("acme/b", "LLAMA 3.1 COMMUNITY LICENSE AGREEMENT", "llama3.1");
        Provenance {
            source: Source::Derived,
            repo: None,
            revision: None,
            files: vec![],
            license: LicenseRecord { id: None, name: "combined".into(), spdx: None, sha256: None, text: None },
            parents: vec![a, b],
            operations: vec![OperationRecord {
                kind: Operation::Merge,
                tool_version: "jafari-nano 0.1.0".into(),
                params_json: serde_json::json!({"method": "slerp", "t": 0.5}),
                at: 1_765_000_000,
            }],
        }
    }

    #[test]
    fn round_trip_json_with_parents_and_operations() {
        let p = merged();
        let json = p.to_json().unwrap();
        let back = Provenance::from_json(json.as_bytes()).unwrap();
        assert_eq!(back, p);
        assert_eq!(back.parents[0].license.id, Some(LicenseId::Apache2));
        assert_eq!(back.parents[0].license.spdx.as_deref(), Some("Apache-2.0"));
        assert_eq!(back.parents[1].license.id, Some(LicenseId::Llama31));
        assert!(json.contains("\"kind\": \"hub\""));
        assert!(json.contains("\"kind\": \"merge\""));
    }

    #[test]
    fn lineage_lists_every_ancestor_license_once() {
        let mut p = merged();
        p.parents.push(leaf("acme/c", APACHE, "apache-2.0"));
        let names: Vec<&str> = p.lineage_licenses().iter().map(|l| l.name.as_str()).collect();
        assert_eq!(names, vec!["combined", "Apache-2.0", "Llama 3.1 Community License"]);
    }

    #[test]
    fn corrupt_input_is_integrity_not_panic() {
        for bad in [&b"{"[..], b"null", b"[]", b"{\"source\":{\"kind\":\"ftp\"}}", &[0xff, 0xfe]] {
            assert!(matches!(Provenance::from_json(bad), Err(NanoError::Integrity(_))));
        }
        let mut p = merged();
        p.parents[0].files[0].sha256 = "XYZ".into();
        assert!(matches!(Provenance::from_json(p.to_json().unwrap().as_bytes()), Err(NanoError::Integrity(_))));
        let mut p = merged();
        p.parents[0].license.text = Some("tampered".into());
        assert!(matches!(p.validate(), Err(NanoError::Integrity(_))));
    }

    #[test]
    fn depth_and_size_limits() {
        let mut p = leaf("x", "t", "mit");
        for _ in 0..MAX_DEPTH {
            p = Provenance { parents: vec![p], ..leaf("x", "t", "mit") };
        }
        assert!(matches!(p.validate(), Err(NanoError::Integrity(_))));
        // A deeply nested document fails in the parser, also as Integrity.
        let deep = format!("{}{}", "[".repeat(10_000), "]".repeat(10_000));
        assert!(matches!(Provenance::from_json(deep.as_bytes()), Err(NanoError::Integrity(_))));
        let huge = vec![b' '; MAX_JSON_BYTES + 1];
        assert!(matches!(Provenance::from_json(&huge), Err(NanoError::Integrity(_))));
        let mut p = leaf("x", "t", "mit");
        p.license.text = Some("a".repeat(MAX_LICENSE_TEXT_BYTES + 1));
        p.license.sha256 = None;
        assert!(matches!(p.validate(), Err(NanoError::Integrity(_))));
    }
}
