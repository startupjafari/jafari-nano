//! Stage 1: may this model be optimized here? (ТЗ-3 §5, §9)
//!
//! Local optimization performs three operations of the license matrix: `Quantize`,
//! `ModifyWeights` and `CreateDerivative`, in the personal, non-distributing context.
//! `Forbidden` stops the run; `RequiresConfirmation` stops it unless the caller passes a
//! stored [`Acceptance`] for that license and operation (the user said yes before) — the
//! pipeline never answers a license question on the user's behalf.

use nano_core::{NanoError, NanoResult};
use nano_license::{
    Acceptance, Condition, FileRecord, Identified, LicenseEvidence, LicenseRecord, Operation, OperationRecord,
    Provenance, Source, UseContext, Verdict, check, identify,
};
use serde::Serialize;
use std::path::Path;

/// The operations local optimization performs.
pub const OPERATIONS: [Operation; 3] = [Operation::Quantize, Operation::ModifyWeights, Operation::CreateDerivative];

const MAX_LICENSE_BYTES: u64 = 1 << 20;

#[derive(Debug, Clone, Serialize)]
pub struct LicenseOutcome {
    pub license: String,
    pub spdx: Option<String>,
    pub license_hash: String,
    pub verdicts: Vec<(Operation, Verdict)>,
    /// Conditions that travel with the derived model (NOTICE, attribution, …).
    pub conditions: Vec<String>,
    #[serde(skip)]
    pub identified: Option<Identified>,
    #[serde(skip)]
    pub text: Option<String>,
}

/// `license:` from the model card's YAML front matter.
pub fn card_license(readme: &str) -> Option<String> {
    let body = readme.strip_prefix("---")?;
    let end = body.find("\n---")?;
    body[..end].lines().find_map(|l| l.strip_prefix("license:")).map(|v| v.trim().trim_matches('"').to_string())
}

fn read_text(dir: &Path, name: &str) -> NanoResult<Option<String>> {
    let p = dir.join(name);
    if !p.is_file() {
        return Ok(None);
    }
    let len = std::fs::metadata(&p)?.len();
    if len > MAX_LICENSE_BYTES {
        return Err(NanoError::ResourceExhausted(format!("{}: {len} bytes", p.display())));
    }
    Ok(Some(String::from_utf8_lossy(&std::fs::read(&p)?).into_owned()))
}

/// Identify the license of a model directory and check the three operations.
pub fn check_model(dir: &Path, acceptances: &[Acceptance]) -> NanoResult<LicenseOutcome> {
    let text = ["LICENSE", "LICENSE.md", "LICENSE.txt", "LICENCE"]
        .iter()
        .find_map(|n| read_text(dir, n).transpose())
        .transpose()?;
    let card = read_text(dir, "README.md")?;
    let tag = card.as_deref().and_then(card_license);
    let identified = identify(&LicenseEvidence { tag: tag.as_deref(), text: text.as_deref(), ..Default::default() });
    let hash = identified.license_hash().unwrap_or_else(|| format!("model:{}", dir.display()));
    let mut verdicts = Vec::new();
    let mut conditions: Vec<String> = Vec::new();
    for op in OPERATIONS {
        let v = check(&identified, op, UseContext::PERSONAL, &hash, acceptances);
        for c in v.conditions() {
            let d = describe(c);
            if !conditions.contains(&d) {
                conditions.push(d);
            }
        }
        verdicts.push((op, v));
    }
    let record = LicenseRecord::from_identified(&identified, None);
    Ok(LicenseOutcome {
        license: record.name,
        spdx: record.spdx,
        license_hash: hash,
        verdicts,
        conditions,
        identified: Some(identified),
        text,
    })
}

fn describe(c: &Condition) -> String {
    c.describe()
}

/// `Ok` if every operation is allowed (with conditions, or by a stored acceptance);
/// `PermissionDenied` naming the reasons otherwise.
pub fn require_allowed(o: &LicenseOutcome) -> NanoResult<()> {
    let mut problems = Vec::new();
    for (op, v) in &o.verdicts {
        match v {
            Verdict::Forbidden { reasons } => problems.push(format!(
                "{} is forbidden by {}: {}",
                op.key(),
                o.license,
                reasons.iter().map(|r| r.message.to_string()).collect::<Vec<_>>().join("; ")
            )),
            Verdict::RequiresConfirmation { reasons, .. } => problems.push(format!(
                "{} needs the user's confirmation (license {}, hash {}): {}",
                op.key(),
                o.license,
                o.license_hash,
                reasons.iter().map(|r| r.message.to_string()).collect::<Vec<_>>().join("; ")
            )),
            _ => {}
        }
    }
    if problems.is_empty() { Ok(()) } else { Err(NanoError::PermissionDenied(problems.join(" | "))) }
}

/// Lineage of the optimized model: the source (with file hashes) as parent, `Quantize` as
/// the operation, parameters = the profile and codec summary.
pub fn provenance(
    o: &LicenseOutcome,
    source_files: Vec<FileRecord>,
    model_dir: &Path,
    params: serde_json::Value,
    at: u64,
) -> Provenance {
    let license = match &o.identified {
        Some(i) => LicenseRecord::from_identified(i, o.text.clone()),
        None => LicenseRecord { id: None, name: o.license.clone(), spdx: o.spdx.clone(), sha256: None, text: None },
    };
    let parent = Provenance {
        source: Source::Local { path: model_dir.display().to_string() },
        repo: None,
        revision: None,
        files: source_files,
        license: license.clone(),
        parents: vec![],
        operations: vec![],
    };
    Provenance {
        source: Source::Derived,
        repo: None,
        revision: None,
        files: vec![],
        license,
        parents: vec![parent],
        operations: vec![OperationRecord {
            kind: Operation::Quantize,
            tool_version: concat!("nano-pipeline ", env!("CARGO_PKG_VERSION")).to_string(),
            params_json: params,
            at,
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const APACHE_HEAD: &str = "\n                                 Apache License\n                           Version 2.0, January 2004\n                        http://www.apache.org/licenses/\n\n   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION\n";

    #[test]
    fn front_matter_license_tag() {
        assert_eq!(card_license("---\nlibrary_name: x\nlicense: apache-2.0\n---\n# M"), Some("apache-2.0".into()));
        assert_eq!(card_license("# no front matter\nlicense: mit"), None);
    }

    #[test]
    fn apache_is_allowed_and_unknown_needs_confirmation() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("README.md"), "---\nlicense: apache-2.0\n---\n").unwrap();
        let o = check_model(dir.path(), &[]).unwrap();
        require_allowed(&o).unwrap();
        assert!(o.license.contains("Apache"), "{}", o.license);
        let _ = APACHE_HEAD;

        let unknown = tempfile::tempdir().unwrap();
        std::fs::write(unknown.path().join("README.md"), "---\nlicense: other\n---\n").unwrap();
        let o = check_model(unknown.path(), &[]).unwrap();
        let err = require_allowed(&o).unwrap_err();
        assert!(matches!(err, NanoError::PermissionDenied(_)), "{err}");
        // The user's stored answer (for every operation) lets the run proceed.
        let acc: Vec<Acceptance> = OPERATIONS
            .iter()
            .map(|&op| Acceptance {
                license_hash: o.license_hash.clone(),
                operation: op,
                context: UseContext::PERSONAL,
                accepted_at: 1,
                by: "test".into(),
            })
            .collect();
        require_allowed(&check_model(unknown.path(), &acc).unwrap()).unwrap();
    }
}
