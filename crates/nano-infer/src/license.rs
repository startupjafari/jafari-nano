//! License detection and policy (TD-004, TD-019) — a thin bridge to `nano-license`.
//!
//! Defaults: only plainly permissive licenses (Apache-2.0, MIT, BSD-2/3, CC0) identified
//! with at least medium confidence load without asking. Everything else — Gemma Terms of
//! Use, LFM Open License, Llama community licenses, non-commercial licenses, ambiguous
//! signals and *unknown or missing* licenses — is flagged `requires_acceptance`; the Model
//! Manager refuses to load such a model until the user accepts it in the registry.
//!
//! Identification lives in `nano_license::identify` (SPDX ids, Hugging Face tags, GGUF
//! metadata, LICENSE text fingerprints); the model family name is never a signal. This
//! module only keeps the old entry point for GGUF metadata and adds the text-aware one
//! used for directory models and downloads.

use nano_core::License;
use nano_license::{Identified, LicenseEvidence};
use std::path::Path;

/// License texts larger than this are not read (real ones are a few to ~100 KiB).
pub const MAX_LICENSE_TEXT_BYTES: u64 = 1024 * 1024;

/// Classify a license from the metadata strings a GGUF file (or a manifest) carries.
/// `= to_core_license(identify_metadata(id, name, link))`, the contract documented in
/// docs/platform/nano-license.md §12.
pub fn classify(id: Option<&str>, name: Option<&str>, link: Option<&str>) -> License {
    nano_license::to_core_license(&nano_license::identify_metadata(id, name, link))
}

/// Identify from every signal available for a local model: tag (`license:` of a model
/// card, GGUF `general.license`), name, link and the LICENSE text.
pub fn identify(tag: Option<&str>, name: Option<&str>, link: Option<&str>, text: Option<&str>) -> Identified {
    nano_license::identify(&LicenseEvidence { tag, name, link, text, ..LicenseEvidence::default() })
}

/// The first license file of a model directory (`LICENSE`, `LICENSE.txt`, `LICENCE`,
/// `COPYING`, `LICENSE-MODEL`, ...), as UTF-8 (lossy), bounded by
/// [`MAX_LICENSE_TEXT_BYTES`]. Returns `(file name, text)`.
pub fn read_license_file(dir: &Path) -> Option<(String, String)> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| {
            let u = n.to_ascii_uppercase();
            u.starts_with("LICENSE") || u.starts_with("LICENCE") || u.starts_with("COPYING")
        })
        .collect();
    // `LICENSE` before `LICENSE-MODEL`/`LICENSE.txt`: the shortest name is the main file.
    names.sort_by_key(|n| (n.len(), n.clone()));
    for n in names {
        let p = dir.join(&n);
        let Ok(md) = std::fs::metadata(&p) else { continue };
        if md.len() == 0 || md.len() > MAX_LICENSE_TEXT_BYTES {
            continue;
        }
        if let Ok(bytes) = std::fs::read(&p) {
            return Some((n, String::from_utf8_lossy(&bytes).into_owned()));
        }
    }
    None
}

/// `license:` from the YAML front matter of a model card (`README.md`), if present.
pub fn card_license_tag(dir: &Path) -> Option<String> {
    let p = dir.join("README.md");
    let md = std::fs::metadata(&p).ok()?;
    if md.len() > MAX_LICENSE_TEXT_BYTES {
        return None;
    }
    let text = std::fs::read_to_string(p).ok()?;
    front_matter_value(&text, "license")
}

/// A scalar `key: value` from YAML front matter (`---` … `---`).
pub fn front_matter_value(text: &str, key: &str) -> Option<String> {
    let mut lines = text.lines();
    if lines.next()?.trim() != "---" {
        return None;
    }
    for line in lines.take(500) {
        if line.trim() == "---" {
            break;
        }
        if let Some(v) = line.strip_prefix(key).and_then(|r| r.strip_prefix(':')) {
            let v = v.trim().trim_matches(['"', '\'']);
            if !v.is_empty() {
                return Some(v.to_string());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permissive_licenses_load_without_acceptance() {
        let l = classify(Some("apache-2.0"), None, None);
        assert_eq!(l.spdx.as_deref(), Some("Apache-2.0"));
        assert!(!l.requires_acceptance);
        assert!(!classify(Some("MIT"), None, None).requires_acceptance);
        assert!(!classify(Some("bsd-3-clause"), None, None).requires_acceptance);
    }

    #[test]
    fn restrictive_and_unknown_require_acceptance() {
        assert!(classify(Some("gemma"), None, None).requires_acceptance);
        assert!(classify(Some("other"), Some("lfm1.0"), None).requires_acceptance);
        assert_eq!(classify(Some("other"), Some("lfm1.0"), None).name, "LFM Open License");
        assert!(classify(Some("llama3.2"), None, None).requires_acceptance);
        assert!(classify(Some("cc-by-nc-4.0"), None, None).requires_acceptance);
        assert!(classify(None, None, None).requires_acceptance);
        assert!(classify(Some("other"), None, None).requires_acceptance);
        // A restrictive link wins over a misleading id.
        assert!(classify(Some("apache-2.0"), None, Some("https://ai.google.dev/gemma/terms")).requires_acceptance);
    }

    #[test]
    fn text_refines_and_files_are_found() {
        let dir = tempfile::tempdir().unwrap();
        assert!(read_license_file(dir.path()).is_none());
        std::fs::write(dir.path().join("LICENSE-MODEL"), "x").unwrap();
        std::fs::write(dir.path().join("LICENSE"), "MIT License\n\nPermission is hereby granted").unwrap();
        let (name, text) = read_license_file(dir.path()).unwrap();
        assert_eq!(name, "LICENSE");
        assert!(text.starts_with("MIT"));
        std::fs::write(dir.path().join("README.md"), "---\nlicense: apache-2.0\n---\n# M").unwrap();
        assert_eq!(card_license_tag(dir.path()).as_deref(), Some("apache-2.0"));
        let id = identify(Some("apache-2.0"), None, None, None);
        assert!(id.is_plainly_permissive());
    }
}
