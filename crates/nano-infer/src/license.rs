//! License detection and policy (TD-004, TD-019).
//!
//! Defaults: only permissive licenses (Apache-2.0, MIT, BSD) load without asking.
//! Everything else — Gemma Terms of Use, LFM Open License, Llama community licenses,
//! non-commercial licenses and *unknown or missing* licenses — is flagged
//! `requires_acceptance`; the Model Manager refuses to load such a model until the user
//! accepts it in the registry. Detection is keyword based on GGUF metadata
//! (`general.license`, `general.license.name`, `general.license.link`) and never on the
//! model family name, so a new model is not misclassified by its name alone.

use nano_core::License;

/// Classify a license from the metadata strings a GGUF file (or a manifest) carries.
pub fn classify(id: Option<&str>, name: Option<&str>, link: Option<&str>) -> License {
    let fields: Vec<String> = [id, name, link]
        .into_iter()
        .flatten()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let display = id.or(name).map(str::trim).filter(|s| !s.is_empty()).unwrap_or("unknown").to_string();
    if fields.is_empty() {
        return License { spdx: None, name: "unknown".into(), requires_acceptance: true };
    }
    let any = |pat: &str| fields.iter().any(|f| f.contains(pat));
    let exact = |pat: &str| fields.iter().any(|f| f == pat);

    // Restrictive families first: a link like ".../gemma/terms" wins over a generic id.
    if any("gemma") {
        return acceptance("Gemma Terms of Use");
    }
    if any("lfm") {
        return acceptance("LFM Open License");
    }
    if any("llama") {
        return acceptance("Llama Community License");
    }
    if any("-nc") || any("non-commercial") || any("noncommercial") {
        return acceptance(&display);
    }
    if any("apache-2.0") || any("apache 2.0") || any("apache license 2.0") || exact("apache2") {
        return permissive("Apache-2.0");
    }
    if exact("mit") || any("mit license") {
        return permissive("MIT");
    }
    if any("bsd-3-clause") {
        return permissive("BSD-3-Clause");
    }
    if any("bsd-2-clause") {
        return permissive("BSD-2-Clause");
    }
    // `other`, custom and unrecognized licenses need an explicit decision.
    acceptance(&display)
}

fn permissive(spdx: &str) -> License {
    License { spdx: Some(spdx.to_string()), name: spdx.to_string(), requires_acceptance: false }
}

fn acceptance(name: &str) -> License {
    License { spdx: None, name: name.to_string(), requires_acceptance: true }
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
}
