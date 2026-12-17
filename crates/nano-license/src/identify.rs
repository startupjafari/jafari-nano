//! License identification from every signal a model carries: SPDX ids, Hugging Face card
//! tags (`license:`, `license_name:`, `license_link:`), GGUF metadata and the LICENSE file.
//!
//! Signals are collected separately and only then reconciled, so a tag that says MIT and a
//! file that is the Llama agreement end as [`Identification::Ambiguous`] with both, never as
//! whichever happened to be checked first. A family name alone (e.g. "llama" in a model
//! name) is never a signal: only license fields and license texts are.

use crate::matrix::terms;
use crate::verdict::LicenseId;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Only the head of a license text is fingerprinted: real license texts are < 64 KiB, and
/// this bounds the work on a hostile multi-gigabyte "LICENSE".
pub const MAX_FINGERPRINT_BYTES: usize = 256 * 1024;
/// Agreement titles count as the license only near the top of the file.
const TITLE_WINDOW: usize = 600;
/// Raw strings kept in signals are truncated to this many chars.
const MAX_RAW_CHARS: usize = 200;

/// How sure the engine is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    /// A mention, a partial text, a single fuzzy match.
    Low,
    /// A license link, a free-form name, a license header without the full text.
    Medium,
    /// An exact tag/SPDX id, a full license text, or two independent sources agreeing.
    High,
}

/// Where a signal came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalSource {
    Spdx,
    /// Hugging Face `license:` tag or GGUF `general.license`.
    Tag,
    /// Hugging Face `license_name:` or GGUF `general.license.name`.
    Name,
    /// Hugging Face `license_link:` or GGUF `general.license.link`.
    Link,
    /// The LICENSE file text.
    LicenseText,
}

/// What one signal says.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "license", rename_all = "snake_case")]
pub enum SignalMatch {
    License(LicenseId),
    /// The `other` tag: "the license is described elsewhere".
    Other,
    /// Present but not recognized.
    Unrecognized,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Signal {
    pub source: SignalSource,
    /// The raw value (truncated), for audit and UI.
    pub raw: String,
    pub matched: SignalMatch,
    pub strength: Confidence,
}

/// The outcome of reconciling all signals.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Identification {
    Known {
        license: LicenseId,
    },
    /// Signals disagree; every candidate is listed.
    Ambiguous {
        candidates: Vec<LicenseId>,
    },
    /// Nothing recognizable (missing, `other` without details, a custom license).
    Unknown {
        /// The most specific raw value seen (e.g. the `license_name`), if any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        raw: Option<String>,
    },
}

/// Result of [`identify`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Identified {
    pub identification: Identification,
    pub confidence: Confidence,
    pub signals: Vec<Signal>,
    /// Lowercase hex SHA-256 of the LICENSE text, when one was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_sha256: Option<String>,
}

impl Identified {
    /// The single license, when identification is unambiguous.
    pub fn license(&self) -> Option<LicenseId> {
        match &self.identification {
            Identification::Known { license } => Some(*license),
            _ => None,
        }
    }

    /// Every license that may apply (one for `Known`, all candidates for `Ambiguous`).
    pub fn candidates(&self) -> Vec<LicenseId> {
        match &self.identification {
            Identification::Known { license } => vec![*license],
            Identification::Ambiguous { candidates } => candidates.clone(),
            Identification::Unknown { .. } => Vec::new(),
        }
    }

    /// Display name: the license name, `ambiguous: A | B`, or the raw unknown value.
    pub fn display_name(&self) -> String {
        match &self.identification {
            Identification::Known { license } => terms(*license).name.to_string(),
            Identification::Ambiguous { candidates } => {
                let names: Vec<&str> = candidates.iter().map(|c| terms(*c).name).collect();
                format!("ambiguous: {}", names.join(" | "))
            }
            Identification::Unknown { raw } => raw.clone().unwrap_or_else(|| "unknown".into()),
        }
    }

    /// Key for [`crate::Acceptance::license_hash`]: the SHA-256 of the license text when
    /// there is one; otherwise a stable hash of the identified license id (accepting the
    /// Llama 3.1 agreement once covers every Llama 3.1 model). `None` for ambiguous or
    /// unknown licenses without a text — the caller must then key the decision to the model
    /// (e.g. its weights SHA-256), or one "yes" would cover every unknown license.
    pub fn license_hash(&self) -> Option<String> {
        if let Some(h) = &self.text_sha256 {
            return Some(h.clone());
        }
        self.license().map(|id| sha256_hex(format!("nano-license/id:{}", id.key()).as_bytes()))
    }

    /// Plainly permissive: one permissive license identified with at least medium
    /// confidence and nothing restrictive in sight.
    pub fn is_plainly_permissive(&self) -> bool {
        self.license().is_some_and(|id| terms(id).permissive) && self.confidence >= Confidence::Medium
    }
}

/// Everything that may say what the license is. All fields are optional.
#[derive(Debug, Clone, Copy, Default)]
pub struct LicenseEvidence<'a> {
    pub spdx: Option<&'a str>,
    /// Hugging Face `license:` tag, GGUF `general.license`.
    pub tag: Option<&'a str>,
    /// Hugging Face `license_name:`, GGUF `general.license.name`.
    pub name: Option<&'a str>,
    /// Hugging Face `license_link:`, GGUF `general.license.link`.
    pub link: Option<&'a str>,
    /// Full text of the LICENSE file.
    pub text: Option<&'a str>,
}

/// Identify a license from GGUF-style metadata (`general.license`, `.name`, `.link`) —
/// the inputs of the old keyword classifier in `nano-infer`.
pub fn identify_metadata(id: Option<&str>, name: Option<&str>, link: Option<&str>) -> Identified {
    identify(&LicenseEvidence { tag: id, name, link, ..LicenseEvidence::default() })
}

/// Identify a license from all available evidence.
pub fn identify(ev: &LicenseEvidence<'_>) -> Identified {
    let mut signals = Vec::new();
    let fields = [
        (SignalSource::Spdx, ev.spdx),
        (SignalSource::Tag, ev.tag),
        (SignalSource::Name, ev.name),
        (SignalSource::Link, ev.link),
    ];
    for (source, value) in fields {
        let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else { continue };
        let (matched, strength) = match source {
            SignalSource::Link => parse_link(raw),
            SignalSource::Name => {
                // A name is free-form: an exact tag match is still only medium evidence.
                let (m, s) = parse_token(raw);
                (m, s.min(Confidence::Medium))
            }
            _ => parse_token(raw),
        };
        if matches!(matched, SignalMatch::Unrecognized) && is_unknown_word(raw) {
            continue; // "unknown", "none": no evidence at all
        }
        signals.push(Signal { source, raw: truncate(raw), matched, strength });
    }
    let mut text_sha256 = None;
    if let Some(text) = ev.text {
        text_sha256 = Some(sha256_hex(text.as_bytes()));
        let found = fingerprint_text(text);
        if found.is_empty() {
            if !text.trim().is_empty() {
                let first = text.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("");
                signals.push(Signal {
                    source: SignalSource::LicenseText,
                    raw: truncate(first),
                    matched: SignalMatch::Unrecognized,
                    strength: Confidence::Low,
                });
            }
        } else {
            for (id, strength) in found {
                signals.push(Signal {
                    source: SignalSource::LicenseText,
                    raw: format!("text fingerprint: {}", terms(id).name),
                    matched: SignalMatch::License(id),
                    strength,
                });
            }
        }
    }
    let (identification, confidence) = reconcile(&signals);
    Identified { identification, confidence, signals, text_sha256 }
}

fn reconcile(signals: &[Signal]) -> (Identification, Confidence) {
    let licensed: Vec<(LicenseId, Confidence, SignalSource)> = signals
        .iter()
        .filter_map(|s| match s.matched {
            SignalMatch::License(id) => Some((id, s.strength, s.source)),
            _ => None,
        })
        .collect();
    let strong: Vec<_> = licensed.iter().filter(|(_, c, _)| *c >= Confidence::Medium).copied().collect();
    let weak: Vec<_> = licensed.iter().filter(|(_, c, _)| *c < Confidence::Medium).copied().collect();

    let pool = if strong.is_empty() { &weak } else { &strong };
    let mut ids: Vec<LicenseId> = Vec::new();
    for (id, _, _) in pool {
        if !ids.contains(id) {
            ids.push(*id);
        }
    }
    // A generic id ("bsd", "openrail", "llama") is refined by a specific one of its family.
    let specific: Vec<LicenseId> = ids.clone();
    ids.retain(|g| !specific.iter().any(|s| s.refines(*g)));

    match ids.len() {
        0 => {
            let raw = signals
                .iter()
                .filter(|s| s.matched == SignalMatch::Unrecognized)
                .map(|s| s.raw.clone())
                .next()
                .or_else(|| signals.iter().find(|s| s.matched == SignalMatch::Other).map(|s| s.raw.clone()));
            (Identification::Unknown { raw }, Confidence::Low)
        }
        1 => {
            let id = ids[0];
            // A permissive verdict must not hide a restrictive license mentioned anywhere
            // (e.g. an Apache text with "Gemma is provided under ... Gemma Terms of Use").
            if !strong.is_empty() && terms(id).permissive {
                let mut restrictive: Vec<LicenseId> = Vec::new();
                for (w, _, _) in &weak {
                    if !terms(*w).permissive && !restrictive.contains(w) {
                        restrictive.push(*w);
                    }
                }
                if !restrictive.is_empty() {
                    let mut candidates = vec![id];
                    candidates.extend(restrictive);
                    return (Identification::Ambiguous { candidates }, Confidence::Low);
                }
            }
            let supporting: Vec<_> = pool.iter().filter(|(p, _, _)| *p == id || id.refines(*p)).collect();
            let mut confidence = supporting.iter().map(|(_, c, _)| *c).max().unwrap_or(Confidence::Low);
            let mut sources: Vec<SignalSource> = supporting.iter().map(|(_, _, s)| *s).collect();
            sources.dedup();
            if confidence == Confidence::Medium && sources.len() >= 2 {
                confidence = Confidence::High;
            }
            (Identification::Known { license: id }, confidence)
        }
        _ => (Identification::Ambiguous { candidates: ids }, Confidence::Low),
    }
}

/// `nano_core::License` for the model registry. `requires_acceptance` is false only for a
/// plainly permissive license (Apache-2.0, MIT, BSD-2/3, CC0) identified with at least
/// medium confidence; everything else needs an explicit decision (TD-004).
pub fn to_core_license(identified: &Identified) -> nano_core::License {
    let spdx = identified.license().and_then(|id| terms(id).spdx).map(str::to_string);
    nano_core::License {
        spdx,
        name: identified.display_name(),
        requires_acceptance: !identified.is_plainly_permissive(),
    }
}

/// Lowercase hex SHA-256.
pub fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in digest.iter() {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn truncate(s: &str) -> String {
    s.chars().take(MAX_RAW_CHARS).collect()
}

fn is_unknown_word(raw: &str) -> bool {
    matches!(raw.to_ascii_lowercase().as_str(), "unknown" | "none" | "n/a" | "null" | "unlicensed-unknown")
}

/// Lowercase, keep ASCII alphanumerics and `+` only: `Llama-3.1` → `llama31`.
fn compact(s: &str) -> String {
    s.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '+').map(|c| c.to_ascii_lowercase()).collect()
}

/// Parse a tag, SPDX id or license name.
fn parse_token(raw: &str) -> (SignalMatch, Confidence) {
    use LicenseId::*;
    let lower = raw.trim().to_ascii_lowercase();
    let exact = match lower.as_str() {
        "apache-2.0" | "apache2" | "apache 2.0" | "apache-2" | "apache license 2.0" => Some(Apache2),
        "mit" => Some(Mit),
        "bsd-2-clause" => Some(Bsd2Clause),
        "bsd-3-clause" => Some(Bsd3Clause),
        "bsd-3-clause-clear" => Some(Bsd3ClauseClear),
        "bsd" => Some(BsdUnspecified),
        "cc0-1.0" => Some(Cc0),
        "cc-by-4.0" => Some(CcBy4),
        "cc-by-sa-4.0" => Some(CcBySa4),
        "cc-by-nc-4.0" => Some(CcByNc4),
        "cc-by-nc-sa-4.0" => Some(CcByNcSa4),
        "openrail" => Some(OpenRail),
        "openrail++" => Some(CreativeMlOpenRailPlusPlusM),
        "creativeml-openrail-m" => Some(CreativeMlOpenRailM),
        "llama2" => Some(Llama2),
        "llama3" => Some(Llama3),
        "llama3.1" => Some(Llama31),
        "llama3.2" => Some(Llama32),
        "llama3.3" => Some(Llama33),
        "llama4" => Some(Llama4),
        "gemma" => Some(Gemma),
        "qwen" => Some(Qwen),
        "qwen-research" => Some(QwenResearch),
        "tongyi-qianwen" => Some(TongyiQianwen),
        "tongyi-qianwen-research" => Some(TongyiQianwenResearch),
        "deepseek" | "deepseek-license" => Some(DeepSeek),
        "mrl" | "mistral-research" => Some(MistralResearch),
        "falcon" | "falcon-llm-license" | "tii-falcon-license" => Some(Falcon),
        "lfm1.0" | "lfm-1.0" | "lfm-open-license" => Some(Lfm),
        _ => None,
    };
    if let Some(id) = exact {
        return (SignalMatch::License(id), Confidence::High);
    }
    if lower == "other" {
        return (SignalMatch::Other, Confidence::Low);
    }
    match fuzzy(&compact(&lower)) {
        Some(id) => (SignalMatch::License(id), Confidence::Medium),
        None => (SignalMatch::Unrecognized, Confidence::Low),
    }
}

/// Keyword rules over a compacted string. Restrictive families first, like the old
/// classifier: "apache-2.0 + gemma terms" must not read as Apache.
fn fuzzy(c: &str) -> Option<LicenseId> {
    use LicenseId::*;
    if c.contains("gemma") {
        return Some(Gemma);
    }
    if c.contains("lfm") {
        return Some(Lfm);
    }
    if c.contains("llama") {
        for (k, id) in [
            ("llama4", Llama4),
            ("llama33", Llama33),
            ("llama32", Llama32),
            ("llama31", Llama31),
            ("llama3", Llama3),
            ("llama2", Llama2),
        ] {
            if c.contains(k) {
                return Some(id);
            }
        }
        return Some(LlamaUnspecified);
    }
    if c.contains("tongyiqianwen") {
        return Some(if c.contains("research") { TongyiQianwenResearch } else { TongyiQianwen });
    }
    if c.contains("qwen") {
        return Some(if c.contains("research") { QwenResearch } else { Qwen });
    }
    if c.contains("deepseek") {
        return Some(DeepSeek);
    }
    if c.contains("mistral") && c.contains("research") {
        return Some(MistralResearch);
    }
    if c.contains("falcon") {
        return Some(Falcon);
    }
    if c.contains("rail++") {
        return Some(CreativeMlOpenRailPlusPlusM);
    }
    if c.contains("creativemlopenrailm") {
        return Some(CreativeMlOpenRailM);
    }
    if c.contains("openrail") || c.contains("bigsciencebloomrail") {
        return Some(OpenRail);
    }
    if c.contains("cc0") || c.contains("publicdomainzero") {
        return Some(Cc0);
    }
    if c.starts_with("cc") || c.contains("creativecommons") || c.contains("attribution") {
        // Only the 4.0 versions are encoded; other versions stay unrecognized.
        for (k, id) in [("byncsa40", CcByNcSa4), ("bync40", CcByNc4), ("bysa40", CcBySa4), ("by40", CcBy4)] {
            if c.contains(k) {
                return Some(id);
            }
        }
        return None;
    }
    if c.contains("apache") && (c.contains("20") || c.ends_with('2')) {
        return Some(Apache2);
    }
    if c.starts_with("mitlicense")
        || c.starts_with("themitlicense")
        || c.contains("licensesmit")
        || c.contains("licensemit")
    {
        return Some(Mit);
    }
    if c.contains("bsd3clauseclear") {
        return Some(Bsd3ClauseClear);
    }
    if c.contains("bsd3") {
        return Some(Bsd3Clause);
    }
    if c.contains("bsd2") {
        return Some(Bsd2Clause);
    }
    if c.contains("bsd") {
        return Some(BsdUnspecified);
    }
    None
}

/// Parse a license link. Only official license locations are evidence: a link to a
/// repository's own LICENSE file carries the model's *name* (e.g. `.../llama-3-finetune/LICENSE`),
/// and a name is at most a weak hint — the text behind such a link is the evidence.
fn parse_link(raw: &str) -> (SignalMatch, Confidence) {
    use LicenseId::*;
    let lower = raw.trim().to_ascii_lowercase();
    let url = lower.trim_start_matches("https://").trim_start_matches("http://").trim_start_matches("www.");
    let found = if url.starts_with("creativecommons.org") {
        // The variant is in the path: /licenses/by-nc-sa/4.0/.
        [
            ("/by-nc-sa/4.0", CcByNcSa4),
            ("/by-nc/4.0", CcByNc4),
            ("/by-sa/4.0", CcBySa4),
            ("/by/4.0", CcBy4),
            ("/zero/1.0", Cc0),
        ]
        .into_iter()
        .find(|(k, _)| url.contains(k))
        .map(|(_, id)| id)
    } else if url.starts_with("apache.org/licenses/license-2.0") {
        Some(Apache2)
    } else if url.starts_with("opensource.org/license") {
        let tail = url.rsplit('/').find(|s| !s.is_empty()).unwrap_or("");
        match tail.trim_end_matches(".php").trim_end_matches(".html") {
            "mit" | "mit-license" => Some(Mit),
            "bsd-2-clause" => Some(Bsd2Clause),
            "bsd-3-clause" => Some(Bsd3Clause),
            "apache-2.0" => Some(Apache2),
            _ => None,
        }
    } else if url.starts_with("ai.google.dev/gemma") || url.starts_with("gemma.ai/") {
        Some(Gemma)
    } else if url.starts_with("llama.com/")
        || url.starts_with("llama.meta.com/")
        || url.starts_with("ai.meta.com/llama")
        || url.starts_with("github.com/meta-llama/")
    {
        fuzzy(&compact(url))
            .filter(|id| matches!(id, Llama2 | Llama3 | Llama31 | Llama32 | Llama33 | Llama4 | LlamaUnspecified))
    } else if url.starts_with("mistral.ai/licenses/mrl") {
        Some(MistralResearch)
    } else if url.starts_with("falconllm.tii.ae") {
        Some(Falcon)
    } else if url.starts_with("github.com/deepseek-ai/") && url.contains("license-model") {
        Some(DeepSeek)
    } else {
        // Any other link (typically the repository's own LICENSE file) carries names, not
        // terms: a family word in it is only a weak hint. Weak hints never grant anything;
        // next to a permissive license they make the result ambiguous, i.e. one question.
        return match fuzzy(&compact(url)) {
            Some(id) => (SignalMatch::License(id), Confidence::Low),
            None => (SignalMatch::Unrecognized, Confidence::Low),
        };
    };
    match found {
        Some(id) => (SignalMatch::License(id), Confidence::Medium),
        None => (SignalMatch::Unrecognized, Confidence::Low),
    }
}

/// Lowercase and replace every non-alphanumeric run with one space.
fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut space = true;
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            out.extend(ch.to_lowercase());
            space = false;
        } else if !space {
            out.push(' ');
            space = true;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Fingerprint a LICENSE text: full permissive texts by their distinctive clauses, model
/// agreements by their title lines. Returns every license found with its strength.
pub fn fingerprint_text(text: &str) -> Vec<(LicenseId, Confidence)> {
    let mut end = text.len().min(MAX_FINGERPRINT_BYTES);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let head = &text[..end];
    let raw_lower = head.to_lowercase();
    let n = normalize(head);
    let mut found: Vec<(LicenseId, Confidence)> = Vec::new();
    let add = |id: LicenseId, c: Confidence, found: &mut Vec<(LicenseId, Confidence)>| {
        if let Some(e) = found.iter_mut().find(|(i, _)| *i == id) {
            e.1 = e.1.max(c);
        } else {
            found.push((id, c));
        }
    };
    let title =
        |needle: &str| n.find(needle).map(|p| if p < TITLE_WINDOW { Confidence::High } else { Confidence::Low });

    // Model agreements, by title.
    use LicenseId::*;
    let titles: [(&str, LicenseId); 13] = [
        ("llama 2 community license", Llama2),
        ("meta llama 3 community license", Llama3),
        ("llama 3 1 community license", Llama31),
        ("llama 3 2 community license", Llama32),
        ("llama 3 3 community license", Llama33),
        ("llama 4 community license", Llama4),
        ("gemma terms of use", Gemma),
        ("qwen research license agreement", QwenResearch),
        ("qwen license agreement", Qwen),
        ("tongyi qianwen research license agreement", TongyiQianwenResearch),
        ("tongyi qianwen license agreement", TongyiQianwen),
        ("deepseek license agreement", DeepSeek),
        ("mistral ai research license", MistralResearch),
    ];
    for (needle, id) in titles {
        if let Some(c) = title(needle) {
            add(id, c, &mut found);
        }
    }
    if let Some(c) = title("lfm open license") {
        add(Lfm, c, &mut found);
    }
    if let Some(c) = title("creativeml open rail") {
        let id = if raw_lower.contains("rail++") { CreativeMlOpenRailPlusPlusM } else { CreativeMlOpenRailM };
        add(id, c, &mut found);
    }
    let falcon = n.find("tii falcon license").or_else(|| n.find("tii license").filter(|p| n[..*p].contains("falcon")));
    if let Some(p) = falcon {
        add(Falcon, if p < TITLE_WINDOW { Confidence::High } else { Confidence::Low }, &mut found);
    }

    // Creative Commons legal code (title line plus the CC name somewhere).
    if n.contains("creative commons") {
        let cc: [(&str, LicenseId); 4] = [
            ("attribution noncommercial sharealike 4 0 international", CcByNcSa4),
            ("attribution noncommercial 4 0 international", CcByNc4),
            ("attribution sharealike 4 0 international", CcBySa4),
            ("attribution 4 0 international", CcBy4),
        ];
        for (needle, id) in cc {
            if let Some(c) = title(needle) {
                add(id, c, &mut found);
            }
        }
        if let Some(c) = title("cc0 1 0 universal") {
            add(Cc0, c, &mut found);
        }
    }

    // Apache-2.0: title + distinctive clauses; the per-file header counts as medium.
    let apache_title = n.contains("apache license version 2 0 january 2004");
    let apache_clauses = [
        "grant of copyright license",
        "grant of patent license",
        "you must give any other recipients of the work or derivative works a copy of this license",
        "end of terms and conditions",
    ]
    .iter()
    .filter(|c| n.contains(**c))
    .count();
    if apache_title && apache_clauses >= 3 {
        add(Apache2, Confidence::High, &mut found);
    } else if apache_title || n.contains("licensed under the apache license version 2 0") {
        add(Apache2, Confidence::Medium, &mut found);
    }

    // MIT (Expat). The X11 variant adds an advertising clause: not plain MIT.
    let m1 = n.contains(
        "permission is hereby granted free of charge to any person obtaining a copy of this software and associated documentation files",
    );
    let m2 = n.contains(
        "the above copyright notice and this permission notice shall be included in all copies or substantial portions of the software",
    );
    let m3 = n.contains("the software is provided as is without warranty of any kind");
    let x11 = n.contains("shall not be used in advertising or otherwise to promote");
    if m1 && m2 && !x11 {
        add(Mit, if m3 { Confidence::High } else { Confidence::Medium }, &mut found);
    }

    // BSD family.
    let b1 = n.contains(
        "redistribution and use in source and binary forms with or without modification are permitted provided that the following conditions are met",
    );
    let b2 = n.contains("redistributions of source code must retain the above copyright notice");
    let b3 = n.contains("redistributions in binary form must reproduce the above copyright notice");
    let endorse =
        n.contains("may be used to endorse or promote products derived from this software without specific prior written permission");
    let advertising = n.contains("all advertising materials mentioning features or use of this software must display");
    let clear = n.contains("no express or implied licenses to any party s patent rights are granted by this license");
    if b1 && b2 && b3 {
        if advertising {
            add(BsdUnspecified, Confidence::Medium, &mut found);
        } else if endorse && clear {
            add(Bsd3ClauseClear, Confidence::High, &mut found);
        } else if endorse {
            add(Bsd3Clause, Confidence::High, &mut found);
        } else {
            add(Bsd2Clause, Confidence::High, &mut found);
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use LicenseId::*;

    fn tag(t: &str) -> Identified {
        identify(&LicenseEvidence { tag: Some(t), ..Default::default() })
    }

    #[test]
    fn hugging_face_tags_map_to_licenses() {
        let cases = [
            ("apache-2.0", Apache2),
            ("mit", Mit),
            ("MIT", Mit),
            ("bsd-2-clause", Bsd2Clause),
            ("bsd-3-clause", Bsd3Clause),
            ("bsd-3-clause-clear", Bsd3ClauseClear),
            ("bsd", BsdUnspecified),
            ("cc0-1.0", Cc0),
            ("cc-by-4.0", CcBy4),
            ("cc-by-sa-4.0", CcBySa4),
            ("cc-by-nc-4.0", CcByNc4),
            ("cc-by-nc-sa-4.0", CcByNcSa4),
            ("openrail", OpenRail),
            ("openrail++", CreativeMlOpenRailPlusPlusM),
            ("creativeml-openrail-m", CreativeMlOpenRailM),
            ("llama2", Llama2),
            ("llama3", Llama3),
            ("llama3.1", Llama31),
            ("llama3.2", Llama32),
            ("llama3.3", Llama33),
            ("llama4", Llama4),
            ("gemma", Gemma),
            ("qwen", Qwen),
            ("qwen-research", QwenResearch),
            ("tongyi-qianwen", TongyiQianwen),
            ("tongyi-qianwen-research", TongyiQianwenResearch),
            ("deepseek", DeepSeek),
            ("mrl", MistralResearch),
            ("falcon", Falcon),
            ("lfm1.0", Lfm),
        ];
        for (t, id) in cases {
            let r = tag(t);
            assert_eq!(r.license(), Some(id), "{t}");
            assert_eq!(r.confidence, Confidence::High, "{t}");
        }
    }

    #[test]
    fn spdx_ids_are_recognized() {
        let r = identify(&LicenseEvidence { spdx: Some("Apache-2.0"), ..Default::default() });
        assert_eq!(r.license(), Some(Apache2));
        let r = identify(&LicenseEvidence { spdx: Some("CC-BY-NC-SA-4.0"), ..Default::default() });
        assert_eq!(r.license(), Some(CcByNcSa4));
    }

    #[test]
    fn other_and_missing_are_unknown() {
        let r = tag("other");
        assert_eq!(r.identification, Identification::Unknown { raw: Some("other".into()) });
        let r = identify(&LicenseEvidence::default());
        assert_eq!(r.identification, Identification::Unknown { raw: None });
        let r = tag("unknown");
        assert_eq!(r.identification, Identification::Unknown { raw: None });
        let r =
            identify(&LicenseEvidence { tag: Some("other"), name: Some("acme-model-license"), ..Default::default() });
        assert_eq!(r.identification, Identification::Unknown { raw: Some("acme-model-license".into()) });
        // Unencoded CC versions and ND variants are not guessed.
        assert_eq!(tag("cc-by-nc-nd-4.0").license(), None);
        assert_eq!(tag("cc-by-3.0").license(), None);
    }

    #[test]
    fn other_with_license_name_uses_the_name() {
        let r = identify(&LicenseEvidence { tag: Some("other"), name: Some("lfm1.0"), ..Default::default() });
        assert_eq!(r.license(), Some(Lfm));
        assert_eq!(r.confidence, Confidence::Medium);
        let r = identify(&LicenseEvidence {
            tag: Some("other"),
            name: Some("qwen-research"),
            link: Some("https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE"),
            ..Default::default()
        });
        // A link to the repository's own LICENSE file is not evidence (the text is).
        assert_eq!(r.license(), Some(QwenResearch));
        let r = identify_metadata(
            Some("apache-2.0"),
            None,
            Some("https://huggingface.co/acme/tiny-chat/blob/main/LICENSE"),
        );
        assert_eq!(r.license(), Some(Apache2));
        assert_eq!(r.confidence, Confidence::High);
        // A family word in a repository link is a weak hint: next to a permissive tag it
        // makes the result ambiguous (one question), it never decides alone.
        let r = identify_metadata(
            Some("apache-2.0"),
            None,
            Some("https://huggingface.co/google/gemma-2b/blob/main/LICENSE"),
        );
        assert_eq!(r.identification, Identification::Ambiguous { candidates: vec![Apache2, Gemma] });
        let r = identify_metadata(None, None, Some("https://huggingface.co/google/gemma-2b/blob/main/LICENSE"));
        assert_eq!((r.license(), r.confidence), (Some(Gemma), Confidence::Low));
    }

    #[test]
    fn fuzzy_names_and_links() {
        assert_eq!(identify_metadata(None, Some("Llama 3.1 Community License"), None).license(), Some(Llama31));
        assert_eq!(identify_metadata(None, Some("llama-3.2"), None).license(), Some(Llama32));
        assert_eq!(identify_metadata(None, Some("Apache License, Version 2.0"), None).license(), Some(Apache2));
        assert_eq!(identify_metadata(None, None, Some("https://ai.google.dev/gemma/terms")).license(), Some(Gemma));
        assert_eq!(
            identify_metadata(None, None, Some("https://creativecommons.org/licenses/by-nc-sa/4.0/")).license(),
            Some(CcByNcSa4)
        );
        assert_eq!(
            identify_metadata(None, None, Some("https://www.llama.com/llama3_1/license/")).license(),
            Some(Llama31)
        );
        assert_eq!(identify_metadata(None, Some("submit"), None).license(), None, "no 'mit' substring match");
    }

    #[test]
    fn agreeing_sources_raise_confidence() {
        let r = identify_metadata(None, Some("Llama 3.1"), Some("https://www.llama.com/llama3_1/license/"));
        assert_eq!(r.license(), Some(Llama31));
        assert_eq!(r.confidence, Confidence::High);
    }

    #[test]
    fn conflicting_signals_are_ambiguous_with_both() {
        let r = identify(&LicenseEvidence {
            tag: Some("mit"),
            text: Some("LLAMA 3.1 COMMUNITY LICENSE AGREEMENT\nLlama 3.1 Version Release Date: July 23, 2024"),
            ..Default::default()
        });
        assert_eq!(r.identification, Identification::Ambiguous { candidates: vec![Mit, Llama31] });
        assert_eq!(r.confidence, Confidence::Low);
        // The old classifier's case: a restrictive link next to a permissive id.
        let r = identify_metadata(Some("apache-2.0"), None, Some("https://ai.google.dev/gemma/terms"));
        assert!(matches!(r.identification, Identification::Ambiguous { .. }));
    }

    #[test]
    fn generic_tags_are_refined_by_specific_evidence() {
        let bsd3 = "Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:\n1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.\n2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation.\n3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.";
        let r = identify(&LicenseEvidence { tag: Some("bsd"), text: Some(bsd3), ..Default::default() });
        assert_eq!(r.license(), Some(Bsd3Clause));
        assert_eq!(r.confidence, Confidence::High);
        let r = identify(&LicenseEvidence {
            tag: Some("openrail"),
            text: Some("CreativeML Open RAIL-M\ndated August 22, 2022"),
            ..Default::default()
        });
        assert_eq!(r.license(), Some(CreativeMlOpenRailM));
    }

    #[test]
    fn bsd_variants_by_clauses() {
        let base = "Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met: Redistributions of source code must retain the above copyright notice. Redistributions in binary form must reproduce the above copyright notice.";
        assert_eq!(fingerprint_text(base), vec![(Bsd2Clause, Confidence::High)]);
        let three = format!(
            "{base} Neither the name of X may be used to endorse or promote products derived from this software without specific prior written permission."
        );
        assert_eq!(fingerprint_text(&three), vec![(Bsd3Clause, Confidence::High)]);
        let clear =
            format!("{three} NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY THIS LICENSE.");
        assert_eq!(fingerprint_text(&clear), vec![(Bsd3ClauseClear, Confidence::High)]);
        let four = format!(
            "{three} All advertising materials mentioning features or use of this software must display the following acknowledgement"
        );
        assert_eq!(fingerprint_text(&four), vec![(BsdUnspecified, Confidence::Medium)]);
    }

    #[test]
    fn agreement_titles() {
        let cases = [
            ("LLAMA 2 COMMUNITY LICENSE AGREEMENT\nLlama 2 Version Release Date: July 18, 2023", Llama2),
            ("META LLAMA 3 COMMUNITY LICENSE AGREEMENT\nMeta Llama 3 Version Release Date: April 18, 2024", Llama3),
            ("LLAMA 3.2 COMMUNITY LICENSE AGREEMENT", Llama32),
            ("LLAMA 3.3 COMMUNITY LICENSE AGREEMENT", Llama33),
            ("LLAMA 4 COMMUNITY LICENSE AGREEMENT", Llama4),
            ("Gemma Terms of Use\n\nLast modified: February 21, 2024", Gemma),
            ("Qwen LICENSE AGREEMENT\n\nQwen LICENSE AGREEMENT Release Date: September 19, 2024", Qwen),
            ("Qwen RESEARCH LICENSE AGREEMENT", QwenResearch),
            ("Tongyi Qianwen LICENSE AGREEMENT", TongyiQianwen),
            ("Tongyi Qianwen RESEARCH LICENSE AGREEMENT", TongyiQianwenResearch),
            ("DEEPSEEK LICENSE AGREEMENT\n\nVersion 1.0, 23 October 2023", DeepSeek),
            ("# Mistral AI Research License\n\nIf You want to use a Mistral Model...", MistralResearch),
            ("CreativeML Open RAIL++-M License\ndated July 26, 2023", CreativeMlOpenRailPlusPlusM),
            ("Falcon 180B TII License Version 1.0\nSeptember 2023", Falcon),
            ("TII Falcon License\nDecember 2024", Falcon),
            ("LFM Open License v1.0", Lfm),
            ("Attribution-NonCommercial 4.0 International\n\n=====\n\nCreative Commons Corporation", CcByNc4),
            ("Attribution-ShareAlike 4.0 International\n\nCreative Commons Corporation", CcBySa4),
            ("Attribution-NonCommercial-ShareAlike 4.0 International\nCreative Commons", CcByNcSa4),
            ("Attribution 4.0 International\nCreative Commons Corporation", CcBy4),
        ];
        for (text, id) in cases {
            assert_eq!(fingerprint_text(text), vec![(id, Confidence::High)], "{text}");
        }
    }

    #[test]
    fn a_mention_far_below_the_title_is_weak() {
        let text = format!("{}\nThis product mentions the Gemma Terms of Use.", "filler words ".repeat(100));
        assert_eq!(fingerprint_text(&text), vec![(Gemma, Confidence::Low)]);
        let r = identify(&LicenseEvidence { text: Some(&text), ..Default::default() });
        assert_eq!(r.license(), Some(Gemma));
        assert_eq!(r.confidence, Confidence::Low);
        assert!(!r.is_plainly_permissive());
    }

    #[test]
    fn permissive_text_with_a_restrictive_mention_is_ambiguous() {
        let text = format!(
            "{}\n\nGemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms",
            include_str!("../tests/fixtures/apache-2.0.txt")
        );
        let r = identify(&LicenseEvidence { tag: Some("apache-2.0"), text: Some(&text), ..Default::default() });
        assert_eq!(r.identification, Identification::Ambiguous { candidates: vec![Apache2, Gemma] });
    }

    #[test]
    fn full_fixture_texts() {
        let apache = include_str!("../tests/fixtures/apache-2.0.txt");
        assert_eq!(fingerprint_text(apache), vec![(Apache2, Confidence::High)]);
        let mit = include_str!("../tests/fixtures/mit.txt");
        assert_eq!(fingerprint_text(mit), vec![(Mit, Confidence::High)]);
        let r = identify(&LicenseEvidence { text: Some(apache), ..Default::default() });
        assert_eq!(r.license(), Some(Apache2));
        assert_eq!(r.text_sha256.as_deref(), Some(sha256_hex(apache.as_bytes()).as_str()));
        assert!(r.is_plainly_permissive());
        // Apache file header only: medium.
        let header = "Licensed under the Apache License, Version 2.0 (the \"License\"); you may not use this file except in compliance with the License.";
        assert_eq!(fingerprint_text(header), vec![(Apache2, Confidence::Medium)]);
    }

    #[test]
    fn x11_and_partial_mit_are_not_plain_mit() {
        let mit = include_str!("../tests/fixtures/mit.txt");
        let x11 = format!(
            "{mit}\nExcept as contained in this notice, the name of X shall not be used in advertising or otherwise to promote the sale."
        );
        assert!(fingerprint_text(&x11).is_empty());
        assert!(fingerprint_text("Permission is hereby granted, free of charge, to any person").is_empty());
    }

    #[test]
    fn unrecognized_text_is_recorded_and_unknown() {
        let r = identify(&LicenseEvidence {
            text: Some("\n  ACME Model License v7\nYou may do things."),
            ..Default::default()
        });
        assert_eq!(r.identification, Identification::Unknown { raw: Some("ACME Model License v7".into()) });
        assert!(r.license_hash().is_some(), "text hash keys the decision");
        let r = tag("other");
        assert!(r.license_hash().is_none(), "unknown without text must be keyed by the caller");
    }

    #[test]
    fn huge_or_odd_texts_are_bounded_and_do_not_panic() {
        let big = "é".repeat(MAX_FINGERPRINT_BYTES); // multi-byte: boundary not on a char edge
        let _ = fingerprint_text(&big);
        let _ = fingerprint_text("");
        let _ = fingerprint_text("\u{0}\u{FFFF}++--");
    }

    #[test]
    fn core_license_matches_old_classifier_contract() {
        let l = to_core_license(&identify_metadata(Some("apache-2.0"), None, None));
        assert_eq!(l.spdx.as_deref(), Some("Apache-2.0"));
        assert!(!l.requires_acceptance);
        assert!(!to_core_license(&identify_metadata(Some("MIT"), None, None)).requires_acceptance);
        assert!(!to_core_license(&identify_metadata(Some("bsd-3-clause"), None, None)).requires_acceptance);
        assert!(!to_core_license(&identify_metadata(Some("bsd-2-clause"), None, None)).requires_acceptance);
        for (id, name) in [
            (Some("gemma"), None),
            (Some("llama3.2"), None),
            (Some("cc-by-nc-4.0"), None),
            (Some("cc-by-4.0"), None),
            (None, None),
            (Some("other"), None),
            (Some("bsd"), None),
        ] {
            assert!(to_core_license(&identify_metadata(id, name, None)).requires_acceptance, "{id:?}");
        }
        let lfm = to_core_license(&identify_metadata(Some("other"), Some("lfm1.0"), None));
        assert!(lfm.requires_acceptance);
        assert_eq!(lfm.name, "LFM Open License");
        assert!(
            to_core_license(&identify_metadata(Some("apache-2.0"), None, Some("https://ai.google.dev/gemma/terms")))
                .requires_acceptance
        );
        assert_eq!(to_core_license(&identify_metadata(None, None, None)).name, "unknown");
        assert_eq!(to_core_license(&identify_metadata(Some("other"), None, None)).name, "other");
    }

    #[test]
    fn identified_round_trips_json() {
        let r = identify(&LicenseEvidence {
            tag: Some("mit"),
            text: Some("LLAMA 4 COMMUNITY LICENSE AGREEMENT"),
            ..Default::default()
        });
        let json = serde_json::to_string(&r).unwrap();
        let back: Identified = serde_json::from_str(&json).unwrap();
        assert_eq!(back, r);
    }
}
