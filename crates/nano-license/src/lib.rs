//! # nano-license — Jafari License Engine (ТЗ-3 §5)
//!
//! **This is an engineering aid, not legal advice.** It encodes the published terms of
//! common model licenses so that Jafari Nano asks the right question at the right time and
//! ships the right notices; it does not replace reading the license or a lawyer.
//!
//! - [`identify`]: what license applies — from SPDX ids, Hugging Face tags, GGUF metadata
//!   and LICENSE text fingerprints — with a [`Confidence`]; conflicting signals are
//!   [`Identification::Ambiguous`], never silently resolved.
//! - [`matrix`]: the versioned permission matrix (license × [`Operation`] → [`Verdict`]),
//!   each row with the URL of the text it encodes.
//! - [`evaluate`] / [`check`]: a verdict for one model under a [`UseContext`], taking stored
//!   [`Acceptance`] records into account so the same question is never asked twice.
//! - [`check_combination`]: merges, fusion and distillation over several models.
//! - [`Provenance`]: the lineage record embedded in the `.jng` License Manifest.
//! - [`notice_text`]: the NOTICE that must ship with a derived model.
//! - [`to_core_license`]: the coarse `nano_core::License` used by the model registry.
//!
//! Conservative by construction: unknown, `other`, ambiguous and low-confidence licenses
//! require confirmation for every operation (even local use asks once), and a rule is
//! `Allowed` only where the clause was checked against the license text.

pub mod combination;
pub mod identify;
pub mod matrix;
pub mod notice;
pub mod policy;
pub mod provenance;
pub mod verdict;

pub use combination::{CombinationInput, Combined, InputVerdict, check_combination};
pub use identify::{
    Confidence, Identification, Identified, LicenseEvidence, Signal, SignalMatch, SignalSource, fingerprint_text,
    identify, identify_metadata, sha256_hex, to_core_license,
};
pub use matrix::{LicenseTerms, MATRIX_VERSION, Rule, all_terms, terms};
pub use notice::{check_derivative_name, notice_text};
pub use policy::{Acceptance, UseContext, check, evaluate};
pub use provenance::{FileRecord, LicenseRecord, OperationRecord, Provenance, Source};
pub use verdict::{Condition, LicenseId, Operation, Reason, Verdict, combine};
