//! The [`ModelSource`] contract and its implementations.

use crate::types::{ModelDetails, RemoteFile, SearchPage, SearchQuery, SourceKind};
use async_trait::async_trait;
use nano_core::{NanoError, NanoResult};

pub mod bucket;
pub mod github;
pub mod huggingface;
pub mod local;
pub mod modelscope;
pub mod url;

/// A model catalog: search, repository details, file resolution.
///
/// Implementations never download weights, never log or return credentials, and report
/// gated/private repositories instead of working around their access controls.
#[async_trait]
pub trait ModelSource: Send + Sync + std::fmt::Debug {
    fn kind(&self) -> SourceKind;

    /// One page of search results. Sources without a search API return `Unsupported`.
    async fn search(&self, query: &SearchQuery) -> NanoResult<SearchPage>;

    /// Details of one repository at `revision` (`None`: the default branch / latest).
    async fn details(&self, repo: &str, revision: Option<&str>) -> NanoResult<ModelDetails>;

    /// A downloadable file built from already fetched details (no network).
    fn remote_file(&self, details: &ModelDetails, path: &str) -> NanoResult<RemoteFile>;

    /// Resolve one file of a repository for the Download Manager.
    async fn resolve_file(&self, repo: &str, revision: Option<&str>, path: &str) -> NanoResult<RemoteFile> {
        let d = self.details(repo, revision).await?;
        self.remote_file(&d, path)
    }
}

/// `NotFound` for a path missing from a repository listing.
pub(crate) fn missing_file(details: &ModelDetails, path: &str) -> NanoError {
    NanoError::NotFound { kind: "file", id: format!("{}:{}/{}", details.source.as_str(), details.id, path) }
}

/// Text filters a source could not apply server-side, applied to the returned page.
pub(crate) fn matches_text(hay: &str, needle: Option<&str>) -> bool {
    match needle {
        None => true,
        Some(n) => hay.to_lowercase().contains(&n.trim().to_lowercase()),
    }
}

/// Unix seconds → `YYYY-MM-DDTHH:MM:SSZ` (proleptic Gregorian, UTC).
pub(crate) fn iso8601_utc(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_dates() {
        assert_eq!(iso8601_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso8601_utc(1_740_594_293), "2025-02-26T18:24:53Z");
        assert_eq!(iso8601_utc(951_782_400), "2000-02-29T00:00:00Z");
    }
}
