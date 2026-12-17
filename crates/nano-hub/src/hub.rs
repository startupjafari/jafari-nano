//! [`Hub`]: the registered sources behind one cached facade.

use crate::cache::TtlCache;
use crate::card::ModelCard;
use crate::plan::{DownloadPlan, PlanRequest, plan_download};
use crate::source::ModelSource;
use crate::types::{ModelDetails, RemoteFile, SearchPage, SearchQuery, SourceKind};
use nano_core::{NanoError, NanoResult};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

/// Cache settings. Local folders and direct URLs are never cached (files change; presigned
/// URLs expire).
#[derive(Debug, Clone, Copy)]
pub struct CacheOptions {
    pub search_ttl: Duration,
    pub details_ttl: Duration,
    pub capacity: usize,
}

impl Default for CacheOptions {
    fn default() -> Self {
        Self { search_ttl: Duration::from_secs(120), details_ttl: Duration::from_secs(600), capacity: 512 }
    }
}

type DetailsKey = (SourceKind, String, Option<String>);

/// The model catalog over all registered sources.
#[derive(Debug)]
pub struct Hub {
    sources: BTreeMap<SourceKind, Arc<dyn ModelSource>>,
    search_cache: TtlCache<(SourceKind, SearchQuery), SearchPage>,
    details_cache: TtlCache<DetailsKey, Arc<ModelDetails>>,
}

impl Hub {
    pub fn new(cache: CacheOptions) -> Self {
        Self {
            sources: BTreeMap::new(),
            search_cache: TtlCache::new(cache.search_ttl, cache.capacity),
            details_cache: TtlCache::new(cache.details_ttl, cache.capacity),
        }
    }

    /// Register (or replace) the source of its kind.
    pub fn with_source(mut self, source: Arc<dyn ModelSource>) -> Self {
        self.sources.insert(source.kind(), source);
        self
    }

    pub fn kinds(&self) -> Vec<SourceKind> {
        self.sources.keys().copied().collect()
    }

    pub fn source(&self, kind: SourceKind) -> NanoResult<&Arc<dyn ModelSource>> {
        self.sources.get(&kind).ok_or_else(|| NanoError::NotFound { kind: "source", id: kind.as_str().to_string() })
    }

    fn cacheable(kind: SourceKind) -> bool {
        !matches!(kind, SourceKind::Local | SourceKind::Url)
    }

    pub async fn search(&self, kind: SourceKind, query: &SearchQuery) -> NanoResult<SearchPage> {
        let key = (kind, query.clone());
        if Self::cacheable(kind)
            && let Some(hit) = self.search_cache.get(&key)
        {
            return Ok(hit);
        }
        let page = self.source(kind)?.search(query).await?;
        if Self::cacheable(kind) {
            self.search_cache.insert(key, page.clone());
        }
        Ok(page)
    }

    pub async fn details(&self, kind: SourceKind, repo: &str, revision: Option<&str>) -> NanoResult<Arc<ModelDetails>> {
        let key = (kind, repo.to_string(), revision.map(str::to_string));
        if Self::cacheable(kind)
            && let Some(hit) = self.details_cache.get(&key)
        {
            return Ok(hit);
        }
        let d = Arc::new(self.source(kind)?.details(repo, revision).await?);
        if Self::cacheable(kind) {
            self.details_cache.insert(key, d.clone());
        }
        Ok(d)
    }

    pub async fn card(&self, kind: SourceKind, repo: &str, revision: Option<&str>) -> NanoResult<ModelCard> {
        Ok(ModelCard::from_details(&*self.details(kind, repo, revision).await?))
    }

    /// Files and total size for a variant/components choice.
    pub async fn plan(
        &self,
        kind: SourceKind,
        repo: &str,
        revision: Option<&str>,
        req: &PlanRequest,
    ) -> NanoResult<DownloadPlan> {
        let d = self.details(kind, repo, revision).await?;
        plan_download(&d, &ModelCard::from_details(&d), req)
    }

    /// Resolve one file through (cached) details.
    pub async fn resolve_file(
        &self,
        kind: SourceKind,
        repo: &str,
        revision: Option<&str>,
        path: &str,
    ) -> NanoResult<RemoteFile> {
        let d = self.details(kind, repo, revision).await?;
        self.source(kind)?.remote_file(&d, path)
    }

    /// Drop all cached entries (after the user adds a token, for instance).
    pub fn invalidate(&self) {
        self.search_cache.clear();
        self.details_cache.clear();
    }
}

impl Default for Hub {
    fn default() -> Self {
        Self::new(CacheOptions::default())
    }
}
