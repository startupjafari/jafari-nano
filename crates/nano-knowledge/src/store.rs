//! The knowledge store: SQLite tables `kn_*` in the shared `nano.db` (TD-006, TD-021).
//!
//! - `kn_documents` — one row per document: tenant, collection, source name, type,
//!   content hash (dedup), extracted text and headings (for re-indexing).
//! - `kn_chunks` — chunk text, byte offsets, heading path, int8 vector + scale (RAM keeps
//!   only 1-bit sketches of the vectors, see [`VectorSet`]).
//! - `kn_fts` — contentless FTS5 (bm25) over the stemmed column; rowid = chunk id.
//! - `kn_meta` — schema version and the embedder the stored vectors belong to.
//!
//! Every query filters by `TenantId`. Heavy work (parsing, chunking, embedding) runs
//! outside the connection lock; only the final transaction holds it.

use crate::analyze::{analyze, fts_query, query_terms};
use crate::chunk::{ChunkParams, HeuristicTokenCounter, TokenCounter, chunk};
use crate::extract::pdf::PdfExtractor;
use crate::extract::{DocType, ExtractLimits, ExtractedDoc, Heading, detect, extract_non_pdf, extract_non_pdf_owned};
use crate::paths::{PathPolicy, read_limited, resolve, walk};
use crate::search::{Reranker, SearchHit, SearchMode, SearchOptions, SearchResults, rrf_weighted};
use crate::vector::{QVec, VectorSet, dot_i8, from_blob, quantize, rank_exact, to_blob};
use nano_core::config::KnowledgeConfig;
use nano_core::{EmbedKind, Embedder, NanoError, NanoResult, TenantId};
use rusqlite::{Connection, OptionalExtension, params, params_from_iter};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

const SCHEMA_VERSION: &str = "1";
pub const DEFAULT_COLLECTION: &str = "default";
/// Service collection of chat attachments (TTL, hidden from knowledge-base lists).
pub const CHAT_COLLECTION: &str = "_chat";

/// Service collections start with `_` (e.g. [`CHAT_COLLECTION`]). A search without named
/// collections skips them, so a chat attachment never answers a knowledge-base question.
pub fn is_service_collection(name: &str) -> bool {
    name.starts_with('_')
}

/// BM25 candidates are first ranked inside FTS5 with this many times `limit` rows,
/// then filtered by tenant/collection (exact fallback when that is not enough).
const BM25_PREFETCH: usize = 4;
/// Query terms in more than this share of chunks are dropped from the BM25 query.
const BM25_MAX_DF_SHARE: f64 = 0.05;
/// Below this many chunks every query term is kept (nothing to gain).
const BM25_PRUNE_MIN_ROWS: i64 = 2000;
/// Dense search re-scores this many times `limit` sketch candidates (at least
/// [`DENSE_POOL_MIN`]) with the exact int8 vectors (see [`VectorSet`]).
const DENSE_POOL_FACTOR: usize = 8;
const DENSE_POOL_MIN: usize = 256;

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS kn_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS kn_documents (
    id INTEGER PRIMARY KEY,
    uid TEXT NOT NULL UNIQUE,
    tenant TEXT NOT NULL,
    collection TEXT NOT NULL,
    source TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    raw_bytes INTEGER NOT NULL,
    title TEXT,
    text TEXT NOT NULL,
    headings TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    UNIQUE (tenant, collection, content_hash)
);
CREATE INDEX IF NOT EXISTS kn_documents_source ON kn_documents (tenant, collection, source);
CREATE TABLE IF NOT EXISTS kn_chunks (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL REFERENCES kn_documents (id) ON DELETE CASCADE,
    tenant TEXT NOT NULL,
    collection TEXT NOT NULL,
    ord INTEGER NOT NULL,
    start INTEGER NOT NULL,
    end INTEGER NOT NULL,
    heading TEXT NOT NULL,
    tokens INTEGER NOT NULL,
    text TEXT NOT NULL,
    vec BLOB,
    vec_scale REAL
);
CREATE INDEX IF NOT EXISTS kn_chunks_doc ON kn_chunks (doc_id);
CREATE INDEX IF NOT EXISTS kn_chunks_tenant ON kn_chunks (tenant, collection);
CREATE VIRTUAL TABLE IF NOT EXISTS kn_fts USING fts5 (
    body, tokenize = 'unicode61 remove_diacritics 0', content = '', contentless_delete = 1
);
-- Document frequencies for pruning very common query terms (see bm25_candidates).
CREATE VIRTUAL TABLE IF NOT EXISTS kn_fts_vocab USING fts5vocab(kn_fts, 'row');
INSERT OR IGNORE INTO kn_meta (key, value)
    SELECT 'total_raw_bytes', COALESCE(SUM(raw_bytes), 0) FROM kn_documents;
-- Running total for the max_total_mb quota (a SUM() per insert would be quadratic).
CREATE TRIGGER IF NOT EXISTS kn_documents_total_ai AFTER INSERT ON kn_documents BEGIN
    UPDATE kn_meta SET value = CAST(value AS INTEGER) + NEW.raw_bytes WHERE key = 'total_raw_bytes';
END;
CREATE TRIGGER IF NOT EXISTS kn_documents_total_ad AFTER DELETE ON kn_documents BEGIN
    UPDATE kn_meta SET value = CAST(value AS INTEGER) - OLD.raw_bytes WHERE key = 'total_raw_bytes';
END;
"#;

/// Store wiring that does not belong in `config.toml`.
#[derive(Debug, Clone)]
pub struct StoreOptions {
    pub pdf: PdfExtractor,
    pub limits: ExtractLimits,
    pub token_counter: Arc<dyn TokenCounter>,
    pub reranker: Option<Arc<dyn Reranker>>,
    /// Texts per `Embedder::embed` call during ingestion.
    pub embed_batch: usize,
}

impl Default for StoreOptions {
    fn default() -> Self {
        StoreOptions {
            pdf: PdfExtractor::default(),
            limits: ExtractLimits::default(),
            token_counter: Arc::new(HeuristicTokenCounter),
            reranker: None,
            embed_batch: 64,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentInfo {
    pub id: String,
    pub tenant: String,
    pub collection: String,
    pub source: String,
    pub doc_type: DocType,
    pub content_hash: String,
    pub raw_bytes: u64,
    pub text_bytes: u64,
    pub chunks: u64,
    pub title: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AddStatus {
    Added,
    /// A document with the same source name was replaced (update / re-index).
    Replaced,
    /// Identical content already exists in this collection; nothing was written.
    Duplicate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AddOutcome {
    pub status: AddStatus,
    pub document: DocumentInfo,
    pub elapsed_ms: f64,
}

/// Input of [`KnowledgeStore::add_bytes`].
#[derive(Debug, Clone)]
pub struct AddRequest<'a> {
    pub tenant: &'a TenantId,
    pub collection: &'a str,
    /// File name or title; path components are stripped.
    pub source: &'a str,
    pub bytes: &'a [u8],
    /// Replace an existing document with the same source name (default true).
    pub replace_same_source: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct KnowledgeStats {
    pub documents: u64,
    pub chunks: u64,
    pub raw_bytes: u64,
    pub text_bytes: u64,
    pub vectors: u64,
    /// On-disk size of all `kn_*` tables and indexes (whole store, all tenants).
    pub index_bytes: u64,
    pub collections: Vec<(String, u64)>,
    pub embedder: Option<String>,
    pub dense_ready: bool,
}

/// The knowledge engine's storage and search.
#[derive(Debug)]
pub struct KnowledgeStore {
    conn: Mutex<Connection>,
    cfg: KnowledgeConfig,
    opts: StoreOptions,
    embedder: Option<Arc<dyn Embedder>>,
    dense_ready: AtomicBool,
    vectors: Mutex<HashMap<String, Arc<VectorSet>>>,
    /// Cached `COUNT(*)` of chunks (all tenants); -1 = unknown, reset on writes.
    chunk_rows: AtomicI64,
}

fn db(e: rusqlite::Error) -> NanoError {
    if let rusqlite::Error::SqliteFailure(f, _) = &e
        && matches!(f.code, rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked)
    {
        return NanoError::NotReady(format!("knowledge db busy: {e}"));
    }
    NanoError::Internal(format!("knowledge db: {e}"))
}

fn now_secs() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Collection names: 1–64 chars, letters/digits/`_-.`.
pub fn validate_collection(name: &str) -> NanoResult<()> {
    let ok = !name.is_empty()
        && name.chars().count() <= 64
        && name.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.'));
    if ok { Ok(()) } else { Err(NanoError::InvalidInput(format!("invalid collection name `{name}`"))) }
}

/// Keep the last path component, drop control characters, cap at 255 chars.
pub fn sanitize_source(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let clean: String = base.chars().filter(|c| !c.is_control()).take(255).collect();
    let clean = clean.trim().to_string();
    if clean.is_empty() || clean == "." || clean == ".." { "document".to_string() } else { clean }
}

/// One document as needed by [`KnowledgeStore::reindex`].
struct ReindexRow {
    tenant: String,
    collection: String,
    source: String,
    text: String,
    title: Option<String>,
    headings: String,
}

/// Prepared chunk rows for insertion. The chunk text is not copied here: it is
/// `doc.text[start..end]`, sliced when the row is written (one copy of a large document
/// less at the peak).
struct PreparedChunk {
    ord: usize,
    start: usize,
    end: usize,
    heading: String,
    tokens: usize,
    stem: String,
    vec: Option<QVec>,
}

/// Bytes to ingest: borrowed (copied only where a format needs it) or owned (text
/// formats decode the buffer in place and free it before chunking).
enum Input<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl Input<'_> {
    fn bytes(&self) -> &[u8] {
        match self {
            Input::Borrowed(b) => b,
            Input::Owned(v) => v,
        }
    }
}

/// Position of one stored chunk (no text): what [`KnowledgeStore::document_spans`]
/// returns for reading a whole document part by part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkSpan {
    /// Row id of the chunk (used to read a run of chunks back).
    pub id: i64,
    pub ord: usize,
    /// Byte range in the document's extracted text (chunks overlap).
    pub start: usize,
    pub end: usize,
    /// Estimated tokens of the chunk text (the store's token counter).
    pub tokens: usize,
}

/// A document with the positions of its chunks, in order.
#[derive(Debug, Clone, PartialEq)]
pub struct DocumentSpans {
    pub info: DocumentInfo,
    /// Row id of the document (reads of its chunks are checked against it).
    pub doc_row: i64,
    pub spans: Vec<ChunkSpan>,
}

impl KnowledgeStore {
    /// Open (and migrate) the store in the SQLite file at `path` (normally `nano.db`).
    /// `embedder = None` gives a BM25-only store.
    pub fn open(
        path: &Path,
        cfg: KnowledgeConfig,
        embedder: Option<Arc<dyn Embedder>>,
        opts: StoreOptions,
    ) -> NanoResult<Self> {
        if let Some(dir) = path.parent()
            && !dir.as_os_str().is_empty()
        {
            std::fs::create_dir_all(dir)?;
        }
        let conn = Connection::open(path).map_err(db)?;
        conn.pragma_update(None, "journal_mode", "WAL").map_err(db)?;
        conn.pragma_update(None, "synchronous", "NORMAL").map_err(db)?;
        Self::init(conn, cfg, embedder, opts)
    }

    /// In-memory store (tests, evaluation).
    pub fn open_in_memory(
        cfg: KnowledgeConfig,
        embedder: Option<Arc<dyn Embedder>>,
        opts: StoreOptions,
    ) -> NanoResult<Self> {
        Self::init(Connection::open_in_memory().map_err(db)?, cfg, embedder, opts)
    }

    fn init(
        conn: Connection,
        cfg: KnowledgeConfig,
        embedder: Option<Arc<dyn Embedder>>,
        opts: StoreOptions,
    ) -> NanoResult<Self> {
        conn.busy_timeout(std::time::Duration::from_secs(5)).map_err(db)?;
        conn.pragma_update(None, "foreign_keys", "ON").map_err(db)?;
        conn.execute_batch(SCHEMA).map_err(db)?;
        let version: Option<String> = conn
            .query_row("SELECT value FROM kn_meta WHERE key = 'schema_version'", [], |r| r.get(0))
            .optional()
            .map_err(db)?;
        match version.as_deref() {
            None => {
                conn.execute("INSERT INTO kn_meta (key, value) VALUES ('schema_version', ?1)", [SCHEMA_VERSION])
                    .map_err(db)?;
            }
            Some(SCHEMA_VERSION) => {}
            Some(v) => {
                return Err(NanoError::Unsupported(format!(
                    "knowledge schema version {v} is newer than {SCHEMA_VERSION}"
                )));
            }
        }
        let dense_ready = match &embedder {
            None => false,
            Some(e) => {
                let stored: Option<String> = conn
                    .query_row("SELECT value FROM kn_meta WHERE key = 'embedder'", [], |r| r.get(0))
                    .optional()
                    .map_err(db)?;
                let current = format!("{}:{}", e.id(), e.dim());
                let vectors: i64 = conn
                    .query_row("SELECT COUNT(*) FROM kn_chunks WHERE vec IS NOT NULL", [], |r| r.get(0))
                    .map_err(db)?;
                match stored {
                    Some(s) if s == current => true,
                    Some(s) if vectors > 0 => {
                        tracing::warn!(stored = %s, current = %current, "knowledge vectors belong to another embedder; dense search disabled until reindex");
                        false
                    }
                    _ => {
                        conn.execute("INSERT OR REPLACE INTO kn_meta (key, value) VALUES ('embedder', ?1)", [&current])
                            .map_err(db)?;
                        true
                    }
                }
            }
        };
        Ok(KnowledgeStore {
            conn: Mutex::new(conn),
            cfg,
            opts,
            embedder,
            dense_ready: AtomicBool::new(dense_ready),
            vectors: Mutex::new(HashMap::new()),
            chunk_rows: AtomicI64::new(-1),
        })
    }

    fn conn(&self) -> MutexGuard<'_, Connection> {
        // A panic while holding the lock cannot leave a half-applied transaction
        // (rusqlite rolls back on drop), so a poisoned lock is safe to reuse.
        self.conn.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn invalidate_vectors(&self, tenant: &str) {
        self.vectors.lock().unwrap_or_else(|e| e.into_inner()).remove(tenant);
        self.chunk_rows.store(-1, Ordering::Relaxed);
    }

    pub fn config(&self) -> &KnowledgeConfig {
        &self.cfg
    }

    pub fn dense_ready(&self) -> bool {
        self.dense_ready.load(Ordering::Relaxed) && self.embedder.is_some()
    }

    /// The embedder of the dense index (also ranks passages of inline documents).
    pub fn embedder(&self) -> Option<&Arc<dyn Embedder>> {
        self.embedder.as_ref()
    }

    pub fn embedder_id(&self) -> Option<&str> {
        self.embedder.as_deref().map(|e| e.id())
    }

    fn max_file_bytes(&self) -> u64 {
        self.cfg.max_file_mb.saturating_mul(1024 * 1024)
    }

    fn chunk_params(&self) -> ChunkParams {
        ChunkParams::new(self.cfg.chunk_tokens as usize, self.cfg.chunk_overlap_tokens as usize)
    }

    // ---------------------------------------------------------------- ingestion

    /// Ingest a file under one of the policy's roots (path traversal and symlink
    /// escapes are rejected; the source name is the path relative to the root).
    pub fn add_file(
        &self,
        tenant: &TenantId,
        collection: &str,
        path: &Path,
        policy: &PathPolicy,
    ) -> NanoResult<AddOutcome> {
        let resolved = resolve(path, policy)?;
        let bytes = read_limited(&resolved, self.max_file_bytes())?;
        self.add_inner(tenant, collection, &resolved.display, Input::Owned(bytes), true)
    }

    /// Ingest every supported file under a directory. Per-file results; one bad file
    /// does not stop the rest.
    pub fn add_dir(
        &self,
        tenant: &TenantId,
        collection: &str,
        dir: &Path,
        policy: &PathPolicy,
    ) -> NanoResult<Vec<(String, NanoResult<AddOutcome>)>> {
        let accept = |p: &Path| p.extension().and_then(|e| e.to_str()).and_then(DocType::from_extension).is_some();
        let files = walk(dir, policy, accept)?;
        Ok(files
            .into_iter()
            .map(|f| {
                let r = read_limited(&f, self.max_file_bytes())
                    .and_then(|bytes| self.add_inner(tenant, collection, &f.display, Input::Owned(bytes), true));
                (f.display, r)
            })
            .collect())
    }

    /// Ingest a document given as bytes (uploads). The type is detected from content.
    pub fn add_bytes(&self, req: &AddRequest<'_>) -> NanoResult<AddOutcome> {
        let source = sanitize_source(req.source);
        self.add_inner(req.tenant, req.collection, &source, Input::Borrowed(req.bytes), req.replace_same_source)
    }

    /// [`add_bytes`](Self::add_bytes) taking ownership of the buffer: text documents are
    /// decoded in place and the raw bytes are freed before chunking, which lowers the peak
    /// memory of a large upload (`docs/platform/long-documents.md`).
    pub fn add_bytes_owned(
        &self,
        tenant: &TenantId,
        collection: &str,
        source: &str,
        bytes: Vec<u8>,
        replace_same_source: bool,
    ) -> NanoResult<AddOutcome> {
        let source = sanitize_source(source);
        self.add_inner(tenant, collection, &source, Input::Owned(bytes), replace_same_source)
    }

    fn add_inner(
        &self,
        tenant: &TenantId,
        collection: &str,
        source: &str,
        input: Input<'_>,
        replace: bool,
    ) -> NanoResult<AddOutcome> {
        let t0 = Instant::now();
        let bytes = input.bytes();
        let raw_len = bytes.len();
        validate_collection(collection)?;
        if tenant.as_str().is_empty() {
            return Err(NanoError::InvalidInput("empty tenant".into()));
        }
        if bytes.len() as u64 > self.max_file_bytes() {
            return Err(NanoError::ResourceExhausted(format!(
                "`{source}` is {} bytes, limit {} MB (knowledge.max_file_mb)",
                bytes.len(),
                self.cfg.max_file_mb
            )));
        }
        let hash = hex(&Sha256::digest(bytes));
        if let Some(existing) = self.find_by_hash(tenant, collection, &hash)? {
            return Ok(AddOutcome { status: AddStatus::Duplicate, document: existing, elapsed_ms: ms(t0) });
        }
        self.check_quota(tenant, collection, source, bytes.len() as u64, replace)?;

        let kind = detect(bytes, source)?;
        let doc = match (kind, input) {
            (DocType::Pdf, input) => self.opts.pdf.extract(input.bytes())?,
            (other, Input::Owned(v)) => extract_non_pdf_owned(other, v, &self.opts.limits)?,
            (other, Input::Borrowed(b)) => extract_non_pdf(other, b, &self.opts.limits)?,
        };
        if doc.text.trim().is_empty() {
            return Err(NanoError::InvalidInput(format!("`{source}` contains no text")));
        }
        let prepared = self.prepare_chunks(&doc, source)?;

        let mut conn = self.conn();
        let tx = conn.transaction().map_err(db)?;
        // Re-check under the lock: a concurrent ingestion may have added it meanwhile.
        if let Some(existing) = find_by_hash_tx(&tx, tenant, collection, &hash)? {
            return Ok(AddOutcome { status: AddStatus::Duplicate, document: existing, elapsed_ms: ms(t0) });
        }
        let mut status = AddStatus::Added;
        if replace {
            let old: Vec<i64> = {
                let mut st = tx
                    .prepare("SELECT id FROM kn_documents WHERE tenant = ?1 AND collection = ?2 AND source = ?3")
                    .map_err(db)?;
                st.query_map(params![tenant.as_str(), collection, source], |r| r.get(0))
                    .map_err(db)?
                    .collect::<Result<_, _>>()
                    .map_err(db)?
            };
            for id in old {
                delete_doc_rows(&tx, id)?;
                status = AddStatus::Replaced;
            }
        }
        let uid = format!("doc_{}", uuid::Uuid::new_v4().simple());
        let now = now_secs();
        let headings_json = serde_json::to_string(&doc.headings).map_err(|e| NanoError::Internal(e.to_string()))?;
        tx.execute(
            "INSERT INTO kn_documents (uid, tenant, collection, source, doc_type, content_hash, raw_bytes, title, text, headings, chunk_count, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?12)",
            params![
                uid,
                tenant.as_str(),
                collection,
                source,
                kind.as_str(),
                hash,
                raw_len as i64,
                doc.title,
                doc.text,
                headings_json,
                prepared.len() as i64,
                now
            ],
        )
        .map_err(db)?;
        let doc_id = tx.last_insert_rowid();
        insert_chunks(&tx, doc_id, tenant.as_str(), collection, &doc.text, &prepared)?;
        tx.commit().map_err(db)?;
        drop(conn);
        self.invalidate_vectors(tenant.as_str());

        let info = DocumentInfo {
            id: uid,
            tenant: tenant.to_string(),
            collection: collection.to_string(),
            source: source.to_string(),
            doc_type: kind,
            content_hash: hash,
            raw_bytes: raw_len as u64,
            text_bytes: doc.text.len() as u64,
            chunks: prepared.len() as u64,
            title: doc.title,
            created_at: now,
            updated_at: now,
        };
        Ok(AddOutcome { status, document: info, elapsed_ms: ms(t0) })
    }

    fn check_quota(
        &self,
        tenant: &TenantId,
        collection: &str,
        source: &str,
        add: u64,
        replace: bool,
    ) -> NanoResult<()> {
        let conn = self.conn();
        let total: i64 = conn
            .query_row("SELECT CAST(value AS INTEGER) FROM kn_meta WHERE key = 'total_raw_bytes'", [], |r| r.get(0))
            .map_err(db)?;
        let replaced: i64 = if replace {
            conn.query_row(
                "SELECT COALESCE(SUM(raw_bytes), 0) FROM kn_documents WHERE tenant = ?1 AND collection = ?2 AND source = ?3",
                params![tenant.as_str(), collection, source],
                |r| r.get(0),
            )
            .map_err(db)?
        } else {
            0
        };
        let limit = self.cfg.max_total_mb.saturating_mul(1024 * 1024);
        let after = (total - replaced).max(0) as u64 + add;
        if after > limit {
            return Err(NanoError::ResourceExhausted(format!(
                "knowledge store would hold {after} bytes, limit {} MB (knowledge.max_total_mb)",
                self.cfg.max_total_mb
            )));
        }
        Ok(())
    }

    /// Chunk, stem and embed (outside the DB lock). Embedding inputs are built one batch
    /// at a time (not for the whole document at once).
    fn prepare_chunks(&self, doc: &ExtractedDoc, source: &str) -> NanoResult<Vec<PreparedChunk>> {
        let chunks = chunk(doc, self.chunk_params(), self.opts.token_counter.as_ref());
        let title = doc.title.as_deref().unwrap_or("");
        let mut out: Vec<PreparedChunk> = chunks
            .into_iter()
            .map(|c| {
                let text = &doc.text[c.start..c.end];
                // Contextual header: title/heading words make chunks findable by topic.
                let header = context_header(title, source, &c.heading_path, text);
                let stem = analyze(&format!("{header}\n{text}"));
                PreparedChunk {
                    ord: c.ord,
                    start: c.start,
                    end: c.end,
                    heading: c.heading_path,
                    tokens: c.tokens,
                    stem,
                    vec: None,
                }
            })
            .collect();
        if self.dense_ready()
            && let Some(emb) = &self.embedder
        {
            let batch = self.opts.embed_batch.max(1);
            for group in out.chunks_mut(batch) {
                let inputs: Vec<String> = group
                    .iter()
                    .map(|c| {
                        let text = &doc.text[c.start..c.end];
                        format!("{}\n{}", context_header(title, source, &c.heading, text), text)
                    })
                    .collect();
                let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
                let vecs = emb.embed(&refs, EmbedKind::Passage)?;
                if vecs.len() != refs.len() || vecs.iter().any(|v| v.len() != emb.dim()) {
                    return Err(NanoError::backend(emb.id(), "embedder returned wrong shape"));
                }
                for (c, v) in group.iter_mut().zip(vecs) {
                    c.vec = Some(quantize(&v));
                }
            }
        }
        Ok(out)
    }

    fn find_by_hash(&self, tenant: &TenantId, collection: &str, hash: &str) -> NanoResult<Option<DocumentInfo>> {
        let conn = self.conn();
        find_by_hash_tx(&conn, tenant, collection, hash)
    }

    // ---------------------------------------------------------------- operations

    pub fn list(&self, tenant: &TenantId, collection: Option<&str>) -> NanoResult<Vec<DocumentInfo>> {
        let conn = self.conn();
        let mut st = conn
            .prepare(&format!(
                "SELECT {DOC_COLS} FROM kn_documents WHERE tenant = ?1 AND (?2 IS NULL OR collection = ?2) ORDER BY collection, source, id"
            ))
            .map_err(db)?;
        st.query_map(params![tenant.as_str(), collection], doc_row).map_err(db)?.collect::<Result<_, _>>().map_err(db)
    }

    pub fn get(&self, tenant: &TenantId, id: &str) -> NanoResult<DocumentInfo> {
        let conn = self.conn();
        conn.query_row(
            &format!("SELECT {DOC_COLS} FROM kn_documents WHERE tenant = ?1 AND uid = ?2"),
            params![tenant.as_str(), id],
            doc_row,
        )
        .optional()
        .map_err(db)?
        .ok_or_else(|| NanoError::NotFound { kind: "document", id: id.to_string() })
    }

    /// Extracted text of a document (what citation offsets refer to).
    pub fn document_text(&self, tenant: &TenantId, id: &str) -> NanoResult<String> {
        let conn = self.conn();
        conn.query_row(
            "SELECT text FROM kn_documents WHERE tenant = ?1 AND uid = ?2",
            params![tenant.as_str(), id],
            |r| r.get(0),
        )
        .optional()
        .map_err(db)?
        .ok_or_else(|| NanoError::NotFound { kind: "document", id: id.to_string() })
    }

    /// A document and the positions of its chunks in order, without any text: the plan
    /// for reading the whole document part by part ([`crate::digest`]). Memory is a few
    /// dozen bytes per chunk, so even a 50 MB text (~60k chunks) costs ~2 MB here.
    pub fn document_spans(&self, tenant: &TenantId, id: &str) -> NanoResult<DocumentSpans> {
        let info = self.get(tenant, id)?;
        let conn = self.conn();
        let doc_row: i64 = conn
            .query_row(
                "SELECT id FROM kn_documents WHERE tenant = ?1 AND uid = ?2",
                params![tenant.as_str(), id],
                |r| r.get(0),
            )
            .optional()
            .map_err(db)?
            .ok_or_else(|| NanoError::NotFound { kind: "document", id: id.to_string() })?;
        let mut st = conn
            .prepare("SELECT id, ord, start, end, tokens FROM kn_chunks WHERE doc_id = ?1 ORDER BY ord")
            .map_err(db)?;
        let spans = st
            .query_map([doc_row], |r| {
                Ok(ChunkSpan {
                    id: r.get(0)?,
                    ord: r.get::<_, i64>(1)? as usize,
                    start: r.get::<_, i64>(2)? as usize,
                    end: r.get::<_, i64>(3)? as usize,
                    tokens: r.get::<_, i64>(4)? as usize,
                })
            })
            .map_err(db)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(db)?;
        Ok(DocumentSpans { info, doc_row, spans })
    }

    /// The text covered by a run of consecutive chunks of a document (from
    /// [`document_spans`](Self::document_spans)), stitched without the chunk overlap:
    /// each chunk contributes only the bytes after the previous one's end, and a gap
    /// between chunks becomes a paragraph break. `from` is the byte offset where the
    /// previous run ended (`None` = start at the first chunk), so consecutive runs never
    /// repeat text. Fails with `conflict` when the document was re-indexed or deleted
    /// meanwhile.
    pub fn read_span_text(&self, doc_row: i64, spans: &[ChunkSpan], from: Option<usize>) -> NanoResult<String> {
        let (Some(first), Some(last)) = (spans.first(), spans.last()) else { return Ok(String::new()) };
        let conn = self.conn();
        // `+doc_id`: walk the rowid range of this run, not every chunk of the document.
        let mut st = conn
            .prepare_cached(
                "SELECT id, start, end, text FROM kn_chunks WHERE +doc_id = ?1 AND id BETWEEN ?2 AND ?3 ORDER BY id",
            )
            .map_err(db)?;
        let lo = first.id.min(last.id);
        let hi = first.id.max(last.id);
        let mut rows: HashMap<i64, (usize, usize, String)> = HashMap::with_capacity(spans.len());
        let mut q = st.query(params![doc_row, lo, hi]).map_err(db)?;
        while let Some(r) = q.next().map_err(db)? {
            let id: i64 = r.get(0).map_err(db)?;
            let start = r.get::<_, i64>(1).map_err(db)? as usize;
            let end = r.get::<_, i64>(2).map_err(db)? as usize;
            rows.insert(id, (start, end, r.get(3).map_err(db)?));
        }
        let changed = || {
            NanoError::NotReady(
                "the document changed while it was being read (re-indexed or deleted); start again".into(),
            )
        };
        let mut out = String::new();
        let mut cursor = from;
        for s in spans {
            let Some((start, end, text)) = rows.get(&s.id) else { return Err(changed()) };
            if (*start, *end) != (s.start, s.end) || text.len() != end.saturating_sub(*start) {
                return Err(changed());
            }
            let skip = match cursor {
                Some(c) if c >= *end => continue,
                Some(c) if c > *start => c - start,
                Some(c) if c < *start => {
                    // The gap is whitespace the chunker left out: one byte is a space
                    // between sentences, more is a paragraph break.
                    if !out.is_empty() {
                        out.push_str(if *start - c <= 1 { " " } else { "\n\n" });
                    }
                    0
                }
                _ => 0,
            };
            let Some(piece) = text.get(skip..) else { return Err(changed()) };
            out.push_str(piece);
            cursor = Some(*end);
        }
        Ok(out)
    }

    pub fn delete(&self, tenant: &TenantId, id: &str) -> NanoResult<()> {
        let mut conn = self.conn();
        let tx = conn.transaction().map_err(db)?;
        let row: Option<i64> = tx
            .query_row(
                "SELECT id FROM kn_documents WHERE tenant = ?1 AND uid = ?2",
                params![tenant.as_str(), id],
                |r| r.get(0),
            )
            .optional()
            .map_err(db)?;
        let Some(doc_id) = row else { return Err(NanoError::NotFound { kind: "document", id: id.to_string() }) };
        delete_doc_rows(&tx, doc_id)?;
        tx.commit().map_err(db)?;
        drop(conn);
        self.invalidate_vectors(tenant.as_str());
        Ok(())
    }

    /// Delete a whole collection of a tenant; returns the number of documents removed.
    pub fn delete_collection(&self, tenant: &TenantId, collection: &str) -> NanoResult<u64> {
        let mut conn = self.conn();
        let tx = conn.transaction().map_err(db)?;
        let ids: Vec<i64> = {
            let mut st = tx.prepare("SELECT id FROM kn_documents WHERE tenant = ?1 AND collection = ?2").map_err(db)?;
            st.query_map(params![tenant.as_str(), collection], |r| r.get(0))
                .map_err(db)?
                .collect::<Result<_, _>>()
                .map_err(db)?
        };
        for id in &ids {
            delete_doc_rows(&tx, *id)?;
        }
        tx.commit().map_err(db)?;
        drop(conn);
        self.invalidate_vectors(tenant.as_str());
        Ok(ids.len() as u64)
    }

    /// Re-chunk and re-embed from the stored text: one document, or (with `None`)
    /// everything of every tenant — the latter also re-binds the store to the current
    /// embedder after an embedder change. Returns the number of documents processed.
    pub fn reindex(&self, tenant: Option<&TenantId>, id: Option<&str>) -> NanoResult<u64> {
        let full = tenant.is_none() && id.is_none();
        if full && let Some(e) = &self.embedder {
            // Vectors computed below belong to the current embedder.
            self.dense_ready.store(true, Ordering::Relaxed);
            let current = format!("{}:{}", e.id(), e.dim());
            self.conn()
                .execute("INSERT OR REPLACE INTO kn_meta (key, value) VALUES ('embedder', ?1)", [&current])
                .map_err(db)?;
        }
        // Ids first, one document's text at a time: reindexing a large store must not
        // hold every document in memory.
        let ids: Vec<i64> = {
            let conn = self.conn();
            let mut st = conn
                .prepare(
                    "SELECT id FROM kn_documents
                     WHERE (?1 IS NULL OR tenant = ?1) AND (?2 IS NULL OR uid = ?2) ORDER BY id",
                )
                .map_err(db)?;
            st.query_map(params![tenant.map(TenantId::as_str), id], |r| r.get(0))
                .map_err(db)?
                .collect::<Result<_, _>>()
                .map_err(db)?
        };
        if ids.is_empty()
            && let Some(id) = id
        {
            return Err(NanoError::NotFound { kind: "document", id: id.to_string() });
        }
        let mut touched = std::collections::HashSet::new();
        let mut done = 0u64;
        for doc_id in &ids {
            let row = self.conn().query_row(
                "SELECT tenant, collection, source, text, title, headings FROM kn_documents WHERE id = ?1",
                [doc_id],
                |r| {
                    Ok(ReindexRow {
                        tenant: r.get(0)?,
                        collection: r.get(1)?,
                        source: r.get(2)?,
                        text: r.get(3)?,
                        title: r.get(4)?,
                        headings: r.get(5)?,
                    })
                },
            );
            let row = match row {
                Ok(r) => r,
                // Deleted concurrently since the id list was read.
                Err(rusqlite::Error::QueryReturnedNoRows) => continue,
                Err(e) => return Err(db(e)),
            };
            let ReindexRow { tenant: ten, collection: coll, source, text, title, headings } = row;
            let headings: Vec<Heading> = serde_json::from_str(&headings).unwrap_or_default();
            let doc = ExtractedDoc { text, headings, title };
            let prepared = self.prepare_chunks(&doc, &source)?;
            let mut conn = self.conn();
            let tx = conn.transaction().map_err(db)?;
            tx.execute("DELETE FROM kn_fts WHERE rowid IN (SELECT id FROM kn_chunks WHERE doc_id = ?1)", [doc_id])
                .map_err(db)?;
            tx.execute("DELETE FROM kn_chunks WHERE doc_id = ?1", [doc_id]).map_err(db)?;
            insert_chunks(&tx, *doc_id, &ten, &coll, &doc.text, &prepared)?;
            tx.execute(
                "UPDATE kn_documents SET chunk_count = ?1, updated_at = ?2 WHERE id = ?3",
                params![prepared.len() as i64, now_secs(), doc_id],
            )
            .map_err(db)?;
            tx.commit().map_err(db)?;
            touched.insert(ten);
            done += 1;
        }
        for t in touched {
            self.invalidate_vectors(&t);
        }
        Ok(done)
    }

    /// Counts and sizes for one tenant (`Some`) or the whole store (`None`).
    pub fn stats(&self, tenant: Option<&TenantId>) -> NanoResult<KnowledgeStats> {
        let conn = self.conn();
        let t = tenant.map(TenantId::as_str);
        let (documents, raw_bytes, text_bytes): (i64, i64, i64) = conn
            .query_row(
                "SELECT COUNT(*), COALESCE(SUM(raw_bytes), 0), COALESCE(SUM(length(CAST(text AS BLOB))), 0)
                 FROM kn_documents WHERE ?1 IS NULL OR tenant = ?1",
                [t],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .map_err(db)?;
        let (chunks, vectors): (i64, i64) = conn
            .query_row("SELECT COUNT(*), COUNT(vec) FROM kn_chunks WHERE ?1 IS NULL OR tenant = ?1", [t], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .map_err(db)?;
        let index_bytes: i64 = conn
            .query_row("SELECT COALESCE(SUM(pgsize), 0) FROM dbstat WHERE name LIKE 'kn\\_%' ESCAPE '\\'", [], |r| {
                r.get(0)
            })
            .unwrap_or(0);
        let mut st = conn
            .prepare(
                "SELECT collection, COUNT(*) FROM kn_documents WHERE ?1 IS NULL OR tenant = ?1 GROUP BY collection ORDER BY collection",
            )
            .map_err(db)?;
        let collections = st
            .query_map([t], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u64)))
            .map_err(db)?
            .collect::<Result<_, _>>()
            .map_err(db)?;
        Ok(KnowledgeStats {
            documents: documents as u64,
            chunks: chunks as u64,
            raw_bytes: raw_bytes as u64,
            text_bytes: text_bytes as u64,
            vectors: vectors as u64,
            index_bytes: index_bytes as u64,
            collections,
            embedder: self.embedder.as_deref().map(|e| e.id().to_string()),
            dense_ready: self.dense_ready(),
        })
    }

    // ---------------------------------------------------------------- search

    /// Hybrid search (BM25 + dense → RRF → optional rerank) inside one tenant.
    pub fn search(&self, tenant: &TenantId, query: &str, opts: &SearchOptions) -> NanoResult<SearchResults> {
        let t0 = Instant::now();
        if query.trim().is_empty() {
            return Err(NanoError::InvalidInput("empty query".into()));
        }
        for c in &opts.collections {
            validate_collection(c)?;
        }
        let k = opts.k.clamp(1, 100);
        let candidates = opts.candidates.max(k).min(1000);
        let mode = match opts.mode {
            SearchMode::Dense | SearchMode::Hybrid if !self.dense_ready() => {
                if opts.mode == SearchMode::Dense {
                    return Err(NanoError::NotReady("dense search needs a ready embedder (reindex?)".into()));
                }
                SearchMode::Bm25
            }
            m => m,
        };

        // Restricted to documents: their internal ids (none of the tenant's → no hits).
        let docs = if opts.documents.is_empty() { None } else { Some(self.document_rows(tenant, &opts.documents)?) };
        if docs.as_ref().is_some_and(Vec::is_empty) {
            return Ok(SearchResults {
                hits: Vec::new(),
                mode,
                reranked: false,
                bm25_ms: 0.0,
                dense_ms: 0.0,
                total_ms: ms(t0),
            });
        }

        let tb = Instant::now();
        let bm25: Vec<(i64, f32)> = match (&docs, mode) {
            (_, SearchMode::Dense) => Vec::new(),
            (Some(d), _) => self.bm25_in_documents(query, d, candidates)?,
            (None, _) => self.bm25_candidates(tenant, query, &opts.collections, candidates)?,
        };
        let bm25_ms = ms(tb);
        let td = Instant::now();
        let dense: Vec<(i64, f32)> = if mode != SearchMode::Bm25 {
            let mut d = match &docs {
                Some(d) => self.dense_in_documents(query, d, candidates)?,
                None => self.dense_candidates(tenant, query, &opts.collections, candidates)?,
            };
            d.retain(|&(_, s)| s > opts.min_dense_score);
            d
        } else {
            Vec::new()
        };
        let dense_ms = ms(td);

        let fused: Vec<(i64, f32)> = match mode {
            // bm25() is negative (lower = better); expose a positive score.
            SearchMode::Bm25 => bm25.iter().map(|&(id, s)| (id, -s)).collect(),
            SearchMode::Dense => dense.clone(),
            SearchMode::Hybrid => {
                let a: Vec<i64> = bm25.iter().map(|x| x.0).collect();
                let b: Vec<i64> = dense.iter().map(|x| x.0).collect();
                rrf_weighted(&[(&a, opts.bm25_weight.max(0.0)), (&b, 1.0)], opts.rrf_k)
            }
        };
        let reranker = self.opts.reranker.as_ref().filter(|_| opts.rerank);
        let pool = if reranker.is_some() { opts.rerank_pool.max(k) } else { k };
        let top: Vec<(i64, f32)> = fused.into_iter().take(pool).collect();
        let ids: Vec<i64> = top.iter().map(|x| x.0).collect();
        let mut rows = self.fetch_hits(tenant, &ids)?;
        let bm25_pos: HashMap<i64, (usize, f32)> =
            bm25.iter().enumerate().map(|(i, &(id, s))| (id, (i + 1, s))).collect();
        let dense_pos: HashMap<i64, (usize, f32)> =
            dense.iter().enumerate().map(|(i, &(id, s))| (id, (i + 1, s))).collect();
        let mut hits: Vec<SearchHit> = top
            .iter()
            .filter_map(|&(id, score)| {
                let mut h = rows.remove(&id)?;
                h.score = score;
                h.bm25_rank = bm25_pos.get(&id).map(|x| x.0);
                h.bm25_score = bm25_pos.get(&id).map(|x| x.1);
                h.dense_rank = dense_pos.get(&id).map(|x| x.0);
                h.dense_score = dense_pos.get(&id).map(|x| x.1);
                Some(h)
            })
            .collect();
        let mut reranked = false;
        if let Some(r) = reranker
            && !hits.is_empty()
        {
            let texts: Vec<&str> = hits.iter().map(|h| h.text.as_str()).collect();
            let scores = r.score(query, &texts)?;
            if scores.len() == hits.len() {
                for (h, s) in hits.iter_mut().zip(scores) {
                    h.score = s;
                }
                hits.sort_by(|a, b| b.score.total_cmp(&a.score));
                reranked = true;
            }
        }
        hits.truncate(k);
        Ok(SearchResults { hits, mode, reranked, bm25_ms, dense_ms, total_ms: ms(t0) })
    }

    fn bm25_candidates(
        &self,
        tenant: &TenantId,
        query: &str,
        collections: &[String],
        limit: usize,
    ) -> NanoResult<Vec<(i64, f32)>> {
        let conn = self.conn();
        let terms = self.prune_common_terms(&conn, query_terms(query, 32))?;
        let Some(q) = fts_query(&terms) else { return Ok(Vec::new()) };
        // Stage 1: rank inside FTS5 only. Joining kn_chunks for the tenant filter made
        // SQLite look up every match (tens of thousands of rows at 100k chunks).
        let prefetch = limit.saturating_mul(BM25_PREFETCH).max(limit);
        let ranked: Vec<(i64, f64)> = {
            let mut st = conn
                .prepare_cached("SELECT rowid, bm25(kn_fts) AS s FROM kn_fts WHERE kn_fts MATCH ?1 ORDER BY s LIMIT ?2")
                .map_err(db)?;
            st.query_map(params![q, prefetch as i64], |r| Ok((r.get(0)?, r.get(1)?)))
                .map_err(db)?
                .collect::<Result<_, _>>()
                .map_err(db)?
        };
        // Stage 2: tenant/collection filter by primary key. Exact when it fills `limit`
        // (any better-ranked row of this tenant would be in the prefix too) or when
        // FTS5 returned fewer rows than asked (all matches seen).
        let mut out = Vec::with_capacity(limit);
        {
            let mut owner =
                conn.prepare_cached("SELECT tenant, collection FROM kn_chunks WHERE id = ?1").map_err(db)?;
            for &(id, s) in &ranked {
                let row: Option<(String, String)> =
                    owner.query_row([id], |r| Ok((r.get(0)?, r.get(1)?))).optional().map_err(db)?;
                if let Some((t, c)) = row
                    && t == tenant.as_str()
                    && (if collections.is_empty() { !is_service_collection(&c) } else { collections.contains(&c) })
                {
                    out.push((id, s as f32));
                    if out.len() == limit {
                        break;
                    }
                }
            }
        }
        if out.len() == limit || ranked.len() < prefetch {
            return Ok(out);
        }
        // Other tenants/collections crowd the prefix: exact joined query.
        let (filter, extra) = collection_filter(collections, 3);
        let sql = format!(
            "SELECT c.id, bm25(kn_fts) AS s FROM kn_fts JOIN kn_chunks c ON c.id = kn_fts.rowid
             WHERE kn_fts MATCH ?1 AND c.tenant = ?2 {filter} ORDER BY s LIMIT {limit}"
        );
        let mut st = conn.prepare_cached(&sql).map_err(db)?;
        let mut args: Vec<rusqlite::types::Value> = vec![q.into(), tenant.as_str().to_string().into()];
        args.extend(extra.into_iter().map(rusqlite::types::Value::from));
        st.query_map(params_from_iter(args), |r| Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)? as f32)))
            .map_err(db)?
            .collect::<Result<_, _>>()
            .map_err(db)
    }

    /// Drops query terms that occur in more than [`BM25_MAX_DF_SHARE`] of all chunks
    /// (keeping the rarest one if all are that common). Such terms add almost nothing
    /// to BM25 scores but make FTS5 score most of the index (docs/phases/PHASE-7.md §3.4).
    fn prune_common_terms(&self, conn: &Connection, terms: Vec<String>) -> NanoResult<Vec<String>> {
        if terms.len() < 2 {
            return Ok(terms);
        }
        let mut total = self.chunk_rows.load(Ordering::Relaxed);
        if total < 0 {
            total = conn.query_row("SELECT COUNT(*) FROM kn_chunks", [], |r| r.get(0)).map_err(db)?;
            self.chunk_rows.store(total, Ordering::Relaxed);
        }
        if total < BM25_PRUNE_MIN_ROWS {
            return Ok(terms);
        }
        let cap = (total as f64 * BM25_MAX_DF_SHARE) as i64;
        let mut st = conn.prepare_cached("SELECT doc FROM kn_fts_vocab WHERE term = ?1").map_err(db)?;
        let mut with_df = Vec::with_capacity(terms.len());
        for t in terms {
            let df: i64 = st.query_row([&t], |r| r.get(0)).optional().map_err(db)?.unwrap_or(0);
            with_df.push((t, df));
        }
        if with_df.iter().all(|(_, df)| *df > cap) {
            let rarest = with_df.into_iter().min_by_key(|(_, df)| *df).map(|(t, _)| t);
            return Ok(rarest.into_iter().collect());
        }
        Ok(with_df.into_iter().filter(|(_, df)| *df <= cap).map(|(t, _)| t).collect())
    }

    fn dense_candidates(
        &self,
        tenant: &TenantId,
        query: &str,
        collections: &[String],
        limit: usize,
    ) -> NanoResult<Vec<(i64, f32)>> {
        let Some(emb) = &self.embedder else { return Ok(Vec::new()) };
        let qv = emb.embed(&[query], EmbedKind::Query)?;
        let Some(qv) = qv.into_iter().next() else { return Ok(Vec::new()) };
        let q = quantize(&qv);
        let set = self.tenant_vectors(tenant, emb.dim())?;
        let pool = set.preselect(&q, limit.saturating_mul(DENSE_POOL_FACTOR).max(DENSE_POOL_MIN), collections);
        let rows = self.exact_vectors(tenant, &pool)?;
        Ok(rank_exact(&q, &rows, limit))
    }

    /// Sketches of a tenant's vectors (built once, dropped on writes).
    fn tenant_vectors(&self, tenant: &TenantId, dim: usize) -> NanoResult<Arc<VectorSet>> {
        if let Some(v) = self.vectors.lock().unwrap_or_else(|e| e.into_inner()).get(tenant.as_str()) {
            return Ok(v.clone());
        }
        let set = {
            let conn = self.conn();
            let rows: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM kn_chunks WHERE tenant = ?1 AND vec IS NOT NULL",
                    [tenant.as_str()],
                    |r| r.get(0),
                )
                .map_err(db)?;
            let mut set = VectorSet::with_capacity(dim, rows.max(0) as usize);
            let mut st = conn
                .prepare_cached(
                    "SELECT id, collection, vec FROM kn_chunks WHERE tenant = ?1 AND vec IS NOT NULL ORDER BY id",
                )
                .map_err(db)?;
            let mut rows = st.query([tenant.as_str()]).map_err(db)?;
            let mut buf: Vec<i8> = Vec::with_capacity(dim);
            while let Some(r) = rows.next().map_err(db)? {
                let id: i64 = r.get(0).map_err(db)?;
                let coll = r.get_ref(1).map_err(db)?.as_str().map_err(|e| db(e.into()))?;
                let blob = r.get_ref(2).map_err(db)?.as_blob().map_err(|e| db(e.into()))?;
                buf.clear();
                buf.extend(blob.iter().map(|&x| x as i8));
                set.push(id, coll, &buf);
            }
            set
        };
        let set = Arc::new(set);
        self.vectors.lock().unwrap_or_else(|e| e.into_inner()).insert(tenant.to_string(), set.clone());
        Ok(set)
    }

    /// int8 vectors and scales of `ids` (re-scoring of sketch candidates), in no order.
    fn exact_vectors(&self, tenant: &TenantId, ids: &[i64]) -> NanoResult<Vec<(i64, Vec<i8>, f32)>> {
        let mut out = Vec::with_capacity(ids.len());
        if ids.is_empty() {
            return Ok(out);
        }
        let conn = self.conn();
        let mut st = conn
            .prepare_cached("SELECT vec, vec_scale FROM kn_chunks WHERE id = ?1 AND tenant = ?2 AND vec IS NOT NULL")
            .map_err(db)?;
        for &id in ids {
            let row = st
                .query_row(params![id, tenant.as_str()], |r| {
                    let blob = r.get_ref(0)?.as_blob().map_err(rusqlite::Error::from)?;
                    Ok((from_blob(blob), r.get::<_, f64>(1)? as f32))
                })
                .optional()
                .map_err(db)?;
            if let Some((v, scale)) = row {
                out.push((id, v, scale));
            }
        }
        Ok(out)
    }

    /// Bytes held by cached vector sketches (for RAM accounting).
    pub fn cached_vector_bytes(&self) -> usize {
        self.vectors.lock().unwrap_or_else(|e| e.into_inner()).values().map(|v| v.bytes()).sum()
    }

    /// Internal ids of the tenant's documents among `uids` (unknown ids are skipped).
    fn document_rows(&self, tenant: &TenantId, uids: &[String]) -> NanoResult<Vec<i64>> {
        let conn = self.conn();
        let mut st = conn.prepare_cached("SELECT id FROM kn_documents WHERE tenant = ?1 AND uid = ?2").map_err(db)?;
        let mut out = Vec::with_capacity(uids.len());
        for u in uids {
            if let Some(id) =
                st.query_row(params![tenant.as_str(), u], |r| r.get::<_, i64>(0)).optional().map_err(db)?
                && !out.contains(&id)
            {
                out.push(id);
            }
        }
        Ok(out)
    }

    /// BM25 inside the given documents (exact: one joined query).
    fn bm25_in_documents(&self, query: &str, docs: &[i64], limit: usize) -> NanoResult<Vec<(i64, f32)>> {
        let conn = self.conn();
        let terms = self.prune_common_terms(&conn, query_terms(query, 32))?;
        let Some(q) = fts_query(&terms) else { return Ok(Vec::new()) };
        let ph = (0..docs.len()).map(|i| format!("?{}", i + 2)).collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT c.id, bm25(kn_fts) AS s FROM kn_fts JOIN kn_chunks c ON c.id = kn_fts.rowid
             WHERE kn_fts MATCH ?1 AND c.doc_id IN ({ph}) ORDER BY s LIMIT {limit}"
        );
        let mut st = conn.prepare(&sql).map_err(db)?;
        let mut args: Vec<rusqlite::types::Value> = vec![q.into()];
        args.extend(docs.iter().map(|&d| rusqlite::types::Value::from(d)));
        st.query_map(params_from_iter(args), |r| Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)? as f32)))
            .map_err(db)?
            .collect::<Result<_, _>>()
            .map_err(db)
    }

    /// Exact dense scores over every chunk of the given documents (no sketch pre-selection:
    /// a document has at most tens of thousands of chunks, scored row by row).
    fn dense_in_documents(&self, query: &str, docs: &[i64], limit: usize) -> NanoResult<Vec<(i64, f32)>> {
        let Some(emb) = &self.embedder else { return Ok(Vec::new()) };
        let qv = emb.embed(&[query], EmbedKind::Query)?;
        let Some(qv) = qv.into_iter().next() else { return Ok(Vec::new()) };
        let q = quantize(&qv);
        let conn = self.conn();
        let mut st = conn
            .prepare_cached("SELECT id, vec, vec_scale FROM kn_chunks WHERE doc_id = ?1 AND vec IS NOT NULL")
            .map_err(db)?;
        let mut scored: Vec<(i64, f32)> = Vec::new();
        for &d in docs {
            let mut rows = st.query([d]).map_err(db)?;
            while let Some(r) = rows.next().map_err(db)? {
                let id: i64 = r.get(0).map_err(db)?;
                let blob = r.get_ref(1).map_err(db)?.as_blob().map_err(|e| db(e.into()))?;
                if blob.len() != q.data.len() {
                    continue;
                }
                let scale = r.get::<_, f64>(2).map_err(db)? as f32;
                let v: Vec<i8> = blob.iter().map(|&x| x as i8).collect();
                scored.push((id, dot_i8(&q.data, &v) as f32 * q.scale * scale));
            }
        }
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scored.truncate(limit);
        Ok(scored)
    }

    /// The first `per_doc` chunks (document order) of each of the given documents: what a
    /// question about a whole file ("what is this about?") falls back to when the search
    /// finds nothing specific.
    pub fn leading_hits(&self, tenant: &TenantId, uids: &[String], per_doc: usize) -> NanoResult<Vec<SearchHit>> {
        let docs = self.document_rows(tenant, uids)?;
        let ids: Vec<i64> = {
            let conn = self.conn();
            let mut st =
                conn.prepare_cached("SELECT id FROM kn_chunks WHERE doc_id = ?1 ORDER BY ord LIMIT ?2").map_err(db)?;
            let mut ids = Vec::new();
            for d in docs {
                let rows: Vec<i64> = st
                    .query_map(params![d, per_doc as i64], |r| r.get(0))
                    .map_err(db)?
                    .collect::<Result<_, _>>()
                    .map_err(db)?;
                ids.extend(rows);
            }
            ids
        };
        let mut rows = self.fetch_hits(tenant, &ids)?;
        Ok(ids.iter().filter_map(|id| rows.remove(id)).collect())
    }

    /// Mark a document as used now (`updated_at`): a re-attached duplicate keeps its TTL
    /// counted from the latest upload. Returns the new timestamp.
    pub fn touch(&self, tenant: &TenantId, id: &str) -> NanoResult<i64> {
        let now = now_secs();
        let n = self
            .conn()
            .execute(
                "UPDATE kn_documents SET updated_at = ?3 WHERE tenant = ?1 AND uid = ?2",
                params![tenant.as_str(), id, now],
            )
            .map_err(db)?;
        if n == 0 {
            return Err(NanoError::NotFound { kind: "document", id: id.to_string() });
        }
        Ok(now)
    }

    /// Delete every document of `collection` (all tenants) last updated before `before`
    /// (unix seconds): TTL cleanup of service collections. Returns the number removed.
    pub fn purge_older_than(&self, collection: &str, before: i64) -> NanoResult<u64> {
        let mut conn = self.conn();
        let tx = conn.transaction().map_err(db)?;
        let rows: Vec<(i64, String)> = {
            let mut st = tx
                .prepare("SELECT id, tenant FROM kn_documents WHERE collection = ?1 AND updated_at < ?2")
                .map_err(db)?;
            st.query_map(params![collection, before], |r| Ok((r.get(0)?, r.get(1)?)))
                .map_err(db)?
                .collect::<Result<_, _>>()
                .map_err(db)?
        };
        for (id, _) in &rows {
            delete_doc_rows(&tx, *id)?;
        }
        tx.commit().map_err(db)?;
        drop(conn);
        let mut tenants: Vec<&str> = rows.iter().map(|(_, t)| t.as_str()).collect();
        tenants.sort_unstable();
        tenants.dedup();
        for t in tenants {
            self.invalidate_vectors(t);
        }
        Ok(rows.len() as u64)
    }

    fn fetch_hits(&self, tenant: &TenantId, ids: &[i64]) -> NanoResult<HashMap<i64, SearchHit>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let conn = self.conn();
        let placeholders = (0..ids.len()).map(|i| format!("?{}", i + 2)).collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT c.id, c.ord, d.uid, d.source, c.collection, c.heading, c.text, c.start, c.end
             FROM kn_chunks c JOIN kn_documents d ON d.id = c.doc_id
             WHERE c.tenant = ?1 AND c.id IN ({placeholders})"
        );
        let mut st = conn.prepare(&sql).map_err(db)?;
        let mut args: Vec<rusqlite::types::Value> = vec![tenant.as_str().to_string().into()];
        args.extend(ids.iter().map(|&i| rusqlite::types::Value::from(i)));
        let rows = st
            .query_map(params_from_iter(args), |r| {
                Ok(SearchHit {
                    chunk_id: r.get(0)?,
                    ord: r.get::<_, i64>(1)? as usize,
                    document_id: r.get(2)?,
                    source: r.get(3)?,
                    collection: r.get(4)?,
                    heading_path: r.get(5)?,
                    text: r.get(6)?,
                    start: r.get::<_, i64>(7)? as usize,
                    end: r.get::<_, i64>(8)? as usize,
                    score: 0.0,
                    bm25_rank: None,
                    dense_rank: None,
                    bm25_score: None,
                    dense_score: None,
                })
            })
            .map_err(db)?;
        let mut out = HashMap::new();
        for h in rows {
            let h = h.map_err(db)?;
            out.insert(h.chunk_id, h);
        }
        Ok(out)
    }
}

const DOC_COLS: &str = "uid, tenant, collection, source, doc_type, content_hash, raw_bytes, length(CAST(text AS BLOB)), chunk_count, title, created_at, updated_at";

fn doc_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<DocumentInfo> {
    let kind: String = r.get(4)?;
    Ok(DocumentInfo {
        id: r.get(0)?,
        tenant: r.get(1)?,
        collection: r.get(2)?,
        source: r.get(3)?,
        doc_type: DocType::parse(&kind).unwrap_or(DocType::Text),
        content_hash: r.get(5)?,
        raw_bytes: r.get::<_, i64>(6)? as u64,
        text_bytes: r.get::<_, i64>(7)? as u64,
        chunks: r.get::<_, i64>(8)? as u64,
        title: r.get(9)?,
        created_at: r.get(10)?,
        updated_at: r.get(11)?,
    })
}

fn find_by_hash_tx(
    conn: &Connection,
    tenant: &TenantId,
    collection: &str,
    hash: &str,
) -> NanoResult<Option<DocumentInfo>> {
    conn.query_row(
        &format!("SELECT {DOC_COLS} FROM kn_documents WHERE tenant = ?1 AND collection = ?2 AND content_hash = ?3"),
        params![tenant.as_str(), collection, hash],
        doc_row,
    )
    .optional()
    .map_err(db)
}

fn delete_doc_rows(conn: &Connection, doc_id: i64) -> NanoResult<()> {
    conn.execute("DELETE FROM kn_fts WHERE rowid IN (SELECT id FROM kn_chunks WHERE doc_id = ?1)", [doc_id])
        .map_err(db)?;
    conn.execute("DELETE FROM kn_chunks WHERE doc_id = ?1", [doc_id]).map_err(db)?;
    conn.execute("DELETE FROM kn_documents WHERE id = ?1", [doc_id]).map_err(db)?;
    Ok(())
}

fn insert_chunks(
    conn: &Connection,
    doc_id: i64,
    tenant: &str,
    collection: &str,
    text: &str,
    chunks: &[PreparedChunk],
) -> NanoResult<()> {
    let mut ins = conn
        .prepare_cached(
            "INSERT INTO kn_chunks (doc_id, tenant, collection, ord, start, end, heading, tokens, text, vec, vec_scale)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        )
        .map_err(db)?;
    let mut fts = conn.prepare_cached("INSERT INTO kn_fts (rowid, body) VALUES (?1, ?2)").map_err(db)?;
    for c in chunks {
        ins.execute(params![
            doc_id,
            tenant,
            collection,
            c.ord as i64,
            c.start as i64,
            c.end as i64,
            c.heading,
            c.tokens as i64,
            &text[c.start..c.end],
            c.vec.as_ref().map(to_blob),
            c.vec.as_ref().map(|v| v.scale as f64),
        ])
        .map_err(db)?;
        let id = conn.last_insert_rowid();
        fts.execute(params![id, c.stem]).map_err(db)?;
    }
    Ok(())
}

/// `AND c.collection IN (?n, ...)` with values; empty = every non-service collection.
fn collection_filter(collections: &[String], first: usize) -> (String, Vec<String>) {
    if collections.is_empty() {
        // Service collections (`_chat`, ...) are searched only when named.
        return ("AND substr(c.collection, 1, 1) <> '_'".to_string(), Vec::new());
    }
    let ph = (0..collections.len()).map(|i| format!("?{}", first + i)).collect::<Vec<_>>().join(",");
    (format!("AND c.collection IN ({ph})"), collections.to_vec())
}

/// Title + heading path (+ source name when there is no title), prepended to the
/// indexed/embedded text but not to the stored chunk text.
fn context_header(title: &str, source: &str, heading: &str, text: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    let name = if title.is_empty() { source } else { title };
    if !name.is_empty() && !text.starts_with(name) {
        parts.push(name);
    }
    if !heading.is_empty() && heading != name {
        parts.push(heading);
    }
    parts.join(" › ")
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Store with `rows` raw FTS rows inserted directly (fast, no extraction).
    fn raw_store(rows: &[(&str, &str)]) -> KnowledgeStore {
        let store = KnowledgeStore::open_in_memory(KnowledgeConfig::default(), None, StoreOptions::default()).unwrap();
        {
            let mut conn = store.conn();
            let tx = conn.transaction().unwrap();
            for tenant in ["a", "b"] {
                tx.execute(
                    "INSERT INTO kn_documents (uid, tenant, collection, source, doc_type, content_hash, raw_bytes, text,
                     headings, chunk_count, created_at, updated_at) VALUES (?1, ?1, 'c', 's', 'text', ?1, 1, '', '[]', 0, 0, 0)",
                    [tenant],
                )
                .unwrap();
            }
            for (tenant, body) in rows {
                tx.execute(
                    "INSERT INTO kn_chunks (doc_id, tenant, collection, ord, start, end, heading, tokens, text)
                     VALUES ((SELECT id FROM kn_documents WHERE uid = ?1), ?1, 'c', 0, 0, 0, '', 1, ?2)",
                    [tenant, body],
                )
                .unwrap();
                tx.execute("INSERT INTO kn_fts (rowid, body) VALUES (last_insert_rowid(), ?1)", [body]).unwrap();
            }
            tx.commit().unwrap();
        }
        store
    }

    #[test]
    fn common_terms_are_pruned_on_large_indexes() {
        let mut rows: Vec<(&str, &str)> = vec![("a", "common often"); 2500];
        rows.extend([("a", "common rare"); 3]);
        let store = raw_store(&rows);
        let conn = store.conn();
        let t = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(store.prune_common_terms(&conn, t(&["common", "rare"])).unwrap(), t(&["rare"]));
        // All common: the rarest survives; a single term is never dropped.
        assert_eq!(store.prune_common_terms(&conn, t(&["often", "common"])).unwrap(), t(&["often"]));
        assert_eq!(store.prune_common_terms(&conn, t(&["common"])).unwrap(), t(&["common"]));
        drop(conn);
        // Small indexes keep everything.
        let small = raw_store(&[("a", "common rare"), ("a", "common")]);
        let conn = small.conn();
        assert_eq!(small.prune_common_terms(&conn, t(&["common", "rare"])).unwrap(), t(&["common", "rare"]));
    }

    #[test]
    fn bm25_falls_back_when_other_tenants_crowd_the_prefix() {
        // Tenant a's chunks all outrank tenant b's (higher term frequency).
        let mut rows: Vec<(&str, &str)> = vec![("a", "zebra zebra zebra zebra"); 300];
        rows.extend([("b", "zebra and many other words here"); 5]);
        let store = raw_store(&rows);
        let b = TenantId::new("b");
        let hits = store.bm25_candidates(&b, "zebra", &[], 50).unwrap();
        assert_eq!(hits.len(), 5, "fallback must find b's rows behind a's 200-row prefix");
        let a = store.bm25_candidates(&TenantId::new("a"), "zebra", &[], 50).unwrap();
        assert_eq!(a.len(), 50);
        assert!(store.bm25_candidates(&b, "zebra", &["other".into()], 50).unwrap().is_empty());
    }
}
