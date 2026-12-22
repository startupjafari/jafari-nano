//! # nano-knowledge
//!
//! Knowledge engine of Jafari Nano (Phase 7, ARCHITECTURE §6.9):
//!
//! 1. **Ingestion** ([`extract`]): txt, md, html, docx, pdf (PDF in a child process with
//!    time/RAM limits, [`pdf_worker_main`]); content-based type detection, size limits,
//!    decompression-bomb limits, path validation ([`paths`]), dedup by content hash.
//! 2. **Chunking** ([`chunk`]): 200–400 tokens with overlap, heading path, byte offsets.
//! 3. **Indexes** ([`store`]): SQLite `kn_*` tables in `nano.db`; FTS5 bm25 over a
//!    column pre-stemmed with Russian/English Snowball ([`analyze`]); int8 vectors with
//!    brute-force search ([`vector`]).
//! 4. **Hybrid search** ([`search`]): BM25 + dense → weighted RRF, optional [`search::Reranker`]
//!    (no reranker model ships), collections, per-tenant isolation.
//! 5. **Context assembly** ([`context`]): token-budgeted, delimited untrusted-data
//!    section for RAG prompts + citations.
//! 6. **[`RetrievalExecutor`]**: `StepKind::Retrieval` → `Output::Chunks`.

pub mod analyze;
pub mod chunk;
pub mod context;
pub mod digest;
pub mod executor;
pub mod extract;
pub mod inline;
pub mod paths;
pub mod search;
pub mod store;
pub mod vector;

pub use chunk::{ChunkParams, HeuristicTokenCounter, TokenCounter};
pub use context::{AssembledContext, PreambleLang, assemble_context, assemble_from_citations};
pub use executor::{DEFAULT_MIN_DENSE_SCORE, RetrievalExecutor};
pub use extract::pdf::{PdfExtractor, PdfMode, pdf_worker_main};
pub use extract::{DocType, ExtractLimits, ExtractedDoc};
pub use paths::PathPolicy;
pub use search::{
    DEFAULT_BM25_WEIGHT, Reranker, SearchHit, SearchMode, SearchOptions, SearchResults, rrf, rrf_weighted,
};
pub use store::{
    AddOutcome, AddRequest, AddStatus, ChunkSpan, DocumentInfo, DocumentSpans, KnowledgeStats, KnowledgeStore,
    StoreOptions,
};
