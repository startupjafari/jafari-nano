//! Chat attachments: files attached to a chat message (txt, md, html, docx, pdf).
//!
//! - **Storage.** An attachment is a knowledge document in the service collection
//!   [`CHAT_COLLECTION`] (`_chat`) of the caller's tenant: the same extraction (type checked
//!   by content, size and decompression limits, PDFs in a child process), chunking and
//!   indexes as the knowledge base. Service collections are hidden from knowledge-base lists
//!   and never searched unless named, so an attachment does not leak into "по документам"
//!   answers.
//! - **TTL.** An attachment lives `knowledge.chat_attachment_ttl_secs` (24 h) after its last
//!   upload or use; [`spawn_cleanup`] deletes expired ones every [`CLEANUP_EVERY`], uploads
//!   also purge opportunistically, and an expired one is refused even before the cleanup.
//! - **Inline or indexed.** At upload the kind is reported for the requested mode: `inline`
//!   when the whole text fits the mode's prompt budget ([`inline_budget`]: context − answer −
//!   reserve; Standard 4096 − 1024 − 500 = 2572 tokens), `indexed` otherwise. The decision
//!   that counts is taken again per chat request ([`resolve`]) with the request's mode and
//!   history: whole texts that fit go in full, the rest as the fragments most relevant to the
//!   question, searched **only inside those documents** (hybrid BM25 + dense), topped up with
//!   the document's opening fragments when the search finds little ("о чём этот файл?").
//! - **Untrusted data.** Texts are passed to the engine in `Request::attachments`; the engine
//!   puts them in a nonce-delimited block with a "data, not instructions" notice
//!   (`nano_engine::prompt`). Chat-template control sequences inside the files are
//!   neutralised here ([`nano_knowledge::context::neutralize`]). Responses never contain
//!   file-system paths: only document ids and file names.

use crate::routes::blocking;
use crate::services::Services;
use nano_core::{Attachment, Budget, Citation, Mode, NanoError, NanoResult, Request, TenantId};
use nano_knowledge::context::neutralize;
use nano_knowledge::store::{CHAT_COLLECTION, sanitize_source};
use nano_knowledge::{
    AddRequest, AddStatus, DocType, DocumentInfo, HeuristicTokenCounter, KnowledgeStore, SearchHit, SearchMode,
    SearchOptions, TokenCounter,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;

/// Attachments one chat request may carry.
pub const MAX_PER_REQUEST: usize = 8;
/// Prompt tokens kept free besides the answer: the data notice, tags, the question.
pub const PROMPT_RESERVE_TOKENS: u32 = 500;
/// A text of more than `tokens × 9` bytes cannot fit `tokens` estimated tokens (the
/// heuristic counts ≥ 1 token per 3 letters, ≤ 3 bytes each): skip loading it.
const MAX_BYTES_PER_TOKEN: u64 = 9;
/// Fragments of an indexed attachment get at least this many tokens.
const MIN_INDEXED_TOKENS: usize = 300;
/// Search candidates per indexed attachment.
const SEARCH_K: usize = 24;
/// Opening fragments used to top up a search that found little.
const LEADING_CHUNKS: usize = 6;
/// Tag overhead of one fragment in the prompt, tokens.
const FRAGMENT_OVERHEAD: usize = 16;
/// Period of the expired-attachment cleanup.
pub const CLEANUP_EVERY: Duration = Duration::from_secs(600);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttachmentKind {
    /// The whole text fits the mode's prompt budget.
    Inline,
    /// Only the fragments relevant to each question go to the model.
    Indexed,
}

/// `POST /api/v1/chat/attachments` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttachmentInfo {
    /// Document id to send in `nano.attachments`.
    pub id: String,
    /// File name (path components stripped).
    pub name: String,
    /// Uploaded size.
    pub bytes: u64,
    /// Estimated tokens of the extracted text.
    pub tokens: u64,
    /// For `mode` without conversation history; each chat request decides again.
    pub kind: AttachmentKind,
    /// Unix seconds; every use in a chat request moves it forward.
    pub expires_at: i64,
    pub doc_type: DocType,
    pub chunks: u64,
    /// Extracted text size.
    pub text_bytes: u64,
    /// The mode `kind` was computed for.
    pub mode: Mode,
    /// Largest attachment (tokens) that goes inline in that mode.
    pub inline_limit: u64,
    /// The same content was already attached: the existing document is reused.
    pub duplicate: bool,
}

/// Tokens of attached text a request of this budget can carry in its prompt (before the
/// conversation history is subtracted).
pub fn inline_budget(budget: &Budget) -> usize {
    let answer = budget.max_output_tokens + if budget.thinking { budget.thinking_budget_tokens } else { 0 };
    budget.max_context_tokens.saturating_sub(answer).saturating_sub(PROMPT_RESERVE_TOKENS) as usize
}

/// Image signatures: images are not attachments (they go into the message as `image_url`
/// content parts to a model with vision).
fn image_kind(b: &[u8]) -> Option<&'static str> {
    if b.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("PNG")
    } else if b.starts_with(b"\xff\xd8\xff") {
        Some("JPEG")
    } else if b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a") {
        Some("GIF")
    } else if b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WEBP" {
        Some("WebP")
    } else if b.starts_with(b"BM") && b.len() > 14 && b[6..10] == [0, 0, 0, 0] {
        Some("BMP")
    } else {
        None
    }
}

fn now_secs() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

fn not_found(id: &str) -> NanoError {
    NanoError::NotFound { kind: "attachment", id: id.to_string() }
}

/// Unix seconds of the last opportunistic purge (uploads purge at most every [`CLEANUP_EVERY`]).
static LAST_PURGE: AtomicI64 = AtomicI64::new(0);

/// Delete every expired attachment of every tenant now. Returns how many were deleted.
pub fn purge_expired(store: &KnowledgeStore, ttl_secs: u64, now: i64) -> NanoResult<u64> {
    let n = store.purge_older_than(CHAT_COLLECTION, now.saturating_sub(ttl_secs as i64))?;
    if n > 0 {
        tracing::info!(deleted = n, "expired chat attachments deleted");
    }
    Ok(n)
}

fn maybe_purge(store: &KnowledgeStore, ttl_secs: u64, now: i64) {
    let last = LAST_PURGE.load(Ordering::Relaxed);
    if now - last < CLEANUP_EVERY.as_secs() as i64
        || LAST_PURGE.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err()
    {
        return;
    }
    if let Err(e) = purge_expired(store, ttl_secs, now) {
        tracing::warn!(error = %e, "chat attachment cleanup failed");
    }
}

/// Periodic cleanup of expired attachments until `cancel` fires. Runs only on a knowledge
/// store something already opened (it never opens the store or loads the embedder).
pub fn spawn_cleanup(services: Arc<Services>, cancel: nano_core::CancellationToken) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(CLEANUP_EVERY);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = cancel.cancelled() => break,
                _ = tick.tick() => {}
            }
            let Some(store) = services.knowledge_if_open() else { continue };
            let ttl = services.config.knowledge.chat_attachment_ttl_secs;
            let now = now_secs();
            LAST_PURGE.store(now, Ordering::Relaxed);
            let res = tokio::task::spawn_blocking(move || purge_expired(&store, ttl, now)).await;
            match res {
                Ok(Err(e)) => tracing::warn!(error = %e, "chat attachment cleanup failed"),
                Err(e) => tracing::warn!(error = %e, "chat attachment cleanup panicked"),
                Ok(Ok(_)) => {}
            }
        }
    })
}

/// Store an uploaded file as an attachment of `tenant` and report its size in tokens and
/// whether it goes inline in `mode`.
pub async fn upload(
    services: &Services,
    tenant: &TenantId,
    name: &str,
    bytes: impl AsRef<[u8]> + Send + 'static,
    mode: Mode,
) -> NanoResult<AttachmentInfo> {
    let name = sanitize_source(name);
    let len = bytes.as_ref().len() as u64;
    if len == 0 {
        return Err(NanoError::InvalidInput(format!("`{name}` is empty")));
    }
    let max = services.config.knowledge.max_file_mb.saturating_mul(1024 * 1024);
    if len > max {
        return Err(NanoError::ResourceExhausted(format!(
            "`{name}` is {len} bytes; knowledge.max_file_mb allows {max}"
        )));
    }
    if let Some(kind) = image_kind(bytes.as_ref()) {
        return Err(NanoError::Unsupported(format!(
            "`{name}` is a {kind} image: images are sent in the message as `image_url` content parts to a model \
             with vision, not as attachments"
        )));
    }
    let store = services.knowledge().await?;
    let ttl = services.config.knowledge.chat_attachment_ttl_secs;
    let limit = inline_budget(&Budget::for_mode(mode, &services.limits));
    let tenant = tenant.clone();
    blocking(move || {
        let now = now_secs();
        maybe_purge(&store, ttl, now);
        let out = store.add_bytes(&AddRequest {
            tenant: &tenant,
            collection: CHAT_COLLECTION,
            source: &name,
            bytes: bytes.as_ref(),
            // Two chats may attach different files with the same name.
            replace_same_source: false,
        })?;
        let duplicate = out.status == AddStatus::Duplicate;
        let doc = out.document;
        let used_at = if duplicate { store.touch(&tenant, &doc.id)? } else { doc.updated_at };
        let text = store.document_text(&tenant, &doc.id)?;
        let tokens = HeuristicTokenCounter.count(&text) as u64;
        // The same test as a chat request without history makes (prompt form included).
        let inline = quoted_tokens(&HeuristicTokenCounter, &text) <= limit;
        drop(text);
        Ok(AttachmentInfo {
            kind: if inline { AttachmentKind::Inline } else { AttachmentKind::Indexed },
            id: doc.id,
            name: doc.source,
            bytes: len,
            tokens,
            expires_at: used_at + ttl as i64,
            doc_type: doc.doc_type,
            chunks: doc.chunks,
            text_bytes: doc.text_bytes,
            mode,
            inline_limit: limit as u64,
            duplicate,
        })
    })
    .await
}

/// Delete an attachment of `tenant` (only documents of the `_chat` collection).
pub async fn delete(services: &Services, tenant: &TenantId, id: &str) -> NanoResult<DocumentInfo> {
    let store = services.knowledge().await?;
    let (tenant, id) = (tenant.clone(), id.to_string());
    blocking(move || {
        let info = store.get(&tenant, &id).map_err(|_| not_found(&id))?;
        if info.collection != CHAT_COLLECTION {
            return Err(not_found(&id));
        }
        store.delete(&tenant, &id)?;
        Ok(info)
    })
    .await
}

fn valid_id(id: &str) -> bool {
    id.len() <= 64 && id.starts_with("doc_") && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Prompt tokens an image takes in a Qwen3.5 vision prompt: one token per 32×32 px patch
/// plus the image's own markers (measured on 0.8B/2B: 512² → 283, 768² → 603, 1024² → 1051;
/// docs/platform/vision.md). Attachments get what is left after the images.
pub fn image_tokens(img: &nano_core::ImagePart) -> usize {
    (img.width.div_ceil(32) as usize) * (img.height.div_ceil(32) as usize) + 32
}

/// Put the attachments `ids` into `req.attachments`: whole texts where they fit the
/// request's prompt budget (mode, answer length, history), the most relevant fragments of
/// the others. Unknown, foreign, non-attachment and expired ids are `not_found`.
pub async fn resolve(services: &Services, req: &mut Request, ids: &[String]) -> NanoResult<()> {
    if ids.is_empty() {
        return Ok(());
    }
    let mut unique: Vec<String> = Vec::with_capacity(ids.len());
    for id in ids {
        if !valid_id(id) {
            return Err(NanoError::InvalidInput(format!("`{id}` is not an attachment id")));
        }
        if !unique.contains(id) {
            unique.push(id.clone());
        }
    }
    if unique.len() > MAX_PER_REQUEST {
        return Err(NanoError::InvalidInput(format!(
            "{} attachments in one request; at most {MAX_PER_REQUEST}",
            unique.len()
        )));
    }
    let store = services.knowledge().await?;
    let cfg = &services.config.knowledge;
    let budget = Budget::for_mode(req.mode, &services.limits).narrowed(&req.overrides);
    let counter = HeuristicTokenCounter;
    let history: usize = req.messages.iter().map(|m| counter.count(&m.content) + 4).sum();
    let images: usize = req.messages.iter().flat_map(|m| m.images.iter()).map(image_tokens).sum();
    let plan = Plan {
        available: inline_budget(&budget).saturating_sub(history).saturating_sub(images),
        ttl: cfg.chat_attachment_ttl_secs,
        bm25_weight: cfg.bm25_weight,
        dense_floor: cfg.dense_floor,
    };
    let question = req.task_text().trim().to_string();
    let tenant = req.tenant.clone();
    req.attachments = blocking(move || select(&store, &tenant, &unique, &question, &plan, now_secs())).await?;
    Ok(())
}

struct Plan {
    /// Prompt tokens left for attachments.
    available: usize,
    ttl: u64,
    bm25_weight: f32,
    dense_floor: f32,
}

/// Tokens a text costs in the prompt: its own, the `> ` the prompt puts before every line,
/// and the `<file …>` wrapper.
fn quoted_tokens(counter: &HeuristicTokenCounter, text: &str) -> usize {
    counter.count(text) + text.matches('\n').count() + 1 + FRAGMENT_OVERHEAD
}

fn select(
    store: &KnowledgeStore,
    tenant: &TenantId,
    ids: &[String],
    question: &str,
    plan: &Plan,
    now: i64,
) -> NanoResult<Vec<Attachment>> {
    let counter = HeuristicTokenCounter;
    let mut docs: Vec<DocumentInfo> = Vec::with_capacity(ids.len());
    for id in ids {
        let d = store.get(tenant, id).map_err(|_| not_found(id))?;
        if d.collection != CHAT_COLLECTION || d.updated_at.saturating_add(plan.ttl as i64) < now {
            return Err(not_found(id));
        }
        docs.push(d);
    }
    let avail = plan.available;
    // Whole-text candidates: the text is loaded only when it could fit at all.
    let mut texts: Vec<Option<(String, usize)>> = Vec::with_capacity(docs.len());
    for d in &docs {
        let maybe = d.text_bytes <= (avail as u64).saturating_mul(MAX_BYTES_PER_TOKEN);
        let t = if maybe {
            let text = store.document_text(tenant, &d.id)?;
            let n = quoted_tokens(&counter, &text);
            (n <= avail).then_some((text, n))
        } else {
            None
        };
        texts.push(t);
    }
    // Files that can only go as fragments keep a share of the budget.
    let too_big = texts.iter().filter(|t| t.is_none()).count();
    let reserve = if too_big > 0 { (avail / 2).min(1200 * too_big) } else { 0 };
    let mut used = 0usize;
    let mut whole: Vec<Option<String>> = Vec::with_capacity(docs.len());
    for t in texts {
        match t {
            Some((text, n)) if used + n <= avail.saturating_sub(reserve) => {
                used += n;
                whole.push(Some(text));
            }
            _ => whole.push(None),
        }
    }
    let indexed = whole.iter().filter(|w| w.is_none()).count();
    let per_doc = avail.saturating_sub(used).checked_div(indexed).map_or(0, |n| n.max(MIN_INDEXED_TOKENS));

    let mut out = Vec::with_capacity(docs.len());
    for (d, w) in docs.iter().zip(whole) {
        let name = neutralize(&d.source);
        let is_whole = w.is_some();
        let excerpts = match w {
            Some(text) => vec![Citation {
                document_id: d.id.clone(),
                source: d.source.clone(),
                chunk_id: format!("{}#whole", d.id),
                start: 0,
                end: text.len(),
                text: neutralize(&text),
                score: 1.0,
            }],
            None => fragments(store, tenant, d, question, per_doc, plan)?,
        };
        out.push(Attachment { document_id: d.id.clone(), name, whole: is_whole, excerpts });
        // In use: the TTL counts from now.
        store.touch(tenant, &d.id)?;
    }
    Ok(out)
}

/// The fragments of `d` most relevant to `question` within `budget` tokens, in document
/// order; the opening fragments fill up what the search leaves.
fn fragments(
    store: &KnowledgeStore,
    tenant: &TenantId,
    d: &DocumentInfo,
    question: &str,
    budget: usize,
    plan: &Plan,
) -> NanoResult<Vec<Citation>> {
    let counter = HeuristicTokenCounter;
    let hits: Vec<SearchHit> = if question.is_empty() {
        Vec::new()
    } else {
        let opts = SearchOptions {
            k: SEARCH_K,
            collections: vec![CHAT_COLLECTION.to_string()],
            documents: vec![d.id.clone()],
            mode: SearchMode::Hybrid,
            bm25_weight: plan.bm25_weight,
            min_dense_score: plan.dense_floor,
            ..SearchOptions::default()
        };
        store.search(tenant, question, &opts)?.hits
    };
    let mut chosen: Vec<SearchHit> = Vec::new();
    let mut used = 0usize;
    let take = |h: SearchHit, chosen: &mut Vec<SearchHit>, used: &mut usize| {
        if chosen.iter().any(|c| c.chunk_id == h.chunk_id) {
            return;
        }
        let cost = quoted_tokens(&counter, &h.text);
        // The first fragment always goes in, even when one chunk exceeds the budget.
        if chosen.is_empty() || *used + cost <= budget {
            *used += cost;
            chosen.push(h);
        }
    };
    for h in hits {
        take(h, &mut chosen, &mut used);
    }
    if used < budget / 2 {
        for h in store.leading_hits(tenant, std::slice::from_ref(&d.id), LEADING_CHUNKS)? {
            take(h, &mut chosen, &mut used);
        }
    }
    chosen.sort_by_key(|h| (h.start, h.chunk_id));
    Ok(chosen
        .into_iter()
        .map(|h| {
            let mut c = h.citation();
            c.text = neutralize(&c.text);
            c
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nano_core::{HardwareProfile, Mode};

    #[test]
    fn inline_budget_follows_the_mode() {
        let l = HardwareProfile::B.limits();
        let std = inline_budget(&Budget::for_mode(Mode::Standard, &l));
        assert_eq!(std, 4096 - 1024 - 500, "Standard: context 4096, answer 1024, reserve 500");
        assert_eq!(inline_budget(&Budget::for_mode(Mode::Fast, &l)), 2048 - 512 - 500);
        let img =
            |w, h| nano_core::ImagePart { media_type: "image/png".into(), data: String::new(), width: w, height: h };
        assert_eq!(image_tokens(&img(768, 768)), 24 * 24 + 32, "≈ 603 measured");
        assert_eq!(image_tokens(&img(1024, 1024)), 32 * 32 + 32, "≈ 1051 measured");
        assert_eq!(image_tokens(&img(768, 432)), 24 * 14 + 32);
        // Profile B caps Deep at the same 4096-token window, and Deep also reserves thinking:
        // less room for files than Standard. A profile with an 8K window gives Deep more.
        assert_eq!(inline_budget(&Budget::for_mode(Mode::Deep, &l)), 4096 - 1536 - 1024 - 500);
        let c = HardwareProfile::C.limits();
        assert_eq!(inline_budget(&Budget::for_mode(Mode::Deep, &c)), 8192 - 1536 - 1024 - 500);
    }

    #[test]
    fn images_are_recognised_by_content() {
        assert_eq!(image_kind(b"\x89PNG\r\n\x1a\n...."), Some("PNG"));
        assert_eq!(image_kind(b"\xff\xd8\xff\xe0JFIF"), Some("JPEG"));
        assert_eq!(image_kind(b"RIFF\0\0\0\0WEBPVP8 "), Some("WebP"));
        assert_eq!(image_kind(b"plain text"), None);
        assert_eq!(image_kind(b"BMW is a car brand"), None);
    }

    #[test]
    fn ids_are_validated() {
        assert!(valid_id("doc_0123abcd"));
        assert!(!valid_id("../etc/passwd") && !valid_id("doc_1 OR 1=1") && !valid_id("x"));
        assert!(!valid_id(&format!("doc_{}", "a".repeat(80))));
    }
}
