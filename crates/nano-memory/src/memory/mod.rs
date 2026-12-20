//! Memory Engine (ARCHITECTURE §6.9, ТЗ §8).
//!
//! Levels:
//! - **request** — the messages of the current request (not stored here; the engine owns them);
//! - **session** — messages per `TenantId` + `SessionId`, with TTL and a message cap;
//! - **conversation summary** — the compressed older part of a session (extractive MMR first,
//!   optionally replaced by an LLM summary through [`Summarizer`]);
//! - **persistent facts** — per tenant, ranked by decay score = recency × frequency × importance;
//! - **knowledge references** — document/chunk ids a session used (text stays in knowledge).
//!
//! Every query is filtered by tenant (and session); no API takes a fact id or session
//! without its tenant. Storage is SQLite (`mem_*` tables); nothing is cached in RAM, so
//! the process footprint does not grow with the amount of memory stored. `enabled = false`
//! turns every write into a no-op and every read into an empty result.

pub(crate) mod compress;

use crate::cache::key::hash_text;
use crate::clock::Clock;
use crate::lexical::{LexicalEmbedder, cosine};
use crate::storage::{Storage, ms_from_sql, ms_to_sql};
use crate::tokens::{HeuristicTokenCounter, MESSAGE_OVERHEAD_TOKENS, TokenCounter};
use async_trait::async_trait;
use compress::{EXTRACT_HEADER, extractive_summary, split_units};
use nano_core::config::MemoryConfig;
use nano_core::normalize::{detect_language, key_text};
use nano_core::{EmbedKind, Embedder, Language, Message, NanoError, NanoResult, Role, SessionId, TenantId};
use rusqlite::{OptionalExtension, Transaction, params};
use serde::Serialize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// LLM summarization of the compressed window, injected by the engine (wired to a model in
/// a later phase; tests use a fake). Called without any lock held.
#[async_trait]
pub trait Summarizer: Send + Sync + std::fmt::Debug {
    async fn summarize(&self, input: &SummaryInput) -> NanoResult<String>;
}

/// What the summarizer gets.
#[derive(Debug, Clone)]
pub struct SummaryInput {
    /// Summary produced by earlier compressions, if any.
    pub previous_summary: Option<String>,
    /// The cheap extractive summary of the same window (a good draft / fallback).
    pub extractive: String,
    /// The messages being compressed (oldest first).
    pub messages: Vec<Message>,
    /// The summary should fit this many tokens (longer answers are rejected).
    pub target_tokens: u32,
    pub language: Language,
}

/// Knobs not in `nano_core::config::MemoryConfig`.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryOptions {
    /// Longer messages are truncated (with a marker) before storing.
    pub max_message_bytes: usize,
    pub max_fact_bytes: usize,
    pub max_knowledge_refs_per_session: u32,
    /// Share of `max_session_tokens` kept verbatim (newest messages) when compressing.
    pub keep_recent_share: f32,
    /// Target size of the summary as a share of `max_session_tokens`.
    pub summary_share: f32,
    /// MMR trade-off between relevance and diversity.
    pub mmr_lambda: f32,
    /// Half-life of the recency factor; `None` = `fact_ttl_secs / 3`.
    pub fact_half_life_secs: Option<u64>,
    /// Shares of a context budget for facts and the summary (the rest goes to messages).
    pub context_facts_share: f32,
    pub context_summary_share: f32,
}

impl Default for MemoryOptions {
    fn default() -> Self {
        MemoryOptions {
            max_message_bytes: 64 * 1024,
            max_fact_bytes: 2 * 1024,
            max_knowledge_refs_per_session: 64,
            keep_recent_share: 0.5,
            summary_share: 0.25,
            mmr_lambda: 0.7,
            fact_half_life_secs: None,
            context_facts_share: 0.2,
            context_summary_share: 0.3,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StoredMessage {
    pub seq: i64,
    pub role: Role,
    pub content: String,
    pub tokens: u32,
    pub created_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryKind {
    Extractive,
    Llm,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Summary {
    pub text: String,
    pub tokens: u32,
    pub kind: SummaryKind,
    /// Messages up to this sequence number are covered by the summary.
    pub until_seq: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SessionInfo {
    pub session: SessionId,
    pub created_ms: u64,
    pub last_active_ms: u64,
    pub messages: u64,
    pub tokens: u64,
    pub has_summary: bool,
}

pub type FactId = i64;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Fact {
    pub id: FactId,
    pub text: String,
    pub importance: f32,
    pub access_count: u64,
    pub created_ms: u64,
    pub last_access_ms: u64,
    pub source_session: Option<SessionId>,
    /// recency × frequency × importance at the time of reading.
    pub score: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct KnowledgeRef {
    pub document_id: String,
    pub chunk_id: String,
    pub collection: Option<String>,
    /// File name / title for display.
    pub source: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AppendOutcome {
    pub stored: bool,
    pub seq: Option<i64>,
    /// Tokens in the session (messages + summary) after the append.
    pub session_tokens: u32,
    /// Over `max_session_tokens`: the engine should call `compress*`.
    pub needs_compression: bool,
    /// Oldest messages dropped to respect `max_session_messages`.
    pub trimmed: u32,
    pub truncated: bool,
}

/// Messages to prepend to a prompt, oldest first.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct MemoryContext {
    pub messages: Vec<Message>,
    pub tokens: u32,
    pub facts: Vec<FactId>,
    pub summary_included: bool,
    pub messages_included: usize,
    /// Session messages left out for lack of budget.
    pub messages_omitted: usize,
    pub knowledge_refs: Vec<KnowledgeRef>,
}

impl MemoryContext {
    /// Stable hash of the context (for `AnswerContext::extra_context_hash`).
    pub fn content_hash(&self) -> Option<String> {
        if self.messages.is_empty() {
            return None;
        }
        let joined: String = self.messages.iter().map(|m| format!("{:?}\u{1}{}\u{2}", m.role, m.content)).collect();
        Some(hash_text(&joined))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ContextOptions {
    pub budget_tokens: u32,
    pub include_facts: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct CompressionReport {
    pub compressed: bool,
    pub kind: Option<SummaryKind>,
    pub messages_removed: u32,
    pub tokens_before: u32,
    pub tokens_after: u32,
    pub summary_tokens: u32,
    /// Another compression won the race; nothing was changed.
    pub conflict: bool,
    /// The LLM summary was rejected (error, empty or too long) and the extract was kept.
    pub llm_fallback: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct ClearReport {
    pub sessions: u64,
    pub messages: u64,
    pub facts: u64,
    pub knowledge_refs: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct MemoryCleanupReport {
    pub sessions_expired: u64,
    pub facts_expired: u64,
    pub facts_evicted: u64,
    /// Sessions removed (least recently active first) to respect `max_db_mb`.
    pub sessions_evicted_for_size: u64,
    pub bytes_before: u64,
    pub bytes_after: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MemoryStats {
    pub enabled: bool,
    pub sessions: u64,
    pub messages: u64,
    pub facts: u64,
    pub knowledge_refs: u64,
    pub bytes: u64,
    pub max_bytes: u64,
    pub appends: u64,
    pub truncated_messages: u64,
    pub trimmed_messages: u64,
    pub compressions: u64,
    pub llm_summaries: u64,
    pub context_builds: u64,
    pub sessions_expired: u64,
    pub facts_evicted: u64,
}

#[derive(Debug, Default)]
struct Counters {
    appends: AtomicU64,
    truncated: AtomicU64,
    trimmed: AtomicU64,
    compressions: AtomicU64,
    llm_summaries: AtomicU64,
    context_builds: AtomicU64,
    sessions_expired: AtomicU64,
    facts_evicted: AtomicU64,
    bytes_since_check: AtomicU64,
}

#[derive(Debug, Clone)]
struct Snapshot {
    summary: Option<String>,
    summary_tokens: u32,
    summary_version: i64,
    messages: Vec<StoredMessage>,
}

/// The memory store. `Send + Sync`; share it as `Arc<MemoryStore>`.
#[derive(Debug)]
pub struct MemoryStore {
    cfg: MemoryConfig,
    opts: MemoryOptions,
    storage: Storage,
    clock: Arc<dyn Clock>,
    counter: Arc<dyn TokenCounter>,
    counters: Counters,
}

fn role_str(r: Role) -> &'static str {
    match r {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
    }
}

fn role_from(s: &str) -> Role {
    match s {
        "system" => Role::System,
        "assistant" => Role::Assistant,
        _ => Role::User,
    }
}

fn kind_from(s: Option<&str>) -> SummaryKind {
    if s == Some("llm") { SummaryKind::Llm } else { SummaryKind::Extractive }
}

fn truncate_bytes(s: &str, max: usize) -> (String, bool) {
    if s.len() <= max {
        return (s.to_string(), false);
    }
    const MARK: &str = " …[truncated]";
    let mut cut = max.saturating_sub(MARK.len());
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    (format!("{}{MARK}", &s[..cut]), true)
}

fn check_ids(tenant: &TenantId, session: Option<&SessionId>) -> NanoResult<()> {
    if tenant.as_str().is_empty() {
        return Err(NanoError::InvalidInput("tenant id must not be empty".into()));
    }
    if session.is_some_and(|s| s.as_str().is_empty()) {
        return Err(NanoError::InvalidInput("session id must not be empty".into()));
    }
    Ok(())
}

/// Delete everything of one session inside a transaction. Returns (messages, refs, sessions).
fn delete_session(tx: &Transaction<'_>, tenant: &str, session: &str) -> rusqlite::Result<(u64, u64, u64)> {
    let m = tx.execute("DELETE FROM mem_messages WHERE tenant = ?1 AND session = ?2", [tenant, session])?;
    let r = tx.execute("DELETE FROM mem_knowledge_refs WHERE tenant = ?1 AND session = ?2", [tenant, session])?;
    let s = tx.execute("DELETE FROM mem_sessions WHERE tenant = ?1 AND session = ?2", [tenant, session])?;
    Ok((m as u64, r as u64, s as u64))
}

impl MemoryStore {
    pub fn new(cfg: &MemoryConfig, storage: Storage, clock: Arc<dyn Clock>) -> Self {
        Self::with_options(cfg, MemoryOptions::default(), storage, clock, Arc::new(HeuristicTokenCounter))
    }

    pub fn with_options(
        cfg: &MemoryConfig,
        opts: MemoryOptions,
        storage: Storage,
        clock: Arc<dyn Clock>,
        counter: Arc<dyn TokenCounter>,
    ) -> Self {
        MemoryStore { cfg: cfg.clone(), opts, storage, clock, counter, counters: Counters::default() }
    }

    pub fn enabled(&self) -> bool {
        self.cfg.enabled
    }

    pub fn config(&self) -> &MemoryConfig {
        &self.cfg
    }

    fn expired(&self, last_active_ms: u64, now: u64) -> bool {
        self.cfg.session_ttl_secs > 0 && last_active_ms.saturating_add(self.cfg.session_ttl_secs * 1000) <= now
    }

    fn max_bytes(&self) -> u64 {
        self.cfg.max_db_mb.saturating_mul(1024 * 1024)
    }

    // ----------------------------------------------------------------------------------
    // Session messages
    // ----------------------------------------------------------------------------------

    /// Append a message to a session (creating it). Over-long messages are truncated, the
    /// oldest messages beyond `max_session_messages` are dropped. Does not compress by
    /// itself (that may need an embedder or a model); check `needs_compression`.
    pub fn append(&self, tenant: &TenantId, session: &SessionId, message: &Message) -> NanoResult<AppendOutcome> {
        check_ids(tenant, Some(session))?;
        if !self.cfg.enabled {
            return Ok(AppendOutcome {
                stored: false,
                seq: None,
                session_tokens: 0,
                needs_compression: false,
                trimmed: 0,
                truncated: false,
            });
        }
        let (content, truncated) = truncate_bytes(&message.content, self.opts.max_message_bytes);
        let tokens = self.counter.count(&content) + MESSAGE_OVERHEAD_TOKENS;
        let now = self.clock.now_ms();
        let max_messages = i64::from(self.cfg.max_session_messages.max(1));
        let (t, s) = (tenant.as_str(), session.as_str());
        let (seq, total, trimmed, expired) = self.storage.with(|c| {
            let tx = c.transaction()?;
            let last: Option<i64> = tx
                .query_row("SELECT last_active_ms FROM mem_sessions WHERE tenant = ?1 AND session = ?2", [t, s], |r| r.get(0))
                .optional()?;
            let expired = last.is_some_and(|l| self.expired(ms_from_sql(l), now));
            if expired {
                delete_session(&tx, t, s)?;
            }
            tx.execute(
                "INSERT INTO mem_sessions(tenant, session, created_ms, last_active_ms, next_seq) VALUES (?1, ?2, ?3, ?3, 0)
                 ON CONFLICT(tenant, session) DO UPDATE SET last_active_ms = excluded.last_active_ms",
                params![t, s, ms_to_sql(now)],
            )?;
            let seq: i64 =
                tx.query_row("SELECT next_seq FROM mem_sessions WHERE tenant = ?1 AND session = ?2", [t, s], |r| r.get(0))?;
            tx.execute("UPDATE mem_sessions SET next_seq = ?3 WHERE tenant = ?1 AND session = ?2", params![t, s, seq + 1])?;
            tx.execute(
                "INSERT INTO mem_messages(tenant, session, seq, role, content, tokens, bytes, created_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![t, s, seq, role_str(message.role), content, tokens, content.len() as i64, ms_to_sql(now)],
            )?;
            let count: i64 =
                tx.query_row("SELECT COUNT(*) FROM mem_messages WHERE tenant = ?1 AND session = ?2", [t, s], |r| r.get(0))?;
            let mut trimmed = 0;
            if count > max_messages {
                trimmed = tx.execute(
                    "DELETE FROM mem_messages WHERE tenant = ?1 AND session = ?2 AND seq IN
                     (SELECT seq FROM mem_messages WHERE tenant = ?1 AND session = ?2 ORDER BY seq ASC LIMIT ?3)",
                    params![t, s, count - max_messages],
                )?;
            }
            let total: i64 = tx.query_row(
                "SELECT COALESCE((SELECT SUM(tokens) FROM mem_messages WHERE tenant = ?1 AND session = ?2), 0)
                      + (SELECT summary_tokens FROM mem_sessions WHERE tenant = ?1 AND session = ?2)",
                [t, s],
                |r| r.get(0),
            )?;
            tx.commit()?;
            Ok((seq, total, trimmed, expired))
        })?;
        self.counters.appends.fetch_add(1, Ordering::Relaxed);
        if truncated {
            self.counters.truncated.fetch_add(1, Ordering::Relaxed);
        }
        if expired {
            self.counters.sessions_expired.fetch_add(1, Ordering::Relaxed);
        }
        self.counters.trimmed.fetch_add(trimmed as u64, Ordering::Relaxed);
        self.maybe_enforce_size(content.len() as u64)?;
        let total = u32::try_from(total.max(0)).unwrap_or(u32::MAX);
        Ok(AppendOutcome {
            stored: true,
            seq: Some(seq),
            session_tokens: total,
            needs_compression: total > self.cfg.max_session_tokens,
            trimmed: trimmed as u32,
            truncated,
        })
    }

    /// Messages of a session, oldest first (empty if missing or expired).
    pub fn messages(&self, tenant: &TenantId, session: &SessionId) -> NanoResult<Vec<StoredMessage>> {
        check_ids(tenant, Some(session))?;
        if !self.cfg.enabled {
            return Ok(Vec::new());
        }
        Ok(self.snapshot(tenant, session)?.map(|s| s.messages).unwrap_or_default())
    }

    pub fn summary(&self, tenant: &TenantId, session: &SessionId) -> NanoResult<Option<Summary>> {
        check_ids(tenant, Some(session))?;
        if !self.cfg.enabled {
            return Ok(None);
        }
        let now = self.clock.now_ms();
        let row = self.storage.with(|c| {
            c.query_row(
                "SELECT summary, summary_tokens, summary_kind, summary_until_seq, last_active_ms FROM mem_sessions
                 WHERE tenant = ?1 AND session = ?2",
                [tenant.as_str(), session.as_str()],
                |r| {
                    Ok((
                        r.get::<_, Option<String>>(0)?,
                        r.get::<_, i64>(1)?,
                        r.get::<_, Option<String>>(2)?,
                        r.get::<_, i64>(3)?,
                        r.get::<_, i64>(4)?,
                    ))
                },
            )
            .optional()
        })?;
        Ok(row.and_then(|(text, tokens, kind, until, last)| {
            if self.expired(ms_from_sql(last), now) {
                return None;
            }
            text.map(|text| Summary { text, tokens: tokens as u32, kind: kind_from(kind.as_deref()), until_seq: until })
        }))
    }

    pub fn list_sessions(&self, tenant: &TenantId) -> NanoResult<Vec<SessionInfo>> {
        check_ids(tenant, None)?;
        if !self.cfg.enabled {
            return Ok(Vec::new());
        }
        let now = self.clock.now_ms();
        let rows = self.storage.with(|c| {
            let mut stmt = c.prepare(
                "SELECT s.session, s.created_ms, s.last_active_ms, s.summary IS NOT NULL,
                        COUNT(m.seq), COALESCE(SUM(m.tokens), 0) + s.summary_tokens
                 FROM mem_sessions s LEFT JOIN mem_messages m ON m.tenant = s.tenant AND m.session = s.session
                 WHERE s.tenant = ?1 GROUP BY s.session ORDER BY s.last_active_ms DESC",
            )?;
            stmt.query_map([tenant.as_str()], |r| {
                Ok(SessionInfo {
                    session: SessionId::new(r.get::<_, String>(0)?),
                    created_ms: ms_from_sql(r.get(1)?),
                    last_active_ms: ms_from_sql(r.get(2)?),
                    has_summary: r.get(3)?,
                    messages: r.get::<_, i64>(4)? as u64,
                    tokens: r.get::<_, i64>(5)? as u64,
                })
            })?
            .collect::<Result<Vec<_>, _>>()
        })?;
        Ok(rows.into_iter().filter(|s| !self.expired(s.last_active_ms, now)).collect())
    }

    fn snapshot(&self, tenant: &TenantId, session: &SessionId) -> NanoResult<Option<Snapshot>> {
        let now = self.clock.now_ms();
        let (t, s) = (tenant.as_str(), session.as_str());
        let snap = self.storage.with(|c| {
            let tx = c.transaction()?;
            let row: Option<(Option<String>, i64, i64, i64)> = tx
                .query_row(
                    "SELECT summary, summary_tokens, summary_version, last_active_ms FROM mem_sessions
                     WHERE tenant = ?1 AND session = ?2",
                    [t, s],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
                )
                .optional()?;
            let Some((summary, summary_tokens, summary_version, last)) = row else { return Ok(None) };
            if self.expired(ms_from_sql(last), now) {
                return Ok(None);
            }
            let messages = {
                let mut stmt = tx.prepare(
                    "SELECT seq, role, content, tokens, created_ms FROM mem_messages
                     WHERE tenant = ?1 AND session = ?2 ORDER BY seq ASC",
                )?;
                stmt.query_map([t, s], |r| {
                    Ok(StoredMessage {
                        seq: r.get(0)?,
                        role: role_from(&r.get::<_, String>(1)?),
                        content: r.get(2)?,
                        tokens: r.get::<_, i64>(3)? as u32,
                        created_ms: ms_from_sql(r.get(4)?),
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?
            };
            Ok(Some(Snapshot { summary, summary_tokens: summary_tokens as u32, summary_version, messages }))
        })?;
        Ok(snap)
    }

    // ----------------------------------------------------------------------------------
    // Context
    // ----------------------------------------------------------------------------------

    /// Messages to prepend to a prompt within `budget_tokens`: top facts, the summary, then
    /// the newest messages that fit (oldest first in the result).
    pub fn build_context(
        &self,
        tenant: &TenantId,
        session: &SessionId,
        budget_tokens: u32,
    ) -> NanoResult<MemoryContext> {
        self.build_context_with(tenant, session, &ContextOptions { budget_tokens, include_facts: true })
    }

    pub fn build_context_with(
        &self,
        tenant: &TenantId,
        session: &SessionId,
        opts: &ContextOptions,
    ) -> NanoResult<MemoryContext> {
        check_ids(tenant, Some(session))?;
        let mut ctx = MemoryContext::default();
        if !self.cfg.enabled || opts.budget_tokens == 0 {
            return Ok(ctx);
        }
        self.counters.context_builds.fetch_add(1, Ordering::Relaxed);
        let budget = opts.budget_tokens;
        let mut used = 0u32;
        let mut head: Vec<Message> = Vec::new();

        if opts.include_facts {
            let facts_budget = (budget as f32 * self.opts.context_facts_share) as u32;
            let mut lines = Vec::new();
            let header = "Known facts about the user (from memory; may be outdated):";
            let mut facts_tokens = self.counter.count(header) + MESSAGE_OVERHEAD_TOKENS;
            for f in self.facts(tenant)? {
                let t = self.counter.count(&f.text) + 2;
                if facts_tokens + t > facts_budget {
                    continue;
                }
                facts_tokens += t;
                lines.push(format!("- {}", f.text));
                ctx.facts.push(f.id);
            }
            if !lines.is_empty() {
                head.push(Message::system(format!("{header}\n{}", lines.join("\n"))));
                used += facts_tokens;
            }
        }

        let Some(snap) = self.snapshot(tenant, session)? else {
            ctx.tokens = used;
            ctx.messages = head;
            return Ok(ctx);
        };
        if let Some(summary) = &snap.summary {
            let summary_budget = (budget as f32 * self.opts.context_summary_share) as u32;
            let text = if snap.summary_tokens + MESSAGE_OVERHEAD_TOKENS <= summary_budget {
                Some(summary.clone())
            } else {
                truncate_to_tokens(summary, summary_budget.saturating_sub(MESSAGE_OVERHEAD_TOKENS + 8), &*self.counter)
            };
            if let Some(text) = text {
                let block = format!("Summary of the earlier conversation:\n{text}");
                used += self.counter.count(&block) + MESSAGE_OVERHEAD_TOKENS;
                head.push(Message::system(block));
                ctx.summary_included = true;
            }
        }
        let mut recent = Vec::new();
        for m in snap.messages.iter().rev() {
            if used + m.tokens > budget {
                break;
            }
            used += m.tokens;
            recent.push(Message { role: m.role, content: m.content.clone(), images: Vec::new() });
        }
        recent.reverse();
        ctx.messages_included = recent.len();
        ctx.messages_omitted = snap.messages.len() - recent.len();
        head.extend(recent);
        ctx.messages = head;
        ctx.tokens = used;
        ctx.knowledge_refs = self.knowledge_refs(tenant, session)?;
        Ok(ctx)
    }

    // ----------------------------------------------------------------------------------
    // Compression
    // ----------------------------------------------------------------------------------

    /// Plan: which messages are compressed (oldest) and which stay verbatim (newest).
    fn plan(&self, snap: &Snapshot) -> Option<(usize, u32)> {
        let total: u32 = snap.summary_tokens + snap.messages.iter().map(|m| m.tokens).sum::<u32>();
        if total <= self.cfg.max_session_tokens || snap.messages.len() < 2 {
            return None;
        }
        let keep_budget = (self.cfg.max_session_tokens as f32 * self.opts.keep_recent_share) as u32;
        let mut kept_tokens = 0u32;
        let mut keep = 0usize;
        for m in snap.messages.iter().rev() {
            // Always keep the last message; keep more while they fit.
            if keep >= 1 && kept_tokens + m.tokens > keep_budget {
                break;
            }
            kept_tokens += m.tokens;
            keep += 1;
        }
        let window_len = snap.messages.len().saturating_sub(keep.max(1));
        (window_len > 0).then_some((window_len, total))
    }

    fn summary_budget(&self) -> u32 {
        ((self.cfg.max_session_tokens as f32 * self.opts.summary_share) as u32).max(32)
    }

    /// Cheap extractive compression (MMR over sentences), no model call.
    pub fn compress_extractive(
        &self,
        tenant: &TenantId,
        session: &SessionId,
        embedder: Option<&dyn Embedder>,
    ) -> NanoResult<CompressionReport> {
        check_ids(tenant, Some(session))?;
        if !self.cfg.enabled {
            return Ok(CompressionReport::default());
        }
        let Some(snap) = self.snapshot(tenant, session)? else { return Ok(CompressionReport::default()) };
        let Some((window_len, total)) = self.plan(&snap) else {
            return Ok(CompressionReport {
                tokens_before: total_tokens(&snap),
                tokens_after: total_tokens(&snap),
                ..Default::default()
            });
        };
        let extract = self.extract(&snap, window_len, embedder)?;
        self.commit(tenant, session, &snap, window_len, total, extract, SummaryKind::Extractive, None)
    }

    /// Extractive compression, then (if a summarizer is given) an LLM summary of the same
    /// window; falls back to the extract if the summarizer fails or overshoots the budget.
    /// No lock is held while the summarizer runs; if the session was compressed meanwhile,
    /// nothing is changed (`conflict = true`).
    pub async fn compress(
        &self,
        tenant: &TenantId,
        session: &SessionId,
        embedder: Option<&dyn Embedder>,
        summarizer: Option<&dyn Summarizer>,
    ) -> NanoResult<CompressionReport> {
        check_ids(tenant, Some(session))?;
        if !self.cfg.enabled {
            return Ok(CompressionReport::default());
        }
        let Some(snap) = self.snapshot(tenant, session)? else { return Ok(CompressionReport::default()) };
        let Some((window_len, total)) = self.plan(&snap) else {
            return Ok(CompressionReport {
                tokens_before: total_tokens(&snap),
                tokens_after: total_tokens(&snap),
                ..Default::default()
            });
        };
        let extract = self.extract(&snap, window_len, embedder)?;
        let Some(summarizer) = summarizer else {
            return self.commit(tenant, session, &snap, window_len, total, extract, SummaryKind::Extractive, None);
        };
        let window: Vec<Message> = snap.messages[..window_len]
            .iter()
            .map(|m| Message { role: m.role, content: m.content.clone(), images: Vec::new() })
            .collect();
        let lang_probe: String = window.iter().map(|m| m.content.as_str()).collect::<Vec<_>>().join(" ");
        let input = SummaryInput {
            previous_summary: snap.summary.clone(),
            extractive: extract.clone(),
            messages: window,
            target_tokens: self.summary_budget(),
            language: detect_language(&lang_probe),
        };
        let (text, kind, fallback) = match summarizer.summarize(&input).await {
            Ok(s) if s.trim().is_empty() => (extract, SummaryKind::Extractive, Some("empty".to_string())),
            Ok(s) if self.counter.count(&s) > input.target_tokens + input.target_tokens / 2 => {
                (extract, SummaryKind::Extractive, Some("too_long".to_string()))
            }
            Ok(s) => (s.trim().to_string(), SummaryKind::Llm, None),
            Err(e) => {
                tracing::warn!(error = %e, "memory: LLM summary failed, keeping the extractive summary");
                (extract, SummaryKind::Extractive, Some(e.code().to_string()))
            }
        };
        self.commit(tenant, session, &snap, window_len, total, text, kind, fallback)
    }

    fn extract(&self, snap: &Snapshot, window_len: usize, embedder: Option<&dyn Embedder>) -> NanoResult<String> {
        let window: Vec<(Role, String)> =
            snap.messages[..window_len].iter().map(|m| (m.role, m.content.clone())).collect();
        let units = split_units(snap.summary.as_deref(), &window, &*self.counter);
        let recent: Vec<String> = snap.messages[window_len..].iter().map(|m| m.content.clone()).collect();
        extractive_summary(&units, &recent, self.summary_budget(), self.opts.mmr_lambda, embedder)
    }

    #[allow(clippy::too_many_arguments)]
    fn commit(
        &self,
        tenant: &TenantId,
        session: &SessionId,
        snap: &Snapshot,
        window_len: usize,
        total_before: u32,
        text: String,
        kind: SummaryKind,
        llm_fallback: Option<String>,
    ) -> NanoResult<CompressionReport> {
        let last_seq = snap.messages[window_len - 1].seq;
        let removed_tokens: u32 = snap.messages[..window_len].iter().map(|m| m.tokens).sum();
        let summary_tokens = self.counter.count(&text);
        let kind_s = match kind {
            SummaryKind::Extractive => "extractive",
            SummaryKind::Llm => "llm",
        };
        let (t, s) = (tenant.as_str(), session.as_str());
        let applied = self.storage.with(|c| {
            let tx = c.transaction()?;
            let version: Option<i64> = tx
                .query_row("SELECT summary_version FROM mem_sessions WHERE tenant = ?1 AND session = ?2", [t, s], |r| {
                    r.get(0)
                })
                .optional()?;
            if version != Some(snap.summary_version) {
                return Ok(false);
            }
            tx.execute(
                "DELETE FROM mem_messages WHERE tenant = ?1 AND session = ?2 AND seq <= ?3",
                params![t, s, last_seq],
            )?;
            tx.execute(
                "UPDATE mem_sessions SET summary = ?3, summary_tokens = ?4, summary_until_seq = ?5, summary_kind = ?6,
                     summary_version = summary_version + 1
                 WHERE tenant = ?1 AND session = ?2",
                params![t, s, text, summary_tokens, last_seq, kind_s],
            )?;
            tx.commit()?;
            Ok(true)
        })?;
        if !applied {
            return Ok(CompressionReport {
                conflict: true,
                tokens_before: total_before,
                tokens_after: total_before,
                ..Default::default()
            });
        }
        self.counters.compressions.fetch_add(1, Ordering::Relaxed);
        if kind == SummaryKind::Llm {
            self.counters.llm_summaries.fetch_add(1, Ordering::Relaxed);
        }
        let after = total_before - removed_tokens - snap.summary_tokens + summary_tokens;
        Ok(CompressionReport {
            compressed: true,
            kind: Some(kind),
            messages_removed: window_len as u32,
            tokens_before: total_before,
            tokens_after: after,
            summary_tokens,
            conflict: false,
            llm_fallback,
        })
    }

    // ----------------------------------------------------------------------------------
    // Facts
    // ----------------------------------------------------------------------------------

    fn half_life_ms(&self) -> f64 {
        let secs = self.opts.fact_half_life_secs.unwrap_or(self.cfg.fact_ttl_secs / 3).max(1);
        secs as f64 * 1000.0
    }

    /// recency × frequency × importance. recency = 0.5^(age / half-life),
    /// frequency = 1 + ln(1 + accesses), importance clamped to [0.01, 1].
    pub fn decay_score(&self, importance: f32, access_count: u64, last_access_ms: u64, now: u64) -> f64 {
        let age = now.saturating_sub(last_access_ms) as f64;
        let recency = 0.5f64.powf(age / self.half_life_ms());
        let frequency = 1.0 + (1.0 + access_count as f64).ln();
        recency * frequency * f64::from(importance.clamp(0.01, 1.0))
    }

    /// Remember a fact for a tenant. The same text (after normalization) is stored once;
    /// remembering it again counts as an access and keeps the higher importance.
    pub fn remember_fact(
        &self,
        tenant: &TenantId,
        text: &str,
        importance: f32,
        source_session: Option<&SessionId>,
    ) -> NanoResult<Option<FactId>> {
        check_ids(tenant, source_session)?;
        if !self.cfg.enabled {
            return Ok(None);
        }
        let text = text.trim();
        if text.is_empty() {
            return Err(NanoError::InvalidInput("fact text must not be empty".into()));
        }
        let (text, _) = truncate_bytes(text, self.opts.max_fact_bytes);
        let key = hash_text(&key_text(&text));
        let now = ms_to_sql(self.clock.now_ms());
        let importance = if importance.is_finite() { importance.clamp(0.0, 1.0) } else { 0.5 };
        let id = self.storage.with(|c| {
            c.execute(
                "INSERT INTO mem_facts(tenant, key_hash, text, importance, access_count, created_ms, last_access_ms, source_session, bytes)
                 VALUES (?1, ?2, ?3, ?4, 0, ?5, ?5, ?6, ?7)
                 ON CONFLICT(tenant, key_hash) DO UPDATE SET access_count = access_count + 1,
                     last_access_ms = excluded.last_access_ms, importance = MAX(importance, excluded.importance)",
                params![tenant.as_str(), key, text, importance, now, source_session.map(SessionId::as_str), text.len() as i64],
            )?;
            c.query_row("SELECT id FROM mem_facts WHERE tenant = ?1 AND key_hash = ?2", [tenant.as_str(), key.as_str()], |r| {
                r.get(0)
            })
        })?;
        self.enforce_fact_limit(tenant)?;
        Ok(Some(id))
    }

    fn load_facts(&self, tenant: &TenantId) -> NanoResult<Vec<Fact>> {
        let now = self.clock.now_ms();
        let ttl_ms = self.cfg.fact_ttl_secs.saturating_mul(1000);
        let mut facts = self.storage.with(|c| {
            let mut stmt = c.prepare(
                "SELECT id, text, importance, access_count, created_ms, last_access_ms, source_session
                 FROM mem_facts WHERE tenant = ?1",
            )?;
            stmt.query_map([tenant.as_str()], |r| {
                Ok(Fact {
                    id: r.get(0)?,
                    text: r.get(1)?,
                    importance: r.get::<_, f64>(2)? as f32,
                    access_count: r.get::<_, i64>(3)? as u64,
                    created_ms: ms_from_sql(r.get(4)?),
                    last_access_ms: ms_from_sql(r.get(5)?),
                    source_session: r.get::<_, Option<String>>(6)?.map(SessionId::new),
                    score: 0.0,
                })
            })?
            .collect::<Result<Vec<_>, _>>()
        })?;
        facts.retain(|f| ttl_ms == 0 || f.last_access_ms.saturating_add(ttl_ms) > now);
        for f in &mut facts {
            f.score = self.decay_score(f.importance, f.access_count, f.last_access_ms, now);
        }
        facts.sort_by(|a, b| b.score.total_cmp(&a.score).then(b.id.cmp(&a.id)));
        Ok(facts)
    }

    /// Facts of a tenant, highest decay score first (expired ones excluded).
    pub fn facts(&self, tenant: &TenantId) -> NanoResult<Vec<Fact>> {
        check_ids(tenant, None)?;
        if !self.cfg.enabled {
            return Ok(Vec::new());
        }
        self.load_facts(tenant)
    }

    /// Facts relevant to `query` (embedding or lexical similarity, weighted by decay
    /// score). Returned facts count as accessed.
    pub fn recall_facts(
        &self,
        tenant: &TenantId,
        query: &str,
        k: usize,
        embedder: Option<&dyn Embedder>,
    ) -> NanoResult<Vec<Fact>> {
        check_ids(tenant, None)?;
        if !self.cfg.enabled || k == 0 {
            return Ok(Vec::new());
        }
        let facts = self.load_facts(tenant)?;
        if facts.is_empty() {
            return Ok(Vec::new());
        }
        let lexical = LexicalEmbedder::default();
        let emb: &dyn Embedder = embedder.unwrap_or(&lexical);
        let q = emb.embed(&[query], EmbedKind::Query)?.pop().unwrap_or_default();
        let texts: Vec<&str> = facts.iter().map(|f| f.text.as_str()).collect();
        let vecs = emb.embed(&texts, EmbedKind::Passage)?;
        let mut scored: Vec<(f64, Fact)> = facts
            .into_iter()
            .zip(vecs)
            .map(|(f, v)| {
                let rel = f64::from(cosine(&q, &v)).max(0.0);
                let decay = f.score / (1.0 + f.score);
                (rel * (0.5 + 0.5 * decay), f)
            })
            .filter(|(s, _)| *s > 0.05)
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(k);
        let now = ms_to_sql(self.clock.now_ms());
        let ids: Vec<FactId> = scored.iter().map(|(_, f)| f.id).collect();
        self.storage.with(|c| {
            let tx = c.transaction()?;
            for id in &ids {
                tx.execute(
                    "UPDATE mem_facts SET access_count = access_count + 1, last_access_ms = ?3 WHERE id = ?1 AND tenant = ?2",
                    params![id, tenant.as_str(), now],
                )?;
            }
            tx.commit()
        })?;
        Ok(scored.into_iter().map(|(_, f)| f).collect())
    }

    /// Delete one fact. A fact id of another tenant is never touched.
    pub fn forget_fact(&self, tenant: &TenantId, id: FactId) -> NanoResult<bool> {
        check_ids(tenant, None)?;
        let n = self
            .storage
            .with(|c| c.execute("DELETE FROM mem_facts WHERE id = ?1 AND tenant = ?2", params![id, tenant.as_str()]))?;
        Ok(n > 0)
    }

    fn enforce_fact_limit(&self, tenant: &TenantId) -> NanoResult<u64> {
        let max = u64::from(self.cfg.max_facts_per_tenant);
        let count: i64 = self.storage.with(|c| {
            c.query_row("SELECT COUNT(*) FROM mem_facts WHERE tenant = ?1", [tenant.as_str()], |r| r.get(0))
        })?;
        if (count as u64) <= max {
            return Ok(0);
        }
        let mut facts = self.load_facts(tenant)?;
        // Expired facts are filtered by load_facts; remove those too.
        let keep: std::collections::HashSet<FactId> = facts.iter().take(max as usize).map(|f| f.id).collect();
        facts.clear();
        let removed = self.storage.with(|c| {
            let ids: Vec<FactId> = {
                let mut stmt = c.prepare("SELECT id FROM mem_facts WHERE tenant = ?1")?;
                stmt.query_map([tenant.as_str()], |r| r.get(0))?.collect::<Result<_, _>>()?
            };
            let tx = c.transaction()?;
            let mut removed = 0u64;
            for id in ids.into_iter().filter(|id| !keep.contains(id)) {
                removed += tx.execute("DELETE FROM mem_facts WHERE id = ?1", [id])? as u64;
            }
            tx.commit()?;
            Ok(removed)
        })?;
        self.counters.facts_evicted.fetch_add(removed, Ordering::Relaxed);
        Ok(removed)
    }

    // ----------------------------------------------------------------------------------
    // Knowledge references
    // ----------------------------------------------------------------------------------

    pub fn add_knowledge_ref(&self, tenant: &TenantId, session: &SessionId, r: &KnowledgeRef) -> NanoResult<()> {
        check_ids(tenant, Some(session))?;
        if !self.cfg.enabled {
            return Ok(());
        }
        let now = ms_to_sql(self.clock.now_ms());
        let (t, s) = (tenant.as_str(), session.as_str());
        let max = i64::from(self.opts.max_knowledge_refs_per_session.max(1));
        self.storage.with(|c| {
            let tx = c.transaction()?;
            tx.execute(
                "INSERT INTO mem_sessions(tenant, session, created_ms, last_active_ms, next_seq) VALUES (?1, ?2, ?3, ?3, 0)
                 ON CONFLICT(tenant, session) DO UPDATE SET last_active_ms = excluded.last_active_ms",
                params![t, s, now],
            )?;
            tx.execute(
                "INSERT INTO mem_knowledge_refs(tenant, session, document_id, chunk_id, collection, source, created_ms, last_used_ms, uses)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7, 1)
                 ON CONFLICT(tenant, session, document_id, chunk_id) DO UPDATE SET uses = uses + 1, last_used_ms = excluded.last_used_ms",
                params![t, s, r.document_id, r.chunk_id, r.collection, r.source, now],
            )?;
            let count: i64 =
                tx.query_row("SELECT COUNT(*) FROM mem_knowledge_refs WHERE tenant = ?1 AND session = ?2", [t, s], |r| r.get(0))?;
            if count > max {
                tx.execute(
                    "DELETE FROM mem_knowledge_refs WHERE rowid IN (SELECT rowid FROM mem_knowledge_refs
                     WHERE tenant = ?1 AND session = ?2 ORDER BY last_used_ms ASC, uses ASC LIMIT ?3)",
                    params![t, s, count - max],
                )?;
            }
            tx.commit()
        })
    }

    /// Most recently used first.
    pub fn knowledge_refs(&self, tenant: &TenantId, session: &SessionId) -> NanoResult<Vec<KnowledgeRef>> {
        check_ids(tenant, Some(session))?;
        if !self.cfg.enabled {
            return Ok(Vec::new());
        }
        self.storage.with(|c| {
            let mut stmt = c.prepare(
                "SELECT document_id, chunk_id, collection, source FROM mem_knowledge_refs
                 WHERE tenant = ?1 AND session = ?2 ORDER BY last_used_ms DESC, uses DESC",
            )?;
            stmt.query_map([tenant.as_str(), session.as_str()], |r| {
                Ok(KnowledgeRef {
                    document_id: r.get(0)?,
                    chunk_id: r.get(1)?,
                    collection: r.get(2)?,
                    source: r.get(3)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()
        })
    }

    // ----------------------------------------------------------------------------------
    // Clearing, cleanup, limits
    // ----------------------------------------------------------------------------------

    /// Delete one session (`Some`) or everything of a tenant (`None`: sessions, facts,
    /// references). Works even when memory is disabled (to remove old data).
    pub fn clear(&self, tenant: &TenantId, session: Option<&SessionId>) -> NanoResult<ClearReport> {
        check_ids(tenant, session)?;
        let t = tenant.as_str();
        self.storage.with(|c| {
            let tx = c.transaction()?;
            let report = match session {
                Some(s) => {
                    let (m, r, n) = delete_session(&tx, t, s.as_str())?;
                    ClearReport { sessions: n, messages: m, facts: 0, knowledge_refs: r }
                }
                None => ClearReport {
                    messages: tx.execute("DELETE FROM mem_messages WHERE tenant = ?1", [t])? as u64,
                    knowledge_refs: tx.execute("DELETE FROM mem_knowledge_refs WHERE tenant = ?1", [t])? as u64,
                    sessions: tx.execute("DELETE FROM mem_sessions WHERE tenant = ?1", [t])? as u64,
                    facts: tx.execute("DELETE FROM mem_facts WHERE tenant = ?1", [t])? as u64,
                },
            };
            tx.commit()?;
            Ok(report)
        })
    }

    /// Remove expired sessions and facts, enforce per-tenant fact limits and `max_db_mb`.
    /// Call from a timer (see [`crate::spawn_periodic_cleanup`]); runs a few statements.
    pub fn cleanup(&self) -> NanoResult<MemoryCleanupReport> {
        let now = self.clock.now_ms();
        let bytes_before = self.storage.logical_bytes()?.memory;
        let mut report = MemoryCleanupReport { bytes_before, ..Default::default() };
        let session_cut = (self.cfg.session_ttl_secs > 0)
            .then(|| ms_to_sql(now.saturating_sub(self.cfg.session_ttl_secs.saturating_mul(1000))));
        let fact_cut = (self.cfg.fact_ttl_secs > 0)
            .then(|| ms_to_sql(now.saturating_sub(self.cfg.fact_ttl_secs.saturating_mul(1000))));
        let (expired_sessions, expired_facts, tenants) = self.storage.with(|c| {
            let mut sessions = 0u64;
            if let Some(cut) = session_cut {
                let stale: Vec<(String, String)> = {
                    let mut stmt = c.prepare("SELECT tenant, session FROM mem_sessions WHERE last_active_ms <= ?1")?;
                    stmt.query_map([cut], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<Result<_, _>>()?
                };
                let tx = c.transaction()?;
                for (t, s) in &stale {
                    sessions += delete_session(&tx, t, s)?.2;
                }
                tx.commit()?;
            }
            let facts = match fact_cut {
                Some(cut) => c.execute("DELETE FROM mem_facts WHERE last_access_ms <= ?1", [cut])? as u64,
                None => 0,
            };
            let tenants: Vec<String> = {
                let mut stmt = c.prepare("SELECT tenant FROM mem_facts GROUP BY tenant HAVING COUNT(*) > ?1")?;
                stmt.query_map([i64::from(self.cfg.max_facts_per_tenant)], |r| r.get(0))?.collect::<Result<_, _>>()?
            };
            Ok((sessions, facts, tenants))
        })?;
        report.sessions_expired = expired_sessions;
        report.facts_expired = expired_facts;
        self.counters.sessions_expired.fetch_add(expired_sessions, Ordering::Relaxed);
        for t in tenants {
            report.facts_evicted += self.enforce_fact_limit(&TenantId::new(t))?;
        }
        let (evicted_sessions, evicted_facts) = self.enforce_size()?;
        report.sessions_evicted_for_size = evicted_sessions;
        report.facts_evicted += evicted_facts;
        report.bytes_after = self.storage.logical_bytes()?.memory;
        Ok(report)
    }

    fn maybe_enforce_size(&self, added: u64) -> NanoResult<()> {
        let since = self.counters.bytes_since_check.fetch_add(added, Ordering::Relaxed) + added;
        let step = (self.max_bytes() / 100).max(64 * 1024);
        if since >= step {
            self.counters.bytes_since_check.store(0, Ordering::Relaxed);
            self.enforce_size()?;
        }
        Ok(())
    }

    /// Keep the logical size under `max_db_mb`: drop least recently active sessions until
    /// ≤ 90 % of the limit, then lowest-score facts if facts alone exceed it.
    fn enforce_size(&self) -> NanoResult<(u64, u64)> {
        let max = self.max_bytes();
        let target = max / 10 * 9;
        let mut bytes = self.storage.logical_bytes()?.memory;
        if bytes <= max {
            return Ok((0, 0));
        }
        let mut sessions = 0u64;
        while bytes > target {
            let victims: Vec<(String, String)> = self.storage.with(|c| {
                let mut stmt =
                    c.prepare("SELECT tenant, session FROM mem_sessions ORDER BY last_active_ms ASC LIMIT 16")?;
                stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<Result<_, _>>()
            })?;
            if victims.is_empty() {
                break;
            }
            self.storage.with(|c| {
                let tx = c.transaction()?;
                for (t, s) in &victims {
                    sessions += delete_session(&tx, t, s)?.2;
                }
                tx.commit()
            })?;
            bytes = self.storage.logical_bytes()?.memory;
        }
        let mut facts = 0u64;
        while bytes > target {
            let now = self.clock.now_ms();
            let all: Vec<(FactId, f32, u64, u64)> = self.storage.with(|c| {
                let mut stmt = c.prepare("SELECT id, importance, access_count, last_access_ms FROM mem_facts")?;
                stmt.query_map([], |r| {
                    Ok((r.get(0)?, r.get::<_, f64>(1)? as f32, r.get::<_, i64>(2)? as u64, ms_from_sql(r.get(3)?)))
                })?
                .collect::<Result<_, _>>()
            })?;
            if all.is_empty() {
                break;
            }
            let mut scored: Vec<(f64, FactId)> =
                all.into_iter().map(|(id, i, a, l)| (self.decay_score(i, a, l, now), id)).collect();
            scored.sort_by(|a, b| a.0.total_cmp(&b.0));
            let batch: Vec<FactId> = scored.iter().take((scored.len() / 10).max(1)).map(|x| x.1).collect();
            facts += self.storage.with(|c| {
                let tx = c.transaction()?;
                let mut n = 0u64;
                for id in &batch {
                    n += tx.execute("DELETE FROM mem_facts WHERE id = ?1", [id])? as u64;
                }
                tx.commit()?;
                Ok(n)
            })?;
            bytes = self.storage.logical_bytes()?.memory;
        }
        self.counters.facts_evicted.fetch_add(facts, Ordering::Relaxed);
        Ok((sessions, facts))
    }

    pub fn stats(&self) -> NanoResult<MemoryStats> {
        let (sessions, messages, facts, refs) = self.storage.with(|c| {
            let q = |sql: &str| c.query_row(sql, [], |r| r.get::<_, i64>(0)).map(|v| v as u64);
            Ok((
                q("SELECT COUNT(*) FROM mem_sessions")?,
                q("SELECT COUNT(*) FROM mem_messages")?,
                q("SELECT COUNT(*) FROM mem_facts")?,
                q("SELECT COUNT(*) FROM mem_knowledge_refs")?,
            ))
        })?;
        let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
        Ok(MemoryStats {
            enabled: self.cfg.enabled,
            sessions,
            messages,
            facts,
            knowledge_refs: refs,
            bytes: self.storage.logical_bytes()?.memory,
            max_bytes: self.max_bytes(),
            appends: l(&self.counters.appends),
            truncated_messages: l(&self.counters.truncated),
            trimmed_messages: l(&self.counters.trimmed),
            compressions: l(&self.counters.compressions),
            llm_summaries: l(&self.counters.llm_summaries),
            context_builds: l(&self.counters.context_builds),
            sessions_expired: l(&self.counters.sessions_expired),
            facts_evicted: l(&self.counters.facts_evicted),
        })
    }
}

fn total_tokens(snap: &Snapshot) -> u32 {
    snap.summary_tokens + snap.messages.iter().map(|m| m.tokens).sum::<u32>()
}

/// Cut `text` to at most `max_tokens`, at a line or word boundary. `None` if nothing fits.
fn truncate_to_tokens(text: &str, max_tokens: u32, counter: &dyn TokenCounter) -> Option<String> {
    if max_tokens == 0 {
        return None;
    }
    let mut out = String::new();
    for line in text.lines() {
        let candidate = if out.is_empty() { line.to_string() } else { format!("{out}\n{line}") };
        if counter.count(&candidate) > max_tokens {
            break;
        }
        out = candidate;
    }
    if out.is_empty() || out == EXTRACT_HEADER {
        let mut words = String::new();
        for w in text.split_whitespace() {
            let candidate = if words.is_empty() { w.to_string() } else { format!("{words} {w}") };
            if counter.count(&candidate) > max_tokens {
                break;
            }
            words = candidate;
        }
        if words.is_empty() {
            return None;
        }
        return Some(format!("{words} …"));
    }
    Some(out)
}
