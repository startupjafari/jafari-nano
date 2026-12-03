//! Cache keys. Every input that can change an answer is part of the key; fields are
//! length-prefixed and tagged so two different inputs can never serialize to the same bytes.

use nano_core::{GenParams, Message, ModelId, NormalizedRequest, Role, TenantId};
use sha2::{Digest, Sha256};

/// Who may reuse an entry.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CacheScope {
    /// Any tenant. Only for answers that cannot depend on tenant data (pure computations).
    Global,
    /// Only the owning tenant (default for responses).
    Tenant(TenantId),
}

impl CacheScope {
    pub fn tenant(t: &TenantId) -> Self {
        CacheScope::Tenant(t.clone())
    }

    /// Stored tag: `None` for global.
    pub(crate) fn tag(&self) -> Option<String> {
        match self {
            CacheScope::Global => None,
            CacheScope::Tenant(t) => Some(t.0.clone()),
        }
    }
}

/// Everything besides the request text that determines an answer. The engine fills what
/// applies; `None` fields are hashed as "absent", so a later `Some` never matches them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnswerContext {
    pub model: Option<ModelId>,
    /// Model file revision (sha256 or registry revision).
    pub model_revision: Option<String>,
    pub sampling: Option<GenParams>,
    /// Hash of the system prompt (see [`hash_text`]).
    pub system_prompt_hash: Option<String>,
    /// Knowledge index version the answer was grounded on.
    pub knowledge_version: Option<String>,
    /// Hash of any other context prepended to the prompt (memory, retrieved chunks).
    pub extra_context_hash: Option<String>,
}

/// SHA-256 hex of a text (system prompts, memory context).
pub fn hash_text(text: &str) -> String {
    hex(&Sha256::digest(text.as_bytes()))
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 15) as usize] as char);
    }
    s
}

/// Tagged, length-prefixed SHA-256 builder.
pub(crate) struct KeyHasher(Sha256);

impl KeyHasher {
    pub fn new(domain: &str) -> Self {
        let mut h = KeyHasher(Sha256::new());
        h.field("domain", domain.as_bytes());
        h
    }

    pub fn field(&mut self, tag: &str, bytes: &[u8]) -> &mut Self {
        self.0.update((tag.len() as u32).to_le_bytes());
        self.0.update(tag.as_bytes());
        self.0.update((bytes.len() as u64).to_le_bytes());
        self.0.update(bytes);
        self
    }

    pub fn opt(&mut self, tag: &str, v: Option<&str>) -> &mut Self {
        match v {
            None => self.field(tag, b"\x00absent"),
            Some(s) => self.field(tag, format!("\x01{s}").as_bytes()),
        }
    }

    pub fn scope(&mut self, scope: &CacheScope) -> &mut Self {
        self.opt("scope", scope.tag().as_deref())
    }

    pub fn finish(self) -> [u8; 32] {
        self.0.finalize().into()
    }
}

fn sampling_bytes(p: &GenParams) -> Vec<u8> {
    let mut b = Vec::with_capacity(64);
    b.extend(p.max_tokens.to_le_bytes());
    b.extend(p.temperature.to_bits().to_le_bytes());
    b.extend(p.top_p.to_bits().to_le_bytes());
    b.extend(p.top_k.to_le_bytes());
    b.extend(p.presence_penalty.to_bits().to_le_bytes());
    match p.seed {
        None => b.push(0),
        Some(s) => {
            b.push(1);
            b.extend(s.to_le_bytes());
        }
    }
    b.push(u8::from(p.thinking));
    for s in &p.stop {
        b.extend((s.len() as u32).to_le_bytes());
        b.extend(s.as_bytes());
    }
    b
}

fn role_byte(r: Role) -> u8 {
    match r {
        Role::System => b's',
        Role::User => b'u',
        Role::Assistant => b'a',
    }
}

/// Hash of the conversation before the task message (all messages except the last user one).
pub(crate) fn prior_messages_hash(messages: &[Message]) -> [u8; 32] {
    let last_user = messages.iter().rposition(|m| m.role == Role::User);
    let mut h = KeyHasher::new("prior/v1");
    for (i, m) in messages.iter().enumerate() {
        if Some(i) == last_user {
            continue;
        }
        h.field("role", &[role_byte(m.role)]);
        h.field("content", m.content.as_bytes());
    }
    h.finish()
}

/// Everything except the task text: scope, request options, conversation, model, sampling,
/// system prompt, knowledge version. Two requests share a partition only if all match.
pub(crate) fn context_hash(req: &NormalizedRequest, scope: &CacheScope, ctx: &AnswerContext) -> [u8; 32] {
    let r = &req.request;
    let mut h = KeyHasher::new("context/v1");
    h.scope(scope);
    h.field("mode", r.mode.as_str().as_bytes());
    h.opt("force_route", r.force_route.map(|k| k.as_str()));
    h.opt("pinned_model", r.model.as_ref().map(ModelId::as_str));
    let mut cols = r.collections.clone();
    cols.sort();
    cols.dedup();
    for c in &cols {
        h.field("collection", c.as_bytes());
    }
    h.field("prior", &prior_messages_hash(&r.messages));
    h.opt("model", ctx.model.as_ref().map(ModelId::as_str));
    h.opt("model_revision", ctx.model_revision.as_deref());
    match &ctx.sampling {
        None => h.field("sampling", b"\x00absent"),
        Some(p) => h.field("sampling", &sampling_bytes(p)),
    };
    h.opt("system_prompt", ctx.system_prompt_hash.as_deref());
    h.opt("knowledge", ctx.knowledge_version.as_deref());
    h.opt("extra", ctx.extra_context_hash.as_deref());
    h.finish()
}

/// Key of the exact cache.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExactKey {
    pub(crate) hash: [u8; 32],
    pub(crate) scope: Option<String>,
}

impl ExactKey {
    /// hash(normalized key text, request options, conversation before the task, model +
    /// revision, sampling, system prompt hash, knowledge version, scope).
    pub fn for_request(req: &NormalizedRequest, scope: &CacheScope, ctx: &AnswerContext) -> ExactKey {
        let mut h = KeyHasher::new("exact/v1");
        h.field("context", &context_hash(req, scope, ctx));
        h.field("key_text", req.key_text.as_bytes());
        ExactKey { hash: h.finish(), scope: scope.tag() }
    }

    pub fn hex(&self) -> String {
        hex(&self.hash)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nano_core::normalize::normalize;
    use nano_core::{HardwareProfile, Request};

    fn req(text: &str) -> NormalizedRequest {
        normalize(Request::prompt(text), &HardwareProfile::B.limits())
    }

    #[test]
    fn key_depends_on_everything_that_changes_an_answer() {
        let ctx = AnswerContext::default();
        let t = CacheScope::tenant(&TenantId::local());
        let base = ExactKey::for_request(&req("2+2"), &t, &ctx);
        assert_eq!(base, ExactKey::for_request(&req("  2+2 "), &t, &ctx), "normalized text");
        assert_ne!(base, ExactKey::for_request(&req("2+3"), &t, &ctx));
        assert_ne!(base, ExactKey::for_request(&req("2+2"), &CacheScope::Global, &ctx));
        assert_ne!(base, ExactKey::for_request(&req("2+2"), &CacheScope::tenant(&"other".into()), &ctx));
        let m = AnswerContext { model: Some("m1".into()), ..ctx.clone() };
        assert_ne!(base, ExactKey::for_request(&req("2+2"), &t, &m));
        let rev = AnswerContext { model_revision: Some("r2".into()), ..m.clone() };
        assert_ne!(ExactKey::for_request(&req("2+2"), &t, &m), ExactKey::for_request(&req("2+2"), &t, &rev));
        let s1 = AnswerContext { sampling: Some(GenParams::default()), ..ctx.clone() };
        let s2 =
            AnswerContext { sampling: Some(GenParams { temperature: 0.7, ..GenParams::default() }), ..ctx.clone() };
        assert_ne!(ExactKey::for_request(&req("2+2"), &t, &s1), ExactKey::for_request(&req("2+2"), &t, &s2));
        let s3 = AnswerContext {
            sampling: Some(GenParams { presence_penalty: 1.0, ..GenParams::default() }),
            ..ctx.clone()
        };
        assert_ne!(ExactKey::for_request(&req("2+2"), &t, &s1), ExactKey::for_request(&req("2+2"), &t, &s3));
        let sp = AnswerContext { system_prompt_hash: Some(hash_text("be brief")), ..ctx.clone() };
        assert_ne!(base, ExactKey::for_request(&req("2+2"), &t, &sp));
        let kv = AnswerContext { knowledge_version: Some("kn:7".into()), ..ctx.clone() };
        assert_ne!(base, ExactKey::for_request(&req("2+2"), &t, &kv));
        let mut with_history = req("2+2");
        with_history.request.messages.insert(0, Message::user("earlier"));
        assert_ne!(base, ExactKey::for_request(&with_history, &t, &ctx));
        let mut deep = req("2+2");
        deep.request.mode = nano_core::Mode::Deep;
        assert_ne!(base, ExactKey::for_request(&deep, &t, &ctx));
        assert_eq!(base.hex().len(), 64);
    }
}
