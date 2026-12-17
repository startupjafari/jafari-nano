//! Tensor-name conventions of Hugging Face checkpoints.
//!
//! Merging needs two facts about a tensor that only its name carries: which transformer
//! block it belongs to (per-layer schedules, layer stacking) and which family it is
//! (attention vs MLP overrides). Names follow `model.layers.<i>.self_attn.q_proj.weight`
//! (Llama/Qwen/Mistral), `transformer.h.<i>.attn…` (GPT-2) or `…blocks.<i>…`.

use serde::{Deserialize, Serialize};

/// Path segments that are followed by a block index.
const LAYER_CONTAINERS: &[&str] = &["layers", "h", "blocks", "layer"];

/// Index of the transformer block a tensor belongs to (`None` for embeddings, the final
/// norm, the LM head).
pub fn layer_index(name: &str) -> Option<u64> {
    layer_split(name).map(|(_, i, _)| i)
}

/// `(prefix, index, suffix)` such that `name == format!("{prefix}{index}{suffix}")`.
pub fn layer_split(name: &str) -> Option<(&str, u64, &str)> {
    let mut start = 0usize;
    let mut prev: Option<&str> = None;
    for seg in name.split('.') {
        if let Some(p) = prev
            && LAYER_CONTAINERS.contains(&p)
            && !seg.is_empty()
            && seg.bytes().all(|b| b.is_ascii_digit())
            && let Ok(i) = seg.parse::<u64>()
        {
            return Some((&name[..start], i, &name[start + seg.len()..]));
        }
        prev = Some(seg);
        start += seg.len() + 1;
    }
    None
}

/// The same name with its block index replaced (layer stacking renumbers blocks).
pub fn with_layer_index(name: &str, index: u64) -> Option<String> {
    layer_split(name).map(|(p, _, s)| format!("{p}{index}{s}"))
}

/// A per-layer key that is the same for every block: `model.layers.*.mlp.up_proj.weight`.
pub fn layer_pattern(name: &str) -> Option<String> {
    layer_split(name).map(|(p, _, s)| format!("{p}*{s}"))
}

/// Coarse role of a tensor, used by schedule overrides and per-family statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    Embedding,
    Attention,
    Mlp,
    Norm,
    Head,
    Other,
}

impl Family {
    pub fn as_str(self) -> &'static str {
        match self {
            Family::Embedding => "embedding",
            Family::Attention => "attention",
            Family::Mlp => "mlp",
            Family::Norm => "norm",
            Family::Head => "head",
            Family::Other => "other",
        }
    }
}

/// Classify a tensor by name. Norms are checked first so that `self_attn.q_norm` (Qwen3)
/// counts as a norm, not as an attention projection.
pub fn family(name: &str) -> Family {
    let n = name.to_ascii_lowercase();
    let segs: Vec<&str> = n.split('.').collect();
    if n.contains("lm_head") || segs.first() == Some(&"output") {
        Family::Head
    } else if n.contains("embed") || segs.iter().any(|s| *s == "wte" || *s == "wpe") {
        Family::Embedding
    } else if n.contains("norm") || segs.iter().any(|s| s.starts_with("ln")) {
        Family::Norm
    } else if n.contains("attn") || n.contains("attention") {
        Family::Attention
    } else if n.contains("mlp") || n.contains("feed_forward") || n.contains("ffn") || n.contains("experts") {
        Family::Mlp
    } else {
        Family::Other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_indices() {
        assert_eq!(layer_index("model.layers.12.mlp.up_proj.weight"), Some(12));
        assert_eq!(layer_index("transformer.h.3.attn.c_attn.weight"), Some(3));
        assert_eq!(layer_index("model.embed_tokens.weight"), None);
        assert_eq!(layer_index("model.layers.x.mlp"), None);
        assert_eq!(
            with_layer_index("model.layers.12.mlp.up_proj.weight", 4).as_deref(),
            Some("model.layers.4.mlp.up_proj.weight")
        );
        assert_eq!(
            layer_pattern("model.layers.7.self_attn.q_proj.weight").as_deref(),
            Some("model.layers.*.self_attn.q_proj.weight")
        );
        assert_eq!(layer_split("layers.0.w"), Some(("layers.", 0, ".w")));
    }

    #[test]
    fn families() {
        assert_eq!(family("model.layers.0.self_attn.q_proj.weight"), Family::Attention);
        assert_eq!(family("model.layers.0.self_attn.q_norm.weight"), Family::Norm);
        assert_eq!(family("model.layers.0.mlp.down_proj.weight"), Family::Mlp);
        assert_eq!(family("model.layers.0.input_layernorm.weight"), Family::Norm);
        assert_eq!(family("model.embed_tokens.weight"), Family::Embedding);
        assert_eq!(family("lm_head.weight"), Family::Head);
        assert_eq!(family("model.norm.weight"), Family::Norm);
        assert_eq!(family("something.else"), Family::Other);
    }
}
