//! What a repository file is: weights (which format, which quantization, which shard),
//! config, tokenizer, license, README. Pure functions over paths — the same rules apply
//! to remote listings and local scans.

use crate::types::StorageFormat;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Role of a file in a model repository.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileKind {
    /// Model weights (`.gguf`, `.safetensors`, or another weight format).
    Weights(StorageFormat),
    /// `model.safetensors.index.json` (maps tensors to shards).
    WeightIndex,
    /// Multimodal projector (`mmproj-*.gguf`), needed only for vision input.
    Projector,
    Config,
    GenerationConfig,
    Tokenizer,
    License,
    Readme,
    Other,
}

/// Classify a repository path.
pub fn classify(path: &str) -> FileKind {
    let name = crate::types::file_name(path);
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".gguf") {
        return if lower.starts_with("mmproj") { FileKind::Projector } else { FileKind::Weights(StorageFormat::Gguf) };
    }
    if lower.ends_with(".safetensors") {
        return FileKind::Weights(StorageFormat::Safetensors);
    }
    if lower.ends_with(".safetensors.index.json") {
        return FileKind::WeightIndex;
    }
    const OTHER_WEIGHTS: &[&str] = &[".bin", ".pt", ".pth", ".onnx", ".onnx_data", ".h5", ".msgpack", ".ckpt", ".pkl"];
    if OTHER_WEIGHTS.iter().any(|e| lower.ends_with(e)) && !lower.starts_with("training_args") {
        return FileKind::Weights(StorageFormat::Other);
    }
    match lower.as_str() {
        "config.json" | "params.json" => FileKind::Config,
        "generation_config.json" => FileKind::GenerationConfig,
        "tokenizer.json"
        | "tokenizer.model"
        | "tokenizer_config.json"
        | "vocab.json"
        | "vocab.txt"
        | "merges.txt"
        | "special_tokens_map.json"
        | "added_tokens.json"
        | "chat_template.jinja"
        | "chat_template.json"
        | "spiece.model"
        | "sentencepiece.bpe.model" => FileKind::Tokenizer,
        _ if lower.ends_with(".tiktoken") => FileKind::Tokenizer,
        _ if lower.starts_with("license")
            || lower.starts_with("licence")
            || lower == "notice"
            || lower == "notice.md" =>
        {
            FileKind::License
        }
        _ if lower.starts_with("use_policy") => FileKind::License,
        "readme.md" | "readme" | "readme.txt" => FileKind::Readme,
        _ => FileKind::Other,
    }
}

/// `-00001-of-00003` shard marker: `(index, count)` and the name with the marker removed.
pub fn shard_info(name: &str) -> Option<(u32, u32, String)> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"-(\d{1,5})-of-(\d{1,5})").expect("static regex"));
    let c = re.captures(name)?;
    let idx = c[1].parse().ok()?;
    let count = c[2].parse().ok()?;
    let whole = c.get(0)?;
    let mut base = String::with_capacity(name.len());
    base.push_str(&name[..whole.start()]);
    base.push_str(&name[whole.end()..]);
    Some((idx, count, base))
}

/// Quantization tag in a GGUF (or other) file name: `Q4_K_M`, `IQ2_XS`, `Q8_0`, `F16`,
/// `BF16`, `TQ1_0`, `MXFP4`, … Returned upper-case.
pub fn quant_tag(name: &str) -> Option<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:^|[-_.])((?:IQ[1-4]_(?:XXS|XS|NL|S|M))|(?:Q[2-8]_K(?:_(?:XL|S|M|L))?)|(?:Q[2-8]_[01])|(?:TQ[12]_0)|(?:MXFP4(?:_MOE)?)|(?:UD-[A-Z0-9_]+)|BF16|F16|F32|FP16|FP32|FP8)(?:[-_.]|$)",
        )
        .expect("static regex")
    });
    // Strip the extension and shard marker first so `.gguf` never ends a match early.
    let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
    let stem = shard_info(stem).map_or_else(|| stem.to_string(), |(_, _, b)| b);
    re.captures_iter(&stem).last().map(|c| c[1].to_ascii_uppercase())
}

/// Nominal bits per weight of a quantization tag (the number in its name). The real
/// bits per weight differ (block scales, mixed tensors); [`crate::card::Variant`]
/// reports the measured value from the file size when the parameter count is known.
pub fn nominal_bits(tag: &str) -> Option<f32> {
    let t = tag.to_ascii_uppercase();
    let t = t.strip_prefix("UD-").unwrap_or(&t);
    match t {
        "F32" | "FP32" => Some(32.0),
        "F16" | "BF16" | "FP16" => Some(16.0),
        "FP8" => Some(8.0),
        _ if t.starts_with("MXFP4") => Some(4.0),
        _ if t.starts_with("TQ1") => Some(1.58),
        _ if t.starts_with("TQ2") => Some(2.0),
        _ => {
            let digits = t.trim_start_matches(['I', 'Q']);
            digits.chars().next().and_then(|c| c.to_digit(10)).map(|d| d as f32)
        }
    }
}

/// Bits of a safetensors / torch dtype name (`BF16`, `bfloat16`, `F32`, `I8`, …).
pub fn dtype_bits(dtype: &str) -> Option<f32> {
    match dtype.to_ascii_lowercase().as_str() {
        "f64" | "float64" => Some(64.0),
        "f32" | "float32" | "float" => Some(32.0),
        "f16" | "float16" | "half" | "bf16" | "bfloat16" => Some(16.0),
        "f8_e4m3" | "f8_e5m2" | "float8_e4m3fn" | "float8_e5m2" | "i8" | "u8" | "int8" | "uint8" => Some(8.0),
        _ => None,
    }
}

/// Floating dtype that codecs can re-encode (`nano-genome`).
pub fn is_float_dtype(dtype: &str) -> bool {
    matches!(
        dtype.to_ascii_lowercase().as_str(),
        "f64" | "float64" | "f32" | "float32" | "f16" | "float16" | "bf16" | "bfloat16"
    )
}

/// Normalize a torch dtype spelling to the safetensors spelling (`bfloat16` → `BF16`).
pub fn normalize_dtype(dtype: &str) -> String {
    match dtype.to_ascii_lowercase().as_str() {
        "bfloat16" | "bf16" => "BF16".into(),
        "float16" | "half" | "f16" => "F16".into(),
        "float32" | "float" | "f32" => "F32".into(),
        "float64" | "f64" => "F64".into(),
        other => other.to_ascii_uppercase(),
    }
}

/// Simple glob: `*` matches any run of characters except `/`, `**` matches across `/`,
/// `?` one character. Case-sensitive (repository paths are).
pub fn glob_match(pattern: &str, path: &str) -> bool {
    #[derive(Clone, Copy)]
    enum Tok {
        Star { cross: bool },
        One,
        Ch(char),
    }
    if pattern.len() > 256 || path.len() > 4096 {
        return false;
    }
    let pc: Vec<char> = pattern.chars().collect();
    let mut toks = Vec::with_capacity(pc.len());
    let mut i = 0;
    while i < pc.len() {
        match pc[i] {
            '*' if pc.get(i + 1) == Some(&'*') => {
                toks.push(Tok::Star { cross: true });
                i += 2;
            }
            '*' => {
                toks.push(Tok::Star { cross: false });
                i += 1;
            }
            '?' => {
                toks.push(Tok::One);
                i += 1;
            }
            c => {
                toks.push(Tok::Ch(c));
                i += 1;
            }
        }
    }
    let s: Vec<char> = path.chars().collect();
    // dp[j] = tokens[t..] match s[j..]; computed from the last token backwards: O(|p|·|s|).
    let mut next = vec![false; s.len() + 1];
    next[s.len()] = true;
    for tok in toks.iter().rev() {
        let mut cur = vec![false; s.len() + 1];
        for j in (0..=s.len()).rev() {
            cur[j] = match *tok {
                Tok::Ch(c) => j < s.len() && s[j] == c && next[j + 1],
                Tok::One => j < s.len() && s[j] != '/' && next[j + 1],
                // Empty match, or consume one char and stay on the star.
                Tok::Star { cross } => next[j] || (j < s.len() && (cross || s[j] != '/') && cur[j + 1]),
            };
        }
        next = cur;
    }
    next[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_common_files() {
        assert_eq!(classify("model-00001-of-00002.safetensors"), FileKind::Weights(StorageFormat::Safetensors));
        assert_eq!(classify("model.safetensors.index.json"), FileKind::WeightIndex);
        assert_eq!(classify("Q4_K_M/x-Q4_K_M.gguf"), FileKind::Weights(StorageFormat::Gguf));
        assert_eq!(classify("mmproj-model-f16.gguf"), FileKind::Projector);
        assert_eq!(classify("pytorch_model.bin"), FileKind::Weights(StorageFormat::Other));
        assert_eq!(classify("training_args.bin"), FileKind::Other);
        assert_eq!(classify("tokenizer.json"), FileKind::Tokenizer);
        assert_eq!(classify("LICENSE"), FileKind::License);
        assert_eq!(classify("README.md"), FileKind::Readme);
        assert_eq!(classify("config.json"), FileKind::Config);
        assert_eq!(classify(".gitattributes"), FileKind::Other);
    }

    #[test]
    fn quant_tags_from_names() {
        assert_eq!(quant_tag("SmolLM2-135M-Instruct-Q4_K_M.gguf").as_deref(), Some("Q4_K_M"));
        assert_eq!(quant_tag("SmolLM2-135M-Instruct-IQ3_XS.gguf").as_deref(), Some("IQ3_XS"));
        assert_eq!(quant_tag("model.IQ2_XXS.gguf").as_deref(), Some("IQ2_XXS"));
        assert_eq!(quant_tag("qwen2.5-0.5b-instruct-q8_0.gguf").as_deref(), Some("Q8_0"));
        assert_eq!(quant_tag("Llama-3-8B-f16.gguf").as_deref(), Some("F16"));
        assert_eq!(quant_tag("x-bf16-00001-of-00002.gguf").as_deref(), Some("BF16"));
        assert_eq!(quant_tag("gpt-oss-20b-MXFP4.gguf").as_deref(), Some("MXFP4"));
        assert_eq!(quant_tag("model.gguf"), None);
        assert_eq!(nominal_bits("Q4_K_M"), Some(4.0));
        assert_eq!(nominal_bits("IQ2_XS"), Some(2.0));
        assert_eq!(nominal_bits("BF16"), Some(16.0));
        assert_eq!(nominal_bits("Q8_0"), Some(8.0));
    }

    #[test]
    fn shards_and_globs() {
        let (i, n, base) = shard_info("model-00002-of-00005.safetensors").unwrap();
        assert_eq!((i, n, base.as_str()), (2, 5, "model.safetensors"));
        assert!(shard_info("model.safetensors").is_none());
        assert!(glob_match("*.safetensors", "model.safetensors"));
        assert!(!glob_match("*.safetensors", "sub/model.safetensors"));
        assert!(glob_match("**.safetensors", "sub/model.safetensors"));
        assert!(glob_match("tokenizer*", "tokenizer_config.json"));
        assert!(glob_match("model-?????-of-00002.safetensors", "model-00001-of-00002.safetensors"));
    }
}
