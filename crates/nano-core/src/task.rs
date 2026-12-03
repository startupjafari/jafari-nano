//! Task taxonomy, routes and compute modes (ARCHITECTURE §5, §6.6).

use serde::{Deserialize, Serialize};
use std::fmt;

/// Class of a request as decided by the Router. The taxonomy is the starting one from
/// ARCHITECTURE §5 and is refined in Phase 4; adding a class is an architectural change
/// (coordinator-owned).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskClass {
    // Algorithmic: exact by construction.
    Arith,
    DateTime,
    UnitConvert,
    JsonOps,
    TextTransform,
    RegexExtract,
    // Specialists or FAST neural with a grammar.
    Classify,
    ExtractStructured,
    Similarity,
    // Retrieval / hybrid.
    DocQa,
    Search,
    // FAST / STANDARD neural.
    ChatSimple,
    Rewrite,
    Summarize,
    Translate,
    // HYBRID / DEEP.
    Reasoning,
    MathWord,
    Code,
    MultiStep,
}

impl TaskClass {
    pub const ALL: [TaskClass; 19] = [
        TaskClass::Arith,
        TaskClass::DateTime,
        TaskClass::UnitConvert,
        TaskClass::JsonOps,
        TaskClass::TextTransform,
        TaskClass::RegexExtract,
        TaskClass::Classify,
        TaskClass::ExtractStructured,
        TaskClass::Similarity,
        TaskClass::DocQa,
        TaskClass::Search,
        TaskClass::ChatSimple,
        TaskClass::Rewrite,
        TaskClass::Summarize,
        TaskClass::Translate,
        TaskClass::Reasoning,
        TaskClass::MathWord,
        TaskClass::Code,
        TaskClass::MultiStep,
    ];

    /// The route a class goes to when nothing else is known. The policy may override it.
    pub fn default_route(self) -> RouteKind {
        use TaskClass::*;
        match self {
            Arith | DateTime | UnitConvert | JsonOps | TextTransform | RegexExtract => RouteKind::Algorithmic,
            Classify | ExtractStructured | Similarity => RouteKind::Specialist,
            Search => RouteKind::Retrieval,
            DocQa | MathWord => RouteKind::Hybrid,
            ChatSimple | Rewrite | Summarize | Translate | Reasoning | Code | MultiStep => RouteKind::Neural,
        }
    }

    /// Classes whose answers are exact and therefore safe for the exact cache by default.
    pub fn is_deterministic(self) -> bool {
        self.default_route() == RouteKind::Algorithmic
    }

    pub fn as_str(self) -> &'static str {
        use TaskClass::*;
        match self {
            Arith => "arith",
            DateTime => "date_time",
            UnitConvert => "unit_convert",
            JsonOps => "json_ops",
            TextTransform => "text_transform",
            RegexExtract => "regex_extract",
            Classify => "classify",
            ExtractStructured => "extract_structured",
            Similarity => "similarity",
            DocQa => "doc_qa",
            Search => "search",
            ChatSimple => "chat_simple",
            Rewrite => "rewrite",
            Summarize => "summarize",
            Translate => "translate",
            Reasoning => "reasoning",
            MathWord => "math_word",
            Code => "code",
            MultiStep => "multi_step",
        }
    }
}

impl fmt::Display for TaskClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// How a request (or one step of it) is executed. Ordered from cheapest to most expensive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteKind {
    Cache,
    Algorithmic,
    Specialist,
    Retrieval,
    Neural,
    Hybrid,
}

impl RouteKind {
    pub fn as_str(self) -> &'static str {
        match self {
            RouteKind::Cache => "cache",
            RouteKind::Algorithmic => "algorithmic",
            RouteKind::Specialist => "specialist",
            RouteKind::Retrieval => "retrieval",
            RouteKind::Neural => "neural",
            RouteKind::Hybrid => "hybrid",
        }
    }
}

impl fmt::Display for RouteKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Size tier of a generative model. The policy picks a tier; the registry maps a tier
/// to a concrete installed model. Never chosen by parameter count alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NeuralTier {
    /// ≤ 0.8B — FAST neural.
    Small,
    /// 0.8–2B — STANDARD neural.
    Standard,
    /// Largest model that fits (2–4B on Profile B/C) — DEEP.
    Deep,
}

/// Adaptive Compute mode (ARCHITECTURE §6.6). Each mode has measurable limits in
/// [`crate::budget::Budget::for_mode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Fast,
    #[default]
    Standard,
    Deep,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Fast => "fast",
            Mode::Standard => "standard",
            Mode::Deep => "deep",
        }
    }
}

impl std::str::FromStr for Mode {
    type Err = crate::NanoError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "fast" => Ok(Mode::Fast),
            "standard" => Ok(Mode::Standard),
            "deep" => Ok(Mode::Deep),
            other => Err(crate::NanoError::InvalidInput(format!("unknown mode `{other}` (fast|standard|deep)"))),
        }
    }
}

/// Detected language of a request. Only RU/EN are first-class (ТЗ); everything else
/// is `Other` and handled by multilingual models without guarantees.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Language {
    Ru,
    En,
    Other,
    #[default]
    Unknown,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taxonomy_is_complete_and_serializes_snake_case() {
        assert_eq!(TaskClass::ALL.len(), 19);
        for c in TaskClass::ALL {
            let s = serde_json::to_string(&c).unwrap();
            assert_eq!(s, format!("\"{}\"", c.as_str()));
        }
        assert!(TaskClass::Arith.is_deterministic());
        assert!(!TaskClass::ChatSimple.is_deterministic());
    }

    #[test]
    fn routes_are_ordered_by_cost() {
        assert!(RouteKind::Cache < RouteKind::Algorithmic);
        assert!(RouteKind::Algorithmic < RouteKind::Neural);
    }

    #[test]
    fn mode_parses() {
        assert_eq!("FAST".parse::<Mode>().unwrap(), Mode::Fast);
        assert!("turbo".parse::<Mode>().is_err());
    }
}
