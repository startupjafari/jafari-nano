//! Quality/cost table `quality[option, class]`, `cost[option, class]` (ARCHITECTURE §6.6).
//!
//! The table is data with provenance (`data/quality_cost.json`): every entry names the
//! measurement it comes from (Phase 2 smoke B-0, Phase 3 algo eval, Phase 6 engine eval).
//! The planner never invents numbers: a missing entry means "not measured" and the
//! planner falls back to the architectural default, saying so in the plan's reasons.

use nano_core::{NanoError, NanoResult, NeuralTier, TaskClass};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::HashMap;
use std::path::Path;

/// The table shipped with the crate.
pub const BUILTIN_TABLE: &str = include_str!("../../data/quality_cost.json");

/// A way of solving a class that the table can rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PlanOption {
    Algorithmic,
    Specialist,
    Retrieval,
    /// A generative model answers directly.
    Neural(NeuralTier),
    /// Program-aided: the model writes an expression, the Algorithmic Engine computes it.
    Formalize(NeuralTier),
    /// Retrieval, then the model answers with the fragments.
    Rag(NeuralTier),
    /// A direct answer by the model of this tier, escalated to the next tier when the
    /// answer's confidence is below the entry's `gate_min_prob` (TD-057).
    Cascade(NeuralTier),
}

pub fn tier_str(t: NeuralTier) -> &'static str {
    match t {
        NeuralTier::Small => "small",
        NeuralTier::Standard => "standard",
        NeuralTier::Deep => "deep",
    }
}

fn parse_tier(s: &str) -> Option<NeuralTier> {
    Some(match s {
        "small" => NeuralTier::Small,
        "standard" => NeuralTier::Standard,
        "deep" => NeuralTier::Deep,
        _ => return None,
    })
}

impl PlanOption {
    pub fn as_string(&self) -> String {
        match self {
            PlanOption::Algorithmic => "algorithmic".into(),
            PlanOption::Specialist => "specialist".into(),
            PlanOption::Retrieval => "retrieval".into(),
            PlanOption::Neural(t) => format!("neural:{}", tier_str(*t)),
            PlanOption::Formalize(t) => format!("formalize:{}", tier_str(*t)),
            PlanOption::Rag(t) => format!("rag:{}", tier_str(*t)),
            PlanOption::Cascade(t) => format!("cascade:{}", tier_str(*t)),
        }
    }

    pub fn parse(s: &str) -> Option<PlanOption> {
        match s {
            "algorithmic" => return Some(PlanOption::Algorithmic),
            "specialist" => return Some(PlanOption::Specialist),
            "retrieval" => return Some(PlanOption::Retrieval),
            _ => {}
        }
        let (kind, tier) = s.split_once(':')?;
        let t = parse_tier(tier)?;
        Some(match kind {
            "neural" => PlanOption::Neural(t),
            "formalize" => PlanOption::Formalize(t),
            "rag" => PlanOption::Rag(t),
            "cascade" => PlanOption::Cascade(t),
            _ => return None,
        })
    }

    pub fn tier(&self) -> Option<NeuralTier> {
        match self {
            PlanOption::Neural(t) | PlanOption::Formalize(t) | PlanOption::Rag(t) | PlanOption::Cascade(t) => Some(*t),
            _ => None,
        }
    }
}

impl Serialize for PlanOption {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.as_string())
    }
}

impl<'de> Deserialize<'de> for PlanOption {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        PlanOption::parse(&s).ok_or_else(|| serde::de::Error::custom(format!("unknown plan option `{s}`")))
    }
}

/// Where a group of entries comes from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableSource {
    pub id: String,
    /// `b0-smoke`, `algo-eval`, `engine-eval`.
    pub kind: String,
    #[serde(default)]
    pub files: Vec<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub profile: Option<String>,
    #[serde(default)]
    pub split: Option<String>,
    #[serde(default)]
    pub noisy: bool,
    #[serde(default)]
    pub notes: String,
}

/// One measured cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableEntry {
    pub class: TaskClass,
    pub option: PlanOption,
    /// Tasks measured.
    pub n: u32,
    /// Accuracy (share of correct answers among all `n` tasks).
    pub quality: f32,
    #[serde(default)]
    pub ci95: Option<[f32; 2]>,
    /// Share of tasks answered at all (ALGORITHMIC: not `NotApplicable`).
    #[serde(default)]
    pub coverage: Option<f32>,
    #[serde(default)]
    pub cpu_s_per_task: Option<f32>,
    #[serde(default)]
    pub latency_ms_p50: Option<f32>,
    #[serde(default)]
    pub latency_ms_p95: Option<f32>,
    #[serde(default)]
    pub completion_tokens_p99: Option<u32>,
    /// `cascade:*` only: the answer is kept when the probability of its least likely token
    /// is at least this; otherwise the next tier answers. `quality`/`cpu_s_per_task` are
    /// measured for the whole cascade.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_min_prob: Option<f32>,
    /// `TableSource::id`.
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityCostTable {
    pub version: u32,
    #[serde(default)]
    pub description: String,
    pub sources: Vec<TableSource>,
    pub entries: Vec<TableEntry>,
    #[serde(skip)]
    index: HashMap<(TaskClass, PlanOption), usize>,
}

impl QualityCostTable {
    pub fn builtin() -> NanoResult<Self> {
        Self::from_json(BUILTIN_TABLE)
    }

    pub fn load(path: &Path) -> NanoResult<Self> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    pub fn from_json(raw: &str) -> NanoResult<Self> {
        let mut t: QualityCostTable =
            serde_json::from_str(raw).map_err(|e| NanoError::InvalidInput(format!("quality/cost table: {e}")))?;
        t.reindex()?;
        Ok(t)
    }

    /// An empty table: every lookup is "not measured".
    pub fn empty() -> Self {
        QualityCostTable {
            version: 1,
            description: String::new(),
            sources: vec![],
            entries: vec![],
            index: HashMap::new(),
        }
    }

    fn reindex(&mut self) -> NanoResult<()> {
        self.index.clear();
        for (i, e) in self.entries.iter().enumerate() {
            if !self.sources.iter().any(|s| s.id == e.source) {
                return Err(NanoError::InvalidInput(format!(
                    "quality/cost table: entry {}/{} cites unknown source `{}`",
                    e.class,
                    e.option.as_string(),
                    e.source
                )));
            }
            if !(0.0..=1.0).contains(&e.quality) || e.n == 0 {
                return Err(NanoError::InvalidInput(format!(
                    "quality/cost table: entry {}/{} has quality {} with n {}",
                    e.class,
                    e.option.as_string(),
                    e.quality,
                    e.n
                )));
            }
            if matches!(e.option, PlanOption::Cascade(_)) && !e.gate_min_prob.is_some_and(|g| (0.0..=1.0).contains(&g))
            {
                return Err(NanoError::InvalidInput(format!(
                    "quality/cost table: entry {}/{} needs gate_min_prob in [0, 1]",
                    e.class,
                    e.option.as_string()
                )));
            }
            // Later entries supersede earlier ones (newer measurements are appended).
            self.index.insert((e.class, e.option), i);
        }
        Ok(())
    }

    pub fn get(&self, class: TaskClass, option: PlanOption) -> Option<&TableEntry> {
        self.index.get(&(class, option)).map(|&i| &self.entries[i])
    }

    pub fn source(&self, id: &str) -> Option<&TableSource> {
        self.sources.iter().find(|s| s.id == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_roundtrip() {
        for o in [
            PlanOption::Algorithmic,
            PlanOption::Retrieval,
            PlanOption::Specialist,
            PlanOption::Neural(NeuralTier::Small),
            PlanOption::Formalize(NeuralTier::Standard),
            PlanOption::Rag(NeuralTier::Deep),
            PlanOption::Cascade(NeuralTier::Small),
        ] {
            assert_eq!(PlanOption::parse(&o.as_string()), Some(o));
        }
        assert!(PlanOption::parse("neural:huge").is_none());
    }

    #[test]
    fn builtin_table_is_consistent() {
        let t = QualityCostTable::builtin().unwrap();
        assert!(!t.entries.is_empty());
        assert!(t.get(TaskClass::Arith, PlanOption::Neural(NeuralTier::Small)).is_some());
    }

    #[test]
    fn rejects_unknown_source_and_bad_quality() {
        let bad = r#"{"version":1,"sources":[],"entries":[{"class":"arith","option":"algorithmic","n":1,"quality":1.0,"source":"x"}]}"#;
        assert!(QualityCostTable::from_json(bad).is_err());
        let bad_q = r#"{"version":1,"sources":[{"id":"x","kind":"k"}],"entries":[{"class":"arith","option":"algorithmic","n":1,"quality":1.5,"source":"x"}]}"#;
        assert!(QualityCostTable::from_json(bad_q).is_err());
    }
}
