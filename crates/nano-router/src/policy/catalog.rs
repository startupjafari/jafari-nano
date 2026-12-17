//! What the planner needs to know about installed models: which model serves a class at a
//! tier, how much RAM it needs, whether it is already loaded. The engine implements this
//! over the Model Registry/Manager and the `inference.models_by_*` config; the planner
//! never picks a model by size alone (ARCHITECTURE §6.6).

use nano_core::{ModelId, NeuralTier, TaskClass};
use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CatalogModel {
    pub id: ModelId,
    pub tier: NeuralTier,
    /// Estimated (or measured) RAM to run it with the engine's runtime limits.
    pub ram_bytes: u64,
    pub loaded: bool,
}

pub trait ModelCatalog: Send + Sync + std::fmt::Debug {
    /// The model for `class` at `tier`. `pinned` = the client's explicit model.
    fn model_for(&self, class: TaskClass, tier: NeuralTier, pinned: Option<&ModelId>) -> Option<CatalogModel>;

    /// RAM held by loaded models that the Model Manager may evict (LRU) for a new one.
    fn reclaimable_bytes(&self, except: &ModelId) -> u64;

    /// Installed models kept out of routing for a reason the user can fix, with that
    /// reason (today: a license that needs explicit acceptance). Lets the planner say why
    /// nothing was found instead of "not found".
    fn blocked(&self) -> Vec<(ModelId, String)> {
        Vec::new()
    }
}

/// A fixed list of models (tests, tools, and engines with a static model set).
#[derive(Debug, Clone, Default)]
pub struct StaticCatalog {
    pub models: Vec<CatalogModel>,
    /// Class-specific model ids (like `inference.models_by_class`).
    pub by_class: Vec<(TaskClass, ModelId)>,
}

impl ModelCatalog for StaticCatalog {
    fn model_for(&self, class: TaskClass, tier: NeuralTier, pinned: Option<&ModelId>) -> Option<CatalogModel> {
        if let Some(p) = pinned {
            return self.models.iter().find(|m| &m.id == p).cloned();
        }
        if let Some((_, id)) = self.by_class.iter().find(|(c, _)| *c == class)
            && let Some(m) = self.models.iter().find(|m| &m.id == id && m.tier == tier)
        {
            return Some(m.clone());
        }
        self.models.iter().find(|m| m.tier == tier).cloned()
    }

    fn reclaimable_bytes(&self, except: &ModelId) -> u64 {
        self.models.iter().filter(|m| m.loaded && &m.id != except).map(|m| m.ram_bytes).sum()
    }
}
