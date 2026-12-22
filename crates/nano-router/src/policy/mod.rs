//! Adaptive Compute policy (ARCHITECTURE §6.6): quality/cost table, model catalog view and
//! the planner.

pub mod catalog;
pub mod constraint;
pub mod planner;
pub mod table;

pub use catalog::{CatalogModel, ModelCatalog, StaticCatalog};
pub use planner::{
    AdaptivePlanner, COMPOSE_REASON, DEFAULT_TIER_TOLERANCE, PlannerSettings, REPLAN_PREFIX, V_CONFIDENCE_PREFIX,
    V_COPIED, compose_validators, confidence_gate, confidence_validator, is_numeric, validators_for,
};
pub use table::{PlanOption, QualityCostTable, TableEntry, TableSource};
