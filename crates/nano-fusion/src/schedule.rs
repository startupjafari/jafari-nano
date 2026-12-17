//! Per-layer and per-tensor-family parameter schedules.
//!
//! Every merge parameter (a model weight, SLERP `t`, TIES density, DARE drop rate, λ) is a
//! [`Scheduled`] value: a constant or a gradient over the layer index, plus ordered
//! overrides for tensors matching a filter (first match wins). This is the mergekit
//! convention, so recipes translate directly:
//!
//! ```json
//! {"value": [0.0, 0.5, 1.0], "overrides": [{"filter": {"family": "mlp"}, "value": 0.3}]}
//! ```
//!
//! Position of a tensor on a gradient: block `i` of `L` sits at `i / (L − 1)`; tensors
//! outside blocks use 0 for embeddings and 1 for everything else (final norm, LM head),
//! i.e. they follow the nearest end of the stack.

use crate::names::{Family, family, layer_index};
use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};

/// A constant or a piecewise-linear gradient over the relative layer position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ParamValue {
    Const(f64),
    Gradient(Vec<f64>),
}

impl ParamValue {
    /// Value at relative position `pos ∈ [0, 1]`.
    pub fn at(&self, pos: f64) -> f64 {
        match self {
            ParamValue::Const(v) => *v,
            ParamValue::Gradient(points) => match points.len() {
                0 => f64::NAN,
                1 => points[0],
                m => {
                    let x = pos.clamp(0.0, 1.0) * (m - 1) as f64;
                    let i = (x.floor() as usize).min(m - 2);
                    let f = x - i as f64;
                    points[i] * (1.0 - f) + points[i + 1] * f
                }
            },
        }
    }

    fn values(&self) -> Vec<f64> {
        match self {
            ParamValue::Const(v) => vec![*v],
            ParamValue::Gradient(p) => p.clone(),
        }
    }
}

/// Which tensors an override applies to. Every given condition must hold.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TensorFilter {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<Family>,
    /// Substring of the tensor name, e.g. `self_attn` or `mlp.down_proj`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name_contains: Option<String>,
    /// Block range `[start, end)`; tensors outside blocks never match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<[u64; 2]>,
}

impl TensorFilter {
    pub fn matches(&self, name: &str) -> bool {
        if let Some(f) = self.family
            && family(name) != f
        {
            return false;
        }
        if let Some(s) = &self.name_contains
            && !name.contains(s.as_str())
        {
            return false;
        }
        if let Some([a, b]) = self.layers {
            match layer_index(name) {
                Some(i) if i >= a && i < b => {}
                _ => return false,
            }
        }
        true
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Override {
    pub filter: TensorFilter,
    pub value: ParamValue,
}

/// A merge parameter with its schedule. Deserializes from a bare number, a bare gradient
/// array or `{"value": …, "overrides": […]}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "ScheduledRepr")]
pub struct Scheduled {
    pub value: ParamValue,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub overrides: Vec<Override>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ScheduledRepr {
    Plain(ParamValue),
    Full {
        value: ParamValue,
        #[serde(default)]
        overrides: Vec<Override>,
    },
}

impl From<ScheduledRepr> for Scheduled {
    fn from(r: ScheduledRepr) -> Self {
        match r {
            ScheduledRepr::Plain(value) => Self { value, overrides: Vec::new() },
            ScheduledRepr::Full { value, overrides } => Self { value, overrides },
        }
    }
}

impl From<f64> for Scheduled {
    fn from(v: f64) -> Self {
        Self::constant(v)
    }
}

impl Scheduled {
    pub fn constant(v: f64) -> Self {
        Self { value: ParamValue::Const(v), overrides: Vec::new() }
    }

    pub fn gradient(points: Vec<f64>) -> Self {
        Self { value: ParamValue::Gradient(points), overrides: Vec::new() }
    }

    pub fn with_override(mut self, filter: TensorFilter, value: ParamValue) -> Self {
        self.overrides.push(Override { filter, value });
        self
    }

    /// Value for a tensor in a model with `num_layers` blocks.
    pub fn resolve(&self, name: &str, num_layers: u64) -> f64 {
        let pos = position(name, num_layers);
        self.overrides.iter().find(|o| o.filter.matches(name)).map_or(&self.value, |o| &o.value).at(pos)
    }

    /// Check every value (including gradient points and overrides) lies in `[lo, hi]`.
    pub fn validate(&self, what: &str, lo: f64, hi: f64) -> NanoResult<()> {
        let all = std::iter::once(&self.value).chain(self.overrides.iter().map(|o| &o.value));
        for v in all {
            let vals = v.values();
            if vals.is_empty() {
                return Err(NanoError::InvalidInput(format!("{what}: empty gradient")));
            }
            if let Some(bad) = vals.iter().find(|x| !x.is_finite() || **x < lo || **x > hi) {
                return Err(NanoError::InvalidInput(format!("{what}: {bad} is outside [{lo}, {hi}]")));
            }
        }
        Ok(())
    }
}

/// Relative position of a tensor along the stack (see module docs).
pub fn position(name: &str, num_layers: u64) -> f64 {
    match layer_index(name) {
        Some(i) if num_layers > 1 => (i as f64 / (num_layers - 1) as f64).clamp(0.0, 1.0),
        Some(_) => 0.0,
        None if family(name) == Family::Embedding => 0.0,
        None => 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_interpolates_over_layers() {
        let s = Scheduled::gradient(vec![0.0, 1.0]);
        assert_eq!(s.resolve("model.layers.0.mlp.up_proj.weight", 3), 0.0);
        assert_eq!(s.resolve("model.layers.1.mlp.up_proj.weight", 3), 0.5);
        assert_eq!(s.resolve("model.layers.2.mlp.up_proj.weight", 3), 1.0);
        assert_eq!(s.resolve("model.embed_tokens.weight", 3), 0.0);
        assert_eq!(s.resolve("model.norm.weight", 3), 1.0);
        // Three points over five layers: 0 → 0, 1 → 0.5·(0.2)… hand-checked at layer 1:
        // pos 0.25, x = 0.5 → between 0 and 10 → 5.
        let s = Scheduled::gradient(vec![0.0, 10.0, 20.0]);
        assert_eq!(s.resolve("model.layers.1.x", 5), 5.0);
        assert_eq!(s.resolve("model.layers.3.x", 5), 15.0);
    }

    #[test]
    fn overrides_first_match_wins() {
        let s = Scheduled::constant(0.5)
            .with_override(
                TensorFilter { family: Some(Family::Mlp), layers: Some([0, 2]), ..Default::default() },
                ParamValue::Const(0.1),
            )
            .with_override(TensorFilter { family: Some(Family::Mlp), ..Default::default() }, ParamValue::Const(0.9));
        assert_eq!(s.resolve("model.layers.1.mlp.up_proj.weight", 4), 0.1);
        assert_eq!(s.resolve("model.layers.3.mlp.up_proj.weight", 4), 0.9);
        assert_eq!(s.resolve("model.layers.3.self_attn.q_proj.weight", 4), 0.5);
        assert_eq!(s.resolve("model.embed_tokens.weight", 4), 0.5);
    }

    #[test]
    fn deserializes_all_forms_and_validates() {
        let a: Scheduled = serde_json::from_str("0.3").unwrap();
        assert_eq!(a, Scheduled::constant(0.3));
        let b: Scheduled = serde_json::from_str("[0, 1]").unwrap();
        assert_eq!(b, Scheduled::gradient(vec![0.0, 1.0]));
        let c: Scheduled =
            serde_json::from_str(r#"{"value":0.5,"overrides":[{"filter":{"family":"attention"},"value":[0,1]}]}"#)
                .unwrap();
        assert_eq!(c.overrides.len(), 1);
        assert_eq!(c.resolve("model.layers.1.self_attn.k_proj.weight", 2), 1.0);
        assert!(c.validate("t", 0.0, 1.0).is_ok());
        assert!(Scheduled::constant(1.5).validate("t", 0.0, 1.0).is_err());
        assert!(Scheduled::gradient(vec![]).validate("t", 0.0, 1.0).is_err());
        let round: Scheduled = serde_json::from_value(serde_json::to_value(&c).unwrap()).unwrap();
        assert_eq!(round, c);
    }
}
