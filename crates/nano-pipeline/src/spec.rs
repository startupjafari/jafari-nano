//! Candidate encodings of one weight matrix and their codec families.

use nano_core::{NanoError, NanoResult};
use nano_genome::lossless::{Half, Lossless};
use nano_genome::raw::Raw;
use nano_genome::rotate::HadamardRtn;
use nano_genome::scalar::{Rtn, RtnConfig};
use nano_genome::sparse::{DenseSparse, Score};
use nano_genome::vq::{Family as VqFamily, VqCodec, VqConfig};
use nano_genome::{EncodeCtx, Encoded, TensorCodec, TensorView};
use nano_tensor::DType;
use serde::{Deserialize, Serialize};

/// Codec families a profile can allow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Family {
    /// `lossless-bf16` (or `raw` when the values are not bf16 numbers).
    Lossless,
    /// Round-to-nearest, groups along the input dimension (`rtn`).
    Rtn,
    /// GPTQ with act-order and static groups (`rtn` layout, `alg = gptq`).
    Gptq,
    /// GPTQ in a randomized Hadamard basis (`hadamard-rtn`, `alg = gptq`): QuIP-style
    /// incoherence + GPTQ.
    HadamardGptq,
    /// Round-to-nearest in a randomized Hadamard basis.
    HadamardRtn,
    /// k-means vector quantization with per-row scales (`vq`).
    Vq,
    /// SqueezeLLM-style dense-and-sparse: top outliers (by `w²·E[x²]`) kept in f16, the
    /// rest `rtn`.
    DenseSparse,
}

impl Family {
    pub const ALL: [Family; 7] = [
        Family::Lossless,
        Family::Rtn,
        Family::Gptq,
        Family::HadamardGptq,
        Family::HadamardRtn,
        Family::Vq,
        Family::DenseSparse,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Family::Lossless => "lossless",
            Family::Rtn => "rtn",
            Family::Gptq => "gptq",
            Family::HadamardGptq => "hadamard-gptq",
            Family::HadamardRtn => "hadamard-rtn",
            Family::Vq => "vq",
            Family::DenseSparse => "dense-sparse",
        }
    }

    pub fn parse(s: &str) -> NanoResult<Self> {
        Family::ALL.into_iter().find(|f| f.name() == s).ok_or_else(|| {
            NanoError::InvalidInput(format!(
                "codec family {s:?} (one of lossless, rtn, gptq, hadamard-gptq, hadamard-rtn, vq, dense-sparse)"
            ))
        })
    }
}

/// One candidate encoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum Spec {
    Lossless,
    Rtn {
        bits: u8,
        group: usize,
        sym: bool,
    },
    /// GPTQ (act-order, static groups, damping 0.01) — optionally after a Hadamard rotation.
    Gptq {
        bits: u8,
        group: usize,
        sym: bool,
        rotate: bool,
    },
    HadamardRtn {
        bits: u8,
        group: usize,
        sym: bool,
    },
    /// VQ, sub-vector `dim`, `bits` per index, per-row scales, own codebook.
    Vq {
        dim: usize,
        bits: u32,
    },
    /// Asymmetric `rtn` + `sparse_bits` bits/weight of f16 outliers.
    DenseSparse {
        bits: u8,
        group: usize,
        sparse_bits: f32,
    },
}

impl Spec {
    pub fn id(&self) -> String {
        let sa = |s: bool| if s { "sym" } else { "asym" };
        match *self {
            Spec::Lossless => "lossless".into(),
            Spec::Rtn { bits, group, sym } => format!("rtn-b{bits}-g{group}-{}", sa(sym)),
            Spec::Gptq { bits, group, sym, rotate } => {
                format!("{}-b{bits}-g{group}-{}", if rotate { "hgptq" } else { "gptq" }, sa(sym))
            }
            Spec::HadamardRtn { bits, group, sym } => format!("hrtn-b{bits}-g{group}-{}", sa(sym)),
            Spec::Vq { dim, bits } => format!("vq-d{dim}-k{bits}"),
            Spec::DenseSparse { bits, group, sparse_bits } => format!("ds-b{bits}-g{group}-s{sparse_bits}"),
        }
    }

    pub fn family(&self) -> Family {
        match self {
            Spec::Lossless => Family::Lossless,
            Spec::Rtn { .. } => Family::Rtn,
            Spec::Gptq { rotate: false, .. } => Family::Gptq,
            Spec::Gptq { rotate: true, .. } => Family::HadamardGptq,
            Spec::HadamardRtn { .. } => Family::HadamardRtn,
            Spec::Vq { .. } => Family::Vq,
            Spec::DenseSparse { .. } => Family::DenseSparse,
        }
    }

    /// Needs the full Hessian (GPTQ).
    pub fn needs_hessian(&self) -> bool {
        matches!(self, Spec::Gptq { .. })
    }

    /// `true` when the runtime executes the codes without decoding them for a matrix with
    /// `cols` inputs (see `nano_runtime::jng`): symmetric 4/8-bit with a group 32/64/128
    /// dividing `cols` → `q4gN`/`q8gN`; every other 2–8-bit `rtn`/GPTQ grid (asymmetric,
    /// any group that is a multiple of 8) → `qa`; the same grids in a Hadamard basis
    /// (`hadamard-rtn`, Hadamard GPTQ) → `qa` with an FWHT of the activation. VQ,
    /// dense-and-sparse (an additive sparse correction) and lossless are decoded.
    pub fn runtime_native(&self, cols: usize) -> bool {
        let kernel = |bits: u8, group: usize, sym: bool| {
            sym && matches!(bits, 4 | 8) && matches!(group, 32 | 64 | 128) && cols.is_multiple_of(group)
        };
        let qa = |bits: u8, group: usize, width: usize| {
            let g = if group == 0 || group > width { width } else { group };
            (2..=8).contains(&bits) && width > 0 && width.is_multiple_of(8) && g.is_multiple_of(8)
        };
        match *self {
            Spec::Rtn { bits, group, sym } | Spec::Gptq { bits, group, sym, rotate: false } => {
                kernel(bits, group, sym) || qa(bits, group, cols)
            }
            Spec::Gptq { bits, group, rotate: true, .. } | Spec::HadamardRtn { bits, group, .. } => {
                qa(bits, group, nano_genome::rotate::rotated_width(cols))
            }
            Spec::Lossless | Spec::Vq { .. } | Spec::DenseSparse { .. } => false,
        }
    }

    /// A configured codec for every spec except GPTQ (which needs a shared factor; see
    /// `candidates`).
    pub fn codec(&self) -> Option<Box<dyn TensorCodec>> {
        Some(match *self {
            Spec::Lossless => Box::new(LosslessOrRaw),
            Spec::Rtn { bits, group, sym } => Box::new(Rtn { cfg: RtnConfig::new(bits, group, sym) }),
            Spec::HadamardRtn { bits, group, sym } => Box::new(HadamardRtn { cfg: RtnConfig::new(bits, group, sym) }),
            Spec::Vq { dim, bits } => Box::new(VqCodec::new(VqConfig::new(VqFamily::Vq, dim, bits))),
            Spec::DenseSparse { bits, group, sparse_bits } => Box::new(DenseSparse {
                dense: Box::new(Rtn { cfg: RtnConfig::new(bits, group, false) }),
                sparse_bits,
                score: Score::Importance,
            }),
            Spec::Gptq { .. } => return None,
        })
    }
}

/// `lossless-bf16` when every value is a bf16 number (bf16 checkpoints), `raw` f32 otherwise:
/// both are bit-exact for the source.
#[derive(Debug, Clone, Copy)]
pub struct LosslessOrRaw;

impl TensorCodec for LosslessOrRaw {
    fn id(&self) -> String {
        "lossless".into()
    }

    fn lossless(&self) -> bool {
        true
    }

    fn encode(&self, t: &TensorView<'_>, ctx: &EncodeCtx<'_>) -> NanoResult<Encoded> {
        match (Lossless { kind: Half::Bf16 }).encode(t, ctx) {
            Ok(e) => Ok(e),
            Err(NanoError::InvalidInput(_)) => Raw { dtype: DType::F32 }.encode(t, ctx),
            Err(e) => Err(e),
        }
    }
}

/// The research-menu spec with this id.
pub fn find(id: &str) -> Option<Spec> {
    research_menu().into_iter().find(|s| s.id() == id)
}

/// The research menu: every candidate the experiments compare (ТЗ-3 §12, §27). Profiles
/// filter it by family; the bit allocator picks from what is left.
pub fn research_menu() -> Vec<Spec> {
    let mut m = vec![Spec::Lossless];
    for (bits, group) in [(2, 64), (2, 128), (3, 64), (3, 128), (4, 64), (4, 128), (5, 128), (6, 128), (8, 128)] {
        m.push(Spec::Rtn { bits, group, sym: false });
    }
    // Runtime-native grids (symmetric, kernel group sizes).
    m.push(Spec::Rtn { bits: 4, group: 64, sym: true });
    m.push(Spec::Rtn { bits: 4, group: 32, sym: true });
    m.push(Spec::Rtn { bits: 8, group: 64, sym: true });
    for (bits, group) in [(2, 64), (3, 128), (4, 128)] {
        m.push(Spec::Gptq { bits, group, sym: false, rotate: false });
        m.push(Spec::Gptq { bits, group, sym: false, rotate: true });
    }
    m.push(Spec::Gptq { bits: 4, group: 64, sym: true, rotate: false });
    m.push(Spec::Vq { dim: 4, bits: 10 });
    m.push(Spec::Vq { dim: 3, bits: 9 });
    m.push(Spec::Vq { dim: 2, bits: 8 });
    m.push(Spec::DenseSparse { bits: 2, group: 128, sparse_bits: 0.25 });
    m.push(Spec::DenseSparse { bits: 2, group: 64, sparse_bits: 0.5 });
    m.push(Spec::DenseSparse { bits: 3, group: 128, sparse_bits: 0.75 });
    m
}
