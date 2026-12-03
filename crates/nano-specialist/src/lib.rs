//! # nano-specialist
//!
//! Narrow models that are orders of magnitude cheaper than an LLM (ARCHITECTURE §6.8).
//! This crate currently provides the **static embedder** (TD-005): a pure-Rust
//! implementation of the model2vec format (WordPiece tokenizer + embedding table +
//! mean pooling) behind [`nano_core::Embedder`]. No C/C++ dependencies, no `unsafe`.
//!
//! The router classifier and the language-id model live elsewhere (Phase 4).

pub mod safetensors;
pub mod static_embedder;
pub mod wordpiece;

pub use static_embedder::{DEFAULT_STATIC_EMBEDDER, StaticEmbedder, l2_normalize};
pub use wordpiece::WordPieceTokenizer;
