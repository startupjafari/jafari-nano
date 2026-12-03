//! Error type of the benchmark engine.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum BenchError {
    #[error("configuration: {0}")]
    Config(String),
    #[error("runtime: {0}")]
    Runtime(String),
    #[error("http: {0}")]
    Http(String),
    #[error("dataset: {0}")]
    Dataset(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

pub type BenchResultT<T> = Result<T, BenchError>;
