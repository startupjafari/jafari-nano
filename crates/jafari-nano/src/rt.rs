//! Tokio runtimes for async commands. Client commands use a current-thread runtime (one
//! thread, smallest footprint); `serve` uses a small multi-thread runtime.

use nano_core::{NanoError, NanoResult};
use std::future::Future;

pub fn block_on<F: Future>(f: F) -> NanoResult<F::Output> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| NanoError::Internal(format!("tokio runtime: {e}")))?;
    let out = rt.block_on(f);
    // Background tasks (idle reapers, keep-alive pools) must not delay the exit.
    rt.shutdown_timeout(std::time::Duration::from_millis(200));
    Ok(out)
}

pub fn multi_thread(workers: usize) -> NanoResult<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers.max(1))
        .thread_name("nano-worker")
        .enable_all()
        .build()
        .map_err(|e| NanoError::Internal(format!("tokio runtime: {e}")))
}
