//! PDF text extraction, isolated in a child process.
//!
//! PDF parsers are a classic attack surface (deep recursion, decompression bombs,
//! hundreds of `unwrap`s in `pdf-extract`). The engine therefore never parses PDF in
//! the daemon: [`PdfExtractor`] spawns a worker (`nano-pdf-worker`, or the main binary
//! with a hidden subcommand that calls [`pdf_worker_main`]), feeds it the bytes over
//! stdin and reads JSON from stdout.
//!
//! Limits: the worker caps its own address space (`RLIMIT_AS`) and CPU time
//! (`RLIMIT_CPU`) on Unix before touching the input; the parent enforces a wall-clock
//! timeout (kill) and a cap on the bytes it reads back. macOS does not support
//! `RLIMIT_AS` (setrlimit fails with EINVAL), so there only the CPU, wall-clock and output
//! limits apply. On Windows only the wall-clock and output limits apply (job objects are
//! not implemented).
//!
//! Protocol (stdin): one JSON line [`WorkerRequest`], then the raw PDF bytes until EOF.
//! Protocol (stdout): one JSON object [`WorkerResponse`].

use super::{Block, ExtractedDoc, build};
use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Header line sent to the worker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerRequest {
    /// Max input bytes the worker accepts.
    pub max_input_bytes: u64,
    /// Address-space cap in MiB (Unix). 0 = no cap.
    pub max_address_space_mb: u64,
    /// CPU-time cap in seconds (Unix). 0 = no cap.
    pub max_cpu_secs: u64,
    /// Max total extracted text bytes; more is an error.
    pub max_output_bytes: u64,
}

/// What the worker prints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerResponse {
    pub ok: bool,
    #[serde(default)]
    pub pages: Vec<String>,
    #[serde(default)]
    pub error: Option<String>,
}

/// How to run PDF extraction.
#[derive(Debug, Clone)]
pub enum PdfMode {
    /// Child process: `program args...` speaking the worker protocol.
    Subprocess { program: PathBuf, args: Vec<String> },
    /// In the current process (tests, `knowledge.pdf_subprocess = false`). Panics are
    /// caught, but memory/CPU are not limited. Not recommended for untrusted files.
    InProcess,
    /// PDF ingestion disabled.
    Disabled,
}

/// PDF extractor with limits.
#[derive(Debug, Clone)]
pub struct PdfExtractor {
    pub mode: PdfMode,
    pub timeout: Duration,
    pub max_address_space_mb: u64,
    pub max_cpu_secs: u64,
    pub max_output_bytes: u64,
}

impl Default for PdfExtractor {
    /// `nano-pdf-worker` next to the current executable, 60 s, 1 GiB address space.
    fn default() -> Self {
        PdfExtractor {
            mode: PdfMode::Subprocess { program: default_worker_path(), args: Vec::new() },
            timeout: Duration::from_secs(60),
            // Address space, not RSS: allocator arenas and thread stacks reserve a lot
            // of virtual memory, so this is set well above the expected peak RSS.
            max_address_space_mb: 1024,
            max_cpu_secs: 60,
            max_output_bytes: 64 * 1024 * 1024,
        }
    }
}

/// `<dir of current exe>/nano-pdf-worker[.exe]`.
pub fn default_worker_path() -> PathBuf {
    let name = if cfg!(windows) { "nano-pdf-worker.exe" } else { "nano-pdf-worker" };
    std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join(name))).unwrap_or_else(|| PathBuf::from(name))
}

impl PdfExtractor {
    pub fn subprocess(program: impl Into<PathBuf>, args: Vec<String>) -> Self {
        PdfExtractor { mode: PdfMode::Subprocess { program: program.into(), args }, ..Default::default() }
    }

    pub fn in_process() -> Self {
        PdfExtractor { mode: PdfMode::InProcess, ..Default::default() }
    }

    /// Extract text; pages become page markers in the heading path.
    pub fn extract(&self, bytes: &[u8]) -> NanoResult<ExtractedDoc> {
        let pages = match &self.mode {
            PdfMode::Disabled => return Err(NanoError::Unsupported("PDF ingestion is disabled".into())),
            PdfMode::InProcess => extract_pages_guarded(bytes, self.max_output_bytes)?,
            PdfMode::Subprocess { program, args } => self.run_worker(program, args, bytes)?,
        };
        let mut blocks = Vec::new();
        for (i, page) in pages.into_iter().enumerate() {
            blocks.push(Block::Page(i as u32 + 1));
            for para in page.split("\n\n") {
                blocks.push(Block::Para(para.to_string()));
            }
        }
        let doc = build(blocks, None);
        if doc.text.trim().is_empty() {
            return Err(NanoError::Unsupported(
                "PDF has no extractable text (scanned images need OCR, which is not implemented)".into(),
            ));
        }
        Ok(doc)
    }

    fn run_worker(&self, program: &PathBuf, args: &[String], bytes: &[u8]) -> NanoResult<Vec<String>> {
        let req = WorkerRequest {
            max_input_bytes: bytes.len() as u64,
            max_address_space_mb: self.max_address_space_mb,
            max_cpu_secs: self.max_cpu_secs,
            max_output_bytes: self.max_output_bytes,
        };
        let mut header = serde_json::to_vec(&req).map_err(|e| NanoError::Internal(e.to_string()))?;
        header.push(b'\n');
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| NanoError::backend("pdf-worker", format!("cannot start {}: {e}", program.display())))?;
        let mut stdin = child.stdin.take().ok_or_else(|| NanoError::Internal("worker stdin".into()))?;
        let mut stdout = child.stdout.take().ok_or_else(|| NanoError::Internal("worker stdout".into()))?;
        let input = bytes.to_vec();
        // Writer and reader threads: the worker may exit early (limits) or produce output
        // before reading all input; neither side may block the other.
        let writer = std::thread::spawn(move || {
            let _ = stdin.write_all(&header).and_then(|_| stdin.write_all(&input));
        });
        let cap = self.max_output_bytes.saturating_mul(2).saturating_add(64 * 1024);
        let reader = std::thread::spawn(move || {
            let mut out = Vec::new();
            let r = (&mut stdout).take(cap + 1).read_to_end(&mut out);
            (r, out)
        });
        let deadline = Instant::now() + self.timeout;
        let status = loop {
            match child.try_wait()? {
                Some(status) => break status,
                None if Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = writer.join();
                    let _ = reader.join();
                    return Err(NanoError::Timeout(self.timeout.as_millis() as u64));
                }
                None => std::thread::sleep(Duration::from_millis(10)),
            }
        };
        let _ = writer.join();
        let (read, out) = reader.join().map_err(|_| NanoError::Internal("worker reader panicked".into()))?;
        read?;
        if out.len() as u64 > cap {
            return Err(NanoError::ResourceExhausted("PDF worker output exceeds the limit".into()));
        }
        let resp: WorkerResponse = serde_json::from_slice(&out).map_err(|_| {
            NanoError::backend(
                "pdf-worker",
                format!("worker died without a valid answer ({status}); likely a resource limit or a crash"),
            )
        })?;
        if resp.ok {
            Ok(resp.pages)
        } else {
            Err(NanoError::InvalidInput(format!("pdf: {}", resp.error.unwrap_or_else(|| "unknown error".into()))))
        }
    }
}

/// Parse in the current process with panics caught.
pub fn extract_pages_guarded(bytes: &[u8], max_output_bytes: u64) -> NanoResult<Vec<String>> {
    let owned = bytes.to_vec();
    let result = std::panic::catch_unwind(move || extract_pages(&owned));
    let pages = match result {
        Ok(r) => r?,
        Err(_) => return Err(NanoError::InvalidInput("pdf: parser panicked on malformed input".into())),
    };
    let total: usize = pages.iter().map(String::len).sum();
    if total as u64 > max_output_bytes {
        return Err(NanoError::ResourceExhausted(format!("pdf: extracted text exceeds {max_output_bytes} bytes")));
    }
    Ok(pages)
}

#[cfg(feature = "pdf")]
fn extract_pages(bytes: &[u8]) -> NanoResult<Vec<String>> {
    pdf_extract::extract_text_from_mem_by_pages(bytes).map_err(|e| NanoError::InvalidInput(format!("pdf: {e}")))
}

#[cfg(not(feature = "pdf"))]
fn extract_pages(_bytes: &[u8]) -> NanoResult<Vec<String>> {
    Err(NanoError::Unsupported("built without the `pdf` feature".into()))
}

/// Entry point of the PDF worker process. Reads the protocol from stdin, writes the
/// answer to stdout, returns the process exit code. Exposed so the main binary can
/// offer it as a hidden subcommand.
pub fn pdf_worker_main() -> i32 {
    // The default hook would print panics to stderr (which the parent discards anyway).
    std::panic::set_hook(Box::new(|_| {}));
    let resp = match worker_inner() {
        Ok(pages) => WorkerResponse { ok: true, pages, error: None },
        Err(e) => WorkerResponse { ok: false, pages: Vec::new(), error: Some(e.to_string()) },
    };
    let ok = resp.ok;
    let mut stdout = std::io::stdout().lock();
    let written = serde_json::to_writer(&mut stdout, &resp).is_ok() && stdout.flush().is_ok();
    if ok && written { 0 } else { 1 }
}

fn worker_inner() -> NanoResult<Vec<String>> {
    let mut stdin = std::io::stdin().lock();
    let mut header = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        if stdin.read(&mut byte)? == 0 {
            return Err(NanoError::InvalidInput("worker: missing header".into()));
        }
        if byte[0] == b'\n' {
            break;
        }
        header.push(byte[0]);
        if header.len() > 4096 {
            return Err(NanoError::InvalidInput("worker: header too long".into()));
        }
    }
    let req: WorkerRequest =
        serde_json::from_slice(&header).map_err(|e| NanoError::InvalidInput(format!("worker: bad header: {e}")))?;
    apply_limits(&req)?;
    let mut input = Vec::new();
    (&mut stdin).take(req.max_input_bytes + 1).read_to_end(&mut input)?;
    if input.len() as u64 > req.max_input_bytes {
        return Err(NanoError::ResourceExhausted("worker: input larger than announced".into()));
    }
    extract_pages_guarded(&input, req.max_output_bytes)
}

#[cfg(unix)]
fn apply_limits(req: &WorkerRequest) -> NanoResult<()> {
    use rlimit::Resource;
    // macOS rejects RLIMIT_AS with EINVAL (see the module docs).
    if req.max_address_space_mb > 0 && cfg!(not(target_os = "macos")) {
        let bytes = req.max_address_space_mb.saturating_mul(1024 * 1024);
        rlimit::setrlimit(Resource::AS, bytes, bytes)
            .map_err(|e| NanoError::Internal(format!("worker: setrlimit(AS): {e}")))?;
    }
    if req.max_cpu_secs > 0 {
        rlimit::setrlimit(Resource::CPU, req.max_cpu_secs, req.max_cpu_secs)
            .map_err(|e| NanoError::Internal(format!("worker: setrlimit(CPU): {e}")))?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn apply_limits(_req: &WorkerRequest) -> NanoResult<()> {
    Ok(())
}
