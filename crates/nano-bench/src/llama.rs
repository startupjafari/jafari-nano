//! Thin supervisor and HTTP client for a pinned `llama-server` build (TD-002, TD-015).
//!
//! Every runtime parameter is passed explicitly; nothing relies on server defaults
//! (`--cache-ram` is 8 GiB by default in this build, `-np` and `-fit` are "auto").
//! The child is killed by PID on drop, so no server outlives a scenario.

use crate::error::{BenchError, BenchResultT};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// Default pinned build directory (`~/.cache/jafari-nano/runtimes/llama-b12859/llama-b12859`).
pub fn default_runtime_dir() -> PathBuf {
    if let Ok(d) = std::env::var("JN_RUNTIME_DIR") {
        return PathBuf::from(d);
    }
    jn_home().join("runtimes/llama-b12859/llama-b12859")
}

pub fn default_models_dir() -> PathBuf {
    if let Ok(d) = std::env::var("JN_MODELS_DIR") {
        return PathBuf::from(d);
    }
    jn_home().join("models")
}

fn jn_home() -> PathBuf {
    if let Ok(d) = std::env::var("JN_HOME") {
        return PathBuf::from(d);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".into());
    PathBuf::from(home).join(".cache/jafari-nano")
}

/// Resolve a model argument: an existing path, or a file name inside the models dir.
pub fn resolve_model(arg: &str, models_dir: &Path) -> BenchResultT<PathBuf> {
    let p = PathBuf::from(arg);
    if p.exists() {
        return Ok(p);
    }
    let in_dir = models_dir.join(arg);
    if in_dir.exists() {
        return Ok(in_dir);
    }
    let with_ext = models_dir.join(format!("{arg}.gguf"));
    if with_ext.exists() {
        return Ok(with_ext);
    }
    Err(BenchError::Config(format!("model `{arg}` not found (looked in {})", models_dir.display())))
}

/// Pinned runtime: binaries and version.
#[derive(Debug, Clone)]
pub struct Runtime {
    pub dir: PathBuf,
}

impl Runtime {
    pub fn new(dir: PathBuf) -> BenchResultT<Runtime> {
        if !dir.join("llama-server").exists() {
            return Err(BenchError::Config(format!("no llama-server in {}", dir.display())));
        }
        Ok(Runtime { dir })
    }

    pub fn server_bin(&self) -> PathBuf {
        self.dir.join("llama-server")
    }

    pub fn bench_bin(&self) -> PathBuf {
        self.dir.join("llama-bench")
    }

    /// Build tag from the directory name (`llama-b12859` → `b12859`).
    pub fn build(&self) -> Option<String> {
        let name = self.dir.file_name()?.to_str()?;
        name.strip_prefix("llama-").map(str::to_string)
    }

    /// `llama-server --version` line, e.g. `1.1.0-dev (build 12859, commit aa631e031)`.
    pub fn version(&self) -> Option<String> {
        let out = Command::new(self.server_bin()).arg("--version").output().ok()?;
        let text = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
        text.lines().find_map(|l| l.strip_prefix("version: ").map(|v| v.trim().to_string()))
    }
}

/// Explicit server configuration. `args()` is what gets executed and recorded.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub model: PathBuf,
    pub threads: u32,
    pub threads_batch: u32,
    pub ctx: u32,
    pub parallel: u32,
    /// Prompt RAM cache, MiB. Benchmarks use 0 (BENCHMARK_PLAN §5.6).
    pub cache_ram_mib: u64,
    /// `--no-repack` (TD-015 default on Profile A/B).
    pub no_repack: bool,
    /// `--reasoning on|off|auto`.
    pub reasoning: String,
    pub port: u16,
    pub api_key: String,
    pub extra: Vec<String>,
}

impl ServerConfig {
    pub fn args(&self) -> Vec<String> {
        let mut a: Vec<String> = vec![
            "-m".into(),
            self.model.display().to_string(),
            "-t".into(),
            self.threads.to_string(),
            "-tb".into(),
            self.threads_batch.to_string(),
            "-c".into(),
            self.ctx.to_string(),
            "-np".into(),
            self.parallel.to_string(),
            "--cache-ram".into(),
            self.cache_ram_mib.to_string(),
            "-fit".into(),
            "off".into(),
            "--no-webui".into(),
            "--reasoning".into(),
            self.reasoning.clone(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            self.port.to_string(),
            "--api-key".into(),
            self.api_key.clone(),
        ];
        if self.no_repack {
            a.push("--no-repack".into());
        }
        a.extend(self.extra.iter().cloned());
        a
    }

    /// Args with the API key redacted (for result files).
    pub fn recorded_args(&self) -> Vec<String> {
        let mut a = self.args();
        if let Some(i) = a.iter().position(|x| x == "--api-key")
            && let Some(v) = a.get_mut(i + 1)
        {
            *v = "<redacted>".into();
        }
        a
    }
}

/// A free loopback TCP port (bind :0, read, release).
pub fn free_port() -> BenchResultT<u16> {
    let l = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

/// 128-bit random hex token from `/dev/urandom` (API key for the child server).
pub fn random_token() -> String {
    let mut buf = [0u8; 16];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let _ = f.read_exact(&mut buf);
    }
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

/// Timing of server start-up.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReadyTiming {
    /// exec → first HTTP answer of `/health` (any status; 503 while loading).
    pub first_response_ms: Option<f64>,
    /// exec → `/health` 200.
    pub ready_ms: f64,
}

/// A running child `llama-server`.
#[derive(Debug)]
pub struct LlamaServer {
    child: Option<Child>,
    pub pid: u32,
    pub port: u16,
    pub api_key: String,
    pub spawned_at: Instant,
    pub log_path: PathBuf,
}

impl LlamaServer {
    /// Spawn with stdout/stderr appended to `log_path` (raw logs kept next to results).
    pub fn spawn(rt: &Runtime, cfg: &ServerConfig, log_path: &Path) -> BenchResultT<LlamaServer> {
        if let Some(d) = log_path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let log = std::fs::OpenOptions::new().create(true).append(true).open(log_path)?;
        let log2 = log.try_clone()?;
        let spawned_at = Instant::now();
        let child = Command::new(rt.server_bin())
            .args(cfg.args())
            .stdin(Stdio::null())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(log2))
            .spawn()
            .map_err(|e| BenchError::Runtime(format!("spawn {}: {e}", rt.server_bin().display())))?;
        Ok(LlamaServer {
            pid: child.id(),
            child: Some(child),
            port: cfg.port,
            api_key: cfg.api_key.clone(),
            spawned_at,
            log_path: log_path.to_path_buf(),
        })
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn client(&self) -> BenchResultT<Http> {
        Http::new(&self.base_url(), Some(self.api_key.clone()))
    }

    /// Poll `/health` every 10 ms until 200; fail fast if the child exits.
    pub async fn wait_ready(&mut self, http: &Http, timeout: Duration) -> BenchResultT<ReadyTiming> {
        let mut first_response_ms = None;
        loop {
            if let Some(child) = self.child.as_mut()
                && let Ok(Some(status)) = child.try_wait()
            {
                return Err(BenchError::Runtime(format!(
                    "llama-server exited during start ({status}); log tail:\n{}",
                    self.log_tail(1500)
                )));
            }
            let elapsed = self.spawned_at.elapsed();
            if elapsed > timeout {
                return Err(BenchError::Runtime(format!("llama-server not ready after {timeout:?}")));
            }
            if let Ok(code) = http.health().await {
                let ms = self.spawned_at.elapsed().as_secs_f64() * 1000.0;
                first_response_ms.get_or_insert(ms);
                if code == 200 {
                    return Ok(ReadyTiming { first_response_ms, ready_ms: ms });
                }
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    pub fn is_running(&mut self) -> bool {
        self.child.as_mut().is_some_and(|c| matches!(c.try_wait(), Ok(None)))
    }

    /// Last `max_bytes` of the log.
    pub fn log_tail(&self, max_bytes: u64) -> String {
        let Ok(mut f) = std::fs::File::open(&self.log_path) else { return String::new() };
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        let _ = f.seek(SeekFrom::Start(len.saturating_sub(max_bytes)));
        let mut s = String::new();
        let _ = f.read_to_string(&mut s);
        s
    }

    /// Kill the child (SIGKILL by PID) and reap it.
    pub fn kill(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for LlamaServer {
    fn drop(&mut self) {
        self.kill();
    }
}

/// Backend timings as reported by llama-server (`timings` object).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct Timings {
    #[serde(default)]
    pub cache_n: Option<f64>,
    #[serde(default)]
    pub prompt_n: f64,
    #[serde(default)]
    pub prompt_ms: f64,
    #[serde(default)]
    pub prompt_per_second: f64,
    #[serde(default)]
    pub predicted_n: f64,
    #[serde(default)]
    pub predicted_ms: f64,
    #[serde(default)]
    pub predicted_per_second: f64,
}

/// Result of one HTTP generation call.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GenResult {
    pub text: String,
    /// Separate reasoning channel, if the server split it out.
    pub reasoning: String,
    /// Client-side time to first non-empty content (streaming only).
    pub ttft_ms: Option<f64>,
    pub total_ms: f64,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub timings: Option<Timings>,
    pub finish_reason: Option<String>,
}

/// Minimal async HTTP client for loopback runtimes (no TLS, no proxies).
#[derive(Debug, Clone)]
pub struct Http {
    client: reqwest::Client,
    base: String,
    api_key: Option<String>,
}

/// When reqwest is built with `rustls-no-provider` (Cargo feature unification with
/// nano-infer `tls` in a workspace build), building a client without a process-wide crypto
/// provider panics. Install `ring` unless the application already installed one.
fn install_tls_provider() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if rustls::crypto::CryptoProvider::get_default().is_none() {
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
    });
}

impl Http {
    pub fn new(base: &str, api_key: Option<String>) -> BenchResultT<Http> {
        install_tls_provider();
        let client = reqwest::Client::builder()
            .no_proxy()
            // Loopback HTTP only: no system CA store needed (the bench container has none).
            .tls_certs_only(Vec::<reqwest::Certificate>::new())
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(1800))
            .build()
            .map_err(|e| BenchError::Http(e.to_string()))?;
        Ok(Http { client, base: base.trim_end_matches('/').to_string(), api_key })
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    fn post(&self, path: &str) -> reqwest::RequestBuilder {
        let rb = self.client.post(format!("{}{path}", self.base));
        match &self.api_key {
            Some(k) => rb.bearer_auth(k),
            None => rb,
        }
    }

    /// `/health` status code.
    pub async fn health(&self) -> BenchResultT<u16> {
        let r = self
            .client
            .get(format!("{}/health", self.base))
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .map_err(|e| BenchError::Http(e.to_string()))?;
        Ok(r.status().as_u16())
    }

    pub async fn tokenize(&self, text: &str) -> BenchResultT<Vec<i64>> {
        let v: Value = self.post_json("/tokenize", &json!({ "content": text })).await?;
        Ok(v["tokens"].as_array().map(|a| a.iter().filter_map(Value::as_i64).collect()).unwrap_or_default())
    }

    pub async fn post_json(&self, path: &str, body: &Value) -> BenchResultT<Value> {
        let r = self.post(path).json(body).send().await.map_err(|e| BenchError::Http(e.to_string()))?;
        let status = r.status();
        let text = r.text().await.map_err(|e| BenchError::Http(e.to_string()))?;
        if !status.is_success() {
            return Err(BenchError::Http(format!("{path}: HTTP {status}: {}", truncate(&text, 400))));
        }
        serde_json::from_str(&text).map_err(|e| BenchError::Http(format!("{path}: bad JSON: {e}")))
    }

    /// POST without status handling: `(status, lower-case headers, body as JSON or as a
    /// string, elapsed ms)`. Used where error bodies and headers matter (the Nano API).
    pub async fn post_raw(
        &self,
        path: &str,
        body: &Value,
    ) -> BenchResultT<(u16, std::collections::BTreeMap<String, String>, Value, f64)> {
        let t0 = Instant::now();
        let r = self.post(path).json(body).send().await.map_err(|e| BenchError::Http(e.to_string()))?;
        let status = r.status().as_u16();
        let headers = r
            .headers()
            .iter()
            .map(|(k, v)| (k.as_str().to_ascii_lowercase(), v.to_str().unwrap_or_default().to_string()))
            .collect();
        let text = r.text().await.map_err(|e| BenchError::Http(e.to_string()))?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let v = serde_json::from_str(&text).unwrap_or(Value::String(text));
        Ok((status, headers, v, ms))
    }

    /// GET status code of `path` (2 s timeout).
    pub async fn get_status(&self, path: &str) -> BenchResultT<u16> {
        let rb = self.client.get(format!("{}{path}", self.base)).timeout(Duration::from_secs(2));
        let rb = match &self.api_key {
            Some(k) => rb.bearer_auth(k),
            None => rb,
        };
        let r = rb.send().await.map_err(|e| BenchError::Http(e.to_string()))?;
        Ok(r.status().as_u16())
    }

    /// GET `path`: `(status, body as JSON or as a string)` (10 s timeout).
    pub async fn get_raw(&self, path: &str) -> BenchResultT<(u16, Value)> {
        let rb = self.client.get(format!("{}{path}", self.base)).timeout(Duration::from_secs(10));
        let rb = match &self.api_key {
            Some(k) => rb.bearer_auth(k),
            None => rb,
        };
        let r = rb.send().await.map_err(|e| BenchError::Http(e.to_string()))?;
        let status = r.status().as_u16();
        let text = r.text().await.map_err(|e| BenchError::Http(e.to_string()))?;
        Ok((status, serde_json::from_str(&text).unwrap_or(Value::String(text))))
    }

    /// Non-streaming OpenAI-compatible chat completion.
    pub async fn chat(&self, body: &Value) -> BenchResultT<GenResult> {
        let t0 = Instant::now();
        let v = self.post_json("/v1/chat/completions", body).await?;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let msg = &v["choices"][0]["message"];
        Ok(GenResult {
            text: msg["content"].as_str().unwrap_or_default().to_string(),
            reasoning: msg["reasoning_content"].as_str().unwrap_or_default().to_string(),
            ttft_ms: None,
            total_ms,
            prompt_tokens: v["usage"]["prompt_tokens"].as_u64(),
            completion_tokens: v["usage"]["completion_tokens"].as_u64(),
            timings: serde_json::from_value(v["timings"].clone()).ok(),
            finish_reason: v["choices"][0]["finish_reason"].as_str().map(str::to_string),
        })
    }

    /// Streaming request (SSE) to `/v1/chat/completions` or llama-native `/completion`.
    /// TTFT is the first chunk with non-empty content (or reasoning) text.
    pub async fn stream(&self, path: &str, body: &Value) -> BenchResultT<GenResult> {
        let t0 = Instant::now();
        let mut resp = self.post(path).json(body).send().await.map_err(|e| BenchError::Http(e.to_string()))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(BenchError::Http(format!("{path}: HTTP {status}: {}", truncate(&text, 400))));
        }
        let mut out = GenResult::default();
        let mut buf: Vec<u8> = Vec::new();
        let mut done = false;
        while !done {
            let Some(chunk) = resp.chunk().await.map_err(|e| BenchError::Http(e.to_string()))? else { break };
            buf.extend_from_slice(&chunk);
            while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=nl).collect();
                let line = String::from_utf8_lossy(&line);
                let Some(data) = line.trim().strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    done = true;
                    break;
                }
                let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
                let delta_text =
                    v["choices"][0]["delta"]["content"].as_str().or_else(|| v["content"].as_str()).unwrap_or_default();
                let delta_reason = v["choices"][0]["delta"]["reasoning_content"].as_str().unwrap_or_default();
                if out.ttft_ms.is_none() && (!delta_text.is_empty() || !delta_reason.is_empty()) {
                    out.ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                }
                out.text.push_str(delta_text);
                out.reasoning.push_str(delta_reason);
                if let Some(fr) = v["choices"][0]["finish_reason"].as_str() {
                    out.finish_reason = Some(fr.to_string());
                }
                if v.get("timings").is_some_and(|t| t.is_object()) {
                    out.timings = serde_json::from_value(v["timings"].clone()).ok();
                }
                if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
                    out.prompt_tokens = u["prompt_tokens"].as_u64().or(out.prompt_tokens);
                    out.completion_tokens = u["completion_tokens"].as_u64().or(out.completion_tokens);
                }
                // llama-native /completion: final chunk carries "stop": true.
                if v["stop"].as_bool() == Some(true) {
                    out.prompt_tokens = v["tokens_evaluated"].as_u64().or(out.prompt_tokens);
                    out.completion_tokens = v["tokens_predicted"].as_u64().or(out.completion_tokens);
                    done = true;
                    break;
                }
            }
        }
        out.total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(t) = out.timings {
            out.prompt_tokens = out.prompt_tokens.or(Some(t.prompt_n as u64));
            out.completion_tokens = out.completion_tokens.or(Some(t.predicted_n as u64));
        }
        Ok(out)
    }
}

fn truncate(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// One row of `llama-bench -o json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlamaBenchRow {
    pub test: String,
    pub n_prompt: u64,
    pub n_gen: u64,
    pub n_threads: u64,
    pub avg_ts: f64,
    pub stddev_ts: f64,
    pub samples_ts: Vec<f64>,
    pub model_size: u64,
    pub model_n_params: u64,
    pub build_number: Option<u64>,
    pub build_commit: Option<String>,
}

/// Run `llama-bench` (B-runtime baseline) with explicit parameters.
pub fn run_llama_bench(
    rt: &Runtime,
    model: &Path,
    threads: u32,
    pp: u32,
    tg: u32,
    reps: u32,
    repack: bool,
) -> BenchResultT<(Vec<String>, Vec<LlamaBenchRow>)> {
    let args: Vec<String> = vec![
        "-m".into(),
        model.display().to_string(),
        "-t".into(),
        threads.to_string(),
        "-p".into(),
        pp.to_string(),
        "-n".into(),
        tg.to_string(),
        "-r".into(),
        reps.to_string(),
        "--repack".into(),
        if repack { "1" } else { "0" }.into(),
        "-o".into(),
        "json".into(),
    ];
    let out = Command::new(rt.bench_bin())
        .args(&args)
        .output()
        .map_err(|e| BenchError::Runtime(format!("spawn llama-bench: {e}")))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(BenchError::Runtime(format!("llama-bench failed: {}", truncate(&err, 800))));
    }
    let rows: Vec<Value> =
        serde_json::from_slice(&out.stdout).map_err(|e| BenchError::Runtime(format!("llama-bench JSON: {e}")))?;
    let parsed = rows
        .iter()
        .map(|r| LlamaBenchRow {
            test: if r["n_prompt"].as_u64().unwrap_or(0) > 0 {
                format!("pp{}", r["n_prompt"])
            } else {
                format!("tg{}", r["n_gen"])
            },
            n_prompt: r["n_prompt"].as_u64().unwrap_or(0),
            n_gen: r["n_gen"].as_u64().unwrap_or(0),
            n_threads: r["n_threads"].as_u64().unwrap_or(0),
            avg_ts: r["avg_ts"].as_f64().unwrap_or(0.0),
            stddev_ts: r["stddev_ts"].as_f64().unwrap_or(0.0),
            samples_ts: r["samples_ts"]
                .as_array()
                .map(|a| a.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default(),
            model_size: r["model_size"].as_u64().unwrap_or(0),
            model_n_params: r["model_n_params"].as_u64().unwrap_or(0),
            build_number: r["build_number"].as_u64(),
            build_commit: r["build_commit"].as_str().map(str::to_string),
        })
        .collect();
    let mut recorded = vec![rt.bench_bin().display().to_string()];
    recorded.extend(args);
    Ok((recorded, parsed))
}

/// Model identity: id, quant guess from the file name, size and sha256.
pub fn model_info(path: &Path, hash: bool) -> crate::schema::ModelInfo {
    let file = path.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
    let stem = path.file_stem().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
    let quant = ["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0", "Q4_0", "IQ4_NL", "F16", "BF16"]
        .iter()
        .find(|q| stem.to_ascii_uppercase().contains(*q))
        .map(|q| q.to_string());
    let id = match &quant {
        Some(q) => stem.replace(&format!("-{q}"), "").replace(&format!("-{}", q.to_lowercase()), ""),
        None => stem.clone(),
    };
    crate::schema::ModelInfo {
        id,
        file,
        sha256: if hash { sha256_file(path).ok() } else { None },
        size_bytes: std::fs::metadata(path).ok().map(|m| m.len()),
        quant,
    }
}

pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_are_explicit_and_key_redacted() {
        let cfg = ServerConfig {
            model: "/m/x.gguf".into(),
            threads: 2,
            threads_batch: 2,
            ctx: 4096,
            parallel: 1,
            cache_ram_mib: 0,
            no_repack: true,
            reasoning: "off".into(),
            port: 1234,
            api_key: "secret".into(),
            extra: vec![],
        };
        let a = cfg.args();
        for flag in
            ["-t", "-tb", "-c", "-np", "--cache-ram", "-fit", "--no-webui", "--host", "--api-key", "--no-repack"]
        {
            assert!(a.iter().any(|x| x == flag), "missing {flag}");
        }
        let r = cfg.recorded_args();
        assert!(!r.iter().any(|x| x == "secret"));
        assert!(r.iter().any(|x| x == "<redacted>"));
    }

    #[test]
    fn model_info_parses_quant() {
        let m = model_info(Path::new("/nope/Qwen3.5-0.8B-Q4_K_M.gguf"), false);
        assert_eq!(m.id, "Qwen3.5-0.8B");
        assert_eq!(m.quant.as_deref(), Some("Q4_K_M"));
        assert_eq!(m.file, "Qwen3.5-0.8B-Q4_K_M.gguf");
    }

    #[test]
    fn token_is_hex_128_bit() {
        let t = random_token();
        assert_eq!(t.len(), 32);
        assert!(t.chars().all(|c| c.is_ascii_hexdigit()));
    }
}
