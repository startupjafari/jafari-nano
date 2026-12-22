//! Configuration (TD-012): built-in defaults → `config.toml` → `JAFARI_NANO_*` env.
//!
//! - Env keys use `__` between levels: `JAFARI_NANO_API__PORT=9000` → `api.port`.
//! - Every value's source is tracked so `jafari-nano config show` can print it.
//! - Validation names the offending field. Config is immutable at runtime.
//! - Unsafe combinations are rejected (e.g. non-loopback bind without auth).

use crate::error::{NanoError, NanoResult};
use crate::profile::{HardwareProfile, ProfileLimits, ResourceProfile};
use crate::resources::DevicePreference;
use crate::task::{Mode, NeuralTier, TaskClass};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const ENV_PREFIX: &str = "JAFARI_NANO_";
/// Default API port. Chosen to avoid llama-server (8080) and Ollama (11434).
pub const DEFAULT_API_PORT: u16 = 8690;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct NanoConfig {
    pub engine: EngineConfig,
    pub resources: ResourcesConfig,
    pub inference: InferenceConfig,
    pub router: RouterConfig,
    pub knowledge: KnowledgeConfig,
    pub memory: MemoryConfig,
    pub cache: CacheConfig,
    pub api: ApiConfig,
    pub logging: LoggingConfig,
    pub bench: BenchConfig,
    /// Model Hub sources (ТЗ-3 §4). Added in the platform wave: absent in old files.
    pub hub: HubConfig,
    /// Download Manager (ТЗ-3 §6).
    pub downloads: DownloadsConfig,
    /// Image input for vision models (`mmproj`). Absent in old files.
    pub vision: VisionConfig,
}

/// Image input (docs/platform/vision.md). Images arrive as `data:` URLs in chat requests,
/// are checked by signature, decoded within limits, turned upright (EXIF), stripped of
/// metadata, downscaled to `max_side_px` and re-encoded before a model sees them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionConfig {
    /// Load linked projectors (`mmproj`) with their models. `None` = automatic: on when the
    /// engine's RAM budget is at least [`VisionConfig::AUTO_MIN_BUDGET_MB`] (off on hardware
    /// profiles A1/A, 2 GB, where a projector does not fit next to a model). `false` saves
    /// the projector's RAM everywhere; `true` forces it on (doctor warns on small budgets).
    pub enabled: Option<bool>,
    /// Largest accepted image file (decoded `data:` URL payload), MiB.
    pub max_image_mb: u64,
    /// Images per request, at most.
    pub max_images: u32,
    /// Longest side after downscaling, pixels (image tokens grow with its square).
    pub max_side_px: u32,
    /// Largest accepted image before downscaling, megapixels (decompression bombs).
    pub max_megapixels: u32,
}

impl Default for VisionConfig {
    fn default() -> Self {
        VisionConfig { enabled: None, max_image_mb: 10, max_images: 4, max_side_px: 768, max_megapixels: 40 }
    }
}

impl VisionConfig {
    /// Smallest engine RAM budget (MiB) at which `enabled = None` turns vision on. Profiles
    /// A1/A have 1400; B has 3000 (2100 with the low-resource policy).
    pub const AUTO_MIN_BUDGET_MB: u64 = 2048;

    /// Whether projectors are loaded under an engine RAM budget of `ram_budget_mb`.
    pub fn enabled_for_budget(&self, ram_budget_mb: u64) -> bool {
        self.enabled.unwrap_or(ram_budget_mb >= Self::AUTO_MIN_BUDGET_MB)
    }

    /// Bytes of a chat request body that may carry `max_images` images as base64 `data:`
    /// URLs (4/3 of the files) next to `base_limit` bytes of text.
    pub fn request_body_limit(&self, base_limit: usize) -> usize {
        let images = (self.max_image_mb as usize).saturating_mul(1024 * 1024).saturating_mul(self.max_images as usize);
        base_limit.saturating_add(images.saturating_mul(4) / 3).saturating_add(64 * 1024)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineConfig {
    /// `None` = detect from effective limits (cgroup-aware).
    pub hardware_profile: Option<HardwareProfile>,
    pub resource_profile: ResourceProfile,
    pub default_mode: Mode,
    /// Data directory (`nano.db`, `models/`, `runtimes/`, `logs/`, `bench/`).
    /// `None` = platform default ([`default_data_dir`]).
    pub data_dir: Option<PathBuf>,
    /// Answer "what does this Python code print?" by running the code in a sandbox (TD-056).
    /// Takes effect only where the sandbox exists (Linux with bubblewrap and
    /// `/usr/bin/python3`); elsewhere such questions go to the model either way.
    pub code_exec: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            hardware_profile: None,
            resource_profile: ResourceProfile::Balanced,
            default_mode: Mode::Standard,
            data_dir: None,
            code_exec: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ResourcesConfig {
    /// Used when `engine.resource_profile = "custom"`.
    pub custom: Option<ProfileLimits>,
    pub device: DevicePreference,
    /// Inference threads; `None` = physical cores in the affinity set (TD-014).
    pub threads: Option<u32>,
    /// Prompt-processing threads (`-tb`); `None` = same as `threads`.
    pub threads_batch: Option<u32>,
    /// VRAM the engine may use; `None` = 90 % of free VRAM at load time.
    pub max_vram_mb: Option<u64>,
    /// Unload a model after this many idle seconds (0 = never).
    pub unload_idle_secs: u64,
    /// Refuse to start work when available RAM drops below this.
    pub min_free_ram_mb: u64,
}

impl Default for ResourcesConfig {
    fn default() -> Self {
        ResourcesConfig {
            custom: None,
            device: DevicePreference::Auto,
            threads: None,
            threads_batch: None,
            max_vram_mb: None,
            unload_idle_secs: 600,
            min_free_ram_mb: 128,
        }
    }
}

/// A remote OpenAI-compatible provider (ТЗ §2.3). Off unless configured and allowed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderConfig {
    pub name: String,
    /// Base URL up to `/v1`, e.g. `http://127.0.0.1:11434/v1` (Ollama) or a remote API.
    pub base_url: String,
    /// Name of the env var holding the API key. Keys are never stored in the config file.
    pub api_key_env: Option<String>,
    /// Remote model names exposed as Nano models `<name>/<model>`.
    pub models: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InferenceConfig {
    /// Directory with pinned llama.cpp builds; `None` = `<data_dir>/runtimes`.
    pub runtime_dir: Option<PathBuf>,
    /// `None` = `<data_dir>/models`.
    pub models_dir: Option<PathBuf>,
    /// More directories (other drives, network shares) the library may use: in-place
    /// imports, download destinations, `models move` targets and local hub roots. Paths
    /// given by API clients must lie inside `models_dir` or one of these.
    pub allowed_dirs: Vec<PathBuf>,
    pub default_model: Option<String>,
    /// Model per task class, e.g. `summarize = "qwen3.5-2b-q4_k_m"`.
    pub models_by_class: BTreeMap<TaskClass, String>,
    /// Model per tier when no class mapping exists.
    pub models_by_tier: BTreeMap<NeuralTier, String>,
    pub load_timeout_secs: u64,
    pub request_timeout_secs: u64,
    /// llama.cpp `--no-repack` (Phase 0: −1.3 GiB on 4B, no speed loss).
    pub no_repack: bool,
    /// `f16` | `q8_0`. Phase 9: q8_0 saves anon RAM but costs up to +93 % CPU on long
    /// prompts, so it is not the default.
    pub kv_cache_type: String,
    /// Overrides of the budget-derived runtime limits (Phase 9 autotune writes these to the
    /// optimization overlay). `None` = derived from the profile and budget.
    pub context_tokens: Option<u32>,
    pub cache_ram_mb: Option<u64>,
    pub parallel_slots: Option<u32>,
    pub batch_size: Option<u32>,
    pub ubatch_size: Option<u32>,
    /// Sampling of interactive answers: `"chat"` (the values below) or `"greedy"`
    /// (temperature 0, fixed seed: reproducible; benchmarks and evals always use greedy).
    pub sampling: String,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    /// Discourages loops in small models (0 = off).
    pub presence_penalty: f32,
    /// Allow remote providers at all. Requests must also allow them.
    pub allow_remote: bool,
    pub providers: Vec<ProviderConfig>,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        InferenceConfig {
            runtime_dir: None,
            models_dir: None,
            allowed_dirs: Vec::new(),
            default_model: None,
            models_by_class: BTreeMap::new(),
            models_by_tier: BTreeMap::new(),
            load_timeout_secs: 120,
            request_timeout_secs: 300,
            no_repack: true,
            kv_cache_type: "f16".to_string(),
            context_tokens: None,
            cache_ram_mb: None,
            parallel_slots: None,
            batch_size: None,
            ubatch_size: None,
            sampling: "chat".to_string(),
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            presence_penalty: 1.0,
            allow_remote: false,
            providers: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RouterConfig {
    /// Minimum classifier probability to send a request to ALGORITHMIC when no detector
    /// fired. Conservative on purpose (R-04: a wrong exact answer sounds confident).
    pub algorithmic_min_confidence: f32,
    /// Below this probability the router falls back to the neural route of the
    /// most likely class.
    pub min_confidence: f32,
    /// Classifier weights; `None` = built-in weights.
    pub classifier_path: Option<PathBuf>,
    /// Keep the last N decisions in memory for the Router UI/API.
    pub history_size: usize,
}

impl Default for RouterConfig {
    fn default() -> Self {
        RouterConfig {
            algorithmic_min_confidence: 0.98,
            min_confidence: 0.5,
            classifier_path: None,
            history_size: 1000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct KnowledgeConfig {
    pub max_file_mb: u64,
    pub max_total_mb: u64,
    pub chunk_tokens: u32,
    pub chunk_overlap_tokens: u32,
    /// Embedder id from the registry; `static` = built-in model2vec-format embedder.
    pub embedder: String,
    pub embedder_path: Option<PathBuf>,
    /// Parse PDFs in a child process (crash/OOM isolation).
    pub pdf_subprocess: bool,
    /// Wall-clock limit of one PDF worker.
    pub pdf_timeout_secs: u64,
    /// Address-space cap of the PDF worker (Linux rlimit). Phase 7: a 4 GiB cap let a PDF
    /// bomb reach 2.1 GB, so the default is 512 MiB.
    pub pdf_max_memory_mb: u64,
    /// Directories from which `knowledge add <dir>` may read. Empty = only explicitly
    /// named files (no directory walking outside these roots).
    pub ingest_roots: Vec<PathBuf>,
    /// Hard cap on stored chunks; `None` = derived from the hardware profile by the engine
    /// (Phase 7: ~45 MiB RSS at 118k chunks exceeds the Profile A share).
    pub max_chunks: Option<u64>,
    /// Minimum cosine for a dense hit to count (Phase 7 calibration).
    pub dense_floor: f32,
    /// Weight of the BM25 list in RRF fusion (1.0 = plain RRF).
    pub bm25_weight: f32,
    /// Lifetime of a chat attachment (service collection `_chat`) after its last upload or
    /// use; expired attachments are deleted by the daemon's periodic cleanup.
    pub chat_attachment_ttl_secs: u64,
    /// "Read the whole document" (`POST /api/v1/knowledge/documents/{id}/digest`) refuses
    /// documents that need more parts than this: 400 parts are ~1.2M tokens in Standard
    /// mode, many hours on a 2-core CPU (docs/platform/long-documents.md).
    pub digest_max_parts: u32,
}

impl Default for KnowledgeConfig {
    fn default() -> Self {
        KnowledgeConfig {
            max_file_mb: 50,
            max_total_mb: 2048,
            chunk_tokens: 300,
            chunk_overlap_tokens: 40,
            embedder: "static".to_string(),
            embedder_path: None,
            pdf_subprocess: true,
            pdf_timeout_secs: 60,
            pdf_max_memory_mb: 512,
            ingest_roots: Vec::new(),
            max_chunks: None,
            dense_floor: 0.30,
            bm25_weight: 1.0,
            chat_attachment_ttl_secs: 24 * 3600,
            digest_max_parts: 400,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MemoryConfig {
    pub enabled: bool,
    pub session_ttl_secs: u64,
    pub max_session_messages: u32,
    /// Older messages beyond this many tokens are summarized/compressed.
    pub max_session_tokens: u32,
    pub max_facts_per_tenant: u32,
    pub fact_ttl_secs: u64,
    pub max_db_mb: u64,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        MemoryConfig {
            enabled: true,
            session_ttl_secs: 7 * 24 * 3600,
            max_session_messages: 200,
            max_session_tokens: 2048,
            max_facts_per_tenant: 1000,
            fact_ttl_secs: 90 * 24 * 3600,
            max_db_mb: 256,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CacheLayerConfig {
    pub enabled: bool,
    /// Time to live; 0 = no expiry (entries leave only by LRU eviction).
    pub ttl_secs: u64,
    pub max_entries: u64,
    pub max_mb: u64,
}

impl Default for CacheLayerConfig {
    fn default() -> Self {
        CacheLayerConfig { enabled: true, ttl_secs: 24 * 3600, max_entries: 10_000, max_mb: 64 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SemanticCacheConfig {
    /// Off by default (TD-017).
    pub enabled: bool,
    /// Time to live; 0 = no expiry.
    pub ttl_secs: u64,
    pub max_entries: u64,
    pub max_mb: u64,
    /// Cosine similarity threshold. Calibrated per embedder on the trap set (Phase 8:
    /// static embedder → 0.93 with all guards). The default stays conservative.
    pub threshold: f32,
    /// Only these classes may be served from the semantic cache.
    pub allowed_classes: Vec<TaskClass>,
}

impl Default for SemanticCacheConfig {
    fn default() -> Self {
        SemanticCacheConfig {
            enabled: false,
            ttl_secs: 3600,
            max_entries: 2000,
            max_mb: 16,
            threshold: 0.95,
            allowed_classes: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CacheConfig {
    pub exact: CacheLayerConfig,
    pub retrieval: CacheLayerConfig,
    pub computation: CacheLayerConfig,
    pub semantic: SemanticCacheConfig,
    /// Prompt/KV-prefix reuse in the runtime (llama-server `cache_prompt`). On by default
    /// (TD-056): a constant prefix (system prompt, few-shot examples, earlier turns) is not
    /// processed again; on Qwen3.5 (hybrid) the runtime checkpoints the recurrent state at
    /// message boundaries, so a formalize step re-processes ~40 of ~176 prompt tokens.
    pub prompt_cache: bool,
}

impl Default for CacheConfig {
    fn default() -> Self {
        CacheConfig {
            exact: CacheLayerConfig::default(),
            retrieval: CacheLayerConfig::default(),
            computation: CacheLayerConfig::default(),
            semantic: SemanticCacheConfig::default(),
            prompt_cache: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ApiConfig {
    /// Loopback by default. Anything else requires `allow_external = true` and auth.
    pub bind: String,
    pub port: u16,
    pub allow_external: bool,
    /// Require `Authorization: Bearer <key>`. Forced on for non-loopback binds.
    pub require_auth: bool,
    /// File with hashed API keys; `None` = `<data_dir>/api_keys.json`.
    pub api_keys_file: Option<PathBuf>,
    pub max_body_kb: u64,
    pub rate_limit_per_minute: u32,
    pub max_concurrent_requests: u32,
    /// Long-lived event streams (`/api/v1/jobs/events`, `/api/v1/jobs/{id}/events`,
    /// `/api/v1/downloads/events`) open at once. They do not hold a request slot of
    /// `max_concurrent_requests` (they would starve ordinary requests) but have this cap.
    pub max_event_streams: u32,
    /// Event streams open at once per client (API key, or remote IP without a key).
    pub max_event_streams_per_client: u32,
    pub request_timeout_secs: u64,
    pub cors_origins: Vec<String>,
    /// Serve the Web interface (the Desktop React build) at `/` (TD-050). Off by default.
    pub web_ui: bool,
    /// Directory with `index.html`; `None` = a `web` directory next to the executable, or
    /// `desktop/dist` of the source tree in development builds.
    pub web_ui_dir: Option<PathBuf>,
}

impl Default for ApiConfig {
    fn default() -> Self {
        ApiConfig {
            bind: "127.0.0.1".to_string(),
            port: DEFAULT_API_PORT,
            allow_external: false,
            require_auth: false,
            api_keys_file: None,
            max_body_kb: 1024,
            rate_limit_per_minute: 120,
            max_concurrent_requests: 16,
            max_event_streams: 64,
            max_event_streams_per_client: 8,
            request_timeout_secs: 300,
            cors_origins: Vec::new(),
            web_ui: false,
            web_ui_dir: None,
        }
    }
}

/// Model Hub sources. Tokens are never stored here: only the *names* of environment
/// variables that hold them, read by the daemon at start and never returned by the API.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HubConfig {
    /// Hugging Face or a mirror (`https://hf-mirror.com`).
    pub huggingface_url: String,
    pub huggingface_token_env: Option<String>,
    pub modelscope_url: String,
    pub modelscope_token_env: Option<String>,
    /// GitHub REST API root (GitHub Enterprise: `https://host/api/v3`).
    pub github_api_url: String,
    pub github_token_env: Option<String>,
    /// Timeout of one catalog API call (not of downloads).
    pub timeout_secs: u64,
    /// An S3-compatible bucket as a model source (`[hub.bucket]`); absent = no bucket source.
    pub bucket: Option<BucketSourceConfig>,
}

/// `[hub.bucket]`: an S3-compatible object store (AWS S3, MinIO, Jafari Storage, Ceph) as a
/// model source. Credentials come from environment variables named here (like the other
/// hub tokens): never in the file, never returned by the API.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BucketSourceConfig {
    /// Endpoint root, e.g. `http://127.0.0.1:9100` or `https://s3.eu-central-1.amazonaws.com`.
    pub endpoint: String,
    /// SigV4 region (`us-east-1` for MinIO / Jafari Storage defaults).
    pub region: String,
    /// `path` (`{endpoint}/{bucket}/{key}`) or `virtual` (`{bucket}.{host}/{key}`).
    pub addressing: String,
    /// Variables with the SigV4 access key id, secret access key and (temporary
    /// credentials) session token. Both key variables set and non-empty = SigV4.
    pub access_key_env: Option<String>,
    pub secret_key_env: Option<String>,
    pub session_token_env: Option<String>,
    /// Variable with a bearer token (gateways that accept one; exclusive with SigV4).
    pub token_env: Option<String>,
    /// Lifetime of a presigned download URL (made for every HTTP request, never stored).
    pub presign_expiry_secs: u64,
    /// Allow credentials over plain HTTP to a non-loopback endpoint (trusted networks).
    pub allow_plain_http: bool,
}

impl Default for BucketSourceConfig {
    fn default() -> Self {
        BucketSourceConfig {
            endpoint: String::new(),
            region: "us-east-1".to_string(),
            addressing: "path".to_string(),
            access_key_env: Some("JAFARI_NANO_S3_ACCESS_KEY_ID".to_string()),
            secret_key_env: Some("JAFARI_NANO_S3_SECRET_ACCESS_KEY".to_string()),
            session_token_env: Some("JAFARI_NANO_S3_SESSION_TOKEN".to_string()),
            token_env: None,
            presign_expiry_secs: 900,
            allow_plain_http: false,
        }
    }
}

impl Default for HubConfig {
    fn default() -> Self {
        HubConfig {
            huggingface_url: "https://huggingface.co".to_string(),
            huggingface_token_env: Some("HF_TOKEN".to_string()),
            modelscope_url: "https://modelscope.cn".to_string(),
            modelscope_token_env: Some("MODELSCOPE_API_TOKEN".to_string()),
            github_api_url: "https://api.github.com".to_string(),
            github_token_env: Some("GITHUB_TOKEN".to_string()),
            timeout_secs: 30,
            bucket: None,
        }
    }
}

/// Download Manager settings (changeable at runtime through the API; these are the
/// values a daemon starts with).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DownloadsConfig {
    /// Default destination root; a download goes to `<dir>/<model id>`. `None` = the
    /// models directory.
    pub dir: Option<PathBuf>,
    /// Files downloaded at once across all downloads.
    pub max_concurrent_files: u32,
    /// Files downloaded at once within one download.
    pub max_files_per_download: u32,
    /// Global throughput cap in KiB/s; `None` = unlimited.
    pub rate_limit_kib: Option<u64>,
    /// After a restart interrupted downloads continue on their own (else they wait paused).
    pub auto_resume: bool,
}

impl Default for DownloadsConfig {
    fn default() -> Self {
        DownloadsConfig {
            dir: None,
            max_concurrent_files: 3,
            max_files_per_download: 2,
            rate_limit_kib: None,
            auto_resume: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LogFormat {
    #[default]
    Human,
    Json,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoggingConfig {
    /// `tracing` env-filter syntax, e.g. `info,nano_infer=debug`.
    pub level: String,
    pub format: LogFormat,
    /// Also write to `<data_dir>/logs/`.
    pub to_file: bool,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        LoggingConfig { level: "info".to_string(), format: LogFormat::Human, to_file: false }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct BenchConfig {
    /// `None` = `<data_dir>/bench`.
    pub results_dir: Option<PathBuf>,
}

/// Where a configuration value came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "detail")]
pub enum ValueSource {
    Default,
    File(PathBuf),
    Env(String),
}

/// A loaded, validated config plus the source of every leaf value (dotted path → source).
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedConfig {
    pub config: NanoConfig,
    pub file: Option<PathBuf>,
    pub sources: BTreeMap<String, ValueSource>,
}

impl NanoConfig {
    /// Load defaults → optional file → env (`std::env::vars`), then validate.
    pub fn load(file: Option<&Path>) -> NanoResult<LoadedConfig> {
        Self::load_with_env(file, std::env::vars())
    }

    /// Like [`NanoConfig::load`] with an explicit environment (testable).
    pub fn load_with_env(
        file: Option<&Path>,
        env: impl IntoIterator<Item = (String, String)>,
    ) -> NanoResult<LoadedConfig> {
        let mut tree = toml::Value::try_from(NanoConfig::default())
            .map_err(|e| NanoError::Internal(format!("default config not serializable: {e}")))?;
        let mut sources = BTreeMap::new();
        collect_leaves(&tree, "", &mut |path| {
            sources.insert(path, ValueSource::Default);
        });

        if let Some(path) = file {
            let raw = std::fs::read_to_string(path)
                .map_err(|e| NanoError::config("<file>", format!("{}: {e}", path.display())))?;
            let file_tree: toml::Value =
                toml::from_str(&raw).map_err(|e| NanoError::config("<file>", format!("{}: {e}", path.display())))?;
            collect_leaves(&file_tree, "", &mut |p| {
                sources.insert(p, ValueSource::File(path.to_path_buf()));
            });
            merge(&mut tree, file_tree);
        }

        // Optimization overlay (Phase 9 safe auto-apply): `<data_dir>/optimize/overrides.toml`,
        // between the file and env. It exists only after `jafari-nano optimize apply`.
        let env: Vec<(String, String)> = env.into_iter().collect();
        let overlay = overlay_path(&tree, &env);
        if overlay.is_file() {
            let raw = std::fs::read_to_string(&overlay)
                .map_err(|e| NanoError::config("<overlay>", format!("{}: {e}", overlay.display())))?;
            let over: toml::Value = toml::from_str(&raw)
                .map_err(|e| NanoError::config("<overlay>", format!("{}: {e}", overlay.display())))?;
            collect_leaves(&over, "", &mut |p| {
                sources.insert(p, ValueSource::File(overlay.clone()));
            });
            merge(&mut tree, over);
        }

        for (key, raw) in env {
            let Some(rest) = key.strip_prefix(ENV_PREFIX) else { continue };
            // Only `SECTION__KEY` variables are config keys. Single-level names such as
            // `JAFARI_NANO_CONFIG` or `JAFARI_NANO_LOG` belong to the CLI, not the config tree.
            if !rest.contains("__") {
                continue;
            }
            let dotted = rest.split("__").map(|s| s.to_ascii_lowercase()).collect::<Vec<_>>().join(".");
            if dotted.is_empty() {
                continue;
            }
            set_path(&mut tree, &dotted, parse_env_value(&raw))?;
            sources.insert(dotted, ValueSource::Env(key));
        }

        let config = deserialize_tree(tree)?;
        config.validate()?;
        Ok(LoadedConfig { config, file: file.map(Path::to_path_buf), sources })
    }

    /// Parse a TOML string over defaults (no env). Used by tests and `config validate`.
    pub fn from_toml_str(raw: &str) -> NanoResult<NanoConfig> {
        let mut tree = toml::Value::try_from(NanoConfig::default()).map_err(|e| NanoError::Internal(e.to_string()))?;
        let file_tree: toml::Value = toml::from_str(raw).map_err(|e| NanoError::config("<file>", e.to_string()))?;
        merge(&mut tree, file_tree);
        let config: NanoConfig = deserialize_tree(tree)?;
        config.validate()?;
        Ok(config)
    }

    /// Reject invalid and unsafe values. Errors name the field.
    pub fn validate(&self) -> NanoResult<()> {
        let api = &self.api;
        let loopback = is_loopback(&api.bind);
        if !loopback && !api.allow_external {
            return Err(NanoError::config(
                "api.bind",
                format!("`{}` is not a loopback address; set api.allow_external = true to expose the API", api.bind),
            ));
        }
        if !loopback && !api.require_auth {
            return Err(NanoError::config(
                "api.require_auth",
                "must be true when the API listens on a non-loopback address",
            ));
        }
        if api.port == 0 {
            return Err(NanoError::config("api.port", "must be 1..=65535"));
        }
        positive("api.max_body_kb", api.max_body_kb)?;
        positive("api.max_concurrent_requests", api.max_concurrent_requests as u64)?;
        positive("api.max_event_streams", api.max_event_streams as u64)?;
        positive("api.max_event_streams_per_client", api.max_event_streams_per_client as u64)?;
        positive("api.request_timeout_secs", api.request_timeout_secs)?;

        if let Some(t) = self.resources.threads {
            positive("resources.threads", t as u64)?;
        }
        if let Some(t) = self.resources.threads_batch {
            positive("resources.threads_batch", t as u64)?;
        }
        for (field, v) in [
            ("inference.context_tokens", self.inference.context_tokens),
            ("inference.parallel_slots", self.inference.parallel_slots),
            ("inference.batch_size", self.inference.batch_size),
            ("inference.ubatch_size", self.inference.ubatch_size),
        ] {
            if let Some(v) = v {
                positive(field, v as u64)?;
            }
        }
        if let (Some(c), Some(custom)) = (self.inference.context_tokens, &self.resources.custom)
            && c > custom.max_context_tokens
        {
            return Err(NanoError::config("inference.context_tokens", "exceeds resources.custom.max_context_tokens"));
        }
        if self.engine.resource_profile == ResourceProfile::Custom {
            let Some(c) = &self.resources.custom else {
                return Err(NanoError::config(
                    "resources.custom",
                    "required when engine.resource_profile = \"custom\"",
                ));
            };
            positive("resources.custom.ram_budget_mb", c.ram_budget_mb)?;
            positive("resources.custom.max_loaded_models", c.max_loaded_models as u64)?;
            positive("resources.custom.max_parallel_inference", c.max_parallel_inference as u64)?;
            positive("resources.custom.queue_capacity", c.queue_capacity as u64)?;
            if c.max_context_tokens < 256 {
                return Err(NanoError::config("resources.custom.max_context_tokens", "must be >= 256"));
            }
        }

        let inf = &self.inference;
        positive("inference.load_timeout_secs", inf.load_timeout_secs)?;
        positive("inference.request_timeout_secs", inf.request_timeout_secs)?;
        if !matches!(inf.kv_cache_type.as_str(), "f16" | "q8_0") {
            return Err(NanoError::config("inference.kv_cache_type", "must be \"f16\" or \"q8_0\""));
        }
        if !matches!(inf.sampling.as_str(), "chat" | "greedy") {
            return Err(NanoError::config("inference.sampling", "must be \"chat\" or \"greedy\""));
        }
        if !(0.0..=2.0).contains(&inf.temperature) {
            return Err(NanoError::config("inference.temperature", "must be in 0..=2"));
        }
        if !(inf.top_p > 0.0 && inf.top_p <= 1.0) {
            return Err(NanoError::config("inference.top_p", "must be in (0, 1]"));
        }
        if !(-2.0..=2.0).contains(&inf.presence_penalty) {
            return Err(NanoError::config("inference.presence_penalty", "must be in -2..=2"));
        }
        for (i, p) in inf.providers.iter().enumerate() {
            if !(p.base_url.starts_with("http://") || p.base_url.starts_with("https://")) {
                return Err(NanoError::config(
                    format!("inference.providers[{i}].base_url"),
                    "must start with http:// or https://",
                ));
            }
            if p.name.is_empty() || p.name.contains('/') {
                return Err(NanoError::config(
                    format!("inference.providers[{i}].name"),
                    "must be non-empty and contain no `/`",
                ));
            }
        }

        let v = &self.vision;
        positive("vision.max_image_mb", v.max_image_mb)?;
        if v.max_image_mb > 64 {
            return Err(NanoError::config("vision.max_image_mb", "must be <= 64"));
        }
        positive("vision.max_images", v.max_images as u64)?;
        if v.max_images > 16 {
            return Err(NanoError::config("vision.max_images", "must be <= 16"));
        }
        if !(64..=4096).contains(&v.max_side_px) {
            return Err(NanoError::config("vision.max_side_px", "must be in 64..=4096"));
        }
        if !(1..=200).contains(&v.max_megapixels) {
            return Err(NanoError::config("vision.max_megapixels", "must be in 1..=200"));
        }

        let r = &self.router;
        unit("router.algorithmic_min_confidence", r.algorithmic_min_confidence)?;
        unit("router.min_confidence", r.min_confidence)?;

        let k = &self.knowledge;
        positive("knowledge.max_file_mb", k.max_file_mb)?;
        positive("knowledge.chat_attachment_ttl_secs", k.chat_attachment_ttl_secs)?;
        positive("knowledge.chunk_tokens", k.chunk_tokens as u64)?;
        positive("knowledge.digest_max_parts", k.digest_max_parts as u64)?;
        positive("knowledge.pdf_timeout_secs", k.pdf_timeout_secs)?;
        if k.pdf_max_memory_mb < 64 {
            return Err(NanoError::config("knowledge.pdf_max_memory_mb", "must be >= 64"));
        }
        unit("knowledge.dense_floor", k.dense_floor)?;
        if !(k.bm25_weight > 0.0 && k.bm25_weight <= 10.0) {
            return Err(NanoError::config("knowledge.bm25_weight", "must be within (0, 10]"));
        }
        if k.chunk_overlap_tokens >= k.chunk_tokens {
            return Err(NanoError::config(
                "knowledge.chunk_overlap_tokens",
                "must be smaller than knowledge.chunk_tokens",
            ));
        }

        let s = &self.cache.semantic;
        unit("cache.semantic.threshold", s.threshold)?;
        if s.enabled && s.allowed_classes.is_empty() {
            return Err(NanoError::config(
                "cache.semantic.allowed_classes",
                "must list classes when the semantic cache is enabled (TD-017)",
            ));
        }
        if s.enabled && s.threshold < 0.85 {
            return Err(NanoError::config("cache.semantic.threshold", "below 0.85 is unsafe (false hits)"));
        }

        let h = &self.hub;
        for (field, url) in [
            ("hub.huggingface_url", &h.huggingface_url),
            ("hub.modelscope_url", &h.modelscope_url),
            ("hub.github_api_url", &h.github_api_url),
        ] {
            if !(url.starts_with("http://") || url.starts_with("https://")) {
                return Err(NanoError::config(field, "must start with http:// or https://"));
            }
        }
        positive("hub.timeout_secs", h.timeout_secs)?;
        if let Some(b) = &h.bucket {
            if !(b.endpoint.starts_with("http://") || b.endpoint.starts_with("https://")) {
                return Err(NanoError::config("hub.bucket.endpoint", "must start with http:// or https://"));
            }
            if !matches!(b.addressing.as_str(), "path" | "virtual") {
                return Err(NanoError::config("hub.bucket.addressing", "must be `path` or `virtual`"));
            }
            if b.region.trim().is_empty() {
                return Err(NanoError::config("hub.bucket.region", "must not be empty"));
            }
            if !(1..=604_800).contains(&b.presign_expiry_secs) {
                return Err(NanoError::config("hub.bucket.presign_expiry_secs", "must be 1..=604800 (7 days)"));
            }
        }
        let d = &self.downloads;
        if !(1..=64).contains(&d.max_concurrent_files) {
            return Err(NanoError::config("downloads.max_concurrent_files", "must be 1..=64"));
        }
        if !(1..=64).contains(&d.max_files_per_download) {
            return Err(NanoError::config("downloads.max_files_per_download", "must be 1..=64"));
        }
        if let Some(r) = d.rate_limit_kib {
            positive("downloads.rate_limit_kib", r)?;
        }
        for (i, dir) in self.inference.allowed_dirs.iter().enumerate() {
            if !dir.is_absolute() {
                return Err(NanoError::config(format!("inference.allowed_dirs[{i}]"), "must be an absolute path"));
            }
        }

        if self.logging.level.trim().is_empty() {
            return Err(NanoError::config("logging.level", "must not be empty"));
        }
        Ok(())
    }

    /// Effective limits: device class (configured or detected) + resource policy.
    pub fn effective_limits(&self, detected: HardwareProfile) -> (HardwareProfile, ProfileLimits) {
        let hw = self.engine.hardware_profile.unwrap_or(detected);
        (hw, hw.limits().with_policy(self.engine.resource_profile, self.resources.custom))
    }

    pub fn data_dir(&self) -> PathBuf {
        self.engine.data_dir.clone().unwrap_or_else(default_data_dir)
    }

    pub fn models_dir(&self) -> PathBuf {
        self.inference.models_dir.clone().unwrap_or_else(|| self.data_dir().join("models"))
    }

    pub fn runtime_dir(&self) -> PathBuf {
        self.inference.runtime_dir.clone().unwrap_or_else(|| self.data_dir().join("runtimes"))
    }

    pub fn db_path(&self) -> PathBuf {
        self.data_dir().join("nano.db")
    }

    /// Default root of download destinations.
    pub fn downloads_dir(&self) -> PathBuf {
        self.downloads.dir.clone().unwrap_or_else(|| self.models_dir())
    }
}

/// Location of the optimization overlay for the data dir that the file/env select.
pub fn overlay_path_for(data_dir: &Path) -> PathBuf {
    data_dir.join("optimize").join("overrides.toml")
}

fn overlay_path(tree: &toml::Value, env: &[(String, String)]) -> PathBuf {
    let from_env = env.iter().find(|(k, _)| k == "JAFARI_NANO_ENGINE__DATA_DIR").map(|(_, v)| PathBuf::from(v));
    let from_tree = tree.get("engine").and_then(|e| e.get("data_dir")).and_then(|v| v.as_str()).map(PathBuf::from);
    overlay_path_for(&from_env.or(from_tree).unwrap_or_else(default_data_dir))
}

/// Deserialize the merged tree, naming the offending dotted field on type errors
/// (`api.port: invalid type ...`) instead of a generic `<config>`.
fn deserialize_tree(tree: toml::Value) -> NanoResult<NanoConfig> {
    serde_path_to_error::deserialize(tree).map_err(|e| {
        let path = e.path().to_string();
        let field = if path.is_empty() || path == "." { "<config>".to_string() } else { path };
        NanoError::config(field, e.inner().to_string())
    })
}

fn positive(field: &str, v: u64) -> NanoResult<()> {
    if v == 0 { Err(NanoError::config(field, "must be > 0")) } else { Ok(()) }
}

fn unit(field: &str, v: f32) -> NanoResult<()> {
    if (0.0..=1.0).contains(&v) { Ok(()) } else { Err(NanoError::config(field, "must be within 0.0..=1.0")) }
}

/// True for `127.0.0.0/8`, `::1` and `localhost`.
pub fn is_loopback(bind: &str) -> bool {
    if bind.eq_ignore_ascii_case("localhost") {
        return true;
    }
    bind.trim_start_matches('[')
        .trim_end_matches(']')
        .parse::<std::net::IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

/// Platform data directory: `$XDG_DATA_HOME/jafari-nano` (Linux), `~/Library/Application
/// Support/jafari-nano` (macOS), `%APPDATA%\jafari-nano` (Windows).
pub fn default_data_dir() -> PathBuf {
    platform_dir("XDG_DATA_HOME", ".local/share")
}

/// Default config file: `$XDG_CONFIG_HOME/jafari-nano/config.toml` and equivalents.
pub fn default_config_path() -> PathBuf {
    platform_dir("XDG_CONFIG_HOME", ".config").join("config.toml")
}

fn platform_dir(xdg_var: &str, home_rel: &str) -> PathBuf {
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Application Support"))
    } else {
        std::env::var_os(xdg_var)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(home_rel)))
    };
    base.unwrap_or_else(|| PathBuf::from(".")).join("jafari-nano")
}

fn merge(base: &mut toml::Value, over: toml::Value) {
    match (base, over) {
        (toml::Value::Table(b), toml::Value::Table(o)) => {
            for (k, v) in o {
                match b.get_mut(&k) {
                    Some(existing) if existing.is_table() && v.is_table() => merge(existing, v),
                    _ => {
                        b.insert(k, v);
                    }
                }
            }
        }
        (b, o) => *b = o,
    }
}

fn collect_leaves(v: &toml::Value, prefix: &str, f: &mut dyn FnMut(String)) {
    match v {
        toml::Value::Table(t) => {
            for (k, child) in t {
                let p = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
                collect_leaves(child, &p, f);
            }
        }
        _ => f(prefix.to_string()),
    }
}

fn set_path(tree: &mut toml::Value, dotted: &str, value: toml::Value) -> NanoResult<()> {
    let mut cur = tree;
    let parts: Vec<&str> = dotted.split('.').collect();
    for (i, part) in parts.iter().enumerate() {
        let toml::Value::Table(t) = cur else {
            return Err(NanoError::config(dotted, "path goes through a non-table value"));
        };
        if i == parts.len() - 1 {
            t.insert((*part).to_string(), value);
            return Ok(());
        }
        cur = t.entry((*part).to_string()).or_insert_with(|| toml::Value::Table(toml::map::Map::new()));
    }
    Ok(())
}

/// Env values are parsed as TOML scalars/arrays when possible (`true`, `42`, `[1,2]`),
/// otherwise taken as plain strings.
fn parse_env_value(raw: &str) -> toml::Value {
    toml::from_str::<toml::Table>(&format!("v = {raw}"))
        .ok()
        .and_then(|mut t| t.remove("v"))
        .unwrap_or_else(|| toml::Value::String(raw.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    #[test]
    fn defaults_are_valid_and_safe() {
        let c = NanoConfig::default();
        c.validate().unwrap();
        assert_eq!(c.api.bind, "127.0.0.1");
        assert!(!c.api.allow_external);
        assert!(!c.cache.semantic.enabled);
        assert!(!c.inference.allow_remote);
        assert!(c.inference.no_repack);
    }

    #[test]
    fn file_then_env_with_sources() {
        let dir = tempfile_dir();
        let path = dir.join("config.toml");
        std::fs::write(&path, "[api]\nport = 9000\n[engine]\nresource_profile = \"low_resource\"\n").unwrap();
        let loaded = NanoConfig::load_with_env(
            Some(&path),
            env(&[("JAFARI_NANO_API__PORT", "9100"), ("JAFARI_NANO_LOGGING__FORMAT", "json"), ("OTHER", "x")]),
        )
        .unwrap();
        assert_eq!(loaded.config.api.port, 9100);
        assert_eq!(loaded.config.logging.format, LogFormat::Json);
        assert_eq!(loaded.config.engine.resource_profile, ResourceProfile::LowResource);
        assert_eq!(loaded.sources["api.port"], ValueSource::Env("JAFARI_NANO_API__PORT".into()));
        assert_eq!(loaded.sources["engine.resource_profile"], ValueSource::File(path.clone()));
        assert_eq!(loaded.sources["api.bind"], ValueSource::Default);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn external_bind_requires_opt_in_and_auth() {
        let e = NanoConfig::from_toml_str("[api]\nbind = \"0.0.0.0\"\n").unwrap_err();
        assert!(e.to_string().contains("api.bind"));
        let e = NanoConfig::from_toml_str("[api]\nbind = \"0.0.0.0\"\nallow_external = true\n").unwrap_err();
        assert!(e.to_string().contains("api.require_auth"));
        NanoConfig::from_toml_str("[api]\nbind = \"0.0.0.0\"\nallow_external = true\nrequire_auth = true\n").unwrap();
        NanoConfig::from_toml_str("[api]\nbind = \"::1\"\n").unwrap();
    }

    #[test]
    fn type_errors_name_the_field() {
        let e = NanoConfig::from_toml_str("[api]\nport = \"abc\"\n").unwrap_err();
        assert!(e.to_string().contains("api.port"), "{e}");
        let e = NanoConfig::from_toml_str("[engine]\nhardware_profile = \"Z\"\n").unwrap_err();
        assert!(e.to_string().contains("engine.hardware_profile"), "{e}");
    }

    #[test]
    fn single_level_env_names_are_not_config_keys() {
        let loaded =
            NanoConfig::load_with_env(None, env(&[("JAFARI_NANO_CONFIG", "/x"), ("JAFARI_NANO_LOG", "debug")]))
                .unwrap();
        assert_eq!(loaded.config, NanoConfig::default());
    }

    #[test]
    fn optimization_overlay_sits_between_file_and_env() {
        let dir = tempfile_dir();
        let cfg = dir.join("config.toml");
        std::fs::write(
            &cfg,
            format!("[engine]\ndata_dir = {:?}\n[resources]\nthreads = 2\n", dir.display().to_string()),
        )
        .unwrap();
        std::fs::create_dir_all(dir.join("optimize")).unwrap();
        let ov = overlay_path_for(&dir);
        std::fs::write(&ov, "[resources]\nthreads = 3\n[inference]\nkv_cache_type = \"q8_0\"\n").unwrap();
        let loaded = NanoConfig::load_with_env(Some(&cfg), env(&[])).unwrap();
        assert_eq!(loaded.config.resources.threads, Some(3));
        assert_eq!(loaded.config.inference.kv_cache_type, "q8_0");
        assert_eq!(loaded.sources["resources.threads"], ValueSource::File(ov.clone()));
        let loaded = NanoConfig::load_with_env(Some(&cfg), env(&[("JAFARI_NANO_RESOURCES__THREADS", "1")])).unwrap();
        assert_eq!(loaded.config.resources.threads, Some(1));
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn unknown_fields_are_rejected() {
        assert!(NanoConfig::from_toml_str("[api]\nprot = 1\n").is_err());
    }

    #[test]
    fn hub_bucket_and_event_stream_settings() {
        let c = NanoConfig::default();
        assert!(c.hub.bucket.is_none());
        assert_eq!((c.api.max_event_streams, c.api.max_event_streams_per_client), (64, 8));
        let c = NanoConfig::from_toml_str(
            "[hub.bucket]\nendpoint = \"http://127.0.0.1:9100\"\naddressing = \"virtual\"\n[api]\nmax_event_streams = 4\n",
        )
        .unwrap();
        let b = c.hub.bucket.unwrap();
        assert_eq!((b.region.as_str(), b.addressing.as_str(), b.presign_expiry_secs), ("us-east-1", "virtual", 900));
        assert_eq!(b.access_key_env.as_deref(), Some("JAFARI_NANO_S3_ACCESS_KEY_ID"));
        assert_eq!(c.api.max_event_streams, 4);
        for bad in [
            "[hub.bucket]\nendpoint = \"ftp://x\"\n",
            "[hub.bucket]\nendpoint = \"http://x\"\naddressing = \"dns\"\n",
            "[hub.bucket]\nendpoint = \"http://x\"\npresign_expiry_secs = 0\n",
            "[hub.bucket]\nendpoint = \"http://x\"\nsecret_key = \"inline secrets are not a field\"\n",
            "[api]\nmax_event_streams_per_client = 0\n",
        ] {
            assert!(NanoConfig::from_toml_str(bad).is_err(), "{bad}");
        }
        // Env overrides reach the nested table.
        let loaded = NanoConfig::load_with_env(
            None,
            env(&[
                ("JAFARI_NANO_HUB__BUCKET__ENDPOINT", "https://s3.example.com"),
                ("JAFARI_NANO_HUB__BUCKET__REGION", "eu-west-1"),
            ]),
        )
        .unwrap();
        let b = loaded.config.hub.bucket.unwrap();
        assert_eq!((b.endpoint.as_str(), b.region.as_str()), ("https://s3.example.com", "eu-west-1"));
    }

    #[test]
    fn semantic_cache_guards() {
        let e = NanoConfig::from_toml_str("[cache.semantic]\nenabled = true\n").unwrap_err();
        assert!(e.to_string().contains("allowed_classes"));
        let e = NanoConfig::from_toml_str(
            "[cache.semantic]\nenabled = true\nallowed_classes = [\"chat_simple\"]\nthreshold = 0.5\n",
        )
        .unwrap_err();
        assert!(e.to_string().contains("threshold"));
    }

    #[test]
    fn custom_profile_requires_limits() {
        let e = NanoConfig::from_toml_str("[engine]\nresource_profile = \"custom\"\n").unwrap_err();
        assert!(e.to_string().contains("resources.custom"));
    }

    #[test]
    fn vision_defaults_follow_the_ram_budget() {
        let v = VisionConfig::default();
        assert!(!v.enabled_for_budget(HardwareProfile::A.limits().ram_budget_mb));
        assert!(!v.enabled_for_budget(HardwareProfile::A1.limits().ram_budget_mb));
        assert!(v.enabled_for_budget(HardwareProfile::B.limits().ram_budget_mb));
        let forced = VisionConfig { enabled: Some(true), ..VisionConfig::default() };
        assert!(forced.enabled_for_budget(1400));
        let off = VisionConfig { enabled: Some(false), ..VisionConfig::default() };
        assert!(!off.enabled_for_budget(12000));
        assert!(v.request_body_limit(1 << 20) > 4 * 10 * (1 << 20));
        let bad = NanoConfig::from_toml_str("[vision]\nmax_side_px = 10\n");
        assert!(matches!(bad, Err(NanoError::Config { field, .. }) if field == "vision.max_side_px"));
        let ok = NanoConfig::from_toml_str("[vision]\nenabled = false\nmax_side_px = 512\n").unwrap();
        assert_eq!((ok.vision.enabled, ok.vision.max_side_px), (Some(false), 512));
    }

    #[test]
    fn effective_limits_use_detected_profile() {
        let c = NanoConfig::default();
        let (hw, l) = c.effective_limits(HardwareProfile::A);
        assert_eq!(hw, HardwareProfile::A);
        assert_eq!(l.ram_budget_mb, 1400);
    }

    fn tempfile_dir() -> PathBuf {
        let d = std::env::temp_dir().join(format!("nano-core-cfg-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }
}
