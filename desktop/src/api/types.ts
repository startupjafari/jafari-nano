/**
 * Wire types of the Jafari Nano HTTP API v1 (TD-026), mirrored from the handlers in
 * `crates/nano-api/src/routes/*` and the serde types they return. `docs/api/openapi.json`
 * is the source of truth once it is complete; until then these follow the Rust code.
 *
 * Rules:
 * - Only fields the Desktop reads are typed strictly; everything else stays optional so
 *   a new server field never breaks the UI.
 * - `null` and absent are both possible for `Option<T>` fields: types say `T | null`.
 */

import type { InstallMode, ModelFormat } from './platform';

// ---------------------------------------------------------------- errors

/** `{"error": {...}}` — every non-2xx response and the SSE error event. */
export interface WireError {
  code: string;
  message: string;
  retryable?: boolean;
  type?: string;
  request_id?: string;
  /** Localizable form of `message` (`{code, message, params}`), e.g. `vision.*` errors. */
  reason?: { code: string; message: string; params?: Record<string, string> };
}

export interface ErrorEnvelope {
  error: WireError;
}

// ---------------------------------------------------------------- service

export interface Health {
  status: string;
  version: string;
  uptime_secs: number;
}

export interface Capabilities {
  /** Chat/completion endpoints are mounted (an engine is attached). */
  chat: boolean;
  /** `model: auto` is served by the Nano Router; otherwise only a pinned model (`pinned-model`). */
  router: boolean;
  local_inference: boolean;
  embeddings: boolean;
  /** `POST /api/v1/knowledge/documents/{id}/digest` is available (absent on older daemons). */
  knowledge_digest?: boolean;
  auth_required: boolean;
}

export interface Ready {
  ready: boolean;
  status: 'ready' | 'not_ready' | 'shutting_down' | string;
  capabilities: Capabilities;
  notes: string[];
}

// ---------------------------------------------------------------- system / hardware

export type HardwareProfile = 'A1' | 'A' | 'B' | 'C' | 'D';
export type ResourceProfile = 'low_resource' | 'balanced' | 'performance' | 'custom';
export type NeuralTier = 'small' | 'standard' | 'deep';
export type Mode = 'fast' | 'standard' | 'deep';

export interface OsInfo {
  os: string;
  arch: string;
  kernel: string | null;
  distro: string | null;
  wsl: boolean;
  container: string | null;
}

export interface ProfileLimits {
  ram_budget_mb: number;
  max_loaded_models: number;
  max_parallel_inference: number;
  max_context_tokens: number;
  queue_capacity: number;
  max_neural_tier: NeuralTier;
  runtime_cache_ram_mb: number;
}

export interface ProcessSample {
  elapsed_ms: number;
  rss_bytes: number | null;
  rss_peak_bytes: number | null;
  cpu_time_us: number | null;
  threads: number | null;
  cgroup_memory_current_bytes: number | null;
  cgroup_memory_peak_bytes: number | null;
  cgroup_cpu_usage_us: number | null;
}

export interface ApiSummary {
  bind: string;
  port: number;
  auth_required: boolean;
  max_body_kb: number;
  rate_limit_per_minute: number;
  max_concurrent_requests: number;
  request_timeout_secs: number;
}

/** `GET /api/v1/system`. */
export interface SystemInfo {
  name: string;
  version: string;
  pid: number;
  started_at: number;
  uptime_secs: number;
  platform: OsInfo;
  hardware_profile: HardwareProfile;
  resource_profile: ResourceProfile;
  limits: ProfileLimits;
  api: ApiSummary;
  data_dir: string;
  process: ProcessSample | null;
  models_loaded: string[];
  inference_queue_depth: number;
  engine_attached: boolean;
  /** `nano-engine` (router) or `pinned-model` (no routing); null without an engine. */
  engine: string | null;
  local_backend: string | null;
  runtime: string | null;
  runtime_note: string | null;
  jobs: { queued: number; running: number };
  requests_in_flight: number;
  http_requests_total: number;
}

export type GpuVendor = 'nvidia' | 'amd' | 'intel' | 'apple' | 'other';

export interface GpuInfo {
  index: number;
  vendor: GpuVendor;
  name: string;
  vram_total_bytes: number | null;
  vram_free_bytes: number | null;
  apis: string[];
}

export interface ResourceSnapshot {
  host_ram_total_bytes: number;
  ram_available_bytes: number;
  ram_limit_bytes: number | null;
  cpu_quota_cores: number | null;
  logical_cores: number;
  physical_cores: number;
  affinity_cores: number;
  load_avg_1m: number | null;
  cpu: { arch: string; model_name: string | null; features: string[] };
  gpus: GpuInfo[];
}

export interface CgroupInfo {
  version: number;
  path: string;
  memory_max_bytes: number | null;
  memory_current_bytes: number | null;
  memory_peak_bytes: number | null;
  cpu_quota_cores: number | null;
  cpu_usage_usec: number | null;
  cpuset_cpus_effective: string | null;
}

/** `GET /api/v1/hardware` (same document as `jafari-nano hardware --json`). */
export interface HardwareReport {
  snapshot: ResourceSnapshot;
  os: OsInfo;
  cgroup: CgroupInfo | null;
  topology: { affinity: number[]; smt_in_affinity: boolean; method: string };
  /** Snapshot fields that could not be detected (placeholders must not be trusted). */
  unknown: string[];
  notes: string[];
  usable_cores: number;
  default_threads: number;
  effective_ram_bytes: number | null;
  hardware_profile: HardwareProfile;
}

// ---------------------------------------------------------------- models

/** `ModelState`: `{"state": "loaded"}` or `{"state": "error", "detail": "..."}`. */
export interface ModelState {
  state:
    | 'not_installed'
    | 'downloading'
    | 'verifying'
    | 'ready'
    | 'loading'
    | 'loaded'
    | 'busy'
    | 'unloading'
    | 'error'
    | string;
  detail?: unknown;
}

export interface ModelSource {
  kind: 'local' | 'endpoint' | string;
  path?: string;
  url?: string;
  provider?: string;
  remote_model?: string;
}

export interface ModelSpec {
  id: string;
  display_name: string;
  /** `gguf`, `safetensors` (directory), `jng` (volume set), `model2_vec`, `onnx`, `remote`. */
  format: ModelFormat | string;
  source: ModelSource;
  sha256: string | null;
  size_bytes: number | null;
  architecture: string | null;
  quantization: string | null;
  parameters: number | null;
  context_length: number | null;
  n_layers: number | null;
  kv_bytes_per_token?: number | null;
  tier: NeuralTier | null;
  capabilities: string[];
  license?: { spdx?: string | null; name: string; requires_acceptance?: boolean } | null;
  /** Linked vision projector (`mmproj-*.gguf`, GGUF models only). */
  projector?: ProjectorSpec | null;
}

export interface ProjectorSpec {
  file: string;
  sha256: string;
  size_bytes: number;
  name?: string | null;
  projector_type?: string | null;
  image_size?: number | null;
  pixels_per_token?: number | null;
  /** Switched on for image input (off saves the projector's memory). */
  enabled: boolean;
}

export interface ModelRecord {
  spec: ModelSpec;
  state: ModelState;
  path: string | null;
  install: InstallMode | string;
  license_accepted: boolean;
  last_error: string | null;
  added_at: number;
  updated_at: number;
}

export interface Footprint {
  weights_bytes: number;
  kv_bytes: number;
  compute_bytes: number;
  overhead_bytes: number;
  vram_bytes: number;
  confidence: unknown;
}

export interface RuntimeLimits {
  threads: number;
  threads_batch: number;
  context_tokens: number;
  parallel_slots: number;
  cache_ram_mb: number;
  device: unknown;
  gpu_layers: number | null;
  no_repack: boolean;
  kv_cache_type: string | null;
  ram_limit_bytes: number | null;
  load_timeout_ms: number;
}

export interface LoadedInfo {
  id: string;
  backend: string;
  state: ModelState;
  footprint: Footprint;
  limits: RuntimeLimits;
  limits_key: string;
  load_ms: number;
  loaded_secs: number;
  idle_secs: number;
  active_generations: number;
  leases: number;
  pid: number | null;
  /** Loaded with its vision projector (absent on older servers). */
  vision?: boolean;
}

/** Why a model with a projector does not accept images now. */
export type VisionOffReason = 'disabled' | 'disabled_globally' | 'not_loaded_with_projector';

export interface VisionStatus {
  projector: string;
  projector_bytes: number;
  /** The model's switch. */
  enabled: boolean;
  /** `[vision] enabled` (auto: on from a 2 GiB engine RAM budget). */
  globally_enabled: boolean;
  /** The loaded instance does not match the setting: it changes at the next load. */
  reload_required: boolean;
  reason: VisionOffReason | null;
}

export interface ModelStatus {
  record: ModelRecord;
  state: ModelState;
  loaded: LoadedInfo | null;
  /** What the model accepts now (absent on older servers). */
  capabilities?: { vision: boolean };
  /** Only for models with a linked projector. */
  vision?: VisionStatus | null;
}

export interface CompatibilityReport {
  model: string;
  compatible: boolean;
  backend: string | null;
  runtime: string | null;
  device: string;
  required_ram_bytes: number;
  available_ram_bytes: number;
  required_vram_bytes: number;
  available_vram_bytes: number;
  footprint: Footprint;
  blockers: string[];
  warnings: string[];
  /** The same reasons with a stable code + params (parallel to `blockers`/`warnings`; absent
   *  on older servers). Localized by `api/reasons/describe.ts`. */
  blocker_details?: ReasonDetail[];
  warning_details?: ReasonDetail[];
  recommended: RuntimeLimits | null;
  /**
   * How the built-in runtime (`nano_runtime`) would hold the weights in RAM. Absent/`null`
   * for llama-server and OpenAI-compatible backends (and on older daemons).
   */
  runtime_plan?: RuntimePlan | null;
}

/** One in-memory format of a runtime plan (`q4g32`, `q8g32`, `bf16`, `f32`, `f32-vector`). */
export interface RuntimePlanFormat {
  format: string;
  tensors: number;
  bytes: number;
}

/** The weight plan of the built-in runtime (`CompatibilityReport.runtime_plan`). */
export interface RuntimePlan {
  /** Weights resident in RAM after the load. */
  weights_bytes: number;
  /** Tensors used as stored in the file. */
  native_tensors: number;
  /** Tensors decoded at load time (codecs the kernels do not read directly). */
  decoded_tensors: number;
  /** Codecs that are decoded at load time (`vq`, …). */
  decoded_codecs: string[];
  formats: RuntimePlanFormat[];
  /** Peak RAM during the load (decode buffers included), when the daemon can tell. */
  peak_load_bytes: number | null;
  kv_bytes_per_token: number;
  kv_dtype: string;
}

/** nano-core ReasonDetail (nano-core/src/reason.rs): English `message` + stable `code` and
 *  string `params` (omitted when empty) for client-side localization. */
export interface ReasonDetail {
  code: string;
  message: string;
  params?: Record<string, string>;
}

/** `GET /api/v1/models/{id}`: the status flattened + compatibility. */
export interface ModelDetail extends ModelStatus {
  compatibility: CompatibilityReport | null;
  compatibility_error: WireError | null;
}

export interface AddModelRequest {
  /** GGUF path on the daemon host, inside `inference.models_dir`. */
  path: string;
  id?: string;
  mode?: 'copy' | 'hardlink' | 'move' | 'in_place';
  sha256?: string;
  display_name?: string;
  tier?: NeuralTier;
}

// ---------------------------------------------------------------- runtimes

export interface RuntimeInfo {
  id: string;
  dir: string;
  server: string;
  bench: string | null;
  version: string | null;
  build: number | null;
  commit: string | null;
  gpu_apis_built: string[];
  devices: unknown[];
  cpu_variants: string[];
  probe_error: string | null;
}

export interface RuntimeList {
  runtime_dir: string;
  active: string | null;
  runtimes: RuntimeInfo[];
}

export interface BackendStats {
  spawns: number;
  crashes: number;
  restarts: number;
  graceful_cancels: number;
  cancel_kills: number;
}

export interface RuntimeStatus {
  local_backend: string | null;
  runtime: RuntimeInfo | null;
  note: string | null;
  stats: BackendStats | null;
  loaded: LoadedInfo[];
  inference_queue_depth: number;
  max_parallel_inference: number;
  queue_capacity: number;
}

// ---------------------------------------------------------------- jobs

export type JobState = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled';

/**
 * The current stage of a stage-reporting job (`genome_optimize`): `index` of `count` (0-based),
 * `fraction` 0..1 of that stage. The job's `progress` is the overall `(index + fraction) / count`
 * and its `message` is the stage's status line (English server text).
 */
export interface JobStage {
  name: string;
  index: number;
  count: number;
  fraction: number;
}

export interface Job {
  id: string;
  /** `benchmark_run`, `knowledge_ingest`, `model_add`, `model_load`. */
  kind: string;
  state: JobState;
  progress: number | null;
  message: string | null;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  cancel_requested: boolean;
  result: unknown;
  error: WireError | null;
  /** Present only for stage-reporting jobs (`genome_optimize`). */
  stage?: JobStage | null;
  /** Job-specific progress (`knowledge_digest`: `DigestProgress`). */
  details?: unknown;
}

export function isFinalJob(j: Pick<Job, 'state'>): boolean {
  return j.state === 'succeeded' || j.state === 'failed' || j.state === 'cancelled';
}

/** A progress update of a running job (no full record: fold it into the last known one). */
export interface JobProgressEvent {
  type: 'progress';
  id: string;
  progress: number | null;
  stage: JobStage | null;
  message: string | null;
  details?: unknown;
}

/** One status line of a job (bounded history on the server; `seq` grows per job). */
export interface JobLogEvent {
  type: 'log';
  id: string;
  seq: number;
  /** Unix seconds. */
  ts: number;
  line: string;
}

/**
 * Frames of `GET /api/v1/jobs/{id}/events` (SSE, `event:` = `type`, `id:` = sequence number).
 * `snapshot` comes first and again after `lagged`; `done` is the last frame (the server then
 * closes the stream).
 */
export type JobEvent =
  | { type: 'snapshot'; job: Job }
  | { type: 'state'; job: Job }
  | JobProgressEvent
  | JobLogEvent
  | { type: 'done'; job: Job }
  | { type: 'lagged'; missed: number };

/**
 * Frames of `GET /api/v1/jobs/events` (every job visible to the key). The first `snapshot`
 * lists up to 100 jobs, newest first; `state` also announces a new job; the stream does not
 * end on `done`.
 */
export type JobsEvent = { type: 'snapshot'; jobs: Job[] } | Exclude<JobEvent, { type: 'snapshot' }>;

/** Fold a `progress` frame into the job it belongs to. */
export function applyJobProgress(job: Job, e: JobProgressEvent): Job {
  if (e.id !== job.id) return job;
  return {
    ...job,
    progress: e.progress,
    stage: e.stage ?? job.stage ?? null,
    message: e.message ?? job.message,
    details: e.details ?? job.details,
  };
}

// ---------------------------------------------------------------- storage

/** Why a server directory accepts server paths. */
export type StorageDirKind = 'models' | 'allowed' | 'downloads';

/** `GET /api/v1/storage/dirs` (admin): directories where server paths are allowed. */
export interface StorageDir {
  path: string;
  kind: StorageDirKind;
  exists: boolean;
  free_bytes: number | null;
  total_bytes: number | null;
}

export interface StorageDirs {
  dirs: StorageDir[];
}

// ---------------------------------------------------------------- benchmark

export interface BenchSummary {
  file: string;
  suite: string;
  name: string;
  created_utc: string;
  status: string;
  noisy: boolean;
  metrics: string[];
  model: string | null;
  error: string | null;
  /** The full schema-v1 result (only with `?full=true`). */
  result?: BenchResultDoc;
}

/** One metric of a schema-v1 result (`Summary` is flattened into it). */
export interface BenchMetric {
  def?: string;
  unit: string;
  better?: 'higher' | 'lower';
  n?: number;
  mean?: number;
  median: number;
  stdev?: number;
  cv?: number;
  min?: number;
  max?: number;
  p95?: number;
  p99?: number;
  noisy?: boolean;
  samples?: number[];
}

/** Schema v1 result document (`nano-bench::schema::BenchResult`); only compared parts typed. */
export interface BenchResultDoc {
  schema?: string;
  suite?: string;
  name?: string;
  created_utc?: string;
  status?: string;
  noisy?: boolean;
  noisy_reasons?: string[];
  metrics?: Record<string, BenchMetric>;
  [k: string]: unknown;
}

export interface BenchList {
  results_dir: string;
  results: BenchSummary[];
  skipped: string[];
}

export interface BenchRunRequest {
  suite: 'micro';
  filter?: string;
  rounds?: number;
  iters?: number;
  warmup_ms?: number;
  label?: string;
}

// ---------------------------------------------------------------- knowledge

export interface DocumentInfo {
  id: string;
  tenant: string;
  collection: string;
  source: string;
  doc_type: string;
  content_hash: string;
  raw_bytes: number;
  text_bytes: number;
  chunks: number;
  title: string | null;
  created_at: number;
  updated_at: number;
}

export interface KnowledgeStats {
  documents: number;
  chunks: number;
  raw_bytes: number;
  text_bytes: number;
  vectors: number;
  index_bytes: number;
  /** `[name, documents]` pairs. */
  collections: [string, number][];
  embedder: string | null;
  dense_ready: boolean;
}

export interface KnowledgeOverview {
  tenant: string;
  stats: KnowledgeStats;
  documents: DocumentInfo[];
  total_documents: number;
}

// ---------------------------------------------------------------- whole-document reading

/** `POST /api/v1/knowledge/documents/{id}/digest`. */
export interface DigestRequest {
  /** The task for the whole document; absent = a summary. ≤ 2000 characters. */
  instruction?: string;
  mode?: Mode;
  /** Language of the answer. */
  lang?: 'kk' | 'ru' | 'en';
  model?: string;
}

export type DigestPhase =
  'loading' | 'planning' | 'map' | 'reduce' | 'final' | 'done' | 'cancelled';

/** `details` of a `knowledge_digest` job. */
export interface DigestProgress {
  phase: DigestPhase;
  /** Finished model calls. */
  done: number;
  /** Expected calls (can grow when a part is split). */
  total: number;
  parts: number;
  level: number;
  elapsed_ms: number;
  eta_ms: number | null;
  tokens_in: number;
  tokens_out: number;
  model: string;
  cancel?: {
    at: 'loading' | 'between_calls' | 'call_finished' | 'decode' | 'prefill';
    runtime_restarted: boolean | null;
    stop_ms: number;
  } | null;
}

/** `result` of a `knowledge_digest` job. */
export interface DigestResult {
  text: string;
  parts: number;
  calls: number;
  levels: number;
  tokens_in: number;
  tokens_out: number;
  elapsed_ms: number;
  model: string;
  mode: string;
  truncated_calls: number;
  /** The answer hit its length cap and was cut back to its last full sentence. */
  answer_truncated?: boolean;
  cut_parts: number;
  /** Calls stopped because the model kept repeating a line. */
  looped_calls?: number;
  document?: { id: string; source: string; collection: string; chunks: number; text_bytes: number };
  instruction?: string | null;
  lang?: string;
}

export type SearchMode = 'bm25' | 'dense' | 'hybrid';

export interface SearchHit {
  chunk_id: number;
  ord: number;
  document_id: string;
  source: string;
  collection: string;
  heading_path: string;
  text: string;
  start: number;
  end: number;
  score: number;
  bm25_rank: number | null;
  dense_rank: number | null;
}

export interface SearchResults {
  hits: SearchHit[];
  mode: SearchMode;
  reranked: boolean;
  bm25_ms: number;
  dense_ms: number;
  total_ms: number;
}

export interface AddDocumentRequest {
  collection?: string;
  source?: string;
  content?: string;
  content_base64?: string;
  /** A file or directory on the daemon host inside `knowledge.ingest_roots`. */
  path?: string;
  replace?: boolean;
}

// ---------------------------------------------------------------- memory / cache

export interface MemoryStats {
  enabled: boolean;
  sessions: number;
  messages: number;
  facts: number;
  knowledge_refs: number;
  bytes: number;
  max_bytes: number;
  appends: number;
  truncated_messages: number;
  trimmed_messages: number;
  compressions: number;
  llm_summaries: number;
  context_builds: number;
  sessions_expired: number;
  facts_evicted: number;
}

export interface CacheLayerStats {
  layer: string;
  enabled: boolean;
  hits: number;
  misses: number;
  hit_rate: number;
  inserts: number;
  evictions: number;
  expirations: number;
  rejections: number;
  invalidations: number;
  entries: number;
  bytes: number;
}

export interface CacheStats {
  /** `true` = the engine's caches (real traffic); `false` = only this process. */
  engine: boolean;
  layers: CacheLayerStats[];
  prompt?: Record<string, unknown>;
}

// ---------------------------------------------------------------- router

export interface DecisionRecord {
  seq: number;
  unix_ms: number;
  request_id: string;
  tenant: string;
  language: string;
  preview: string;
  class: string;
  route: string;
  confidence: number;
  complexity: number;
  decided_by: string;
  latency_us: number;
}

export interface RouterStats {
  decisions: number;
  by_route: Record<string, number>;
  by_class: Record<string, number>;
  by_stage: Record<string, number>;
  by_detector: Record<string, number>;
  escalations: number;
  replans: number;
  latency: { n: number; p50_us: number; p99_us: number; max_us: number };
  history_len: number;
  history_capacity: number;
  classifier_id: string;
  classifier_bytes: number;
}

/** Engine-wide counters (`nano-engine::EngineStats`), if the router stats carry them. */
export interface EngineStats {
  requests: number;
  succeeded: number;
  errors: number;
  errors_by_code: Record<string, number>;
  by_route: Record<string, number>;
  escalations: number;
  replans: number;
  degraded: number;
  latency: { n: number; avg_ms: number | null; p50_ms: number | null; p95_ms: number | null };
  prompt_tokens: number;
  completion_tokens: number;
  decode_tokens_per_s_avg: number | null;
  cpu_ms_avg: number | null;
  in_flight: number;
  queue_depth: number;
  queue_capacity: number;
}

// ---------------------------------------------------------------- chat

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface NanoOptions {
  mode?: Mode;
  collections?: string[];
  session_id?: string;
  use_memory?: boolean;
  force_route?: string;
  allow_neural?: boolean;
  max_latency_ms?: number;
}

export interface ChatRequest {
  /** `auto` (router decides) or a registered model id. */
  model: string;
  messages: ChatMessage[];
  stream: boolean;
  stream_options?: { include_usage: boolean };
  max_tokens?: number;
  nano?: NanoOptions;
}

export interface Escalation {
  from: string;
  to: string;
  reason: string;
}

export interface RouteDecision {
  class: string;
  confidence: number;
  complexity: number;
  route: string;
  decided_by: string;
  reasons: string[];
  alternatives: [string, number][];
}

export interface Provenance {
  route: string;
  executor: string;
  model: string | null;
  cache_layer: string | null;
  decision: RouteDecision | null;
  escalations: Escalation[];
  degraded: boolean;
}

export interface ExecStats {
  total_ms: number;
  ttft_ms: number | null;
  queue_ms: number;
  cpu_ms: number | null;
  prompt_tokens: number;
  completion_tokens: number;
  decode_tokens_per_s: number | null;
}

export interface Citation {
  document_id: string;
  source: string;
  chunk_id: string;
  text: string;
  start: number;
  end: number;
  score: number;
}

/** The `nano` extension object on the final chunk / response. */
export interface NanoExtension {
  request_id: string;
  provenance: Provenance;
  stats: ExecStats;
  citations: Citation[];
  output_type: 'text' | 'json' | 'chunks' | string;
  ignored_params: string[];
  /** An escalation replaced a streamed draft; this is the final answer. */
  final_output?: string;
}

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface ChatChunk {
  id: string;
  object: string;
  created: number;
  model: string;
  choices: {
    index: number;
    delta: { role?: string; content?: string };
    finish_reason: string | null;
  }[];
  usage?: Usage;
  nano?: NanoExtension;
}

export interface ChatCompletion {
  id: string;
  model: string;
  choices: { index: number; message: ChatMessage; finish_reason: string | null }[];
  usage?: Usage;
  nano?: NanoExtension;
}

// ---------------------------------------------------------------- openapi

export interface OpenApiDoc {
  openapi: string;
  info: { title: string; version: string; description?: string };
  paths: Record<
    string,
    Record<string, { summary?: string; description?: string; tags?: string[] }>
  >;
}
