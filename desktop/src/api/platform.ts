/**
 * Wire types of the ТЗ-3 platform endpoints (hub, downloads, licenses, library operations,
 * hardware report/recommend, genome, fusion), mirrored from the Rust serde output of
 * `crates/nano-api` and the crates it serialises (nano-hub, nano-download, nano-license,
 * nano-resources, nano-jng, nano-fusion, nano-infer) at 694e10d. `docs/api/openapi.json`
 * leaves most of these as opaque objects; each type names its Rust source (paths relative to
 * `crates/`).
 *
 * Conventions: `Option<T>` → `T | null` (key present); `skip_serializing_if` → optional `?`;
 * `PathBuf` → `string`, always a path ON THE DAEMON HOST (TD-050). Tagging follows serde —
 * several enums are internally/adjacently/externally tagged, see the comments.
 *
 * Admin-only (403 `permission_denied` without a `license` field for other keys): POST
 * downloads, DELETE/pause/resume of a download, POST downloads/settings, models rename/clone/
 * move/export, license/accept, genome/convert, genome/optimize, fusion/merge, hardware/report with
 * `bandwidth=true` or `disk=`.
 */

/** Job `kind` strings spawned by the new routes (plus the pre-existing ones).
 *  genome_verify: nano-api/src/routes/genome.rs:42; genome_convert: genome.rs:64;
 *  fusion_merge: genome.rs:110; model_clone: library.rs:102; model_move: library.rs:130;
 *  model_export: library.rs:167. Pre-existing: model_add, model_load, benchmark_run,
 *  knowledge_ingest. NOTE: downloads are NOT jobs (they live in nano-download, see §2). */
export type PlatformJobKind =
  | 'genome_verify'
  | 'genome_convert'
  | 'genome_optimize'
  | 'fusion_merge'
  | 'model_clone'
  | 'model_move'
  | 'model_export'
  | 'model_add'
  | 'model_load'
  | 'benchmark_run'
  | 'knowledge_ingest';

// =====================================================================================
// 1. Model Hub: /api/v1/hub/*
// =====================================================================================

/** nano-hub SourceKind (nano-hub/src/types.rs:14), rename_all = "snake_case".
 *  !!! serde gives "hugging_face" / "model_scope" / "git_hub" — this is what appears in
 *  ModelSummary.source, ModelDetails.source, ModelCard.source and DownloadPlan.source.
 *  `SourceKind::as_str()` (types.rs:27) gives "huggingface" / "modelscope" / "github" and is
 *  what /hub/sources, DownloadRef.source (Download.model_ref.source) and provenance
 *  Source.hub use. Both spellings are accepted as input (routes/hub.rs:32 parse_source). */
export type HubSourceWire = 'hugging_face' | 'model_scope' | 'git_hub' | 'url' | 'bucket' | 'local';
/** SourceKind::as_str() spelling (nano-hub/src/types.rs:27) */
export type HubSourceName = 'huggingface' | 'modelscope' | 'github' | 'url' | 'bucket' | 'local';
/** Accepted by `source` path/query/body params (routes/hub.rs:32 parse_source; trimmed,
 *  lower-cased, '-'→'_'). "bucket" parses but no Bucket source is registered in the daemon
 *  (platform/mod.rs:156-204) → 404 not_found `source`. "local" is not downloadable
 *  (POST /downloads → 400). */
export type HubSourceInput =
  | 'huggingface'
  | 'hugging_face'
  | 'hf'
  | 'modelscope'
  | 'model_scope'
  | 'ms'
  | 'github'
  | 'git_hub'
  | 'gh'
  | 'url'
  | 'local'
  | 'bucket';

// ---- GET /api/v1/hub/sources  (routes/hub.rs:52)
/** json! at routes/hub.rs:59-61. Order = BTreeMap<SourceKind> order: huggingface,
 *  modelscope, github, url, local (a source whose HTTP client failed is omitted + `note`). */
export interface HubSources {
  sources: { source: HubSourceName; token_configured: boolean }[];
  note: string | null; // "<name> source disabled: <err>; ..." or null
}

// ---- GET /api/v1/hub/search  (routes/hub.rs:103, params routes/hub.rs:66)
/** nano-hub StorageFormat (nano-hub/src/types.rs:42), snake_case */
export type StorageFormat = 'gguf' | 'safetensors' | 'other';
/** nano-hub SortBy (nano-hub/src/types.rs:52), snake_case, default "downloads"; all descending */
export type HubSort = 'downloads' | 'likes' | 'updated';
/** Query params: SearchParams (routes/hub.rs:66), #[serde(deny_unknown_fields)] → any other
 *  query key = 400. `tags` is NOT accepted (SearchQuery.tags is always []). */
export interface HubSearchParams {
  source?: HubSourceInput; // default "huggingface"
  q?: string; // blank → no text filter
  author?: string;
  task?: string; // e.g. text-generation (HF pipeline_tag)
  format?: StorageFormat;
  sort?: HubSort;
  limit?: number; // u32; 0/absent → 20 (DEFAULT_LIMIT), clamped to 100 (MAX_LIMIT) (types.rs:60-61)
  cursor?: string; // opaque, from SearchPage.next_cursor
}
/** nano-hub Gate (nano-hub/src/types.rs:96), snake_case */
export type HubGate = 'open' | 'auto' | 'manual';
/** nano-hub ModelSummary (nano-hub/src/types.rs:114) */
export interface HubModelSummary {
  source: HubSourceWire; // "hugging_face" etc. (see above)
  id: string; // owner/name, or path/URL for local/url
  author: string | null;
  name: string;
  task: string | null;
  tags: string[];
  formats: StorageFormat[]; // empty when the source does not say
  downloads: number | null;
  likes: number | null;
  updated: string | null; // ISO-8601
  license: string | null; // raw tag as the hub spells it
  gate: HubGate | null; // null: search API does not report it (HF search)
  private: boolean;
}
/** nano-hub SearchPage (nano-hub/src/types.rs:137). A page may hold < limit items. */
export interface HubSearchPage {
  items: HubModelSummary[];
  next_cursor: string | null;
}

// ---- GET /api/v1/hub/models/{source}/{id}?revision=  (routes/hub.rs:129)
// `id` is ONE path segment: URL-encode the slash (`owner%2Fname`). Query: only `revision`
// (RevisionParam routes/hub.rs:113, deny_unknown_fields).

/** nano-hub RepoFile (nano-hub/src/types.rs:144). `download_url` is redacted by the handler
 *  (routes/hub.rs:116 → nano-hub/src/secret.rs:47: query/fragment/userinfo stripped,
 *  "?…" appended when a query existed). */
export interface HubRepoFile {
  path: string;
  size: number | null;
  sha256: string | null; // lower-case hex sha256 when published (never a git sha1)
  lfs: boolean;
  download_url?: string; // skip_serializing_if None
  accept_ranges?: boolean; // skip_serializing_if None
}
/** nano-hub ParamSource (nano-hub/src/types.rs:186), snake_case */
export type ParamSource = 'reported' | 'counted' | 'computed' | 'estimate' | 'unknown';
/** nano-hub ParamCount (nano-hub/src/types.rs:200) */
export interface ParamCount {
  value: number | null;
  source: ParamSource;
}
/** nano-hub GgufFacts (nano-hub/src/types.rs:215) */
export interface GgufFacts {
  architecture: string | null;
  context_length: number | null;
  params: number | null;
  quantization: string | null; // local files only
  name: string | null;
  license: string | null;
}
/** nano-tensor MoeConfig (nano-tensor/src/hf_config.rs:14) */
export interface MoeConfig {
  num_experts: number;
  experts_per_token: number;
  expert_intermediate_size: number | null;
  shared_experts: number | null;
}
/** nano-tensor HfConfig (nano-tensor/src/hf_config.rs:22) — parsed config.json */
export interface HfConfig {
  architecture: string | null; // first of `architectures`
  model_type: string | null;
  hidden_size: number | null;
  intermediate_size: number | null;
  num_hidden_layers: number | null;
  num_attention_heads: number | null;
  num_key_value_heads: number | null;
  head_dim: number | null;
  vocab_size: number | null;
  max_position_embeddings: number | null;
  rope_theta: number | null;
  rms_norm_eps: number | null;
  tie_word_embeddings: boolean;
  attention_bias: boolean;
  torch_dtype: string | null;
  bos_token_id: number | null;
  eos_token_ids: number[];
  moe: MoeConfig | null;
  raw: unknown; // the whole original config.json (top-level object)
}
/** nano-hub ModelDetails (nano-hub/src/types.rs:227) */
export interface HubModelDetails {
  source: HubSourceWire;
  id: string;
  revision: string; // as asked (main/master/latest)
  sha: string | null; // resolved immutable commit/version
  name: string;
  author: string | null;
  description: string | null; // first README paragraph
  gate: HubGate;
  private: boolean;
  license: string | null; // raw id (apache-2.0, llama3.2, other, SPDX for GitHub)
  languages: string[];
  tags: string[];
  task: string | null;
  base_models: string[];
  downloads: number | null;
  likes: number | null;
  updated: string | null;
  files: HubRepoFile[];
  config: HfConfig | null;
  params: ParamCount;
  param_dtypes: Record<string, number>; // BTreeMap e.g. {"BF16": n}
  gguf: GgufFacts | null;
  web_url: string | null;
}
/** nano-hub Runner (nano-hub/src/card.rs:28), snake_case */
export type HubRunner = 'llama_cpp' | 'nano_runtime';
/** nano-hub Capability (nano-hub/src/card.rs:38), snake_case (NOT nano-core Capability) */
export type HubCapability =
  | 'text_generation'
  | 'chat'
  | 'embeddings'
  | 'reranking'
  | 'vision'
  | 'speech'
  | 'image_generation'
  | 'classification'
  | 'tools'
  | 'code'
  | 'reasoning';
/** nano-hub Variant (nano-hub/src/card.rs:55). id = `${"gguf"|"safetensors"|"other"}:${qual}`
 *  where qual = quantization (GGUF tag e.g. Q4_K_M, safetensors dtype e.g. BF16, or
 *  quantization_config method e.g. gptq-4bit) or "default"; for `other` qual = the file
 *  base name (card.rs:386-396). Pass `id` as PlanRequest.variant. */
export interface HubVariant {
  id: string;
  format: StorageFormat;
  quantization: string | null;
  nominal_bits: number | null; // number in the quant name (Q4_K_M → 4), NOT real bpw
  bits_per_weight: number | null; // measured: weight bytes*8/params (null for `other`)
  dir: string; // "" = repo root
  files: string[]; // weight files (+ safetensors index), shard order
  total_bytes: number | null; // null if any size unknown
  complete: boolean; // all shards 1..N present
  float_weights: boolean; // re-encodable by nano-genome
}
/** nano-hub ModelCard (nano-hub/src/card.rs:97). There is NO `requirements` field
 *  (nano-hub Requirements card.rs:79 exists but no endpoint serves it). */
export interface HubModelCard {
  source: HubSourceWire;
  id: string;
  name: string;
  author: string | null;
  description: string | null;
  revision: string;
  sha: string | null;
  web_url: string | null;
  architecture: string | null;
  model_type: string | null;
  params: ParamCount;
  active_params: ParamCount | null; // only for MoE configs; source "estimate" (or unknown)
  formats: StorageFormat[];
  variants: HubVariant[];
  repo_bytes: number | null; // null if any file size unknown
  license: string | null; // details.license ?? gguf.license
  languages: string[]; // always present (may be empty)
  tags: string[];
  task: string | null;
  base_models: string[];
  context_length: number | null;
  capabilities: HubCapability[];
  gate: HubGate;
  private: boolean;
  requires_auth: boolean; // private || gated
  runnable_by: HubRunner[];
  optimizable: boolean;
  merge_family: string | null; // `architecture:h<hidden>:l<layers>:v<vocab>`
  kv_bytes_per_token_f16: number | null;
  has_tokenizer: boolean;
  has_config: boolean;
  downloads: number | null;
  likes: number | null;
  updated: string | null;
}
/** Response json! at routes/hub.rs:140-147. Verdict is for LocalUse + PERSONAL context
 *  (no acceptances are consulted: nano_license::evaluate, not check). */
export interface HubModelResponse {
  details: HubModelDetails;
  card: HubModelCard;
  license: {
    name: string; // Identified::display_name(): terms name, "ambiguous: A | B", raw unknown value or "unknown"
    identification: Identified;
    local_use: Verdict;
  };
}

// ---- POST /api/v1/hub/plan  (routes/hub.rs:181, body PlanBody routes/hub.rs:153)
/** nano-hub Components (nano-hub/src/plan.rs:15), #[serde(default)] → omitted keys take the
 *  Default (plan.rs:24-29): config/generation_config/tokenizer/license = true,
 *  readme/projector = false. Note: sending `components: {}` = defaults; sending
 *  `{tokenizer:false}` keeps the other defaults. `null`/absent = defaults. */
export interface Components {
  config?: boolean;
  generation_config?: boolean;
  tokenizer?: boolean;
  license?: boolean;
  readme?: boolean;
  projector?: boolean; // mmproj-*.gguf
}
/** PlanBody (routes/hub.rs:153), deny_unknown_fields */
export interface PlanBody {
  source: HubSourceInput;
  id: string;
  revision?: string | null;
  variant?: string | null; // HubVariant.id; null → the only runnable variant if exactly one, else no weights unless `include`
  components?: Components | null;
  include?: string[]; // globs (*, **, ?)
  exclude?: string[]; // applied last
}
/** nano-hub FileKind (nano-hub/src/files.rs:13), snake_case, EXTERNALLY tagged:
 *  `Weights(StorageFormat)` → `{"weights": "gguf"}`; unit variants → bare strings. */
export type HubFileKind =
  | { weights: StorageFormat }
  | 'weight_index'
  | 'projector'
  | 'config'
  | 'generation_config'
  | 'tokenizer'
  | 'license'
  | 'readme'
  | 'other';
/** nano-hub PlannedFile (nano-hub/src/plan.rs:72) */
export interface PlannedFile {
  path: string;
  size: number | null;
  sha256: string | null;
  kind: HubFileKind;
}
/** nano-hub DownloadPlan (nano-hub/src/plan.rs:81) */
export interface DownloadPlan {
  source: HubSourceWire;
  id: string;
  revision: string;
  sha: string | null;
  variant: string | null;
  files: PlannedFile[];
  total_bytes: number; // sum of KNOWN sizes (lower bound if unknown_sizes > 0)
  unknown_sizes: number;
  requires_auth: boolean;
}
/** Response json! at routes/hub.rs:193-199 */
export interface PlanResponse {
  plan: DownloadPlan;
  license: { name: string; local_use: Verdict }; // no `identification` here
  destination: string; // downloads.dir or models dir (server path, NOT including <name>/)
  free_bytes: number | null; // free space of that volume (nearest existing ancestor), null on error
  enough_space: boolean | null; // free >= total_bytes + 512 MiB (FREE_SPACE_MARGIN routes/hub.rs:28)
}

// =====================================================================================
// 2. Downloads: /api/v1/downloads*  (nano-download, NOT the job system)
// =====================================================================================

/** EnqueueBody (routes/hub.rs:206), deny_unknown_fields. Admin only. */
export interface EnqueueDownloadBody extends PlanBody {
  name?: string | null; // registry id; default = last repo segment lower-cased via id_from_file_name (routes/hub.rs:237), e.g. HuggingFaceTB/SmolLM2-135M → smollm2-135m
  display_name?: string | null;
  destination?: string | null; // absolute server dir inside models dir / inference.allowed_dirs; files go to <destination>/<name>/
  accept_license?: boolean; // default false
  commercial?: boolean; // default false (UseContext.commercial)
  priority?: number; // i32, clamped to -100..=100
}
// Response: 202 + DownloadView. Errors: 400 (name taken / download exists / dest not empty /
// plan selects no weights / local source), 403 permission_denied (non-admin, path outside
// allowed dirs, gated repo without token, license forbidden [+license]), 409
// license_confirmation_required [+license], 503 resource_exhausted (not enough space),
// 501 unsupported (GitHub private assets needing headers).

/** nano-download JobState (nano-download/src/types.rs:15), snake_case */
export type DownloadState =
  'queued' | 'running' | 'paused' | 'verifying' | 'completed' | 'failed' | 'cancelled';
/** nano-download FileState (nano-download/src/types.rs:74), snake_case */
export type DownloadFileState = 'pending' | 'downloading' | 'verifying' | 'completed' | 'failed';
/** nano-download FileRecord (nano-download/src/types.rs:208). `url` redacted by
 *  download_view (routes/hub.rs:250-256). */
export interface DownloadFileRecord {
  index: number;
  url: string; // redacted
  rel_path: string;
  expected_size: number | null;
  expected_sha256: string | null;
  total_size: number | null; // server-reported or expected, once known
  bytes_done: number; // live for running files in snapshots
  etag: string | null;
  last_modified: string | null;
  state: DownloadFileState;
  needs_auth: boolean;
  reused: boolean; // already present with the right sha256
  sha256: string | null; // of the completed file
  error: string | null;
  error_code?: string; // stable code of `error` (api/reasons), absent when none
  error_params?: Record<string, string>;
}
/** platform DownloadRef (nano-api/src/platform/mod.rs:33) — stored as JobRecord.model_ref for
 *  downloads enqueued through the API (`kind: "nano-hub"`). Other jobs may carry any JSON. */
export interface DownloadRef {
  kind: 'nano-hub';
  source: HubSourceName; // as_str spelling ("huggingface")
  repo: string;
  revision: string | null;
  sha: string | null;
  variant: string | null;
  model_id: string;
  display_name: string | null;
  license_tag: string | null;
  license_accepted: boolean;
  accepted_by: string | null; // API key id or "local"
  commercial: boolean;
}
/** platform Registration (nano-api/src/platform/mod.rs:63): internally tagged "status",
 *  snake_case. */
export type Registration =
  { status: 'registered'; model_id: string } | { status: 'failed'; error: string };
/** nano-download JobRecord (nano-download/src/types.rs:241) + fields added by download_view
 *  (routes/hub.rs:248-263). */
export interface DownloadView {
  id: string;
  name: string; // display_name ?? name
  model_ref: DownloadRef | null;
  dest_dir: string; // <root>/<name>
  priority: number;
  state: DownloadState;
  error: string | null; // e.g. "token required ..." when paused after restart
  error_code?: string; // stable code of `error`; a file's failure adds params.rel_path
  error_params?: Record<string, string>;
  created_at_ms: number;
  updated_at_ms: number;
  files: DownloadFileRecord[];
  speed_bps: number | null; // EWMA, live only
  eta_secs: number | null; // live only
  // added by download_view:
  model_id: string | null; // DownloadRef.model_id (null for non-platform jobs)
  bytes_done: number; // Σ files.bytes_done
  total_bytes: number | null; // Σ known sizes, null if any unknown
  registration: Registration | null; // set after completion (or if the id is already in the registry)
}
/** GET /api/v1/downloads (routes/hub.rs:398-407) */
export interface DownloadList {
  downloads: DownloadView[];
  settings: DownloadSettings;
}
/** GET /api/v1/downloads/settings (routes/hub.rs:473-480) and response of POST. */
export interface DownloadSettings {
  max_concurrent_files: number; // 1..=256
  max_files_per_download: number; // 1..=256
  rate_limit_bps: number | null; // bytes/s; null = unlimited
}
/** POST /api/v1/downloads/settings body: SettingsBody (routes/hub.rs:485), deny_unknown_fields.
 *  Admin only. Runtime-only (not persisted to config).
 *  !!! `rate_limit_bps: 0` = unlimited; `null`/absent = UNCHANGED (asymmetric with GET where
 *  null = unlimited). Concurrency values outside 1..=256 → 400 (nano-download manager.rs:653). */
export interface DownloadSettingsBody {
  max_concurrent_files?: number | null;
  max_files_per_download?: number | null;
  rate_limit_bps?: number | null;
}
/** DELETE /api/v1/downloads/{id} (routes/hub.rs:417-433). Admin. Cancels if unfinished, then
 *  forgets the record; files already in dest stay, temp files are deleted. */
export interface DownloadRemoved {
  removed: string; // job id
  was: DownloadState;
}
// POST /api/v1/downloads/{id}/pause | /resume → DownloadView (admin). Resume works for
// paused and failed downloads (back to queued).

// ---- GET /api/v1/downloads/events  (routes/hub.rs:516-537) — Server-Sent Events
// * Older daemons write no `event:` field (the SSE event name is the default "message"), newer
//   ones write `event: <type>`; the JSON always carries `type`. Discriminate on `data.type`.
// * Snapshot: current daemons send `{"type":"snapshot",...}` first and after every `lagged`;
//   older ones send none (subscribe, then GET /api/v1/downloads to seed state).
// * 503 resource_exhausted (+ Retry-After) when too many event streams are open.
// * Keep-alive: axum KeepAlive comment frames (":" line) every `sse_keep_alive` (15 s default,
//   nano-api/src/state.rs:40); they carry no data and fire no EventSource message.
// * `progress` is emitted every 500 ms (DownloadConfig.progress_interval,
//   nano-download/src/types.rs:326) for every job in running|verifying state, even at speed 0.
// * `state` with state "completed" is sent AFTER the registration hook ran, so a GET right
//   after it shows `registration`.
// * The stream ends on daemon shutdown (take_until shutdown).
// * Auth: the route is behind the normal Bearer auth → browser EventSource cannot be used when
//   api.require_auth = true; use fetch() streaming (desktop/src/api/sse.ts already does).
/** nano-download DownloadEvent (nano-download/src/types.rs:339): internally tagged "type",
 *  snake_case; plus the synthetic `lagged` frame written by the route (routes/hub.rs:532). */
export type DownloadEvent =
  | {
      type: 'state';
      job: string;
      state: DownloadState;
      error: string | null;
      error_code?: string;
      error_params?: Record<string, string>;
    }
  | {
      type: 'file_state';
      job: string;
      index: number;
      rel_path: string;
      state: DownloadFileState;
      reused: boolean;
      error: string | null;
      error_code?: string;
      error_params?: Record<string, string>;
    }
  | {
      type: 'progress';
      job: string;
      bytes_done: number;
      total: number | null;
      speed_bps: number; // 0.0 until a second tick
      eta_secs: number | null;
    }
  | { type: 'removed'; job: string }
  // Sent first and after every `lagged` by daemons that support it (older ones send none):
  // the same shape as GET /api/v1/downloads.
  | { type: 'snapshot'; downloads: DownloadView[]; settings: DownloadSettings }
  | { type: 'lagged'; missed: number }; // slow client missed n events (a snapshot follows on new daemons)

// =====================================================================================
// 3. Licenses: nano-license shapes, /api/v1/license/*, 409/403 bodies
// =====================================================================================

/** nano-license LicenseId (nano-license/src/verdict.rs:19), snake_case (digits do not split:
 *  same as LicenseId::key(), verdict.rs:97). */
export type LicenseId =
  | 'apache2'
  | 'mit'
  | 'bsd2_clause'
  | 'bsd3_clause'
  | 'bsd3_clause_clear'
  | 'bsd_unspecified'
  | 'cc0'
  | 'cc_by4'
  | 'cc_by_sa4'
  | 'cc_by_nc4'
  | 'cc_by_nc_sa4'
  | 'open_rail'
  | 'creative_ml_open_rail_m'
  | 'creative_ml_open_rail_plus_plus_m'
  | 'llama2'
  | 'llama3'
  | 'llama31'
  | 'llama32'
  | 'llama33'
  | 'llama4'
  | 'llama_unspecified'
  | 'gemma'
  | 'qwen'
  | 'qwen_research'
  | 'tongyi_qianwen'
  | 'tongyi_qianwen_research'
  | 'deep_seek'
  | 'mistral_research'
  | 'falcon'
  | 'lfm';
/** nano-license Operation (nano-license/src/verdict.rs:149), snake_case == Operation::key() */
export type LicenseOperation =
  | 'local_use'
  | 'commercial_use'
  | 'modify_weights'
  | 'quantize'
  | 'merge'
  | 'create_derivative'
  | 'distill'
  | 'redistribute'
  | 'redistribute_derivative';
/** nano-license UseContext (nano-license/src/policy.rs:15) */
export interface UseContext {
  commercial: boolean;
  will_distribute: boolean;
}
/** nano-license Condition (nano-license/src/verdict.rs:232): internally tagged "kind", snake_case */
export type LicenseCondition =
  | { kind: 'include_license_text' }
  | { kind: 'keep_copyright_notices' }
  | { kind: 'notice_text'; text: string }
  | { kind: 'mark_modifications' }
  | { kind: 'attribution'; phrase: string; or_phrase?: string } // or_phrase skip_serializing_if None
  | { kind: 'derivative_name_prefix'; prefix: string }
  | { kind: 'acceptable_use_policy'; url: string }
  | { kind: 'pass_through_use_restrictions' }
  | { kind: 'user_count_threshold'; monthly_active_users: number }
  | { kind: 'revenue_threshold'; annual_usd: number }
  | { kind: 'non_commercial_only' }
  | { kind: 'share_alike'; license: string }
  | { kind: 'no_endorsement' }
  | { kind: 'no_additional_restrictions' }
  | { kind: 'other'; text: string };
/** nano-license Reason (nano-license/src/verdict.rs:311). `code` is a dotted stable id for
 *  translations. Codes found in the crate: bsd.variant_unknown, cc.non_commercial,
 *  cc.sa_distill_unsettled, combination.name_prefix_conflict,
 *  combination.no_improving_other_llms, combination.non_commercial_input,
 *  combination.share_alike_conflict, combination.share_alike_incompatible,
 *  combination.share_alike_unknown_input, deepseek.distribution_terms_partial,
 *  falcon.variant_unknown, gemma.distribution_terms_unverified, identify.ambiguous,
 *  identify.low_confidence, identify.unknown, lfm.revenue_threshold, lfm.terms_unverified,
 *  license.agreement, llama.no_improving_other_llms, llama.version_unknown,
 *  matrix.missing_row, mrl.derivative_distribution_unverified, mrl.research_only,
 *  notice.name_prefix, openrail.variant_unknown, qwen_research.non_commercial,
 *  tongyi.no_improving_other_llms, tongyi_research.non_commercial,
 *  tongyi_research.terms_unverified (some built in policy.rs:76-128 may be dynamic — treat as
 *  open string). */
export interface LicenseReason {
  code: string;
  message: string; // English
  params?: Record<string, string>; // values substituted into the code's template (api/reasons)
}
/** nano-license Verdict (nano-license/src/verdict.rs:338): internally tagged "verdict",
 *  snake_case. Ordered least → most restrictive. */
export type Verdict =
  | { verdict: 'allowed' }
  | { verdict: 'allowed_with_conditions'; conditions: LicenseCondition[] }
  | { verdict: 'requires_confirmation'; reasons: LicenseReason[]; conditions: LicenseCondition[] }
  | { verdict: 'forbidden'; reasons: LicenseReason[] };
/** nano-license InputVerdict (nano-license/src/combination.rs:31) */
export interface InputVerdict {
  label: string; // model id (or repo id for downloads)
  license: string; // display name
  license_id?: LicenseId; // skip_serializing_if None (only when unambiguous)
  source_url?: string; // skip_serializing_if None
  license_hash: string; // acceptance key
  verdict: Verdict;
}
/** nano-license Combined (nano-license/src/combination.rs:46) */
export interface Combined {
  operation: LicenseOperation;
  context: UseContext;
  matrix_version: string;
  verdict: Verdict; // whole operation, conflicts already folded in
  inputs: InputVerdict[]; // same order as the request's models (merge: models then base)
  conflicts: LicenseReason[];
}
/** nano-license Confidence (nano-license/src/identify.rs:25), snake_case */
export type LicenseConfidence = 'low' | 'medium' | 'high';
/** nano-license SignalSource (nano-license/src/identify.rs:37), snake_case */
export type SignalSource = 'spdx' | 'tag' | 'name' | 'link' | 'license_text';
/** nano-license SignalMatch (nano-license/src/identify.rs:52): ADJACENTLY tagged
 *  (tag "kind", content "license"); unit variants carry only the tag. */
export type SignalMatch =
  { kind: 'license'; license: LicenseId } | { kind: 'other' } | { kind: 'unrecognized' };
/** nano-license Signal (nano-license/src/identify.rs:61) */
export interface LicenseSignal {
  source: SignalSource;
  raw: string; // truncated raw value
  matched: SignalMatch;
  strength: LicenseConfidence;
}
/** nano-license Identification (nano-license/src/identify.rs:72): internally tagged "kind" */
export type Identification =
  | { kind: 'known'; license: LicenseId }
  | { kind: 'ambiguous'; candidates: LicenseId[] }
  | { kind: 'unknown'; raw?: string }; // raw skip_serializing_if None
/** nano-license Identified (nano-license/src/identify.rs:90) */
export interface Identified {
  identification: Identification;
  confidence: LicenseConfidence;
  signals: LicenseSignal[];
  text_sha256?: string; // skip_serializing_if None
}
/** nano-license Acceptance (nano-license/src/policy.rs:34) */
export interface Acceptance {
  license_hash: string; // the key (text sha256, id hash, or "model-sha256:<sha>" / "hub:<src>:<id>@<rev>")
  operation: LicenseOperation;
  context: UseContext;
  accepted_at: number; // unix seconds
  by: string; // API key id or "local"
}

/** 409 license_confirmation_required / 403 permission_denied body:
 *  license_block_response (nano-api/src/routes/mod.rs:85-108). Built with json!, NOT via
 *  ApiError: `request_id` key is always present (string; null only if the middleware were
 *  absent). Returned by POST /downloads, /genome/convert, /fusion/merge. To proceed after
 *  409, repeat the SAME request with `accept_license: true` (acceptances are then recorded
 *  per input and the request continues). 403 forbidden cannot be overridden.
 *  For merge, the check runs twice (operation "merge" then "create_derivative"); the 409 can
 *  name either operation. */
export interface LicenseBlockBody {
  error: {
    code: 'license_confirmation_required' | 'permission_denied';
    message: string; // "license requires confirmation for `op`: reasons… (repeat with accept_license = true / --accept-license)" | "license forbids `op`: reasons…"
    retryable: false;
    type: 'invalid_request_error' | 'permission_error'; // 409 → invalid_request_error, 403 → permission_error
    request_id: string | null;
  };
  license: Combined;
}
// NOTE: a plain 403 permission_denied (ErrorEnvelope, WITHOUT `license`) is also returned for
// non-admin keys and for paths outside the allowed dirs — distinguish by `'license' in body`.

/** POST /api/v1/license/evaluate and /accept body: LicenseBody
 *  (nano-api/src/routes/library.rs:183), deny_unknown_fields. models: 1..=16 registered ids.
 *  operation: Operation key; also accepts '-' for '_' and any case (ops.rs:194). */
export interface LicenseBody {
  models: string[];
  operation: LicenseOperation;
  commercial?: boolean;
  will_distribute?: boolean;
}
/** POST /api/v1/license/evaluate response: evaluate_license (platform/ops.rs:122-154).
 *  Read-only; stored acceptances ARE taken into account. Not admin. */
export interface LicenseEvaluation {
  operation: LicenseOperation;
  context: UseContext;
  allowed: boolean; // verdict allowed | allowed_with_conditions (Verdict::is_allowed, verdict.rs:356)
  needs_confirmation: boolean;
  forbidden: boolean;
  combined: Combined;
  models: {
    model: string;
    license: string; // display name
    identification: Identified;
    license_key: string;
  }[];
}
/** POST /api/v1/license/accept response (routes/library.rs:216). Admin only. A forbidden
 *  operation → 403 permission_denied ErrorEnvelope (no `license` field) and nothing after the
 *  failing model is recorded (models before it ARE recorded). LocalUse acceptance also sets
 *  ModelRecord.license_accepted. */
export interface LicenseAccepted {
  accepted: Acceptance[];
}
/** GET /api/v1/license/acceptances (routes/library.rs:219-223); ordered by accepted_at. */
export interface LicenseAcceptances {
  acceptances: Acceptance[];
}

// =====================================================================================
// 4. Library: /api/v1/models/{id}/{files,provenance,rename,clone,move,export}, GET /models
// =====================================================================================

/** nano-core ModelFormat (nano-core/src/model.rs:18), rename_all snake_case.
 *  !!! Model2Vec serializes as "model2_vec" (serde), while ModelFormat::as_str() and
 *  openapi.json say "model2vec". Accept both. */
export type ModelFormat =
  'gguf' | 'model2_vec' | 'model2vec' | 'onnx' | 'remote' | 'safetensors' | 'jng';
/** ModelFormat::runtime_pending (nano-core/src/model.rs:36) is NOT serialized anywhere; compute
 *  client-side: safetensors | jng → "runs on nano-runtime (pending)". */
export function runtimePending(f: ModelFormat | string): boolean {
  return f === 'safetensors' || f === 'jng';
}

/** nano-infer InstallMode (nano-infer/src/registry.rs:66), snake_case — two new values */
export type InstallMode =
  'copied' | 'hardlinked' | 'moved' | 'in_place' | 'endpoint' | 'downloaded' | 'derived';
/** nano-core ModelState (nano-core/src/model.rs:72): ADJACENTLY tagged state/detail */
export type ModelStateWire =
  | { state: 'not_installed' | 'verifying' | 'ready' | 'loading' | 'loaded' | 'busy' | 'unloading' }
  | { state: 'downloading'; detail: { done_bytes: number; total_bytes: number | null } }
  | { state: 'error'; detail: string };
/** nano-core ModelSource (nano-core/src/model.rs:86), tag "kind" */
export type ModelSourceWire =
  | { kind: 'local'; path: string }
  | { kind: 'endpoint'; url: string; provider: string; remote_model: string };
/** nano-core License (nano-core/src/model.rs:94) */
export interface CoreLicense {
  spdx: string | null;
  name: string; // derived merge of several licenses: "combination: A + B" with requires_acceptance true (ops.rs:682-685)
  requires_acceptance: boolean;
}
/** nano-core ModelSpec (nano-core/src/model.rs:105) — UNCHANGED by the platform merge:
 *  no provenance / bits / runtime_pending fields. */
export interface ModelSpecWire {
  id: string;
  display_name: string;
  format: ModelFormat;
  source: ModelSourceWire;
  sha256: string | null;
  size_bytes: number | null;
  architecture: string | null;
  quantization: string | null;
  parameters: number | null;
  context_length: number | null;
  n_layers: number | null;
  kv_bytes_per_token: number | null;
  tier: 'small' | 'standard' | 'deep' | null;
  capabilities: (
    | 'chat'
    | 'completion'
    | 'embeddings'
    | 'rerank'
    | 'multimodal'
    | 'tokenize'
    | 'streaming'
    | 'grammar'
    | 'gpu_offload'
    | 'vision'
  )[];
  license: CoreLicense | null;
  /** Linked vision projector (nano-core ProjectorSpec); absent when none. */
  projector?: import('./types').ProjectorSpec;
}
/** nano-infer MeasuredFootprint (nano-infer/src/footprint.rs:116) */
export interface MeasuredFootprint {
  rss_after_load_bytes: number;
  peak_rss_bytes: number;
  anon_after_load_bytes: number;
  load_ms: number;
  samples: number;
}
/** nano-infer ModelRecord (nano-infer/src/registry.rs:194). GET /api/v1/models returns
 *  {models: [{record: ModelRecord, state, loaded}]} (nano-infer manager.rs:285) as before. */
export interface ModelRecordWire {
  spec: ModelSpecWire;
  state: ModelStateWire;
  path: string | null; // resolved absolute path of local weights (dir for safetensors, first volume for jng)
  install: InstallMode;
  license_accepted: boolean;
  last_error: string | null;
  /** nano-infer FileStat (registry.rs:157). mtime_ns is i128 → JSON number > 2^53: JSON.parse
   *  loses precision (harmless for display). */
  file_stat: { size: number; mtime_ns: number; inode: number } | null;
  added_at: number;
  updated_at: number;
  footprints: [string, MeasuredFootprint][]; // Vec<(limits_key, MeasuredFootprint)> → array of 2-tuples
}

/** nano-infer ModelFile (nano-infer/src/library.rs:208) */
export interface ModelFile {
  path: string; // relative to the model set root
  size: number;
  sha256: string | null; // recorded at registration
}
/** GET /api/v1/models/{id}/files (routes/library.rs:28-41). Not admin. Error for endpoints
 *  (no local set). */
export interface ModelFilesResponse {
  model: string;
  format: ModelFormat;
  path: string | null;
  install: InstallMode;
  total_bytes: number;
  files: ModelFile[];
}

/** nano-license Source (nano-license/src/provenance.rs:30): internally tagged "kind" */
export type ProvenanceSource =
  | { kind: 'hub'; hub: HubSourceName } // as_str spelling ("huggingface")
  | { kind: 'url'; url: string } // redacted URL
  | { kind: 'local'; path: string }
  | { kind: 'derived' };
/** nano-license FileRecord (nano-license/src/provenance.rs:43) */
export interface ProvenanceFile {
  path: string;
  sha256: string;
  size: number;
}
/** nano-license LicenseRecord (nano-license/src/provenance.rs:52) */
export interface LicenseRecord {
  id?: LicenseId;
  name: string;
  spdx?: string;
  sha256?: string;
  text?: string; // original LICENSE text (can be long)
}
/** nano-license OperationRecord (nano-license/src/provenance.rs:83) */
export interface OperationRecord {
  kind: LicenseOperation; // convert: "quantize" (lossy) or "local_use" (lossless); merge: "merge"
  tool_version: string; // "jafari-nano <ver>"
  /** convert (ops.rs:505-511): {conversion:"safetensors-to-jng", source_model, source_sha256,
   *  codec: CodecPolicy, total_bytes}; merge (ops.rs:697-699): {inputs: string[], base:
   *  string|null, method: MergeMethodWire (Scheduled in object form), seed} */
  params_json: unknown;
  at: number; // unix seconds
}
/** nano-license Provenance (nano-license/src/provenance.rs:96) — recursive via parents */
export interface LicenseProvenance {
  source: ProvenanceSource;
  repo?: string;
  revision?: string; // commit sha when known
  files: ProvenanceFile[];
  license: LicenseRecord;
  parents: LicenseProvenance[]; // derived models: the inputs' provenance (only those that had one)
  operations: OperationRecord[];
}
/** GET /api/v1/models/{id}/provenance (routes/library.rs:45-62). `identification` is the
 *  recorded Identified, or re-derived from spec.license for pre-platform models. */
export interface ModelProvenanceResponse {
  model: string;
  license: CoreLicense | null; // ModelSpec.license
  license_key: string;
  identification: Identified;
  license_file: string | null; // file name next to the weights
  provenance: LicenseProvenance | null; // null for models registered before the platform
}

/** POST /api/v1/models/{id}/rename body: RenameBody (routes/library.rs:66), deny_unknown_fields.
 *  Admin. 1..=200 printable chars (trimmed). Response 200: ModelRecordWire (synchronous). */
export interface RenameBody {
  display_name: string;
}
/** POST /api/v1/models/{id}/clone body: CloneBody (routes/library.rs:84), deny_unknown_fields.
 *  Admin. 202 JobInfo kind "model_clone"; progress null, message "copying <id> to <new_id>";
 *  result: ModelRecordWire (copy always goes to the models directory). */
export interface CloneBody {
  new_id: string;
  display_name?: string | null;
}
/** POST /api/v1/models/{id}/move body: MoveBody (routes/library.rs:112), deny_unknown_fields.
 *  Admin. Path checked synchronously (403 if outside allowed dirs). 202 JobInfo kind
 *  "model_move" (model unloaded first); message "moving <id> to <dest>"; result:
 *  ModelRecordWire. */
export interface MoveBody {
  destination: string; // absolute server dir
}
/** POST /api/v1/models/{id}/export body: ExportBody (routes/library.rs:143), deny_unknown_fields.
 *  Admin. 202 JobInfo kind "model_export"; message "exporting <id> to <dest>"; result
 *  ExportResult. Output dir = <destination>/<id>/ (must not exist). format "safetensors" only
 *  for jng models (else job fails with invalid_input). */
export interface ExportBody {
  destination: string;
  format?: 'original' | 'safetensors' | null; // unknown value → 400 synchronously
}
/** model_export job result (routes/library.rs:174) */
export interface ExportResult {
  files: string[]; // absolute server paths of the top-level entries written, sorted
}

// =====================================================================================
// 5. Hardware: /api/v1/hardware/report, /api/v1/hardware/recommend
// =====================================================================================

/** GET /api/v1/hardware/report query: ReportParams (routes/library.rs:229),
 *  deny_unknown_fields. serde_urlencoded bools: only "true"/"false" ("1" → 400).
 *  Either measurement requires admin (403 otherwise). `disk` must be an absolute server dir
 *  inside the allowed dirs; writes + reads a 256 MiB temp file. bandwidth ≈ 1 s. */
export interface HardwareReportParams {
  bandwidth?: boolean;
  disk?: string;
}
/** nano-core GpuInfo (nano-core/src/resources.rs:68) */
export interface CoreGpuInfo {
  index: number;
  vendor: 'nvidia' | 'amd' | 'intel' | 'apple' | 'other';
  name: string;
  vram_total_bytes: number | null;
  vram_free_bytes: number | null;
  apis: ('cuda' | 'rocm' | 'vulkan' | 'metal' | 'sycl')[];
}
/** nano-core ResourceSnapshot (nano-core/src/resources.rs:8) */
export interface CoreResourceSnapshot {
  host_ram_total_bytes: number; // 0 = not detected
  ram_available_bytes: number;
  ram_limit_bytes: number | null;
  cpu_quota_cores: number | null;
  logical_cores: number;
  physical_cores: number; // 0 = not detected
  affinity_cores: number;
  load_avg_1m: number | null;
  cpu: { arch: string; model_name: string | null; features: string[] }; // CpuInfo resources.rs:58
  gpus: CoreGpuInfo[];
}
/** nano-resources ResourceReport (nano-resources/src/lib.rs:101) */
export interface ResourceReport {
  snapshot: CoreResourceSnapshot;
  os: {
    os: string;
    arch: string;
    kernel: string | null;
    distro: string | null;
    wsl: boolean;
    container: string | null;
  }; // OsInfo lib.rs:115
  cgroup: {
    version: number; // 1 | 2
    path: string;
    memory_max_bytes: number | null;
    memory_current_bytes: number | null;
    memory_peak_bytes: number | null;
    cpu_quota_cores: number | null;
    cpu_usage_usec: number | null;
    cpuset_cpus_effective: string | null;
  } | null; // CgroupInfo lib.rs:132
  topology: { affinity: number[]; smt_in_affinity: boolean; method: string }; // Topology lib.rs:150
  unknown: string[]; // snapshot fields holding placeholders — do not trust them
  notes: string[];
}
/** nano-resources CacheInfo (nano-resources/src/cpu_details.rs:66) */
export interface CacheInfo {
  level: number;
  kind: 'data' | 'instruction' | 'unified'; // CacheKind cpu_details.rs:56
  size_bytes: number; // one instance
  instances: number | null;
  shared_by_cpus: number | null;
  line_bytes: number | null;
}
/** nano-resources CpuDetails (nano-resources/src/cpu_details.rs:164). NB: there is no
 *  IsaSummary in the report (it is only used internally by recommend). */
export interface CpuDetails {
  vendor: string | null;
  vendor_id: string | null;
  model_name: string | null;
  architecture: string;
  physical_cores: number;
  logical_threads: number;
  sockets: number | null;
  frequency: {
    base_mhz: number | null;
    base_source: string | null;
    max_mhz: number | null;
    max_source: string | null;
    current_mhz: number | null;
    current_source: string | null;
  }; // CpuFrequency cpu_details.rs:88
  caches: CacheInfo[];
  cache_source: string; // sysfs | sysctl | cim | unavailable
  isa: string[]; // names from ISA_FLAGS
  isa_source: string;
  isa_undetectable: string[]; // unknown, not absent
}
/** nano-resources NumaInfo / NumaNode (nano-resources/src/numa.rs:25, :14) */
export interface NumaInfo {
  nodes: {
    id: number;
    cpus: number[];
    mem_total_bytes: number | null;
    mem_free_bytes: number | null;
    distances: number[];
  }[];
  source: string; // sysfs | unavailable
}
/** nano-resources KernelResult (nano-resources/src/membw.rs:64) */
export interface KernelResult {
  best_gbps: number; // 10^9 B/s
  median_gbps: number;
  repetitions: number;
  bytes_per_repetition: number;
}
/** nano-resources BandwidthMeasurement (nano-resources/src/membw.rs:75) — MEASURED */
export interface BandwidthMeasurement {
  kind: 'measured';
  method: string;
  read: KernelResult;
  copy: KernelResult;
  triad: KernelResult;
  threads: number;
  working_set_bytes: number;
  elements_per_array_per_thread: number;
  duration_ms: number;
  optimized_build: boolean; // false → numbers far below reality (debug build)
  load_avg_1m_before: number | null;
  noisy: boolean; // loadavg ≥ 0.5 before the run
  notes: string[];
}
/** nano-resources MemoryReport (nano-resources/src/hardware.rs:32) */
export interface MemoryReport {
  total_bytes: number | null;
  available_bytes: number | null;
  effective_bytes: number | null; // min(host RAM, cgroup limit)
  source: string;
  bandwidth: BandwidthMeasurement | null; // only with ?bandwidth=true
}
/** nano-resources StorageKind (nano-resources/src/storage.rs:30), snake_case */
export type StorageKind = 'nvme' | 'ssd' | 'hdd' | 'network' | 'virtual' | 'memory' | 'unknown';
/** nano-resources Volume (nano-resources/src/storage.rs:59) */
export interface Volume {
  mount_point: string;
  source: string; // /dev/nvme0n1p2, server:/export, C:\
  fs_type: string;
  kind: StorageKind;
  device: string | null;
  model: string | null;
  rotational: boolean | null;
  removable: boolean | null;
  read_only: boolean;
  total_bytes: number | null;
  free_bytes: number | null; // f_bavail (unprivileged)
  note: string | null;
}
/** nano-resources ReadSpeedMeasurement (nano-resources/src/storage.rs:514) — MEASURED */
export interface ReadSpeedMeasurement {
  kind: 'measured';
  dir: string;
  file_bytes: number;
  block_bytes: number;
  write_mb_per_s: number; // 10^6 B/s, incl. fsync
  read_mb_per_s: number;
  write_ms: number;
  read_ms: number;
  cache: 'cold' | 'probably_cold' | 'cached_approximate'; // CacheHandling storage.rs:502
  label: string; // "cold" | "probably cold" | "cached/approximate"
  method: string;
  notes: string[];
}
/** nano-resources NpuInfo (nano-resources/src/accel.rs:17) */
export interface NpuInfo {
  name: string;
  vendor: string | null;
  driver: string | null;
  device: string | null;
  pci_id: string | null;
  usable_by_nano: boolean; // always false today
}
/** nano-resources HardwareReport (nano-resources/src/hardware.rs:52), schema_version 1
 *  (HARDWARE_REPORT_SCHEMA hardware.rs:20). Field names: volumes are `storage`, GPUs/NPUs are
 *  under `accelerators`, bandwidth under `memory.bandwidth`, disk under `storage_read_test`. */
export interface HardwareReportV1 {
  schema_version: 1;
  generated_unix_ms: number;
  resources: ResourceReport;
  cpu: CpuDetails;
  numa: NumaInfo;
  memory: MemoryReport;
  storage: Volume[];
  storage_read_test: ReadSpeedMeasurement | null; // only with ?disk=
  accelerators: {
    gpus: CoreGpuInfo[]; // same as resources.snapshot.gpus (detected ≠ supported)
    npus: NpuInfo[];
    npu_detection: 'detected' | 'not_detected' | 'not_implemented'; // NpuDetection accel.rs:32
  }; // Accelerators hardware.rs:44
  notes: string[]; // detection notes and failed measurements (not errors)
}

/** GET /api/v1/hardware/recommend query: RecommendParams (routes/library.rs:257),
 *  deny_unknown_fields. Not admin. `model` = REGISTERED model id only. */
export interface RecommendParams {
  model: string;
  context?: number; // u32; default spec.context_length ?? 4096, min 256
}
/** nano-resources ModelRequirements (nano-resources/src/recommend.rs:80) as built by
 *  recommend_for (platform/ops.rs:738-744): params = spec.parameters ?? 0, active_params
 *  ALWAYS null, weight_bytes = spec.size_bytes ?? 0, kv_bytes_per_token = spec value ?? 0
 *  (0 → KV ignored, with a note), max_context as above. These are INPUTS, not estimates. */
export interface ModelRequirements {
  params: number;
  active_params: number | null;
  weight_bytes: number;
  kv_bytes_per_token: number;
  max_context: number;
}
/** nano-resources Fit (nano-resources/src/recommend.rs:190) */
export type Fit = 'in_ram' | 'offload' | 'cannot_run' | 'unknown';
/** nano-resources Precision (recommend.rs:203) / KernelSupport (:224) / OptimizationProfile (:245) */
export type Precision = 'bf16' | 'int8' | 'int4';
export type KernelSupport = 'native' | 'simd' | 'scalar';
export type OptimizationProfile =
  'maximum_quality' | 'balanced' | 'maximum_compression' | 'maximum_performance';
/** nano-resources PrecisionOption (recommend.rs:253) — ESTIMATE (assumes convertible originals) */
export interface PrecisionOption {
  precision: Precision;
  weight_bytes: number;
  fit: Fit;
  kernel_support: KernelSupport;
  decode_tps_upper_bound: number | null; // estimate; null without a bandwidth figure
}
/** nano-resources Estimate (recommend.rs:264) */
export interface Estimate {
  value: number;
  unit: string; // "tokens/s"
  kind: 'estimate';
  basis: string; // human explanation of the formula
}
/** nano-resources MemoryEstimate (recommend.rs:279) — ESTIMATE */
export interface MemoryEstimate {
  weights_bytes: number;
  kv_bytes: number;
  buffer_bytes: number;
  total_bytes: number;
  budget_bytes: number; // min(effective RAM − OS reserve, available)
  usable_bytes: number; // budget after 10 % margin
}
/** nano-resources Recommendation (recommend.rs:296). Everything here is computed/estimated
 *  from detection; nothing is measured by this endpoint. */
export interface Recommendation {
  fit: Fit;
  fit_reason: string;
  offload_warning: string | null;
  fit_reason_code?: string; // fit.* (api/reasons); absent on older servers
  fit_reason_params?: Record<string, string>;
  offload_warning_code?: string; // offload.*
  offload_warning_params?: Record<string, string>;
  threads: number;
  threads_reason: string;
  context: number; // capped at 8192 by default options
  max_context_that_fits: number;
  parallel_requests: number;
  precision: Precision;
  precision_options: PrecisionOption[];
  profile: OptimizationProfile;
  profile_reason: string;
  memory: MemoryEstimate;
  /** !!! recommend_for always calls hardware_report(false, None) (ops.rs:745): no bandwidth is
   *  ever measured here, so for fit "in_ram" both decode estimates are null (note added). Only
   *  "offload" yields an estimate (from ASSUMED storage speed). */
  decode_tps_upper_bound: Estimate | null;
  decode_tps_at_full_context: Estimate | null;
  notes: string[];
}
/** GET /api/v1/hardware/recommend response: recommend_for (platform/ops.rs:755-761). */
export interface RecommendResponse {
  model: string;
  format: ModelFormat;
  requirements: ModelRequirements;
  recommendation: Recommendation;
  /** e.g. "safetensors models run on nano-runtime (pending); figures are for memory only",
   *  "KV cache size unknown (no config); context estimate ignores it" */
  notes: string[];
}

// =====================================================================================
// 6. Genome (.jng): /api/v1/genome/*
// =====================================================================================

/** nano-tensor DType (nano-tensor/src/dtype.rs:8): NO rename → PascalCase-ish variant names */
export type DType = 'F64' | 'F32' | 'F16' | 'BF16' | 'I64' | 'I32' | 'I16' | 'I8' | 'U8' | 'Bool';
/** codec summary json! (platform/ops.rs:235-238), BTreeMap order by codec name.
 *  Codec names stored in tensors: raw, lossless-bf16, lossless-f16, rtn, hadamard-rtn (convert
 *  produces only these); other writers: spectral, vq, pq, rvq, aq, lowrank, sparse, ... */
export interface JngCodecSummary {
  codec: string;
  tensors: number;
  params: number; // Σ numel
  stored_bytes: number;
  bits_per_param: number; // stored_bytes*8/params (0 if params = 0)
}
/** nano-jng SectionMeta (nano-jng/src/reader.rs:48) */
export interface JngSection {
  kind: number; // SectionKind transparent u32 (format.rs:48)
  /** format.rs:80-96: model_manifest(1) architecture(2) source_references(3)
   *  license_manifest(4) license_text(5) tokenizer(6) precision_map(7) hardware_profiles(8)
   *  runtime_config(9) benchmark_results(10) optimization_history(11) model_card(12)
   *  signature(13), else `unknown_<n>` */
  kind_name: string;
  name: string | null; // NOT skipped
  required: boolean;
  known: boolean;
  bytes: number;
}
/** nano-jng TensorMeta (nano-jng/src/reader.rs:28) */
export interface JngTensor {
  name: string;
  codec: string;
  params: unknown; // codec parameters JSON
  shape: number[];
  source_dtype: DType | null;
  payload_bytes: number; // incl. nested corrections
  stored_bytes: number;
  effective_bits: number; // stored_bytes*8/numel (no shared dicts)
  corrections: number;
  shared_refs: string[];
}
/** GET /api/v1/genome/inspect/{model} (platform/ops.rs:243-259). Not admin. 400 if the model is
 *  not jng. */
export interface GenomeInspect {
  model: string;
  path: string | null; // ModelRecord.path (first volume) — not in openapi schema
  version: string; // "major.minor"
  set_uuid: string; // hex
  set_digest: string; // hex sha256 recorded (not verified here)
  writer: string;
  volumes: string[]; // absolute server paths
  total_bytes: number;
  tensor_count: number;
  logical_params: number;
  effective_bits_per_param: number; // total_bytes*8/logical_params (TD-048)
  codecs: JngCodecSummary[];
  sections: JngSection[];
  tensors: JngTensor[]; // first 4096 (INSPECT_MAX_TENSORS ops.rs:218)
  tensors_truncated: boolean;
}

/** POST /api/v1/genome/verify/{model} → 202 JobInfo kind "genome_verify" (NOT admin).
 *  progress stays null; message "verifying <id>". Result (platform/ops.rs:264-280): */
export type GenomeVerifyResult =
  | { model: string; format: 'jng'; ok: boolean; report: JngVerifyReport }
  | { model: string; format: ModelFormat; ok: true }
  | { model: string; format: ModelFormat; ok: false; error: string }; // registered sha256 mismatch
/** nano-jng VerifyReport (nano-jng/src/reader.rs:69) / Damage (:60) */
export interface JngVerifyReport {
  bytes_read: number;
  blobs_checked: number;
  digest_ok: boolean;
  damaged: { item: string; message: string }[]; // item: "tensor <n>", "tensor <n> correction 1", "section …", "shared <id>", "set digest"
}

/** platform CodecPolicy (nano-api/src/platform/ops.rs:286): internally tagged "policy",
 *  rename_all KEBAB-case, deny_unknown_fields.
 *  Validation (ops.rs:323-338): bits 2..=8 (u8); group ≤ 65536, 0 = per row, default 128;
 *  search ≤ 64, default 0 (= plain RTN); symmetric default false.
 *  Matrices (rank ≥ 2) get the codec; vectors (norms/biases) stay raw in their dtype.
 *  raw-bf16 converts every float tensor to bf16 (counts as lossy). lossless: bf16/f16 packed
 *  losslessly, f32 raw. Lossy policies (raw-bf16, rtn, hadamard-rtn) are license operation
 *  "quantize"; lossless is "local_use". */
export type CodecPolicy =
  | { policy: 'raw-bf16' }
  | { policy: 'lossless' }
  | { policy: 'rtn'; bits: number; group?: number; symmetric?: boolean; search?: number }
  | { policy: 'hadamard-rtn'; bits: number; group?: number; symmetric?: boolean; search?: number };
/** POST /api/v1/genome/convert body: ConvertRequest (platform/ops.rs:411). NOT
 *  deny_unknown_fields (unknown keys ignored; CodecPolicy itself is strict). Admin.
 *  Preflight is synchronous (400 for non-safetensors source / bad codec / name taken /
 *  <dest>/<name> exists; 403 path; 409/403 license) then 202 JobInfo kind "genome_convert". */
export interface GenomeConvertBody {
  model: string; // registered safetensors model
  codec: CodecPolicy;
  name: string; // new model id = directory name (plain name, ≤128, no leading '.')
  display_name?: string | null;
  destination?: string | null; // default models dir; output <destination>/<name>/<name>.jng
  accept_license?: boolean;
  commercial?: boolean;
}
// genome_convert job progress (ops.rs:365-389 + genome.rs:67): no stages. progress =
// (float elements encoded so far / all float elements) after each tensor, message
// "encoded <tensor name>"; no message before the first tensor; nothing after the last one
// (staging rename + registration happen silently). Cancellation checked between tensors.
// Result: ModelRecordWire of the new model (format "jng", install "derived").
export type GenomeConvertResult = ModelRecordWire;

/** Optimization profiles of nano-pipeline (`docs/platform/nano-pipeline.md` §2). */
export type OptimizeProfile =
  | 'lossless'
  | 'maximum-quality'
  | 'balanced'
  | 'maximum-performance'
  | 'maximum-compression'
  | 'auto'
  | 'custom';
export type OptimizeEmbeddings = 'lossless' | 'int8' | 'int4';
/** `custom` targets: required iff profile == "custom", forbidden otherwise. */
export interface OptimizeCustomTargets {
  target_bits: number; // body bits per weight (true stored size), 2.0..=16.0
  max_kl: number;
  max_ppl_ratio: number;
  min_top1?: number; // default 0
  native_only?: boolean; // only int4/int8 kernel-executable encodings, default false
  embeddings?: OptimizeEmbeddings; // default int8
}
/** POST /api/v1/genome/optimize body. Admin; license gate over `quantize`, `modify_weights`,
 *  `create_derivative` (409 license_confirmation_required / 403 with `license`, like convert).
 *  400 invalid_input names the expected default text paths when they are missing.
 *  → 202 JobInfo kind "genome_optimize". */
export interface GenomeOptimizeBody {
  model: string; // registered safetensors model
  profile: OptimizeProfile;
  custom?: OptimizeCustomTargets;
  /** Server paths inside the allowed dirs; defaults
   *  `<data_dir>/optimize/texts/{calibration,evaluation}.txt`; must differ. */
  calibration?: string | null;
  evaluation?: string | null;
  calibration_tokens?: number; // 512..=65536, default 8192
  evaluation_tokens?: number; // 512..=65536, default 8192
  name?: string; // default "<model>-<profile>"
  display_name?: string | null;
  destination?: string | null; // server dir inside the allowed dirs
  accept_license?: boolean;
  commercial?: boolean;
}

/** Stage names of a `genome_optimize` job, in order (`JobStage.name`). */
export const OPTIMIZE_STAGES = [
  'license',
  'analyze',
  'statistics',
  'baseline',
  'calibrate',
  'candidates',
  'sensitivity',
  'allocate',
  'encode',
  'quality_guard',
  'report',
] as const;
export type OptimizeStage = (typeof OPTIMIZE_STAGES)[number];

export interface OptimizeThresholds {
  max_kl: number;
  max_ppl_ratio: number;
  min_top1: number;
}
/** Quality of a candidate against the source model on the held-out text. */
export interface OptimizeQuality {
  tokens_scored: number;
  ppl: number;
  ppl_ref: number;
  ppl_ratio: number;
  mean_kl: number;
  top1_agreement: number;
  top1_accuracy: number;
  seconds: number;
}
/** Quality of the source model itself (baseline). */
export interface OptimizeBaseline {
  ppl: number;
  top1_accuracy: number;
  tokens_scored: number;
  [k: string]: unknown;
}
export interface OptimizeAttempt {
  iteration: number;
  method: string;
  body_bits: number;
  file_bytes: number;
  quality: OptimizeQuality;
  passed: boolean;
  failures: string[]; // English server text, e.g. "mean KL 0.21 > 0.15"
  changed?: unknown[];
}
export interface OptimizeGuard {
  thresholds: OptimizeThresholds;
  kept: number | null; // index into attempts of the kept model
  attempts: OptimizeAttempt[];
}
export interface OptimizeRuntime {
  native_tensors: number;
  decoded_tensors: number;
  runtime_weight_bytes: number;
  formats: Record<string, number>;
}
export interface OptimizeSpeed {
  decode_tokens_per_second: number;
  prefill_tokens_per_second: number;
  ttft_seconds: number;
  weight_bytes: number;
  [k: string]: unknown;
}
export interface OptimizeStageTiming {
  stage: string;
  seconds: number;
  cpu_seconds: number | null;
  resumed: boolean;
}
export interface OptimizeTargets {
  profile: string;
  resolved_from: string | null; // why `auto` chose this profile (English server text)
  body_bits: number | null;
  native_only: boolean;
  embeddings: string;
  thresholds: OptimizeThresholds;
  max_repairs: number;
  families: unknown[];
}
/** The optimization report (§27), embedded in the job result. Fields not listed here
 *  (hardware, data, statistics, tensors) are kept but not typed. */
export interface OptimizeReport {
  status: string; // "passed" | "failed-quality-guard"
  targets: OptimizeTargets;
  source: {
    dir: string;
    architecture: string;
    bytes: number;
    total_params: number;
    [k: string]: unknown;
  };
  quality_before: OptimizeBaseline | null;
  quality_after: OptimizeQuality | null;
  guard: OptimizeGuard;
  predicted_kl: number | null;
  output_bytes: number | null; // the kept file (or the last attempt's when failed)
  effective_bits_file: number | null; // all file bytes × 8 / all params
  body_bits: number | null;
  runtime: OptimizeRuntime | null;
  speed_before: OptimizeSpeed | null;
  speed_after: OptimizeSpeed | null;
  stages: OptimizeStageTiming[];
  optimization_seconds: number;
  [k: string]: unknown;
}
/** Result of a succeeded `genome_optimize` job. `passed: false` — the Quality Guard rejected
 *  every attempt: nothing was registered and `model` is null. */
export interface GenomeOptimizeResult {
  passed: boolean;
  status: string; // "passed" | "failed-quality-guard"
  model: ModelRecordWire | null;
  report_json: string; // server path
  report_md: string; // server path
  report: OptimizeReport;
}

// =====================================================================================
// 7. Fusion: /api/v1/fusion/*
// =====================================================================================

/** POST /api/v1/fusion/analyze body: AnalyzeBody (routes/genome.rs:76), deny_unknown_fields.
 *  Not admin. models: 2..=8 registered SAFETENSORS models. `base` must be ONE OF `models`
 *  (it becomes CompatibilityReport.base = its index) — unlike merge. */
export interface FusionAnalyzeBody {
  models: string[];
  base?: string | null;
  similarity?: boolean | null; // default true (reads a bounded sample, ≤ 65536 elements/tensor)
}
/** nano-fusion MethodKind (nano-fusion/src/analysis.rs:32), snake_case. "dare_ties" is a
 *  report value only; as a merge input it is {method:"dare", ties:true}. Methods needing a
 *  base: task_arithmetic, ties, dare, dare_ties (NEED_BASE analysis.rs:62). */
export type MethodKind =
  'linear' | 'slerp' | 'task_arithmetic' | 'ties' | 'dare' | 'dare_ties' | 'passthrough';
/** nano-fusion ModelSummary (nano-fusion/src/analysis.rs:97) */
export interface FusionModelSummary {
  name: string; // the model DIRECTORY's file name (nano-fusion/src/model.rs:55), not the registry id
  dir: string; // server path
  architecture: string | null;
  model_type: string | null;
  tensors: number;
  float_params: number;
  dtypes: string[];
  tokenizer_vocab: number | null;
  declared_base_model: string[];
  name_or_path: string | null;
  license: string | null;
}
/** nano-fusion DimCheck (analysis.rs:113). keys (analysis.rs:335-344): hidden_size,
 *  num_hidden_layers, num_attention_heads, num_key_value_heads, head_dim, intermediate_size,
 *  vocab_size, num_experts */
export interface DimCheck {
  key: string;
  values: (number | null)[]; // one per model
  equal: boolean;
}
/** nano-fusion TensorSetCheck (analysis.rs:126) / ShapeMismatch (:120) */
export interface TensorSetCheck {
  common: number;
  missing_vs_first: number[];
  extra_vs_first: number[];
  differing_names: string[]; // sample
  shape_mismatches: { name: string; shapes: (number[] | null)[] }[];
  shape_mismatch_count: number;
  layer_patterns_match: boolean;
  identical: boolean;
}
/** nano-fusion TokenizerCompat (nano-fusion/src/tokenizer.rs:47) */
export type TokenizerCompat =
  'identical' | 'same_vocab_different_specials' | 'incompatible' | 'unverifiable';
/** nano-fusion TokenizerPair (analysis.rs:143) — indices into `models` */
export interface TokenizerPair {
  a: number;
  b: number;
  compat: TokenizerCompat;
}
/** nano-fusion Family (nano-fusion/src/names.rs:51) */
export type TensorFamily = 'embedding' | 'attention' | 'mlp' | 'norm' | 'head' | 'other';
/** nano-fusion TensorSimilarity (analysis.rs:150) */
export interface TensorSimilarity {
  name: string;
  family: TensorFamily;
  layer: number | null;
  compared: number;
  sampled: boolean;
  cosine: number | null;
  rel_distance: number | null;
}
/** nano-fusion Relation (analysis.rs:164) */
export type Relation = 'same_base' | 'distant' | 'unrelated' | 'unknown';
/** nano-fusion PairSimilarity (analysis.rs:177) — measured from a SAMPLE of elements */
export interface PairSimilarity {
  a: number; // reference: base when given, else model 0
  b: number;
  tensors_compared: number;
  elements_compared: number;
  weighted_cosine: number | null;
  weighted_rel_distance: number | null;
  mean_cosine: number | null;
  median_cosine: number | null;
  min_cosine: number | null;
  min_cosine_tensor: string | null;
  median_rel_distance: number | null;
  max_rel_distance: number | null;
  by_family: Record<string, number>; // family → weighted cosine
  relation: Relation;
  per_tensor: TensorSimilarity[]; // ALWAYS [] via the API (keep_per_tensor: false, ops.rs:564)
}
/** nano-fusion LineageReport (analysis.rs:209) / DeclaredLink (:199) */
export interface LineageReport {
  declared: { model: number; declared: string; matches_input: number | null }[];
  pairs: PairSimilarity[];
  measured: boolean; // false when similarity: false
}
/** nano-fusion Issue (analysis.rs:217). Codes (analysis.rs): blockers — dimension_mismatch,
 *  architecture_mismatch, layer_structure_mismatch, tensor_set_mismatch,
 *  tokenizer_incompatible, unrelated_weights, no_base, slerp_needs_two; warnings —
 *  architecture_unknown, lineage_unmeasured, distant_weights, lineage_contradiction,
 *  special_token_ids_differ, tokenizer_specials_differ, tokenizer_unverifiable,
 *  mixed_dtypes, passthrough_unrelated. */
export interface FusionIssue {
  code: string;
  message: string;
  blocks?: MethodKind[]; // skip_serializing_if empty (always absent on warnings)
  params?: Record<string, string>; // values for the code's template (api/reasons)
}
/** nano-fusion Suggestion (analysis.rs:228): internally tagged "kind", snake_case */
export type FusionSuggestion = (
  | {
      kind: 'knowledge_distillation';
      teacher: number;
      student: number;
      mode: 'logit' | 'sequence_level';
      reason: string;
    }
  | { kind: 'mixture_of_experts'; reason: string }
  | { kind: 'layer_stacking'; reason: string }
  | { kind: 'not_possible'; reason: string }
) & {
  reason_code?: string; // suggestion.* (api/reasons); absent on older servers
  reason_params?: Record<string, string>;
};
/** nano-fusion CompatibilityReport (nano-fusion/src/analysis.rs:251) */
export interface FusionCompatibilityReport {
  models: FusionModelSummary[];
  base: number | null; // index into models
  architecture_equal: boolean;
  dims: DimCheck[];
  tensors: TensorSetCheck;
  tokenizers: TokenizerPair[];
  lineage: LineageReport;
  compatible_methods: MethodKind[];
  blockers: FusionIssue[];
  warnings: FusionIssue[];
  suggestions: FusionSuggestion[];
}

/** nano-fusion ParamValue (nano-fusion/src/schedule.rs:23): untagged: a constant, or a
 *  gradient = piecewise-linear values over relative layer position (non-empty). */
export type ParamValue = number | number[];
/** nano-fusion TensorFilter (schedule.rs:56) — all given conditions must hold */
export interface TensorFilter {
  family?: TensorFamily;
  name_contains?: string;
  layers?: [number, number]; // [start, end)
}
/** nano-fusion Scheduled (schedule.rs:99). INPUT accepts (ScheduledRepr, schedule.rs:107,
 *  untagged): a bare number, a bare gradient array, or {value, overrides?}. OUTPUT (e.g.
 *  provenance params_json.method) is always the object form {value, overrides?}. */
export type ScheduledInput =
  ParamValue | { value: ParamValue; overrides?: { filter: TensorFilter; value: ParamValue }[] };
export interface ScheduledOutput {
  value: ParamValue;
  overrides?: { filter: TensorFilter; value: ParamValue }[]; // skip_serializing_if empty
}
/** nano-fusion MergeMethod (nano-fusion/src/merge.rs:69): internally tagged "method",
 *  snake_case. Per-input lists have exactly models.length entries (base excluded).
 *  Constraints (MergeSpec::validate merge.rs:167-241), n = models.length:
 *  - linear: n ≥ 2; weights each in [-100, 100]; normalize default TRUE; base must be absent.
 *  - slerp: n == 2; t in [0, 1] (models[0] at t=0, models[1] at t=1); base absent.
 *  - task_arithmetic: base REQUIRED; lambdas each in [-10, 10].
 *  - ties: base REQUIRED; weights in [0, 100]; density in [0, 1]; lambda in [-10, 10], default 1.
 *  - dare: base REQUIRED; weights in [0, 100]; drop in [0, 0.999]; lambda in [-10, 10],
 *    default 1; ties default false (true = DARE-TIES).
 *  - passthrough: base absent; ≥ 1 slice; each slice model < n and start < end (blocks
 *    [start,end)); non_layer_from < n, default 0 (source of embeddings/final norm/LM head).
 *  Every value incl. gradient points and overrides must be finite and in range. */
export type MergeMethodInput =
  | { method: 'linear'; weights: ScheduledInput[]; normalize?: boolean }
  | { method: 'slerp'; t: ScheduledInput }
  | { method: 'task_arithmetic'; lambdas: ScheduledInput[] }
  | { method: 'ties'; weights: ScheduledInput[]; density: ScheduledInput; lambda?: ScheduledInput }
  | {
      method: 'dare';
      weights: ScheduledInput[];
      drop: ScheduledInput;
      lambda?: ScheduledInput;
      ties?: boolean;
    }
  | {
      method: 'passthrough';
      slices: { model: number; start: number; end: number }[];
      non_layer_from?: number;
    };
/** POST /api/v1/fusion/merge body: MergeRequest (platform/ops.rs:569). NOT
 *  deny_unknown_fields. Admin. models: 1..=8 registered safetensors models, merge order;
 *  `base` is a SEPARATE registered model (must not be counted in per-input lists).
 *  tokenizer_donor / output_dtype / max_shard_bytes of MergeSpec are NOT exposed (defaults:
 *  auto donor, reference dtype per tensor). License: operation "merge" then
 *  "create_derivative" over models + base. */
export interface FusionMergeBody {
  models: string[];
  base?: string | null;
  method: MergeMethodInput;
  seed?: number; // u64, default 0 (DARE randomness)
  name: string;
  display_name?: string | null;
  destination?: string | null; // default models dir; output <destination>/<name>/
  accept_license?: boolean;
  commercial?: boolean;
}
/** fusion_merge job (routes/genome.rs:110-116): progress 0.0 "merging <n> models" → (no
 *  intermediate progress; nano-fusion has no hook) → 1.0 "registered". Cancel is honoured only
 *  before/after the merge pass. Result: */
export interface FusionMergeResult {
  model: ModelRecordWire; // new model, format "safetensors", install "derived"
  merge: {
    method: MethodKind; // MergeOutcome.method
    validation: FusionValidationReport;
    files: { name: string; bytes: number; sha256: string }[]; // FileHash provenance.rs:19
    timings: {
      open_ms: number;
      analysis_ms: number;
      merge_ms: number;
      validate_ms: number;
      hash_ms: number;
      total_ms: number;
    }; // MergeTimings merge.rs:270
    license: Combined; // the "merge" verdict
  }; // json! at platform/ops.rs:706-712
}
/** nano-fusion ValidationReport (nano-fusion/src/validate.rs:47) */
export interface FusionValidationReport {
  ok: boolean;
  tensors_checked: number;
  nonfinite_tensors: string[];
  norm_mismatches: string[];
  missing_tensors: string[];
  unexpected_tensors: string[];
  suspicious_norms: { name: string; out_norm: number; min_input: number; max_input: number }[]; // warnings only
  config_ok: boolean;
  layer_count_ok: boolean;
  tokenizer_present: boolean;
  errors: string[];
}
