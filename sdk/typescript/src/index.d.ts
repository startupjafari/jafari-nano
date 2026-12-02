// Types for the Jafari Nano API client, written from docs/api/openapi.json (v1.0.0).
// Large documents the client does not interpret are typed loosely (`Record<string, unknown>`).

export declare const REQUEST_ID_HEADER: "x-request-id";

export type ErrorCode =
  | "invalid_input" | "not_applicable" | "not_found" | "resource_exhausted" | "timeout" | "cancelled"
  | "unsupported" | "backend_error" | "integrity_failed" | "permission_denied" | "rate_limited"
  | "not_ready" | "io_error" | "internal"
  // client-side
  | "connect" | "decode" | "config" | `http_${number}`;

export declare class NanoError extends Error {
  readonly code: ErrorCode | string;
  readonly status: number | null;
  readonly retryable: boolean;
  readonly requestId: string | null;
  readonly retryAfterSecs: number | null;
}

export declare class SSEParser {
  push(text: string): string[];
}

export interface Health { status: "ok"; version: string; uptime_secs: number }
export interface Ready {
  ready: boolean;
  status: "ready" | "not_ready" | "shutting_down";
  capabilities: { chat: boolean; router: boolean; local_inference: boolean; embeddings: boolean; auth_required: boolean };
  notes: string[];
}

export type JobState = "queued" | "running" | "succeeded" | "failed" | "cancelled";
export interface ErrorBody { code: string; message: string; retryable: boolean }
export interface Job {
  id: string;
  kind: "benchmark_run" | "knowledge_ingest" | "model_add" | "model_load" | string;
  state: JobState;
  progress: number | null;
  message: string | null;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  cancel_requested: boolean;
  result?: unknown;
  error: ErrorBody | null;
}

export interface AddModel {
  path: string;
  id?: string;
  mode?: "copy" | "hardlink" | "move" | "in_place";
  sha256?: string;
  display_name?: string;
  tier?: "small" | "standard" | "deep";
}

export interface BenchRun { suite?: "micro"; filter?: string; rounds?: number; iters?: number; warmup_ms?: number; label?: string }
export interface AddDocument {
  collection?: string;
  source?: string;
  content?: string;
  content_base64?: string;
  path?: string;
  replace?: boolean;
}

export type Mode = "fast" | "standard" | "deep";
export type RouteKind = "cache" | "algorithmic" | "specialist" | "retrieval" | "neural" | "hybrid";
export interface NanoExt {
  mode?: Mode;
  collections?: string[];
  session_id?: string;
  use_memory?: boolean;
  force_route?: RouteKind;
  allow_neural?: boolean;
  max_latency_ms?: number;
}

export interface ChatMessage {
  role: "system" | "developer" | "user" | "assistant";
  content: string | { type: "text"; text: string }[] | null;
}

export interface ChatRequest {
  /** `auto` = the router decides (needs the Nano Router); a registered id pins the model. */
  model?: string;
  messages: ChatMessage[];
  stream_options?: { include_usage: boolean };
  max_tokens?: number;
  max_completion_tokens?: number;
  /** Accepted, not applied (reported in `nano.ignored_params`). */
  temperature?: number;
  top_p?: number;
  stop?: string | string[];
  seed?: number;
  user?: string;
  nano?: NanoExt;
}

export interface Usage { prompt_tokens: number; completion_tokens: number; total_tokens: number }
export interface NanoResult {
  request_id: string;
  provenance: {
    route: RouteKind;
    executor: string;
    model: string | null;
    cache_layer: string | null;
    decision: Record<string, unknown> | null;
    escalations: { from: string; to: string; reason: string }[];
    degraded: boolean;
  };
  stats: {
    total_ms: number;
    ttft_ms: number | null;
    queue_ms: number;
    cpu_ms: number | null;
    prompt_tokens: number;
    completion_tokens: number;
    decode_tokens_per_s: number | null;
  };
  citations: Record<string, unknown>[];
  output_type: "text" | "json" | "chunks";
  ignored_params: string[];
  final_output?: string;
}

export interface ChatCompletion {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: { index: number; message: { role: string; content: string }; finish_reason: "stop" | "length" }[];
  usage: Usage;
  nano: NanoResult;
}

export interface ChatCompletionChunk {
  id: string;
  object: "chat.completion.chunk";
  created: number;
  model: string;
  choices: { index: number; delta: { role?: string; content?: string }; finish_reason: "stop" | "length" | null }[];
  usage?: Usage;
  nano?: NanoResult;
}

export interface CompletionRequest {
  model?: string;
  prompt: string | [string];
  stream_options?: { include_usage: boolean };
  max_tokens?: number;
  nano?: NanoExt;
}

export interface Completion {
  id: string;
  object: "text_completion";
  created: number;
  model: string;
  choices: { index: number; text: string; finish_reason: string | null }[];
  usage?: Usage;
  nano?: NanoResult;
}

export interface EmbeddingsResponse {
  object: "list";
  data: { object: "embedding"; index: number; embedding: number[] | string }[];
  model: string;
  usage: { prompt_tokens: number; total_tokens: number };
}

export interface CallOptions { requestId?: string; signal?: AbortSignal }

export declare class NanoClient {
  constructor(baseUrl?: string, opts?: { apiKey?: string; timeoutMs?: number; fetch?: typeof fetch });
  readonly base: string;

  health(): Promise<Health>;
  ready(): Promise<Ready>;
  metrics(): Promise<string>;
  openapi(): Promise<Record<string, unknown>>;

  system(): Promise<Record<string, unknown>>;
  hardware(): Promise<Record<string, unknown>>;
  models(): Promise<{ models: Record<string, unknown>[] }>;
  model(id: string): Promise<Record<string, unknown>>;
  addModel(req: AddModel): Promise<Job>;
  removeModel(id: string, deleteFile?: boolean): Promise<{ removed: string; was_loaded: boolean }>;
  loadModel(id: string): Promise<Job>;
  unloadModel(id: string): Promise<{ unloaded: string }>;
  runtimes(): Promise<Record<string, unknown>>;
  runtimeStatus(): Promise<Record<string, unknown>>;
  routerStats(recent?: number): Promise<{ router: Record<string, unknown>; recent: DecisionRecord[] }>;
  stats(): Promise<Record<string, unknown>>;
  benchmarks(opts?: { limit?: number; full?: boolean }): Promise<{ results_dir: string; results: Record<string, unknown>[]; skipped: string[] }>;
  runBenchmark(req?: BenchRun): Promise<Job>;
  knowledge(opts?: { collection?: string; limit?: number }): Promise<Record<string, unknown>>;
  searchKnowledge(q: string, opts?: { k?: number; collection?: string; mode?: "bm25" | "dense" | "hybrid" }): Promise<{ hits: Record<string, unknown>[] } & Record<string, unknown>>;
  addDocument(req: AddDocument): Promise<Job>;
  uploadDocument(bytes: Uint8Array | ArrayBuffer, opts: { source: string; collection?: string; replace?: boolean }): Promise<Job>;
  cacheStats(): Promise<Record<string, unknown>>;
  memoryStats(): Promise<Record<string, unknown>>;
  memorySessions(): Promise<{ tenant: string; sessions: SessionInfo[] }>;
  memorySession(id: string): Promise<{ info: SessionInfo; summary: Record<string, unknown> | null; messages: { seq: number; role: string; content: string; tokens: number; created_ms: number }[] }>;
  deleteMemorySession(id: string): Promise<ClearReport>;
  memoryFacts(): Promise<{ tenant: string; facts: Record<string, unknown>[] }>;
  deleteMemoryFact(id: number): Promise<{ id: number; deleted: boolean }>;
  clearMemory(): Promise<ClearReport>;
  deleteDocument(id: string): Promise<Record<string, unknown>>;
  collections(): Promise<{ tenant: string; collections: { name: string; documents: number }[] }>;
  deleteCollection(name: string): Promise<{ collection: string; deleted_documents: number }>;
  keys(): Promise<{ require_auth: boolean; keys: KeyInfo[] }>;
  createKey(req: { name: string; tenant?: string; admin?: boolean }): Promise<{ key: string; info: KeyInfo }>;
  revokeKey(id: string): Promise<KeyInfo>;
  logs(tail?: number): Promise<{ file: string; file_bytes: number; lines: string[]; redaction: string }>;
  config(): Promise<{ file: string | null; config: Record<string, unknown>; sources: Record<string, { kind: string; detail?: unknown }>; redaction: string }>;
  optimizeRecommendations(opts?: { model?: string; workload?: "short" | "mixed" | "long" }): Promise<Record<string, unknown>>;
  jobs(opts?: { state?: JobState; limit?: number }): Promise<Job[]>;
  job(id: string): Promise<Job>;
  cancelJob(id: string): Promise<Job>;
  cancelRequest(requestId: string): Promise<{ id: string; cancelled: boolean }>;
  waitJob(id: string, opts?: { pollMs?: number; timeoutMs?: number | null }): Promise<Job>;

  openaiModels(): Promise<{ object: "list"; data: { id: string; object: "model"; created: number; owned_by: string; nano?: Record<string, unknown> }[] }>;
  embeddings(input: string | string[], opts?: { model?: string; encodingFormat?: "float" | "base64"; dimensions?: number }): Promise<EmbeddingsResponse>;
  chat(req: ChatRequest, opts?: CallOptions): Promise<ChatCompletion>;
  completions(req: CompletionRequest, opts?: CallOptions): Promise<Completion>;
  chatStream(req: ChatRequest, opts?: CallOptions): AsyncGenerator<ChatCompletionChunk, void, void>;
  completionsStream(req: CompletionRequest, opts?: CallOptions): AsyncGenerator<Completion, void, void>;
  chatText(req: ChatRequest, opts?: CallOptions): Promise<{ text: string; last: ChatCompletionChunk | null }>;
}

export interface DecisionRecord {
  seq: number; unix_ms: number; request_id: string; tenant: string; language: string; preview: string;
  class: string; route: string; confidence: number; complexity: number; decided_by: string; latency_us: number;
}
export interface SessionInfo { session: string; created_ms: number; last_active_ms: number; messages: number; tokens: number; has_summary: boolean }
export interface ClearReport { sessions: number; messages: number; facts: number; knowledge_refs: number }
export interface KeyInfo {
  id: string; prefix: string; name: string; tenant: string; admin: boolean;
  created_at: number; revoked_at: number | null; last_used_at: number | null;
}
