/**
 * Test fixtures shaped exactly like the daemon's responses (nano-api types). Used by
 * vitest screen tests and by the Playwright mock daemon (`e2e/mock-daemon.ts`) when no
 * real `jafari-nano serve` is available. Never imported by production code (enforced by
 * `src/architecture.test.ts`).
 */
import type {
  BenchList,
  CacheStats,
  HardwareReport,
  Health,
  Job,
  KnowledgeOverview,
  MemoryStats,
  ModelStatus,
  OpenApiDoc,
  Ready,
  RouterStats,
  RuntimeList,
  RuntimeStatus,
  SearchResults,
  SystemInfo,
} from '../api/types';

export const health: Health = { status: 'ok', version: '0.1.0', uptime_secs: 3725 };

export const readyFull: Ready = {
  ready: true,
  status: 'ready',
  capabilities: {
    chat: true,
    router: true,
    local_inference: true,
    embeddings: true,
    auth_required: false,
  },
  notes: [],
};

export const readyNoEngine: Ready = {
  ready: false,
  status: 'not_ready',
  capabilities: {
    chat: false,
    router: false,
    local_inference: false,
    embeddings: false,
    auth_required: false,
  },
  notes: ['engine not attached: no llama.cpp runtime installed'],
};

const limits = {
  ram_budget_mb: 6144,
  max_loaded_models: 1,
  max_parallel_inference: 1,
  max_context_tokens: 8192,
  queue_capacity: 16,
  max_neural_tier: 'standard' as const,
  runtime_cache_ram_mb: 512,
};

export const system: SystemInfo = {
  name: 'jafari-nano',
  version: '0.1.0',
  pid: 4242,
  started_at: 1_764_669_600,
  uptime_secs: 3725,
  platform: {
    os: 'linux',
    arch: 'x86_64',
    kernel: '6.18.0',
    distro: 'Ubuntu 24.04',
    wsl: false,
    container: null,
  },
  hardware_profile: 'B',
  resource_profile: 'balanced',
  limits,
  api: {
    bind: '127.0.0.1',
    port: 8690,
    auth_required: false,
    max_body_kb: 1024,
    rate_limit_per_minute: 600,
    max_concurrent_requests: 32,
    request_timeout_secs: 300,
  },
  data_dir: '/home/user/.local/share/jafari-nano',
  process: {
    elapsed_ms: 3_725_000,
    rss_bytes: 210 * 1024 * 1024,
    rss_peak_bytes: 260 * 1024 * 1024,
    cpu_time_us: 41_000_000,
    threads: 9,
    cgroup_memory_current_bytes: null,
    cgroup_memory_peak_bytes: null,
    cgroup_cpu_usage_us: null,
  },
  models_loaded: ['qwen3.5-2b-q4'],
  inference_queue_depth: 0,
  engine_attached: true,
  engine: 'nano-engine',
  local_backend: 'llama.cpp',
  runtime: 'b6500-cpu',
  runtime_note: null,
  jobs: { queued: 0, running: 0 },
  requests_in_flight: 0,
  http_requests_total: 128,
};

export const hardware: HardwareReport = {
  snapshot: {
    host_ram_total_bytes: 16 * 1024 ** 3,
    ram_available_bytes: 9 * 1024 ** 3,
    ram_limit_bytes: null,
    cpu_quota_cores: null,
    logical_cores: 8,
    physical_cores: 4,
    affinity_cores: 8,
    load_avg_1m: 0.42,
    cpu: {
      arch: 'x86_64',
      model_name: 'Test CPU 4C/8T',
      features: ['sse4_2', 'avx', 'avx2', 'fma'],
    },
    gpus: [],
  },
  os: system.platform,
  cgroup: null,
  topology: { affinity: [0, 1, 2, 3, 4, 5, 6, 7], smt_in_affinity: true, method: 'sysfs' },
  unknown: [],
  notes: [],
  usable_cores: 4,
  default_threads: 4,
  effective_ram_bytes: 16 * 1024 ** 3,
  hardware_profile: 'B',
};

export const models: ModelStatus[] = [
  {
    record: {
      spec: {
        id: 'qwen3.5-2b-q4',
        display_name: 'Qwen3.5 2B Q4_K_M',
        format: 'gguf',
        source: { kind: 'local', path: '/models/qwen3.5-2b-q4_k_m.gguf' },
        sha256: 'ab'.repeat(32),
        size_bytes: 1_400_000_000,
        architecture: 'qwen3',
        quantization: 'Q4_K_M',
        parameters: 2_000_000_000,
        context_length: 32768,
        n_layers: 28,
        tier: 'standard',
        capabilities: ['chat'],
        license: null,
      },
      state: { state: 'loaded' },
      path: '/home/user/.local/share/jafari-nano/models/qwen3.5-2b-q4_k_m.gguf',
      install: 'copied',
      license_accepted: true,
      last_error: null,
      added_at: 1_764_600_000,
      updated_at: 1_764_669_700,
    },
    state: { state: 'loaded' },
    loaded: null,
  },
];

export const runtimes: RuntimeList = {
  runtime_dir: '/home/user/.local/share/jafari-nano/runtimes',
  active: 'b6500-cpu',
  runtimes: [
    {
      id: 'b6500-cpu',
      dir: '/home/user/.local/share/jafari-nano/runtimes/b6500-cpu',
      server: 'llama-server',
      bench: 'llama-bench',
      version: '6500',
      build: 6500,
      commit: 'abcdef0',
      gpu_apis_built: [],
      devices: [],
      cpu_variants: ['x64'],
      probe_error: null,
    },
  ],
};

export const runtimeStatus: RuntimeStatus = {
  local_backend: 'llama.cpp',
  runtime: runtimes.runtimes[0] ?? null,
  note: null,
  stats: { spawns: 1, crashes: 0, restarts: 0, graceful_cancels: 0, cancel_kills: 0 },
  loaded: [],
  inference_queue_depth: 0,
  max_parallel_inference: 1,
  queue_capacity: 16,
};

export const knowledgeEmpty: KnowledgeOverview = {
  tenant: 'local',
  stats: {
    documents: 0,
    chunks: 0,
    raw_bytes: 0,
    text_bytes: 0,
    vectors: 0,
    index_bytes: 0,
    collections: [],
    embedder: null,
    dense_ready: false,
  },
  documents: [],
  total_documents: 0,
};

export const knowledge: KnowledgeOverview = {
  tenant: 'local',
  stats: {
    documents: 1,
    chunks: 12,
    raw_bytes: 48_000,
    text_bytes: 40_000,
    vectors: 0,
    index_bytes: 120_000,
    collections: [['docs', 1]],
    embedder: null,
    dense_ready: false,
  },
  documents: [
    {
      id: 'doc-1',
      tenant: 'local',
      collection: 'docs',
      source: 'architecture.md',
      doc_type: 'markdown',
      content_hash: 'cd'.repeat(32),
      raw_bytes: 48_000,
      text_bytes: 40_000,
      chunks: 12,
      title: 'Architecture',
      created_at: 1_764_660_000,
      updated_at: 1_764_660_000,
    },
  ],
  total_documents: 1,
};

export const searchResults: SearchResults = {
  hits: [
    {
      chunk_id: 3,
      ord: 2,
      document_id: 'doc-1',
      source: 'architecture.md',
      collection: 'docs',
      heading_path: 'Router',
      text: 'The router picks the cheapest route that can answer.',
      start: 100,
      end: 152,
      score: 7.25,
      bm25_rank: 1,
      dense_rank: null,
    },
  ],
  mode: 'bm25',
  reranked: false,
  bm25_ms: 0.8,
  dense_ms: 0,
  total_ms: 1.1,
};

export const memoryStats: MemoryStats = {
  enabled: true,
  sessions: 2,
  messages: 14,
  facts: 0,
  knowledge_refs: 0,
  bytes: 9_000,
  max_bytes: 64 * 1024 * 1024,
  appends: 14,
  truncated_messages: 0,
  trimmed_messages: 0,
  compressions: 0,
  llm_summaries: 0,
  context_builds: 7,
  sessions_expired: 0,
  facts_evicted: 0,
};

export const cacheStats: CacheStats = {
  engine: true,
  layers: [
    {
      layer: 'exact',
      enabled: true,
      hits: 3,
      misses: 9,
      hit_rate: 0.25,
      inserts: 9,
      evictions: 0,
      expirations: 0,
      rejections: 0,
      invalidations: 0,
      entries: 9,
      bytes: 18_000,
    },
  ],
};

export const routerStats: RouterStats = {
  decisions: 12,
  by_route: { algorithmic: 4, neural: 8 },
  by_class: { math: 4, general: 8 },
  by_stage: { detector: 4, classifier: 8 },
  by_detector: { arithmetic: 4 },
  escalations: 0,
  replans: 0,
  latency: { n: 12, p50_us: 42, p99_us: 95, max_us: 130 },
  history_len: 0,
  history_capacity: 256,
  classifier_id: 'nb-v1',
  classifier_bytes: 20_480,
};

export const benchList: BenchList = {
  results_dir: '/home/user/.local/share/jafari-nano/bench',
  results: [],
  skipped: [],
};

export const jobs: Job[] = [];

export const openapi: OpenApiDoc = {
  openapi: '3.1.0',
  info: { title: 'Jafari Nano API', version: '1.0.0' },
  paths: {
    '/health': { get: { summary: 'Liveness' } },
    '/api/v1/system': { get: { summary: 'Daemon status' } },
  },
};

export const metricsText = `# TYPE nano_http_requests_total counter
nano_http_requests_total{method="POST",route="/v1/chat/completions",status="200"} 5
nano_http_request_duration_seconds_sum{method="POST",route="/v1/chat/completions"} 0.9
nano_http_request_duration_seconds_count{method="POST",route="/v1/chat/completions"} 5
`;
