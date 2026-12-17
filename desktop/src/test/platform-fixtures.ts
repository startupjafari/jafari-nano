/**
 * Fixtures for the ТЗ-3 platform endpoints, shaped exactly like the daemon's serde output
 * (`src/api/platform.ts`). Tests and the e2e mock daemon only — never production code.
 */
import type {
  Combined,
  DownloadView,
  HubModelResponse,
  HubSearchPage,
  LicenseBlockBody,
} from '../api/platform';

export const licenseRequiresConfirmation: Combined = {
  operation: 'local_use',
  context: { commercial: false, will_distribute: false },
  matrix_version: '2026-12-01',
  verdict: {
    verdict: 'requires_confirmation',
    reasons: [
      { code: 'license.agreement', message: 'The Llama 3.2 Community License must be accepted.' },
    ],
    conditions: [
      { kind: 'acceptable_use_policy', url: 'https://llama.example/use-policy' },
      { kind: 'attribution', phrase: 'Built with Llama' },
    ],
  },
  inputs: [
    {
      label: 'meta-llama/Llama-3.2-1B',
      license: 'Llama 3.2 Community License',
      license_id: 'llama32',
      license_hash: 'hub:huggingface:meta-llama/Llama-3.2-1B@abc',
      verdict: {
        verdict: 'requires_confirmation',
        reasons: [
          {
            code: 'license.agreement',
            message: 'The Llama 3.2 Community License must be accepted.',
          },
        ],
        conditions: [{ kind: 'attribution', phrase: 'Built with Llama' }],
      },
    },
  ],
  conflicts: [],
};

export const licenseForbidden: Combined = {
  ...licenseRequiresConfirmation,
  operation: 'merge',
  verdict: {
    verdict: 'forbidden',
    reasons: [{ code: 'combination.share_alike_conflict', message: 'Share-alike terms conflict.' }],
  },
  conflicts: [{ code: 'combination.share_alike_conflict', message: 'Share-alike terms conflict.' }],
};

export const license409: LicenseBlockBody = {
  error: {
    code: 'license_confirmation_required',
    message: 'license requires confirmation for `local_use`',
    retryable: false,
    type: 'invalid_request_error',
    request_id: 'req-lic',
  },
  license: licenseRequiresConfirmation,
};

export const searchPage: HubSearchPage = {
  items: [
    {
      source: 'hugging_face',
      id: 'HuggingFaceTB/SmolLM2-135M',
      author: 'HuggingFaceTB',
      name: 'SmolLM2-135M',
      task: 'text-generation',
      tags: ['safetensors', 'llama'],
      formats: ['safetensors'],
      downloads: 123456,
      likes: 321,
      updated: '2026-10-01T10:00:00Z',
      license: 'apache-2.0',
      gate: null,
      private: false,
    },
  ],
  next_cursor: null,
};

export const hubModel: HubModelResponse = {
  details: {
    source: 'hugging_face',
    id: 'HuggingFaceTB/SmolLM2-135M',
    revision: 'main',
    sha: '0123456789abcdef0123456789abcdef01234567',
    name: 'SmolLM2-135M',
    author: 'HuggingFaceTB',
    description: 'A compact language model.',
    gate: 'open',
    private: false,
    license: 'apache-2.0',
    languages: ['en'],
    tags: ['safetensors'],
    task: 'text-generation',
    base_models: [],
    downloads: 123456,
    likes: 321,
    updated: '2026-10-01T10:00:00Z',
    files: [
      { path: 'model.safetensors', size: 269060552, sha256: 'aa'.repeat(32), lfs: true },
      { path: 'config.json', size: 704, sha256: null, lfs: false },
      { path: 'tokenizer.json', size: 2104556, sha256: null, lfs: false },
    ],
    config: null,
    params: { value: 134515008, source: 'counted' },
    param_dtypes: { BF16: 134515008 },
    gguf: null,
    web_url: null,
  },
  card: {
    source: 'hugging_face',
    id: 'HuggingFaceTB/SmolLM2-135M',
    name: 'SmolLM2-135M',
    author: 'HuggingFaceTB',
    description: 'A compact language model.',
    revision: 'main',
    sha: '0123456789abcdef0123456789abcdef01234567',
    web_url: null,
    architecture: 'LlamaForCausalLM',
    model_type: 'llama',
    params: { value: 134515008, source: 'counted' },
    active_params: null,
    formats: ['safetensors'],
    variants: [
      {
        id: 'safetensors:BF16',
        format: 'safetensors',
        quantization: 'BF16',
        nominal_bits: 16,
        bits_per_weight: 16.0,
        dir: '',
        files: ['model.safetensors'],
        total_bytes: 269060552,
        complete: true,
        float_weights: true,
      },
    ],
    repo_bytes: 271165812,
    license: 'apache-2.0',
    languages: ['en'],
    tags: ['safetensors'],
    task: 'text-generation',
    base_models: [],
    context_length: 8192,
    capabilities: ['text_generation'],
    gate: 'open',
    private: false,
    requires_auth: false,
    runnable_by: ['nano_runtime'],
    optimizable: true,
    merge_family: 'LlamaForCausalLM:h576:l30:v49152',
    kv_bytes_per_token_f16: 30720,
    has_tokenizer: true,
    has_config: true,
    downloads: 123456,
    likes: 321,
    updated: '2026-10-01T10:00:00Z',
  },
  license: {
    name: 'Apache 2.0',
    identification: {
      identification: { kind: 'known', license: 'apache2' },
      confidence: 'high',
      signals: [
        {
          source: 'tag',
          raw: 'apache-2.0',
          matched: { kind: 'license', license: 'apache2' },
          strength: 'high',
        },
      ],
    },
    local_use: { verdict: 'allowed' },
  },
};

export const downloadRunning: DownloadView = {
  id: 'dl-1',
  name: 'smollm2-135m',
  model_ref: null,
  dest_dir: '/srv/nano/models/smollm2-135m',
  priority: 0,
  state: 'running',
  error: null,
  created_at_ms: 1_765_000_000_000,
  updated_at_ms: 1_765_000_001_000,
  files: [
    {
      index: 0,
      url: 'https://hub.local/model.safetensors?…',
      rel_path: 'model.safetensors',
      expected_size: 1000,
      expected_sha256: null,
      total_size: 1000,
      bytes_done: 100,
      etag: null,
      last_modified: null,
      state: 'downloading',
      needs_auth: false,
      reused: false,
      sha256: null,
      error: null,
    },
  ],
  speed_bps: null,
  eta_secs: null,
  model_id: 'smollm2-135m',
  bytes_done: 100,
  total_bytes: 1000,
  registration: null,
};
