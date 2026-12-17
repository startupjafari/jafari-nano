/**
 * Fixtures for the Hardware report / recommendation and Model Fusion screens, shaped like
 * the daemon's responses (api/platform.ts types).
 */
import type {
  BandwidthMeasurement,
  Combined,
  FusionCompatibilityReport,
  FusionMergeResult,
  HardwareReportV1,
  LicenseEvaluation,
  RecommendResponse,
} from '../api/platform';
import type { Job, ModelStatus } from '../api/types';
import * as fx from './fixtures';

export const hardwareReport: HardwareReportV1 = {
  schema_version: 1,
  generated_unix_ms: 1_765_000_000_000,
  resources: {
    snapshot: fx.hardware.snapshot as HardwareReportV1['resources']['snapshot'],
    os: {
      os: 'linux',
      arch: 'x86_64',
      kernel: '6.8.0',
      distro: 'Ubuntu 24.04',
      wsl: false,
      container: null,
    },
    cgroup: null,
    topology: { affinity: [0, 1, 2, 3, 4, 5, 6, 7], smt_in_affinity: true, method: 'sysfs' },
    unknown: [],
    notes: [],
  },
  cpu: {
    vendor: 'AMD',
    vendor_id: 'AuthenticAMD',
    model_name: 'AMD Ryzen 7 5800H',
    architecture: 'x86_64',
    physical_cores: 4,
    logical_threads: 8,
    sockets: 1,
    frequency: {
      base_mhz: 3200,
      base_source: 'cpuinfo',
      max_mhz: 4400,
      max_source: 'cpufreq',
      current_mhz: null,
      current_source: null,
    },
    caches: [
      {
        level: 1,
        kind: 'data',
        size_bytes: 32 * 1024,
        instances: 4,
        shared_by_cpus: 2,
        line_bytes: 64,
      },
      {
        level: 2,
        kind: 'unified',
        size_bytes: 512 * 1024,
        instances: 4,
        shared_by_cpus: 2,
        line_bytes: 64,
      },
      {
        level: 3,
        kind: 'unified',
        size_bytes: 16 * 1024 ** 2,
        instances: 1,
        shared_by_cpus: 8,
        line_bytes: 64,
      },
    ],
    cache_source: 'sysfs',
    isa: ['sse4.2', 'avx', 'avx2', 'fma'],
    isa_source: 'cpuid',
    isa_undetectable: ['amx'],
  },
  numa: {
    nodes: [
      {
        id: 0,
        cpus: [0, 1, 2, 3, 4, 5, 6, 7],
        mem_total_bytes: 16 * 1024 ** 3,
        mem_free_bytes: 9 * 1024 ** 3,
        distances: [10],
      },
    ],
    source: 'sysfs',
  },
  memory: {
    total_bytes: 16 * 1024 ** 3,
    available_bytes: 9 * 1024 ** 3,
    effective_bytes: 16 * 1024 ** 3,
    source: 'meminfo',
    bandwidth: null,
  },
  storage: [
    {
      mount_point: '/',
      source: '/dev/nvme0n1p2',
      fs_type: 'ext4',
      kind: 'nvme',
      device: 'nvme0n1',
      model: 'Samsung SSD 980',
      rotational: false,
      removable: false,
      read_only: false,
      total_bytes: 500 * 1024 ** 3,
      free_bytes: 200 * 1024 ** 3,
      note: null,
    },
    {
      mount_point: '/mnt/backup',
      source: '/dev/sdb1',
      fs_type: 'ext4',
      kind: 'hdd',
      device: 'sdb',
      model: null,
      rotational: true,
      removable: true,
      read_only: true,
      total_bytes: 2 * 1024 ** 4,
      free_bytes: 1024 ** 4,
      note: null,
    },
  ],
  storage_read_test: null,
  accelerators: {
    gpus: [],
    npus: [
      {
        name: 'AMD XDNA',
        vendor: 'AMD',
        driver: 'amdxdna',
        device: '/dev/accel/accel0',
        pci_id: '1022:1502',
        usable_by_nano: false,
      },
    ],
    npu_detection: 'detected',
  },
  notes: ['current CPU frequency unavailable'],
};

export const bandwidth: BandwidthMeasurement = {
  kind: 'measured',
  method: 'stream-like read/copy/triad',
  read: { best_gbps: 41.2, median_gbps: 39.8, repetitions: 5, bytes_per_repetition: 1 << 28 },
  copy: { best_gbps: 30.1, median_gbps: 29.4, repetitions: 5, bytes_per_repetition: 1 << 28 },
  triad: { best_gbps: 32.5, median_gbps: 31.9, repetitions: 5, bytes_per_repetition: 1 << 28 },
  threads: 8,
  working_set_bytes: 768 * 1024 ** 2,
  elements_per_array_per_thread: 4_194_304,
  duration_ms: 940,
  optimized_build: false,
  load_avg_1m_before: 0.2,
  noisy: false,
  notes: [],
};

export const hardwareReportWithBandwidth: HardwareReportV1 = {
  ...hardwareReport,
  memory: { ...hardwareReport.memory, bandwidth },
};

export const recommend: RecommendResponse = {
  model: 'qwen3.5-2b-q4',
  format: 'gguf',
  requirements: {
    params: 2_000_000_000,
    active_params: null,
    weight_bytes: 1_400_000_000,
    kv_bytes_per_token: 114_688,
    max_context: 32768,
  },
  recommendation: {
    fit: 'in_ram',
    fit_reason: 'weights + KV + buffers fit into usable RAM',
    offload_warning: null,
    threads: 4,
    threads_reason: 'one thread per physical core',
    context: 8192,
    max_context_that_fits: 32768,
    parallel_requests: 2,
    precision: 'int4',
    precision_options: [
      {
        precision: 'bf16',
        weight_bytes: 4_000_000_000,
        fit: 'in_ram',
        kernel_support: 'simd',
        decode_tps_upper_bound: null,
      },
      {
        precision: 'int4',
        weight_bytes: 1_000_000_000,
        fit: 'in_ram',
        kernel_support: 'native',
        decode_tps_upper_bound: null,
      },
    ],
    profile: 'balanced',
    profile_reason: 'the model fits with room to spare',
    memory: {
      weights_bytes: 1_400_000_000,
      kv_bytes: 939_524_096,
      buffer_bytes: 268_435_456,
      total_bytes: 2_607_959_552,
      budget_bytes: 8_000_000_000,
      usable_bytes: 7_200_000_000,
    },
    decode_tps_upper_bound: {
      value: 42,
      unit: 'tokens/s',
      kind: 'estimate',
      basis: 'assumed storage read speed / weight bytes',
    },
    decode_tps_at_full_context: null,
    notes: ['memory bandwidth not measured: no in-RAM decode estimate'],
  },
  notes: [],
};

function safetensors(id: string, name: string): ModelStatus {
  const base = fx.models[0]!;
  return {
    ...base,
    record: {
      ...base.record,
      spec: {
        ...base.record.spec,
        id,
        display_name: name,
        format: 'safetensors',
        quantization: null,
      },
      path: `/srv/models/${id}`,
    },
  };
}

/** Two safetensors models (mergeable), a base and a GGUF one (not mergeable). */
export const fusionModels: ModelStatus[] = [
  safetensors('qwen-a', 'Qwen A'),
  safetensors('qwen-b', 'Qwen B'),
  safetensors('qwen-base', 'Qwen Base'),
  fx.models[0]!,
];

export const fusionReport: FusionCompatibilityReport = {
  models: ['qwen-a', 'qwen-b', 'qwen-base'].map((name) => ({
    name,
    dir: `/srv/models/${name}`,
    architecture: 'Qwen2ForCausalLM',
    model_type: 'qwen2',
    tensors: 290,
    float_params: 494_032_768,
    dtypes: ['BF16'],
    tokenizer_vocab: 151_936,
    declared_base_model: name === 'qwen-base' ? [] : ['Qwen/Qwen2.5-0.5B'],
    name_or_path: null,
    license: 'apache-2.0',
  })),
  base: 2,
  architecture_equal: true,
  dims: [
    { key: 'hidden_size', values: [896, 896, 896], equal: true },
    { key: 'num_hidden_layers', values: [24, 24, 24], equal: true },
  ],
  tensors: {
    common: 290,
    missing_vs_first: [0, 0, 0],
    extra_vs_first: [0, 0, 0],
    differing_names: [],
    shape_mismatches: [],
    shape_mismatch_count: 0,
    layer_patterns_match: true,
    identical: true,
  },
  tokenizers: [
    { a: 0, b: 1, compat: 'identical' },
    { a: 0, b: 2, compat: 'same_vocab_different_specials' },
  ],
  lineage: {
    declared: [{ model: 0, declared: 'Qwen/Qwen2.5-0.5B', matches_input: 2 }],
    pairs: [
      {
        a: 2,
        b: 0,
        tensors_compared: 290,
        elements_compared: 9_000_000,
        weighted_cosine: 0.9931,
        weighted_rel_distance: 0.0812,
        mean_cosine: 0.99,
        median_cosine: 0.995,
        min_cosine: 0.91,
        min_cosine_tensor: 'model.embed_tokens.weight',
        median_rel_distance: 0.07,
        max_rel_distance: 0.4,
        by_family: { attention: 0.99 },
        relation: 'same_base',
        per_tensor: [],
      },
    ],
    measured: true,
  },
  compatible_methods: ['linear', 'task_arithmetic', 'ties', 'dare', 'dare_ties', 'passthrough'],
  blockers: [
    {
      code: 'slerp_needs_two',
      message: 'SLERP merges exactly two models',
      blocks: ['slerp'],
    },
  ],
  warnings: [{ code: 'tokenizer_specials_differ', message: 'special tokens differ' }],
  suggestions: [],
};

/** Same models without a base: SLERP is compatible. */
export const fusionReportPair: FusionCompatibilityReport = {
  ...fusionReport,
  models: fusionReport.models.slice(0, 2),
  base: null,
  dims: fusionReport.dims.map((d) => ({ ...d, values: d.values.slice(0, 2) })),
  tokenizers: fusionReport.tokenizers.slice(0, 1),
  lineage: { declared: [], pairs: [], measured: false },
  compatible_methods: ['linear', 'slerp', 'passthrough'],
  blockers: [],
  warnings: [],
};

export const mergeLicense: Combined = {
  operation: 'merge',
  context: { commercial: false, will_distribute: false },
  matrix_version: '2026-12-01',
  verdict: { verdict: 'allowed' },
  inputs: [],
  conflicts: [],
};

export function licenseEvaluation(combined: Combined = mergeLicense): LicenseEvaluation {
  return {
    operation: combined.operation,
    context: combined.context,
    allowed: true,
    needs_confirmation: false,
    forbidden: false,
    combined,
    models: [],
  };
}

export const mergeJobQueued: Job = {
  id: 'job-merge-1',
  kind: 'fusion_merge',
  state: 'queued',
  progress: 0,
  message: 'merging 2 models',
  created_at: 1_765_000_000,
  started_at: null,
  finished_at: null,
  cancel_requested: false,
  result: null,
  error: null,
};

export const mergeResult: FusionMergeResult = {
  model: {
    spec: {
      id: 'qwen-merged',
      display_name: 'Qwen merged',
      format: 'safetensors',
      source: { kind: 'local', path: '/srv/models/qwen-merged' },
      sha256: null,
      size_bytes: 988_000_000,
      architecture: 'qwen2',
      quantization: null,
      parameters: 494_032_768,
      context_length: 32768,
      n_layers: 24,
      kv_bytes_per_token: null,
      tier: null,
      capabilities: ['chat'],
      license: null,
    },
    state: { state: 'registered' },
    path: '/srv/models/qwen-merged',
    install: 'derived',
    license_accepted: false,
    last_error: null,
    file_stat: null,
  } as unknown as FusionMergeResult['model'],
  merge: {
    method: 'ties',
    validation: {
      ok: true,
      tensors_checked: 290,
      nonfinite_tensors: [],
      norm_mismatches: [],
      missing_tensors: [],
      unexpected_tensors: [],
      suspicious_norms: [
        { name: 'lm_head.weight', out_norm: 410.5, min_input: 120.1, max_input: 130.2 },
      ],
      config_ok: true,
      layer_count_ok: true,
      tokenizer_present: true,
      errors: [],
    },
    files: [{ name: 'model.safetensors', bytes: 988_000_000, sha256: 'cd'.repeat(32) }],
    timings: {
      open_ms: 12,
      analysis_ms: 340,
      merge_ms: 5100,
      validate_ms: 800,
      hash_ms: 1200,
      total_ms: 7452,
    },
    license: mergeLicense,
  },
};

export const mergeJobDone: Job = {
  ...mergeJobQueued,
  state: 'succeeded',
  progress: 1,
  message: 'registered',
  started_at: 1_765_000_001,
  finished_at: 1_765_000_009,
  result: mergeResult,
};
