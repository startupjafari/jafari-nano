/**
 * Fixtures for «Мои модели» and «Оптимизация» (library, provenance, genome endpoints), shaped
 * like the daemon's serde output (`src/api/platform.ts`). Tests only — never production code.
 */
import type {
  Acceptance,
  GenomeInspect,
  GenomeVerifyResult,
  ModelFilesResponse,
  ModelProvenanceResponse,
  ModelRecordWire,
} from '../api/platform';
import type { ModelDetail, ModelStatus } from '../api/types';
import { models as ggufModels } from './fixtures';

const SHA_A = 'a1'.repeat(32);
const SHA_B = 'b2'.repeat(32);
const LICENSE_KEY = 'hub:huggingface:acme/tiny-llm@0123abc';

export const safetensorsModel: ModelStatus = {
  record: {
    spec: {
      id: 'tiny-llm',
      display_name: 'Tiny LLM 0.5B',
      format: 'safetensors',
      source: { kind: 'local', path: '/srv/nano/models/tiny-llm' },
      sha256: null,
      size_bytes: 1_000_000_000,
      architecture: 'llama',
      quantization: null,
      parameters: 500_000_000,
      context_length: 8192,
      n_layers: 24,
      tier: 'small',
      // The Jafari runtime refused it (e.g. unsupported rope_scaling): no capabilities.
      capabilities: [],
      license: { spdx: 'apache-2.0', name: 'Apache License 2.0', requires_acceptance: false },
    },
    state: { state: 'ready' },
    path: '/srv/nano/models/tiny-llm',
    install: 'downloaded',
    license_accepted: true,
    last_error: null,
    added_at: 1_765_000_000,
    updated_at: 1_765_000_000,
  },
  state: { state: 'ready' },
  loaded: null,
};

export const jngModel: ModelStatus = {
  record: {
    spec: {
      id: 'tiny-llm-rtn-q4',
      display_name: 'Tiny LLM rtn q4',
      format: 'jng',
      source: { kind: 'local', path: '/srv/nano/models/tiny-llm-rtn-q4/tiny-llm-rtn-q4.jng' },
      sha256: null,
      size_bytes: 290_000_000,
      architecture: 'llama',
      quantization: null,
      parameters: 500_000_000,
      context_length: 8192,
      n_layers: 24,
      tier: 'small',
      capabilities: ['chat'],
      license: { spdx: 'apache-2.0', name: 'Apache License 2.0', requires_acceptance: false },
    },
    state: { state: 'error', detail: 'checksum mismatch in volume 0' },
    path: '/srv/nano/models/tiny-llm-rtn-q4/tiny-llm-rtn-q4.jng',
    install: 'derived',
    license_accepted: true,
    last_error: null,
    added_at: 1_765_100_000,
    updated_at: 1_765_100_000,
  },
  state: { state: 'error', detail: 'checksum mismatch in volume 0' },
  loaded: null,
};

/** A Model2Vec embedder serialised the serde way (`model2_vec`). */
export const model2vecModel: ModelStatus = {
  record: {
    ...safetensorsModel.record,
    spec: {
      ...safetensorsModel.record.spec,
      id: 'potion-8m',
      display_name: 'Potion 8M',
      format: 'model2_vec',
      capabilities: ['embeddings'],
    },
    install: 'in_place',
  },
  state: { state: 'ready' },
  loaded: null,
};

export const libraryModels: ModelStatus[] = [
  ...ggufModels,
  safetensorsModel,
  jngModel,
  model2vecModel,
];

export const jngDetail: ModelDetail = {
  ...jngModel,
  compatibility: null,
  compatibility_error: null,
};

export const jngFiles: ModelFilesResponse = {
  model: 'tiny-llm-rtn-q4',
  format: 'jng',
  path: '/srv/nano/models/tiny-llm-rtn-q4/tiny-llm-rtn-q4.jng',
  install: 'derived',
  total_bytes: 290_000_000,
  files: [
    { path: 'tiny-llm-rtn-q4.jng', size: 200_000_000, sha256: SHA_A },
    { path: 'tiny-llm-rtn-q4.jng.1', size: 90_000_000, sha256: SHA_B },
  ],
};

export const jngProvenance: ModelProvenanceResponse = {
  model: 'tiny-llm-rtn-q4',
  license: { spdx: 'apache-2.0', name: 'Apache License 2.0', requires_acceptance: false },
  license_key: LICENSE_KEY,
  identification: {
    identification: { kind: 'known', license: 'apache2' },
    confidence: 'high',
    signals: [
      {
        source: 'spdx',
        raw: 'apache-2.0',
        matched: { kind: 'license', license: 'apache2' },
        strength: 'high',
      },
    ],
  },
  license_file: 'LICENSE',
  provenance: {
    source: { kind: 'derived' },
    files: [{ path: 'tiny-llm-rtn-q4.jng', size: 200_000_000, sha256: SHA_A }],
    license: { id: 'apache2', name: 'Apache License 2.0', spdx: 'Apache-2.0' },
    parents: [
      {
        source: { kind: 'hub', hub: 'huggingface' },
        repo: 'acme/tiny-llm',
        revision: '0123abc',
        files: [{ path: 'model.safetensors', size: 1_000_000_000, sha256: SHA_B }],
        license: {
          id: 'apache2',
          name: 'Apache License 2.0',
          spdx: 'Apache-2.0',
          sha256: SHA_A,
          text: 'Apache License\nVersion 2.0, January 2004\nhttp://www.apache.org/licenses/',
        },
        parents: [],
        operations: [],
      },
    ],
    operations: [
      {
        kind: 'quantize',
        tool_version: 'jafari-nano 0.4.0',
        params_json: { codec: { policy: 'rtn', bits: 4, group: 128 }, total_bytes: 290_000_000 },
        at: 1_765_100_000,
      },
    ],
  },
};

export const acceptances: { acceptances: Acceptance[] } = {
  acceptances: [
    {
      license_hash: LICENSE_KEY,
      operation: 'quantize',
      context: { commercial: false, will_distribute: false },
      accepted_at: 1_765_090_000,
      by: 'local',
    },
    {
      license_hash: 'hub:huggingface:other/model@ffff',
      operation: 'merge',
      context: { commercial: true, will_distribute: false },
      accepted_at: 1_765_080_000,
      by: 'key-ops',
    },
  ],
};

export const genomeInspect: GenomeInspect = {
  model: 'tiny-llm-rtn-q4',
  path: '/srv/nano/models/tiny-llm-rtn-q4/tiny-llm-rtn-q4.jng',
  version: '1.0',
  set_uuid: '0f'.repeat(16),
  set_digest: 'cd'.repeat(32),
  writer: 'jafari-nano 0.4.0',
  volumes: [
    '/srv/nano/models/tiny-llm-rtn-q4/tiny-llm-rtn-q4.jng',
    '/srv/nano/models/tiny-llm-rtn-q4/tiny-llm-rtn-q4.jng.1',
  ],
  total_bytes: 290_000_000,
  tensor_count: 3,
  logical_params: 500_000_000,
  effective_bits_per_param: 4.64,
  codecs: [
    {
      codec: 'rtn',
      tensors: 2,
      params: 499_000_000,
      stored_bytes: 280_000_000,
      bits_per_param: 4.49,
    },
    { codec: 'raw', tensors: 1, params: 1_000_000, stored_bytes: 2_000_000, bits_per_param: 16 },
  ],
  sections: [
    { kind: 1, kind_name: 'model_manifest', name: null, required: true, known: true, bytes: 2048 },
    {
      kind: 6,
      kind_name: 'tokenizer',
      name: 'tokenizer.json',
      required: false,
      known: true,
      bytes: 4_000_000,
    },
  ],
  tensors: [
    {
      name: 'model.layers.0.self_attn.q_proj.weight',
      codec: 'rtn',
      params: { bits: 4, group: 128 },
      shape: [1024, 1024],
      source_dtype: 'BF16',
      payload_bytes: 600_000,
      stored_bytes: 600_000,
      effective_bits: 4.58,
      corrections: 0,
      shared_refs: [],
    },
  ],
  tensors_truncated: false,
};

export const convertedRecord: ModelRecordWire = {
  spec: {
    ...(jngModel.record.spec as ModelRecordWire['spec']),
    kv_bytes_per_token: null,
  } as ModelRecordWire['spec'],
  state: { state: 'ready' },
  path: '/srv/nano/models/tiny-llm-rtn-q4/tiny-llm-rtn-q4.jng',
  install: 'derived',
  license_accepted: true,
  last_error: null,
  file_stat: null,
  added_at: 1_765_100_000,
  updated_at: 1_765_100_000,
  footprints: [],
};

export const verifyOk: GenomeVerifyResult = {
  model: 'tiny-llm-rtn-q4',
  format: 'jng',
  ok: true,
  report: { bytes_read: 290_000_000, blobs_checked: 5, digest_ok: true, damaged: [] },
};
