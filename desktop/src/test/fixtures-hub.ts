import type { DownloadView, HardwareReportV1, HubSources, PlanResponse } from '../api/platform';
import { downloadRunning, hubModel } from './platform-fixtures';

/** Wire shapes of the Model Hub and Downloads screens (daemon JSON as of ТЗ-3 §21). */

export const hubSources: HubSources = {
  sources: [
    { source: 'huggingface', token_configured: false },
    { source: 'modelscope', token_configured: false },
    { source: 'url', token_configured: false },
    { source: 'local', token_configured: false },
  ],
  note: null,
};

export const planResponse: PlanResponse = {
  plan: {
    source: 'hugging_face',
    id: hubModel.card.id,
    revision: hubModel.card.sha!,
    sha: hubModel.card.sha,
    variant: 'safetensors:BF16',
    files: [
      {
        path: 'model.safetensors',
        size: 269060552,
        sha256: 'aa'.repeat(32),
        kind: { weights: 'safetensors' },
      },
      { path: 'config.json', size: 704, sha256: null, kind: 'config' },
      { path: 'tokenizer.json', size: null, sha256: null, kind: 'tokenizer' },
    ],
    total_bytes: 269061256,
    unknown_sizes: 1,
    requires_auth: false,
  },
  license: { name: 'Apache 2.0', local_use: { verdict: 'allowed' } },
  destination: '/srv/nano/models',
  free_bytes: 50 * 1024 ** 3,
  enough_space: true,
};

/**
 * A hardware report with only what the Hub reads (`memory`, `storage`); the rest of the
 * schema is irrelevant to these screens, hence the cast.
 */
export const hardwareSmall = {
  schema_version: 1,
  generated_unix_ms: 1_765_000_000_000,
  memory: {
    total_bytes: 16 * 1024 ** 3,
    available_bytes: 8 * 1024 ** 3,
    effective_bytes: 16 * 1024 ** 3,
    source: 'meminfo',
    bandwidth: null,
  },
  storage: [
    {
      mount_point: '/',
      source: '/dev/sda1',
      fs_type: 'ext4',
      kind: 'ssd',
      device: 'sda',
      model: null,
      rotational: false,
      removable: false,
      read_only: false,
      total_bytes: 500 * 1024 ** 3,
      free_bytes: 100 * 1024 ** 3,
      note: null,
    },
    {
      mount_point: '/mnt/fast',
      source: '/dev/nvme0n1p1',
      fs_type: 'ext4',
      kind: 'nvme',
      device: 'nvme0n1',
      model: null,
      rotational: false,
      removable: false,
      read_only: false,
      total_bytes: 1024 ** 4,
      free_bytes: 700 * 1024 ** 3,
      note: null,
    },
  ],
  storage_read_test: null,
  notes: [],
} as unknown as HardwareReportV1;

export const downloadCompleted: DownloadView = {
  ...downloadRunning,
  id: 'dl-2',
  name: 'qwen-0.5b',
  dest_dir: '/srv/nano/models/qwen-0.5b',
  state: 'completed',
  bytes_done: 2000,
  total_bytes: 2000,
  model_id: 'qwen-0.5b',
  files: downloadRunning.files.map((f) => ({
    ...f,
    bytes_done: 2000,
    total_size: 2000,
    expected_size: 2000,
    state: 'completed',
    sha256: 'bb'.repeat(32),
  })),
  registration: { status: 'registered', model_id: 'qwen-0.5b' },
};
