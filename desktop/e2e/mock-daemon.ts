/**
 * Mock `jafari-nano serve` for E2E screens that need an attached Nano Router (chat with
 * route explanation, router statistics, benchmark history). Shapes come from
 * `src/test/fixtures.ts` (typed by the API wire types). Test-only: every number here is
 * a fixture, which is why screenshots taken against it are named `mock-*.png`.
 */
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';

import type {
  BenchResultDoc,
  BenchSummary,
  DecisionRecord,
  EngineStats,
  ModelDetail,
} from '../src/api/types';
import * as fx from '../src/test/fixtures';

const decisions: DecisionRecord[] = [
  {
    seq: 12,
    unix_ms: Date.UTC(2026, 11, 2, 10, 4, 12),
    request_id: 'desk-a1',
    tenant: 'local',
    language: 'ru',
    preview: 'Сколько будет 17 * 23?',
    class: 'math',
    route: 'algorithmic',
    confidence: 0.98,
    complexity: 0.05,
    decided_by: 'detector',
    latency_us: 38,
  },
  {
    seq: 11,
    unix_ms: Date.UTC(2026, 11, 2, 10, 3, 40),
    request_id: 'desk-a0',
    tenant: 'local',
    language: 'ru',
    preview: 'Что такое гибридный поиск в базе знаний?',
    class: 'knowledge',
    route: 'retrieval',
    confidence: 0.81,
    complexity: 0.3,
    decided_by: 'classifier',
    latency_us: 95,
  },
  {
    seq: 10,
    unix_ms: Date.UTC(2026, 11, 2, 10, 2, 5),
    request_id: 'desk-9f',
    tenant: 'local',
    language: 'en',
    preview: 'Write a haiku about CPUs',
    class: 'creative',
    route: 'neural',
    confidence: 0.74,
    complexity: 0.55,
    decided_by: 'classifier',
    latency_us: 120,
  },
];

const engineStats: EngineStats = {
  requests: 12,
  succeeded: 12,
  errors: 0,
  errors_by_code: {},
  by_route: { algorithmic: 4, retrieval: 2, neural: 6 },
  escalations: 0,
  replans: 0,
  degraded: 0,
  latency: { n: 12, avg_ms: 410, p50_ms: 22, p95_ms: 1900 },
  prompt_tokens: 820,
  completion_tokens: 1430,
  decode_tokens_per_s_avg: 21.4,
  cpu_ms_avg: 380,
  in_flight: 0,
  queue_depth: 0,
  queue_capacity: 16,
};

function benchDoc(name: string, created: string, tokS: number, ttft: number): BenchResultDoc {
  return {
    schema: 'jafari-nano.bench.v1',
    suite: 'micro',
    name,
    created_utc: created,
    status: 'ok',
    noisy: false,
    metrics: {
      'bm25.search': {
        unit: 'us',
        better: 'lower',
        n: 30,
        mean: ttft * 1.02,
        median: ttft,
        stdev: ttft * 0.04,
        cv: 0.04,
        min: ttft * 0.95,
        max: ttft * 1.1,
        p95: ttft * 1.08,
        p99: ttft * 1.1,
      },
      'router.decide': {
        unit: 'us',
        better: 'lower',
        n: 30,
        mean: 41,
        median: 40,
        stdev: 2,
        cv: 0.05,
        min: 37,
        max: 46,
        p95: 45,
        p99: 46,
      },
      'tokenizer.throughput': {
        unit: 'MB/s',
        better: 'higher',
        n: 30,
        mean: tokS,
        median: tokS,
        stdev: 1,
        cv: 0.02,
        min: tokS - 2,
        max: tokS + 2,
        p95: tokS + 1.5,
        p99: tokS + 2,
      },
    },
  };
}

const benchResults: BenchSummary[] = [
  {
    file: 'micro-after-2026-12-02T10-00-00Z.json',
    suite: 'micro',
    name: 'after',
    created_utc: '2026-12-02T10:00:00Z',
    status: 'ok',
    noisy: false,
    metrics: ['bm25.search', 'router.decide', 'tokenizer.throughput'],
    model: null,
    error: null,
    result: benchDoc('after', '2026-12-02T10:00:00Z', 61, 180),
  },
  {
    file: 'micro-before-2026-12-01T09-00-00Z.json',
    suite: 'micro',
    name: 'before',
    created_utc: '2026-12-01T09:00:00Z',
    status: 'ok',
    noisy: false,
    metrics: ['bm25.search', 'router.decide', 'tokenizer.throughput'],
    model: null,
    error: null,
    result: benchDoc('before', '2026-12-01T09:00:00Z', 55, 210),
  },
];

const modelDetail = (id: string): ModelDetail | null => {
  const m = fx.models.find((x) => x.record.spec.id === id);
  if (!m) return null;
  return {
    ...m,
    compatibility: {
      model: id,
      compatible: true,
      backend: 'llama.cpp',
      runtime: 'b6500-cpu',
      device: 'cpu',
      required_ram_bytes: 2_100_000_000,
      available_ram_bytes: fx.hardware.snapshot.ram_available_bytes,
      required_vram_bytes: 0,
      available_vram_bytes: 0,
      footprint: {
        weights_bytes: 1_400_000_000,
        kv_bytes: 470_000_000,
        compute_bytes: 150_000_000,
        overhead_bytes: 80_000_000,
        vram_bytes: 0,
        confidence: 'estimated',
      },
      blockers: [],
      warnings: [],
      recommended: {
        threads: 4,
        threads_batch: 4,
        context_tokens: 8192,
        parallel_slots: 1,
        cache_ram_mb: 512,
        device: 'cpu',
        gpu_layers: null,
        no_repack: true,
        kv_cache_type: 'f16',
        ram_limit_bytes: null,
        load_timeout_ms: 120_000,
      },
    },
    compatibility_error: null,
  };
};

function send(res: ServerResponse, status: number, body: unknown, type = 'application/json') {
  res.writeHead(status, { 'content-type': type, 'x-request-id': 'mock' });
  res.end(typeof body === 'string' ? body : JSON.stringify(body));
}

const notFound = (res: ServerResponse, path: string) =>
  send(res, 404, {
    error: {
      code: 'not_found',
      message: `route ${path} not found`,
      retryable: false,
      type: 'not_found_error',
      request_id: 'mock',
    },
  });

async function readBody(req: IncomingMessage): Promise<string> {
  let s = '';
  for await (const chunk of req) s += String(chunk);
  return s;
}

const CONTINUE = 'Продолжи с того места, где остановился.';

async function chat(req: IncomingMessage, res: ServerResponse) {
  const body = JSON.parse(await readBody(req)) as {
    model?: string;
    messages?: { content: string }[];
  };
  const requestId = String(req.headers['x-request-id'] ?? 'mock-req');
  const question = body.messages?.at(-1)?.content ?? '';
  // «подробный план» is cut by the length limit (`finish_reason: length`); the Playground's
  // «Продолжить» sends CONTINUE and gets the rest.
  const cut = /подробный план/i.test(question);
  const answer = /17\s*\*\s*23/.test(question)
    ? '17 × 23 = 391'
    : cut
      ? 'План на месяц: неделя 1 — основы, неделя 2 —'
      : question === CONTINUE
        ? 'неделя 3 — практика, неделя 4 — итоги.'
        : 'Это ответ mock-демона для E2E.';
  res.writeHead(200, {
    'content-type': 'text/event-stream',
    'cache-control': 'no-cache',
    'x-request-id': requestId,
  });
  const chunk = (delta: object, finish: string | null, extra: object = {}) =>
    `data: ${JSON.stringify({ id: `chatcmpl-${requestId}`, object: 'chat.completion.chunk', created: 1_764_669_852, model: body.model ?? 'auto', choices: [{ index: 0, delta, finish_reason: finish }], ...extra })}\n\n`;
  res.write(': keep-alive\n\n');
  res.write(chunk({ role: 'assistant' }, null));
  for (const piece of answer.match(/.{1,4}/gu) ?? []) {
    res.write(chunk({ content: piece }, null));
    await new Promise((r) => setTimeout(r, 15));
  }
  const nano = {
    request_id: requestId,
    provenance: {
      route: 'algorithmic',
      executor: 'calculator',
      model: null,
      cache_layer: null,
      decision: {
        class: 'math',
        confidence: 0.98,
        complexity: 0.05,
        route: 'algorithmic',
        decided_by: 'detector',
        reasons: ['arithmetic expression detected'],
        alternatives: [['neural', 0.02]],
      },
      escalations: [],
      degraded: false,
    },
    stats: {
      total_ms: 1.4,
      ttft_ms: 0.9,
      queue_ms: 0,
      cpu_ms: 0.6,
      prompt_tokens: 0,
      completion_tokens: cut ? 512 : 0,
      decode_tokens_per_s: null,
    },
    citations: [],
    output_type: 'text',
    ignored_params: [],
  };
  res.write(chunk({}, cut ? 'length' : 'stop', { nano }));
  res.write(
    `data: ${JSON.stringify({ id: `chatcmpl-${requestId}`, object: 'chat.completion.chunk', created: 1_764_669_852, model: body.model ?? 'auto', choices: [], usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 } })}\n\n`,
  );
  res.end('data: [DONE]\n\n');
}

export interface MockDaemon {
  url: string;
  close: () => Promise<void>;
}

export async function startMockDaemon(port: number): Promise<MockDaemon> {
  const server = createServer((req, res) => {
    const origin = req.headers.origin;
    if (origin) {
      res.setHeader('access-control-allow-origin', origin);
      res.setHeader('vary', 'origin');
      res.setHeader('access-control-expose-headers', 'x-request-id');
    }
    if (req.method === 'OPTIONS') {
      res.writeHead(204, {
        'access-control-allow-methods': 'GET, POST, DELETE',
        'access-control-allow-headers': 'authorization, content-type, x-request-id',
      });
      res.end();
      return;
    }
    const url = new URL(req.url ?? '/', 'http://127.0.0.1');
    const path = url.pathname;
    const get = req.method === 'GET';
    if (get && path === '/health') return send(res, 200, fx.health);
    if (get && path === '/ready') return send(res, 200, fx.readyFull);
    if (get && path === '/metrics')
      return send(res, 200, fx.metricsText, 'text/plain; version=0.0.4');
    if (get && path === '/openapi.json') return send(res, 200, fx.openapi);
    if (get && path === '/api/v1/system') return send(res, 200, fx.system);
    if (get && path === '/api/v1/hardware') return send(res, 200, fx.hardware);
    if (get && path === '/api/v1/models') return send(res, 200, { models: fx.models });
    if (get && path.startsWith('/api/v1/models/')) {
      const d = modelDetail(decodeURIComponent(path.slice('/api/v1/models/'.length)));
      return d ? send(res, 200, d) : notFound(res, path);
    }
    if (get && path === '/api/v1/runtimes') return send(res, 200, fx.runtimes);
    if (get && path === '/api/v1/runtimes/status') return send(res, 200, fx.runtimeStatus);
    if (get && path === '/api/v1/benchmark')
      return send(res, 200, { ...fx.benchList, results: benchResults });
    if (get && path === '/api/v1/knowledge') return send(res, 200, fx.knowledge);
    if (get && path === '/api/v1/knowledge/search') return send(res, 200, fx.searchResults);
    if (get && path === '/api/v1/memory/stats') return send(res, 200, fx.memoryStats);
    if (get && path === '/api/v1/cache/stats') return send(res, 200, fx.cacheStats);
    if (get && path === '/api/v1/router/stats')
      return send(res, 200, {
        ...engineStats,
        router: { ...fx.routerStats, history_len: decisions.length },
        recent: decisions,
      });
    if (get && path === '/api/v1/jobs') return send(res, 200, { jobs: fx.jobs });
    if (req.method === 'POST' && path === '/v1/chat/completions') return void chat(req, res);
    if (req.method === 'POST' && path.startsWith('/api/v1/requests/'))
      return send(res, 200, { id: path.split('/')[4], cancelled: true });
    return notFound(res, path);
  });
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, '127.0.0.1', () => resolve());
  });
  const { port: bound } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${bound}`,
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  };
}
