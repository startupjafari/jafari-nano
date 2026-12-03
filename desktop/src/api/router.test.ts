import { describe, expect, it } from 'vitest';

import { normalizeRouterStats } from './router';

const router = {
  decisions: 12,
  by_route: { algorithmic: 4, neural: 8 },
  by_class: {},
  by_stage: { detector: 4, classifier: 8 },
  by_detector: {},
  escalations: 1,
  replans: 0,
  latency: { n: 12, p50_us: 40, p99_us: 90, max_us: 120 },
  history_len: 2,
  history_capacity: 256,
  classifier_id: 'c1',
  classifier_bytes: 1024,
};
const engine = {
  requests: 12,
  succeeded: 11,
  errors: 1,
  errors_by_code: { backend_error: 1 },
  by_route: {},
  escalations: 1,
  replans: 0,
  degraded: 0,
  latency: { n: 12, avg_ms: 50, p50_ms: 40, p95_ms: 90 },
  prompt_tokens: 100,
  completion_tokens: 200,
  decode_tokens_per_s_avg: 18.5,
  cpu_ms_avg: null,
  in_flight: 0,
  queue_depth: 0,
  queue_capacity: 8,
};
const decision = {
  seq: 1,
  unix_ms: 0,
  request_id: 'r',
  tenant: 'local',
  language: 'ru',
  preview: '2+2',
  class: 'math',
  route: 'algorithmic',
  confidence: 0.99,
  complexity: 0.1,
  decided_by: 'detector',
  latency_us: 30,
};

describe('normalizeRouterStats', () => {
  it('accepts bare RouterStats', () => {
    expect(normalizeRouterStats(router)).toEqual({ router, engine: null, recent: [] });
  });

  it('accepts EngineStats with nested router stats and recent decisions', () => {
    const s = normalizeRouterStats({ ...engine, router, recent: [decision, { junk: true }] });
    expect(s.engine?.decode_tokens_per_s_avg).toBe(18.5);
    expect(s.router).toEqual(router);
    expect(s.recent).toEqual([decision]);
  });

  it('accepts wrappers with other key names', () => {
    const s = normalizeRouterStats({ stats: engine, router: { ...router, history: [decision] } });
    expect(s.engine).toEqual(engine);
    expect(s.router?.decisions).toBe(12);
    expect(s.recent).toEqual([decision]);
  });

  it('returns nothing for unknown shapes instead of guessing', () => {
    expect(normalizeRouterStats({ hello: 'world' })).toEqual({
      router: null,
      engine: null,
      recent: [],
    });
    expect(normalizeRouterStats(null)).toEqual({ router: null, engine: null, recent: [] });
    expect(normalizeRouterStats([router])).toEqual({ router: null, engine: null, recent: [] });
  });
});
