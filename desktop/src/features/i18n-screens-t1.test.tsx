import { render, screen, waitFor } from '@testing-library/react';
import type { ReactElement } from 'react';
import { afterEach, describe, expect, it } from 'vitest';

import type { BenchSummary, DecisionRecord, EngineStats, Job, NanoExtension } from '../api/types';
import { appMessages } from '../app/messages';
import { stopConnectionPolling, useConnection } from '../daemon/store';
import { setLocale, translator, type Locale } from '../shared/lib/i18n';
import { ConfirmProvider } from '../shared/ui/confirm-dialog';
import { TooltipProvider } from '../shared/ui/tooltip';
import * as fx from '../test/fixtures';
import { connectMock, type Route } from '../test/mock-api';
import { BenchmarkView } from './benchmark/BenchmarkView';
import { benchmarkMessages } from './benchmark/messages';
import { DashboardView } from './dashboard/DashboardView';
import { dashboardMessages } from './dashboard/messages';
import { playgroundMessages } from './playground/messages';
import { PlaygroundView } from './playground/PlaygroundView';
import { usePlayground, type PlaySession } from './playground/store';
import { routerMessages } from './router/messages';
import { RouterView } from './router/RouterView';
import { runtimesMessages } from './runtimes/messages';
import { RuntimesView } from './runtimes/RuntimesView';

/**
 * The screens of group T1 (Overview, Playground, Runtimes, Benchmark, Router) speak the
 * chosen language completely: rendered with full fixture data in English there is not a
 * single Cyrillic letter on the screen (the fixtures themselves carry none), and in Kazakh
 * the page title and a screen string are the Kazakh ones.
 */
const CYRILLIC = /[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]/;

const text =
  (body: string): Route =>
  () =>
    new Response(body, { status: 200 });

afterEach(() => {
  stopConnectionPolling();
  useConnection.setState({ phase: 'init', client: null, ready: null, health: null, error: null });
  usePlayground.setState({ sessions: [], activeId: null });
});

function renderScreen(ui: ReactElement) {
  return render(
    <ConfirmProvider>
      <TooltipProvider>{ui}</TooltipProvider>
    </ConfirmProvider>,
  );
}

/** Wait until no region is loading, then return the visible text of the page. */
async function settledText(container: HTMLElement): Promise<string> {
  await waitFor(() => expect(screen.queryAllByRole('status')).toHaveLength(0));
  return container.textContent ?? '';
}

function cyrillicIn(textContent: string): string[] {
  return textContent
    .split(/(?<=[.:;!?])\s+|\n/)
    .filter((s) => CYRILLIC.test(s))
    .slice(0, 5);
}

const job: Job = {
  id: 'job-1',
  kind: 'benchmark_run',
  state: 'running',
  progress: 0.4,
  message: null,
  created_at: 1,
  started_at: 1,
  finished_at: null,
  cancel_requested: false,
  result: null,
  error: null,
};

const engine: EngineStats = {
  requests: 12,
  succeeded: 11,
  errors: 1,
  errors_by_code: { timeout: 1 },
  by_route: { neural: 8, algorithmic: 4 },
  escalations: 1,
  replans: 0,
  degraded: 0,
  latency: { n: 12, avg_ms: 210, p50_ms: 150, p95_ms: 900 },
  prompt_tokens: 120,
  completion_tokens: 480,
  decode_tokens_per_s_avg: 21.5,
  cpu_ms_avg: 40,
  in_flight: 0,
  queue_depth: 0,
  queue_capacity: 16,
};

const decision: DecisionRecord = {
  seq: 1,
  unix_ms: 1_700_000_000_000,
  request_id: 'r1',
  tenant: 'default',
  language: 'en',
  preview: 'what is 19*13',
  class: 'math',
  route: 'algorithmic',
  confidence: 0.98,
  complexity: 0.1,
  decided_by: 'detector:arithmetic',
  latency_us: 42,
};

const routerWithHistory = {
  router: { ...fx.routerStats, history_len: 1, escalations: 1 },
  engine,
  recent: [decision],
};

const benchResult: BenchSummary = {
  file: 'micro-1.json',
  suite: 'micro',
  name: 'micro',
  created_utc: '2026-12-01T10:00:00Z',
  status: 'ok',
  noisy: true,
  metrics: ['router.decide'],
  model: null,
  error: null,
  result: {
    metrics: { 'router.decide': { unit: 'us', median: 40, better: 'lower', noisy: true } },
  },
};

const nano: NanoExtension = {
  request_id: 'r1',
  provenance: {
    route: 'neural',
    executor: 'llama-server',
    model: 'qwen',
    cache_layer: 'exact',
    decision: {
      class: 'general',
      confidence: 0.8,
      complexity: 0.4,
      route: 'neural',
      decided_by: 'classifier',
      reasons: ['long question'],
      alternatives: [['retrieval', 0.2]],
    },
    escalations: [{ from: 'algorithmic', to: 'neural', reason: 'validation' }],
    degraded: true,
  },
  stats: {
    total_ms: 1200,
    ttft_ms: 300,
    queue_ms: 5,
    cpu_ms: 900,
    prompt_tokens: 7,
    completion_tokens: 1024,
    decode_tokens_per_s: 20,
  },
  citations: [
    { document_id: 'd', source: 'doc.md', chunk_id: 'c1', text: 'x', start: 0, end: 1, score: 1 },
  ],
  output_type: 'text',
  ignored_params: ['temperature'],
};

const session: PlaySession = {
  id: 'play-1',
  title: '',
  createdAt: 1,
  updatedAt: 1,
  messages: [
    { id: 'm1', role: 'user', content: 'hello', status: 'done', createdAt: 1 },
    {
      id: 'm2',
      role: 'assistant',
      content: 'partial answer',
      status: 'done',
      createdAt: 2,
      meta: {
        requestId: 'r1',
        model: 'qwen',
        finishReason: 'length',
        nano,
        usage: { prompt_tokens: 7, completion_tokens: 1024, total_tokens: 1031 },
        clientMs: 1300,
        clientTtftMs: 310,
        mode: 'standard',
        pinnedModel: 'auto',
        maxTokens: 1024,
      },
    },
    {
      id: 'm3',
      role: 'assistant',
      content: '',
      status: 'error',
      error: { code: 'timeout', message: 'deadline' },
      createdAt: 3,
    },
    { id: 'm4', role: 'assistant', content: 'cut', status: 'cancelled', createdAt: 4 },
  ],
};

interface Case {
  name: string;
  section: 'dashboard' | 'playground' | 'runtimes' | 'benchmark' | 'router';
  setup: () => void;
  ui: () => ReactElement;
  /** A screen string (in the given language) that must be on the screen. */
  probe: (l: Locale) => string;
}

const cases: Case[] = [
  {
    name: 'Overview',
    section: 'dashboard',
    setup: () =>
      connectMock(
        {
          '/api/v1/system': fx.system,
          '/api/v1/hardware': fx.hardware,
          '/metrics': text(fx.metricsText),
          '/api/v1/router/stats': routerWithHistory,
          '/api/v1/jobs': { jobs: [job] },
        },
        fx.readyFull,
      ),
    ui: () => <DashboardView />,
    probe: (l) => translator(dashboardMessages, l)('readiness'),
  },
  {
    name: 'Playground',
    section: 'playground',
    setup: () => {
      connectMock({ '/api/v1/models': { models: fx.models } }, fx.readyFull);
      usePlayground.setState({ sessions: [session], activeId: session.id });
    },
    ui: () => <PlaygroundView />,
    probe: (l) => translator(playgroundMessages, l)('truncatedTitle'),
  },
  {
    name: 'Runtimes',
    section: 'runtimes',
    setup: () =>
      connectMock(
        {
          '/api/v1/runtimes': fx.runtimes,
          '/api/v1/runtimes/status': fx.runtimeStatus,
          '/api/v1/models': { models: fx.models },
        },
        fx.readyFull,
      ),
    ui: () => <RuntimesView />,
    probe: (l) => translator(runtimesMessages, l)('builds'),
  },
  {
    name: 'Benchmark',
    section: 'benchmark',
    setup: () =>
      connectMock(
        { '/api/v1/benchmark': { ...fx.benchList, results: [benchResult], skipped: ['x.json'] } },
        fx.readyFull,
      ),
    ui: () => <BenchmarkView />,
    probe: (l) => translator(benchmarkMessages, l)('comparison'),
  },
  {
    name: 'Router',
    section: 'router',
    setup: () => connectMock({ '/api/v1/router/stats': routerWithHistory }, fx.readyFull),
    ui: () => <RouterView />,
    probe: (l) => translator(routerMessages, l)('history'),
  },
];

describe.each(cases)('$name screen in other languages', (c) => {
  it('has no Cyrillic text in English', async () => {
    setLocale('en');
    c.setup();
    const { container } = renderScreen(c.ui());
    const title = translator(appMessages, 'en')(`section.${c.section}.title`);
    expect(await screen.findByRole('heading', { level: 1, name: title })).toBeInTheDocument();
    const all = await settledText(container);
    // Not vacuous: the screen's own content is there, in English.
    expect(all).toContain(c.probe('en'));
    expect(cyrillicIn(all)).toEqual([]);
  });

  it('shows the Kazakh title and texts in Kazakh', async () => {
    setLocale('kk');
    c.setup();
    const { container } = renderScreen(c.ui());
    const title = translator(appMessages, 'kk')(`section.${c.section}.title`);
    expect(await screen.findByRole('heading', { level: 1, name: title })).toBeInTheDocument();
    expect(await settledText(container)).toContain(c.probe('kk'));
  });
});
