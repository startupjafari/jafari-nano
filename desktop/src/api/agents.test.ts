import { describe, expect, it, vi } from 'vitest';

import {
  cancelRun,
  createAgent,
  deleteAgent,
  getAgent,
  getMcp,
  getRun,
  listAgents,
  listRuns,
  listTools,
  parseRunEvent,
  runAgentSync,
  streamRun,
  updateAgent,
  type RunEvent,
} from './agents';
import { NanoClient } from './client';
import { describeError, NanoApiError } from './errors';

type Handler = (url: string, init: RequestInit) => Response | Promise<Response>;

function client(handler: Handler) {
  const calls: { url: string; init: RequestInit }[] = [];
  const fetch = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    calls.push({ url, init: init ?? {} });
    return Promise.resolve(handler(url, init ?? {}));
  }) as unknown as typeof globalThis.fetch;
  return { c: new NanoClient({ baseUrl: 'http://127.0.0.1:8690', fetch, apiKey: 'jnk_k' }), calls };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

const body = (init: RequestInit) => JSON.parse(String(init.body)) as Record<string, unknown>;

const agent = {
  id: 'helper',
  name: 'Helper',
  description: '',
  model: null,
  system_prompt: '',
  tools: ['list_models'],
  max_steps: 4,
  temperature: 0.2,
  preset: false,
  created_at: 1,
  updated_at: 1,
};

/** A streamed response cut into small chunks (a chunk boundary may fall anywhere). */
function sse(frames: string, headers: Record<string, string> = {}, chunk = 5) {
  const bytes = new TextEncoder().encode(frames);
  return new Response(
    new ReadableStream<Uint8Array>({
      start(ctl) {
        for (let i = 0; i < bytes.length; i += chunk) ctl.enqueue(bytes.slice(i, i + chunk));
        ctl.close();
      },
    }),
    { status: 200, headers: { 'content-type': 'text/event-stream', ...headers } },
  );
}

const data = (v: unknown) => `data: ${typeof v === 'string' ? v : JSON.stringify(v)}\n\n`;

describe('agents API client', () => {
  it('tools, agents CRUD, runs, cancel and MCP hit the documented routes', async () => {
    const { c, calls } = client((url, init) => {
      const path = new URL(url).pathname;
      if (path === '/api/v1/tools') return json({ tools: [] });
      if (path === '/api/v1/agents' && init.method === 'GET') return json({ agents: [agent] });
      if (path === '/api/v1/agents' && init.method === 'POST') return json(agent, 201);
      if (path.endsWith('/cancel')) return json({ cancelled: true });
      if (path.endsWith('/runs') && init.method === 'GET') return json({ runs: [] });
      if (path.endsWith('/runs') && init.method === 'POST') return json({ id: 'r1', events: [] });
      if (path.includes('/runs/')) return json({ id: 'r 1', events: [] });
      if (path === '/api/v1/mcp') return json({ enabled: true });
      if (init.method === 'DELETE') return json({ deleted: 'a/b' });
      return json(agent);
    });
    expect(await listTools(c)).toEqual([]);
    expect(await listAgents(c)).toEqual([agent]);
    await getAgent(c, 'a/b');
    await createAgent(c, { name: 'Helper', model: null, tools: ['list_models'] });
    await updateAgent(c, 'a/b', { model: 'qwen', max_steps: 8 });
    expect(await deleteAgent(c, 'a/b')).toEqual({ deleted: 'a/b' });
    expect(await listRuns(c, 'a/b')).toEqual([]);
    await getRun(c, 'a/b', 'r 1');
    expect(await cancelRun(c, 'a/b', 'r 1')).toEqual({ cancelled: true });
    await runAgentSync(c, 'a/b', { input: 'hi' });
    await getMcp(c);

    const seen = calls.map((x) => `${x.init.method} ${x.url.replace('http://127.0.0.1:8690', '')}`);
    expect(seen).toEqual([
      'GET /api/v1/tools',
      'GET /api/v1/agents',
      'GET /api/v1/agents/a%2Fb',
      'POST /api/v1/agents',
      'PUT /api/v1/agents/a%2Fb',
      'DELETE /api/v1/agents/a%2Fb',
      'GET /api/v1/agents/a%2Fb/runs',
      'GET /api/v1/agents/a%2Fb/runs/r%201',
      'POST /api/v1/agents/a%2Fb/runs/r%201/cancel',
      'POST /api/v1/agents/a%2Fb/runs',
      'GET /api/v1/mcp',
    ]);
    expect(body(calls[3]!.init)).toEqual({ name: 'Helper', model: null, tools: ['list_models'] });
    expect(body(calls[4]!.init)).toEqual({ model: 'qwen', max_steps: 8 });
    expect(body(calls[9]!.init)).toEqual({ input: 'hi', stream: false });
    expect((calls[0]!.init.headers as Record<string, string>).Authorization).toBe('Bearer jnk_k');
  });

  it('a 403 on create is a permission_denied NanoApiError with a readable text', async () => {
    const { c } = client(() =>
      json(
        {
          error: {
            code: 'permission_denied',
            message: 'admin key required',
            retryable: false,
            type: 'permission_error',
            request_id: 'req-1',
          },
        },
        403,
      ),
    );
    const e = (await createAgent(c, { name: 'x' }).catch((x: unknown) => x)) as NanoApiError;
    expect(e).toBeInstanceOf(NanoApiError);
    expect(e.code).toBe('permission_denied');
    expect(e.status).toBe(403);
    expect(e.license).toBeNull();
    expect(describeError(e)).toContain('admin key required');
  });
});

describe('run stream', () => {
  const events: RunEvent[] = [
    { type: 'run', run: { id: 'run-1', agent_id: 'helper', model: 'qwen', started_at: 5 } },
    { type: 'step', step: 1 },
    { type: 'delta', step: 1, text: 'Let me ' },
    { type: 'delta', step: 1, text: 'check.' },
    { type: 'tool_call', step: 1, id: 'c1', name: 'list_models', arguments: { limit: 2 } },
    {
      type: 'tool_result',
      step: 1,
      id: 'c1',
      name: 'list_models',
      ok: true,
      result: { models: ['qwen'] },
      error: null,
      ms: 12,
    },
    { type: 'step', step: 2 },
    { type: 'delta', step: 2, text: 'One model: qwen.' },
    { type: 'final', content: 'One model: qwen.', steps: 2, finish_reason: 'stop' },
  ];

  it('parses every event in order, ends at [DONE], sends stream:true and the conversation', async () => {
    const frames = ':\n\n' + events.map(data).join('') + data('[DONE]');
    const { c, calls } = client(() => sse(frames, { 'X-Nano-Run-Id': 'run-1' }));
    const got: RunEvent[] = [];
    const ids: string[] = [];
    const r = await streamRun(
      c,
      'helper',
      { input: 'how many?', conversation: [{ role: 'user', content: 'hi' }] },
      { onEvent: (e) => got.push(e), onRunId: (id) => ids.push(id) },
    );
    expect(got).toEqual(events);
    expect(r).toEqual({ runId: 'run-1', done: true });
    // The header gives the id first; the `run` event does not repeat it.
    expect(ids).toEqual(['run-1']);
    expect(body(calls[0]!.init)).toEqual({
      input: 'how many?',
      conversation: [{ role: 'user', content: 'hi' }],
      stream: true,
    });
    expect((calls[0]!.init.headers as Record<string, string>).Accept).toBe('text/event-stream');
  });

  it('without the header the run id comes from the run event; unknown types are skipped', async () => {
    const frames =
      data(events[0]) + data({ type: 'future_thing', x: 1 }) + data({ type: 'cancelled' });
    const { c } = client(() => sse(frames));
    const got: RunEvent[] = [];
    const ids: string[] = [];
    const r = await streamRun(
      c,
      'helper',
      { input: 'x' },
      { onEvent: (e) => got.push(e), onRunId: (id) => ids.push(id) },
    );
    expect(ids).toEqual(['run-1']);
    expect(got.map((e) => e.type)).toEqual(['run', 'cancelled']);
    // The stream ended without [DONE].
    expect(r).toEqual({ runId: 'run-1', done: false });
  });

  it('an HTTP error before the stream is thrown; an error event is delivered', async () => {
    const denied = client(() =>
      json({ error: { code: 'not_found', message: 'agent ghost', retryable: false } }, 404),
    );
    const e = (await streamRun(denied.c, 'ghost', { input: 'x' }, { onEvent: () => {} }).catch(
      (x: unknown) => x,
    )) as NanoApiError;
    expect(e.code).toBe('not_found');
    expect(e.status).toBe(404);

    const failing = client(() =>
      sse(
        data({ type: 'error', error: { code: 'not_ready', message: 'no engine' } }) +
          data('[DONE]'),
      ),
    );
    const got: RunEvent[] = [];
    await streamRun(failing.c, 'helper', { input: 'x' }, { onEvent: (ev) => got.push(ev) });
    expect(got).toEqual([{ type: 'error', error: { code: 'not_ready', message: 'no engine' } }]);
  });

  it('aborting the signal stops reading with an aborted error', async () => {
    const ctl = new AbortController();
    const { c } = client(
      () =>
        new Response(
          new ReadableStream<Uint8Array>({
            start(s) {
              s.enqueue(new TextEncoder().encode(data(events[0])));
              // Never closes: only the abort ends the read.
            },
          }),
          { status: 200, headers: { 'content-type': 'text/event-stream' } },
        ),
    );
    const got: RunEvent[] = [];
    const p = streamRun(
      c,
      'helper',
      { input: 'x' },
      {
        signal: ctl.signal,
        onEvent: (e) => {
          got.push(e);
          ctl.abort();
        },
      },
    ).catch((x: unknown) => x);
    const e = (await p) as NanoApiError;
    expect(got).toHaveLength(1);
    expect(e.code).toBe('aborted');
  });

  it('parseRunEvent: [DONE], envelopes, junk', () => {
    expect(parseRunEvent('[DONE]')).toBe('done');
    expect(parseRunEvent('{"type":"step","step":3}')).toEqual({ type: 'step', step: 3 });
    expect(parseRunEvent('{"error":{"code":"internal","message":"boom"}}')).toEqual({
      type: 'error',
      error: { code: 'internal', message: 'boom' },
    });
    expect(parseRunEvent('{"type":"nope"}')).toBeNull();
    expect(parseRunEvent('42')).toBeNull();
    expect(() => parseRunEvent('not json')).toThrow(NanoApiError);
  });
});
