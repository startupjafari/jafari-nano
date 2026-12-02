import { describe, expect, it, vi } from 'vitest';

import { NanoClient } from './client';
import { describeError, NanoApiError } from './errors';

type Handler = (url: string, init: RequestInit) => Response | Promise<Response>;

function client(handler: Handler, opts: { apiKey?: string; timeoutMs?: number } = {}) {
  const calls: { url: string; init: RequestInit }[] = [];
  const fetch = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    calls.push({ url, init: init ?? {} });
    return Promise.resolve(handler(url, init ?? {}));
  }) as unknown as typeof globalThis.fetch;
  return { c: new NanoClient({ baseUrl: 'http://127.0.0.1:8690/', fetch, ...opts }), calls };
}

const json = (body: unknown, status = 200, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json', ...headers },
  });

const wireError = (code: string, message: string, status: number, retryable = false) =>
  json({ error: { code, message, retryable, type: 'error', request_id: 'req-1' } }, status, {
    'x-request-id': 'req-1',
  });

function sse(events: string[], cut = 0): Response {
  const text = events.map((e) => `data: ${e}\n\n`).join('');
  const bytes = new TextEncoder().encode(text);
  const body = new ReadableStream<Uint8Array>({
    start(ctl) {
      if (cut > 0) {
        for (let i = 0; i < bytes.length; i += cut) ctl.enqueue(bytes.slice(i, i + cut));
      } else ctl.enqueue(bytes);
      ctl.close();
    },
  });
  return new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } });
}

describe('NanoClient', () => {
  it('builds URLs and query strings, sends the bearer key only when set', async () => {
    const { c, calls } = client(() => json({ models: [] }), { apiKey: ' jnk_secret ' });
    await c.models();
    await c.knowledgeSearch('что такое BM25', 3, undefined, 'bm25');
    await c.removeModel('qwen/3b', true);
    expect(calls[0]?.url).toBe('http://127.0.0.1:8690/api/v1/models');
    expect((calls[0]?.init.headers as Record<string, string>).Authorization).toBe(
      'Bearer jnk_secret',
    );
    expect(calls[1]?.url).toBe(
      'http://127.0.0.1:8690/api/v1/knowledge/search?q=%D1%87%D1%82%D0%BE+%D1%82%D0%B0%D0%BA%D0%BE%D0%B5+BM25&k=3&mode=bm25',
    );
    expect(calls[2]).toMatchObject({
      url: 'http://127.0.0.1:8690/api/v1/models/qwen%2F3b?delete_file=true',
    });
    expect(calls[2]?.init.method).toBe('DELETE');

    const anon = client(() => json({ status: 'ok', version: '0.1.0', uptime_secs: 1 }));
    await anon.c.health();
    expect((anon.calls[0]?.init.headers as Record<string, string>).Authorization).toBeUndefined();
  });

  it('maps the wire error envelope to NanoApiError with code, status and request id', async () => {
    const { c } = client(() => wireError('permission_denied', 'missing API key', 401));
    const err = await c.system().catch((e: unknown) => e);
    expect(err).toBeInstanceOf(NanoApiError);
    expect(err).toMatchObject({
      code: 'permission_denied',
      status: 401,
      requestId: 'req-1',
      retryable: false,
    });
    expect(describeError(err)).toContain('API-ключ');
  });

  it('maps a non-JSON error to http_<status>', async () => {
    const { c } = client(
      () => new Response('bad gateway', { status: 502, statusText: 'Bad Gateway' }),
    );
    await expect(c.system()).rejects.toMatchObject({ code: 'http_502', status: 502 });
  });

  it('maps a refused connection to `network`, and a 2xx non-JSON body to `bad_response`', async () => {
    const refused = client(() => {
      throw new TypeError('Failed to fetch');
    });
    await expect(refused.c.health()).rejects.toMatchObject({ code: 'network' });
    const html = client(() => new Response('<html>', { status: 200 }));
    await expect(html.c.system()).rejects.toMatchObject({ code: 'bad_response' });
  });

  it('times out with `timeout`', async () => {
    const { c } = client(
      (_u, init) =>
        new Promise<Response>((_r, reject) => {
          init.signal?.addEventListener('abort', () =>
            reject(new DOMException('aborted', 'AbortError')),
          );
        }),
      { timeoutMs: 20 },
    );
    await expect(c.system()).rejects.toMatchObject({ code: 'timeout' });
  });

  it('returns the /ready body on 503 instead of throwing', async () => {
    const body = {
      ready: false,
      status: 'not_ready',
      capabilities: {
        chat: false,
        router: false,
        local_inference: false,
        embeddings: false,
        auth_required: false,
      },
      notes: ['no model'],
    };
    const { c } = client(() => json(body, 503));
    await expect(c.ready()).resolves.toEqual(body);
  });

  it('streams chat deltas, keeps the final nano extension and usage', async () => {
    const nano = {
      request_id: 'desk-1',
      provenance: {
        route: 'neural',
        executor: 'llama.cpp',
        model: 'm',
        cache_layer: null,
        decision: null,
        escalations: [],
        degraded: false,
      },
      stats: {
        total_ms: 120,
        ttft_ms: 30,
        queue_ms: 1,
        cpu_ms: null,
        prompt_tokens: 5,
        completion_tokens: 2,
        decode_tokens_per_s: 40,
      },
      citations: [],
      output_type: 'text',
      ignored_params: [],
    };
    const chunk = (content: string | null, extra: object = {}) =>
      JSON.stringify({
        id: 'c',
        object: 'chat.completion.chunk',
        created: 0,
        model: 'm',
        choices: content === null ? [] : [{ index: 0, delta: { content }, finish_reason: null }],
        ...extra,
      });
    const { c, calls } = client(() =>
      sse(
        [
          chunk('При'),
          chunk('вет'),
          JSON.stringify({
            id: 'c',
            object: 'chat.completion.chunk',
            created: 0,
            model: 'm',
            choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
            nano,
          }),
          chunk(null, { usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 } }),
          '[DONE]',
        ],
        7,
      ),
    );
    const deltas: string[] = [];
    const r = await c.streamChat(
      { model: 'auto', messages: [{ role: 'user', content: 'hi' }] },
      { onDelta: (d) => deltas.push(d), requestId: 'desk-1' },
    );
    expect(deltas.join('')).toBe('Привет');
    expect(r).toMatchObject({
      requestId: 'desk-1',
      text: 'Привет',
      model: 'm',
      finishReason: 'stop',
    });
    expect(r.nano?.stats.decode_tokens_per_s).toBe(40);
    expect(r.usage?.total_tokens).toBe(7);
    expect(r.clientTtftMs).not.toBeNull();
    const sent = JSON.parse(String(calls[0]?.init.body)) as Record<string, unknown>;
    expect(sent).toMatchObject({
      stream: true,
      stream_options: { include_usage: true },
      model: 'auto',
    });
    expect((calls[0]?.init.headers as Record<string, string>)['X-Request-Id']).toBe('desk-1');
  });

  it('replaces an escalated draft with final_output', async () => {
    const nano = {
      request_id: 'r',
      provenance: {},
      stats: {},
      citations: [],
      output_type: 'text',
      ignored_params: [],
      final_output: 'Итог',
    };
    const { c } = client(() =>
      sse([
        JSON.stringify({
          id: 'c',
          object: 'x',
          created: 0,
          model: 'm',
          choices: [{ index: 0, delta: { content: 'черновик' }, finish_reason: null }],
        }),
        JSON.stringify({
          id: 'c',
          object: 'x',
          created: 0,
          model: 'm',
          choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
          nano,
        }),
        '[DONE]',
      ]),
    );
    const r = await c.streamChat({ model: 'auto', messages: [] });
    expect(r.text).toBe('Итог');
  });

  it('throws a server error event sent after the stream started', async () => {
    const { c } = client(() =>
      sse([
        JSON.stringify({
          id: 'c',
          object: 'x',
          created: 0,
          model: 'm',
          choices: [{ index: 0, delta: { content: 'a' }, finish_reason: null }],
        }),
        JSON.stringify({
          error: {
            code: 'backend_error',
            message: 'llama-server died',
            retryable: true,
            type: 'error',
            request_id: 'r',
          },
        }),
        '[DONE]',
      ]),
    );
    await expect(c.streamChat({ model: 'auto', messages: [] })).rejects.toMatchObject({
      code: 'backend_error',
      retryable: true,
    });
  });

  it('reports a stream cancelled by the user as `aborted`', async () => {
    const ctl = new AbortController();
    const { c } = client(
      (_u, init) =>
        new Promise<Response>((_r, reject) => {
          init.signal?.addEventListener('abort', () =>
            reject(new DOMException('aborted', 'AbortError')),
          );
        }),
    );
    const p = c.streamChat({ model: 'auto', messages: [] }, { signal: ctl.signal });
    ctl.abort();
    await expect(p).rejects.toMatchObject({ code: 'aborted' });
  });

  it('uploads a file as the raw request body', async () => {
    const { c, calls } = client(() =>
      json(
        {
          id: 'j1',
          kind: 'knowledge_ingest',
          state: 'queued',
          created_at: 0,
          cancel_requested: false,
        },
        202,
      ),
    );
    const job = await c.uploadDocument(new Blob(['# Заголовок']), 'notes.md', 'docs');
    expect(job.id).toBe('j1');
    expect(calls[0]?.url).toBe(
      'http://127.0.0.1:8690/api/v1/knowledge/documents?source=notes.md&collection=docs',
    );
    expect((calls[0]?.init.headers as Record<string, string>)['Content-Type']).toBe(
      'application/octet-stream',
    );
    expect(calls[0]?.init.body).toBeInstanceOf(Blob);
  });
});
