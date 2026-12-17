import { describe, expect, it, vi } from 'vitest';

import * as pfx from '../test/platform-fixtures';
import { NanoClient } from './client';
import { describeError, NanoApiError } from './errors';
import type { DownloadEvent } from './platform';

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

describe('NanoClient — platform endpoints (ТЗ-3)', () => {
  it('hub: search query, the repo id as ONE encoded path segment, plan body', async () => {
    const { c, calls } = client((url) =>
      url.includes('/search')
        ? json(pfx.searchPage)
        : url.includes('/hub/models/')
          ? json(pfx.hubModel)
          : json({ plan: {}, license: {}, destination: '/srv' }),
    );
    const page = await c.hubSearch({
      source: 'huggingface',
      q: 'smol lm',
      format: 'gguf',
      limit: 20,
    });
    expect(page.items[0]?.source).toBe('hugging_face');
    await c.hubModel('huggingface', 'HuggingFaceTB/SmolLM2-135M', 'main');
    await c.hubPlan({ source: 'huggingface', id: 'a/b', variant: 'gguf:Q4_K_M' });
    expect(calls[0]?.url).toBe(
      'http://127.0.0.1:8690/api/v1/hub/search?source=huggingface&q=smol+lm&format=gguf&limit=20',
    );
    expect(calls[1]?.url).toBe(
      'http://127.0.0.1:8690/api/v1/hub/models/huggingface/HuggingFaceTB%2FSmolLM2-135M?revision=main',
    );
    expect(calls[2]?.init.method).toBe('POST');
    expect(body(calls[2]!.init)).toEqual({
      source: 'huggingface',
      id: 'a/b',
      variant: 'gguf:Q4_K_M',
    });
  });

  it('downloads: list, enqueue, pause/resume/remove, settings', async () => {
    const { c, calls } = client((url, init) => {
      if (url.endsWith('/settings'))
        return json({ max_concurrent_files: 4, max_files_per_download: 4, rate_limit_bps: null });
      if (init.method === 'DELETE') return json({ removed: 'dl-1', was: 'running' });
      if (url.endsWith('/api/v1/downloads') && init.method !== 'POST')
        return json({
          downloads: [pfx.downloadRunning],
          settings: { max_concurrent_files: 4, max_files_per_download: 4, rate_limit_bps: null },
        });
      return json(
        pfx.downloadRunning,
        init.method === 'POST' && url.endsWith('/downloads') ? 202 : 200,
      );
    });
    expect((await c.downloads()).downloads).toHaveLength(1);
    await c.enqueueDownload({
      source: 'huggingface',
      id: 'a/b',
      name: 'b',
      destination: '/srv/m',
      accept_license: false,
    });
    await c.pauseDownload('dl/1');
    await c.resumeDownload('dl-1');
    expect(await c.removeDownload('dl-1')).toEqual({ removed: 'dl-1', was: 'running' });
    await c.setDownloadSettings({ rate_limit_bps: 0 });
    expect(
      calls.map((x) => `${x.init.method} ${x.url.replace('http://127.0.0.1:8690', '')}`),
    ).toEqual([
      'GET /api/v1/downloads',
      'POST /api/v1/downloads',
      'POST /api/v1/downloads/dl%2F1/pause',
      'POST /api/v1/downloads/dl-1/resume',
      'DELETE /api/v1/downloads/dl-1',
      'POST /api/v1/downloads/settings',
    ]);
    expect(body(calls[1]!.init)).toMatchObject({ destination: '/srv/m', accept_license: false });
    expect(body(calls[5]!.init)).toEqual({ rate_limit_bps: 0 });
  });

  it('a 409 license_confirmation_required keeps the verdict on the error', async () => {
    const { c } = client(() => json(pfx.license409, 409));
    const err = await c
      .enqueueDownload({ source: 'huggingface', id: 'a/b' })
      .catch((e: unknown) => e);
    expect(err).toBeInstanceOf(NanoApiError);
    const e = err as NanoApiError;
    expect(e.status).toBe(409);
    expect(e.needsLicenseConfirmation).toBe(true);
    expect(e.licenseForbidden).toBe(false);
    expect(e.license?.verdict.verdict).toBe('requires_confirmation');
    expect(describeError(e)).toContain('Лицензия требует подтверждения');
  });

  it('a plain 403 (not admin, path outside the allowed dirs) has no license', async () => {
    const { c } = client(() =>
      json(
        {
          error: {
            code: 'permission_denied',
            message: 'needs an admin key',
            retryable: false,
            type: 'permission_error',
          },
        },
        403,
      ),
    );
    const e = (await c
      .genomeConvert({ model: 'm', codec: { policy: 'lossless' }, name: 'n' })
      .catch((x: unknown) => x)) as NanoApiError;
    expect(e.code).toBe('permission_denied');
    expect(e.license).toBeNull();
    expect(e.licenseForbidden).toBe(false);
  });

  it('a 403 with a license verdict is a license refusal', async () => {
    const { c } = client(() =>
      json(
        {
          error: { ...pfx.license409.error, code: 'permission_denied', type: 'permission_error' },
          license: pfx.licenseForbidden,
        },
        403,
      ),
    );
    const e = (await c
      .fusionMerge({ models: ['a', 'b'], method: { method: 'slerp', t: 0.5 }, name: 'm' })
      .catch((x: unknown) => x)) as NanoApiError;
    expect(e.licenseForbidden).toBe(true);
    expect(e.license?.verdict.verdict).toBe('forbidden');
  });

  it('library, license, hardware, genome and fusion routes', async () => {
    const { c, calls } = client(() => json({}));
    await c.modelFiles('qwen2.5-0.5b');
    await c.modelProvenance('qwen2.5-0.5b');
    await c.renameModel('m', 'New name');
    await c.cloneModel('m', { new_id: 'm2' });
    await c.moveModel('m', { destination: '/mnt/fast' });
    await c.exportModel('m', { destination: '/srv/out', format: 'safetensors' });
    await c.licenseEvaluate({ models: ['m'], operation: 'merge' });
    await c.licenseAccept({ models: ['m'], operation: 'local_use' });
    await c.licenseAcceptances();
    await c.hardwareReport();
    await c.hardwareReport({ bandwidth: true, disk: '/srv/models' });
    await c.hardwareRecommend('m', 4096);
    await c.genomeInspect('m.jng');
    await c.genomeVerify('m');
    await c.genomeConvert({
      model: 'm',
      codec: { policy: 'rtn', bits: 4, group: 128 },
      name: 'm-q4',
    });
    await c.fusionAnalyze({ models: ['a', 'b'], base: 'a' });
    await c.fusionMerge({
      models: ['a', 'b'],
      method: { method: 'linear', weights: [0.5, 0.5] },
      name: 'ab',
    });
    expect(
      calls.map((x) => `${x.init.method} ${x.url.replace('http://127.0.0.1:8690', '')}`),
    ).toEqual([
      'GET /api/v1/models/qwen2.5-0.5b/files',
      'GET /api/v1/models/qwen2.5-0.5b/provenance',
      'POST /api/v1/models/m/rename',
      'POST /api/v1/models/m/clone',
      'POST /api/v1/models/m/move',
      'POST /api/v1/models/m/export',
      'POST /api/v1/license/evaluate',
      'POST /api/v1/license/accept',
      'GET /api/v1/license/acceptances',
      'GET /api/v1/hardware/report',
      'GET /api/v1/hardware/report?bandwidth=true&disk=%2Fsrv%2Fmodels',
      'GET /api/v1/hardware/recommend?model=m&context=4096',
      'GET /api/v1/genome/inspect/m.jng',
      'POST /api/v1/genome/verify/m',
      'POST /api/v1/genome/convert',
      'POST /api/v1/fusion/analyze',
      'POST /api/v1/fusion/merge',
    ]);
    expect(body(calls[2]!.init)).toEqual({ display_name: 'New name' });
    expect(body(calls[14]!.init)).toEqual({
      model: 'm',
      codec: { policy: 'rtn', bits: 4, group: 128 },
      name: 'm-q4',
    });
    // Every call carries the key (the Web UI talks to a remote daemon with auth).
    for (const x of calls) {
      expect((x.init.headers as Record<string, string>).Authorization).toBe('Bearer jnk_k');
    }
  });

  it('download events: SSE without event names, keep-alives ignored, Bearer key sent', async () => {
    const frames =
      ':\n\n' +
      'data: {"type":"progress","job":"dl-1","bytes_done":500,"total":1000,"speed_bps":2048,"eta_secs":3}\n\n' +
      ':\n\n' +
      'data: {"type":"lagged","missed":4}\n\n' +
      'data: not json\n\n' +
      'data: {"type":"removed","job":"dl-1"}\n\n';
    const bytes = new TextEncoder().encode(frames);
    const { c, calls } = client(
      () =>
        new Response(
          new ReadableStream<Uint8Array>({
            start(ctl) {
              for (let i = 0; i < bytes.length; i += 7) ctl.enqueue(bytes.slice(i, i + 7));
              ctl.close();
            },
          }),
          { status: 200, headers: { 'content-type': 'text/event-stream' } },
        ),
    );
    const events: DownloadEvent[] = [];
    let opened = false;
    await c.streamDownloadEvents({ onEvent: (e) => events.push(e), onOpen: () => (opened = true) });
    expect(opened).toBe(true);
    expect(events.map((e) => e.type)).toEqual(['progress', 'lagged', 'removed']);
    expect(calls[0]?.url).toBe('http://127.0.0.1:8690/api/v1/downloads/events');
    expect((calls[0]?.init.headers as Record<string, string>).Authorization).toBe('Bearer jnk_k');
  });

  it('download events: an HTTP error before the stream is a NanoApiError', async () => {
    const { c } = client(() =>
      json(
        {
          error: {
            code: 'permission_denied',
            message: 'no key',
            retryable: false,
            type: 'authentication_error',
          },
        },
        401,
      ),
    );
    const e = (await c
      .streamDownloadEvents({ onEvent: () => {} })
      .catch((x: unknown) => x)) as NanoApiError;
    expect(e.status).toBe(401);
  });
});
