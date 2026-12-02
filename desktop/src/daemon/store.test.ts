import { mockIPC } from '@tauri-apps/api/mocks';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { DaemonState } from './bridge';

const health = { status: 'ok', version: '0.1.0', uptime_secs: 3 };
const ready = {
  ready: true,
  status: 'ready',
  capabilities: {
    chat: true,
    router: true,
    local_inference: true,
    embeddings: false,
    auth_required: false,
  },
  notes: [],
};

function daemon(over: Partial<DaemonState>): DaemonState {
  return {
    status: 'stopped',
    address: null,
    owner: null,
    pid: null,
    version: null,
    authRequired: false,
    dataDir: '/data',
    binary: '/bin/jafari-nano',
    error: null,
    log: [],
    ...over,
  };
}

function stubFetch(ok: boolean) {
  const fetch = vi.fn((input: RequestInfo | URL) => {
    if (!ok) return Promise.reject(new TypeError('Failed to fetch'));
    const url = String(input);
    const body = url.endsWith('/health') ? health : ready;
    return Promise.resolve(new Response(JSON.stringify(body), { status: 200 }));
  });
  vi.stubGlobal('fetch', fetch);
  return fetch;
}

async function freshStore() {
  vi.resetModules();
  return import('./store');
}

describe('useConnection (browser mode)', () => {
  let mod: Awaited<ReturnType<typeof freshStore>> | null = null;
  beforeEach(() => localStorage.clear());
  afterEach(() => {
    mod?.stopConnectionPolling();
    vi.unstubAllGlobals();
  });

  it('connects over HTTP to the default address', async () => {
    const fetch = stubFetch(true);
    mod = await freshStore();
    const s = mod.useConnection;
    expect(s.getState().mode).toBe('browser');
    await s.getState().connect();
    expect(s.getState()).toMatchObject({ phase: 'connected', health, ready, error: null });
    expect(s.getState().client?.baseUrl).toBe(mod.DEFAULT_URL);
    expect(String(fetch.mock.calls[0]?.[0])).toBe('http://127.0.0.1:8690/health');
  });

  it('goes offline with an honest reason when nothing answers', async () => {
    stubFetch(false);
    mod = await freshStore();
    const s = mod.useConnection;
    await s.getState().connect();
    expect(s.getState()).toMatchObject({ phase: 'offline', client: null, corsBlocked: false });
    expect(s.getState().error).toContain('не отвечает');
  });

  it('remembers a custom address', async () => {
    stubFetch(true);
    mod = await freshStore();
    mod.useConnection.getState().setBrowserUrl('http://127.0.0.1:9100/');
    await vi.waitFor(() => expect(mod!.useConnection.getState().phase).toBe('connected'));
    expect(mod.useConnection.getState().baseUrl).toBe('http://127.0.0.1:9100');
    expect(JSON.parse(localStorage.getItem('jafari-nano.desktop.url')!)).toBe(
      'http://127.0.0.1:9100',
    );
  });
});

describe('useConnection (Tauri shell)', () => {
  let mod: Awaited<ReturnType<typeof freshStore>> | null = null;
  beforeEach(() => localStorage.clear());
  afterEach(() => {
    mod?.stopConnectionPolling();
    vi.unstubAllGlobals();
  });

  it('starts a sidecar when no daemon runs, then talks HTTP to the address it reports', async () => {
    const calls: string[] = [];
    mockIPC((cmd) => {
      calls.push(cmd);
      if (cmd === 'daemon_status') return daemon({});
      if (cmd === 'daemon_start')
        return daemon({
          status: 'running',
          address: 'http://127.0.0.1:8691',
          owner: 'sidecar',
          pid: 42,
        });
      throw new Error(`unexpected ${cmd}`);
    });
    const fetch = stubFetch(true);
    mod = await freshStore();
    const s = mod.useConnection;
    expect(s.getState().mode).toBe('tauri');
    await s.getState().init();
    expect(calls).toEqual(['daemon_status', 'daemon_start']);
    expect(s.getState()).toMatchObject({ phase: 'connected' });
    expect(s.getState().daemon?.owner).toBe('sidecar');
    expect(String(fetch.mock.calls[0]?.[0])).toBe('http://127.0.0.1:8691/health');
  });

  it('does not start a second daemon when the found one refuses the Desktop origin (CORS)', async () => {
    const calls: string[] = [];
    mockIPC((cmd) => {
      calls.push(cmd);
      return daemon({
        status: 'running',
        address: 'http://127.0.0.1:8690',
        owner: 'external',
        pid: 7,
      });
    });
    stubFetch(false);
    mod = await freshStore();
    const s = mod.useConnection;
    await s.getState().init();
    expect(calls).toEqual(['daemon_status']);
    expect(s.getState()).toMatchObject({ phase: 'offline', corsBlocked: true });
  });

  it('respects autostart = off', async () => {
    const calls: string[] = [];
    mockIPC((cmd) => {
      calls.push(cmd);
      return daemon({});
    });
    stubFetch(true);
    localStorage.setItem('jafari-nano.desktop.autostart', 'false');
    mod = await freshStore();
    await mod.useConnection.getState().init();
    expect(calls).toEqual(['daemon_status']);
    expect(mod.useConnection.getState().phase).toBe('offline');
  });
});
