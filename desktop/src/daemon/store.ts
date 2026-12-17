import { create } from 'zustand';

import { NanoClient } from '../api/client';
import { NanoApiError } from '../api/errors';
import type { Health, Ready } from '../api/types';
import { readJson, removeKey, writeJson } from '../lib/storage';
import { translator } from '../shared/lib/i18n';
import { DEFAULT_URL, isSameOrigin, pageOrigin, resolveDaemonUrl } from './address';
import { daemonStart, daemonStatus, daemonStop, isTauri, type DaemonState } from './bridge';
import { daemonMessages } from './messages';

/**
 * Connection to the daemon. In the Tauri shell the Rust side finds a running daemon
 * (`<data_dir>/daemon.json` + `/health`) or starts `jafari-nano serve` as a sidecar. In a
 * browser the address is resolved by `address.ts`: the page origin when the daemon serves
 * this build (web mode, TD-050), otherwise the stored address, `VITE_NANO_URL` or the
 * default. Either way the UI then talks to the daemon over HTTP only, through one
 * `NanoClient`.
 *
 * Modes: `tauri` — the desktop shell (sidecar controls); `web` — the page is served by the
 * daemon it talks to (same origin: no sidecar, no CORS, paths are server paths); `browser` —
 * a development page pointed at some daemon.
 */
export type Phase = 'init' | 'connecting' | 'starting' | 'connected' | 'offline';
export type Mode = 'tauri' | 'web' | 'browser';

export { DEFAULT_URL };
const URL_KEY = 'jafari-nano.desktop.url';
const AUTOSTART_KEY = 'jafari-nano.desktop.autostart';
const POLL_MS = 5_000;

export interface ConnectionState {
  mode: Mode;
  phase: Phase;
  /** Native daemon state (Tauri only). */
  daemon: DaemonState | null;
  baseUrl: string;
  /** API key for a daemon with `api.require_auth`; kept in memory only. */
  apiKey: string | null;
  client: NanoClient | null;
  health: Health | null;
  ready: Ready | null;
  /** Why the last connection attempt failed (in the interface language at that moment). */
  error: string | null;
  /**
   * The daemon answers the Desktop shell but the webview cannot read it: it was started
   * without the Desktop origin in `api.cors_origins`.
   */
  corsBlocked: boolean;
  autoStart: boolean;
  busy: boolean;
  init: () => Promise<void>;
  connect: () => Promise<void>;
  start: () => Promise<void>;
  stop: () => Promise<void>;
  setApiKey: (key: string | null) => void;
  setBrowserUrl: (url: string) => void;
  /** Forget the typed address: back to the page origin (web) or the build default. */
  resetBrowserUrl: () => void;
  setAutoStart: (on: boolean) => void;
}

function browserUrl(stored = readJson<string | null>(URL_KEY, null)): string {
  return resolveDaemonUrl({
    stored,
    env: import.meta.env.VITE_NANO_URL as string | undefined,
    origin: pageOrigin(),
    dev: import.meta.env.DEV,
  });
}

function browserMode(url: string): Mode {
  return isSameOrigin(url, pageOrigin()) ? 'web' : 'browser';
}

const tr = (key: keyof typeof daemonMessages.ru, vars?: Record<string, string | number>) =>
  translator(daemonMessages)(key, vars);

let poller: ReturnType<typeof setInterval> | null = null;

export const useConnection = create<ConnectionState>((set, get) => {
  /** Probe `/health` + `/ready` through the webview; publish the client on success. */
  async function probe(baseUrl: string): Promise<boolean> {
    const client = new NanoClient({ baseUrl, apiKey: get().apiKey });
    try {
      const health = await client.health();
      const ready = await client.ready().catch(() => null);
      set({ client, health, ready, baseUrl, phase: 'connected', error: null, corsBlocked: false });
      return true;
    } catch (e) {
      const daemon = get().daemon;
      const cors =
        e instanceof NanoApiError && e.code === 'network' && daemon?.status === 'running';
      set({
        client: null,
        health: null,
        ready: null,
        phase: 'offline',
        corsBlocked: cors,
        error: cors
          ? tr('corsError')
          : e instanceof NanoApiError && e.code === 'network'
            ? tr('noAnswer', { url: baseUrl })
            : e instanceof Error
              ? e.message
              : String(e),
      });
      return false;
    }
  }

  function startPolling() {
    if (poller) return;
    poller = setInterval(async () => {
      const s = get();
      if (s.busy || s.phase === 'starting' || s.phase === 'connecting') return;
      if (s.phase === 'connected' && s.client) {
        try {
          const health = await s.client.health();
          const ready = await s.client.ready().catch(() => s.ready);
          set({ health, ready });
        } catch {
          // Lost it: ask the shell what happened, then fall back to offline.
          if (s.mode === 'tauri') {
            const daemon = await daemonStatus().catch(() => null);
            set({ daemon });
          }
          await probe(get().baseUrl);
        }
      } else if (s.phase === 'offline') {
        // Reconnect silently when a daemon appears (started from the CLI, for example).
        if (s.mode === 'tauri') {
          const daemon = await daemonStatus().catch(() => null);
          set({ daemon });
          if (daemon?.status === 'running' && daemon.address) await probe(daemon.address);
        } else {
          await probe(s.baseUrl);
        }
      }
    }, POLL_MS);
  }

  const initialUrl = isTauri() ? DEFAULT_URL : browserUrl();
  return {
    mode: isTauri() ? 'tauri' : browserMode(initialUrl),
    phase: 'init',
    daemon: null,
    baseUrl: initialUrl,
    apiKey: null,
    client: null,
    health: null,
    ready: null,
    error: null,
    corsBlocked: false,
    autoStart: readJson<boolean>(AUTOSTART_KEY, true),
    busy: false,

    async init() {
      if (get().phase !== 'init') return;
      await get().connect();
      if (
        get().mode === 'tauri' &&
        get().phase === 'offline' &&
        get().autoStart &&
        !get().corsBlocked
      ) {
        await get().start();
      }
      startPolling();
    },

    async connect() {
      set({ phase: 'connecting', busy: true });
      try {
        if (get().mode === 'tauri') {
          let daemon: DaemonState | null = null;
          try {
            daemon = await daemonStatus();
          } catch (e) {
            set({ phase: 'offline', error: tr('shellError', { error: String(e) }), daemon: null });
            return;
          }
          set({ daemon });
          if (daemon.status === 'running' && daemon.address) {
            await probe(daemon.address);
          } else {
            set({
              phase: 'offline',
              client: null,
              corsBlocked: false,
              error: daemon.error ?? tr('notRunning'),
            });
          }
        } else {
          await probe(get().baseUrl);
        }
      } finally {
        set({ busy: false });
      }
    },

    async start() {
      if (get().mode !== 'tauri') return;
      set({ phase: 'starting', busy: true, error: null });
      try {
        const daemon = await daemonStart();
        set({ daemon });
        if (daemon.status === 'running' && daemon.address) {
          await probe(daemon.address);
        } else {
          set({
            phase: 'offline',
            client: null,
            error: daemon.error ?? tr('startFailed'),
          });
        }
      } catch (e) {
        set({ phase: 'offline', client: null, error: String(e) });
      } finally {
        set({ busy: false });
      }
    },

    async stop() {
      if (get().mode !== 'tauri') return;
      set({ busy: true });
      try {
        const daemon = await daemonStop();
        set({
          daemon,
          client: null,
          health: null,
          ready: null,
          phase: daemon.status === 'running' ? get().phase : 'offline',
          error: daemon.error ?? (daemon.status === 'running' ? null : tr('stopped')),
        });
      } catch (e) {
        set({ error: String(e) });
      } finally {
        set({ busy: false });
      }
    },

    setApiKey(key) {
      const apiKey = key?.trim() || null;
      set({ apiKey });
      const { baseUrl, phase } = get();
      if (phase === 'connected' || phase === 'offline') {
        set({ client: new NanoClient({ baseUrl, apiKey }) });
        void probe(baseUrl);
      }
    },

    setBrowserUrl(url) {
      const u = url.trim().replace(/\/+$/, '');
      writeJson(URL_KEY, u);
      set({ baseUrl: u, mode: browserMode(u) });
      void get().connect();
    },

    resetBrowserUrl() {
      removeKey(URL_KEY);
      const u = browserUrl(null);
      set({ baseUrl: u, mode: browserMode(u) });
      void get().connect();
    },

    setAutoStart(on) {
      writeJson(AUTOSTART_KEY, on);
      set({ autoStart: on });
    },
  };
});

/** Test hook: stop the background poller. */
export function stopConnectionPolling() {
  if (poller) clearInterval(poller);
  poller = null;
}
