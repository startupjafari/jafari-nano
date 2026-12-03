import { create } from 'zustand';

import { NanoClient } from '../api/client';
import { NanoApiError } from '../api/errors';
import type { Health, Ready } from '../api/types';
import { readJson, writeJson } from '../lib/storage';
import { daemonStart, daemonStatus, daemonStop, isTauri, type DaemonState } from './bridge';

/**
 * Connection to the daemon. In the Tauri shell the Rust side finds a running daemon
 * (`<data_dir>/daemon.json` + `/health`) or starts `jafari-nano serve` as a sidecar; in a
 * plain browser (`vite preview`, e2e) the address comes from `VITE_NANO_URL` or the
 * default `http://127.0.0.1:8690`. Either way the UI then talks to the daemon over HTTP
 * only, through one `NanoClient`.
 */
export type Phase = 'init' | 'connecting' | 'starting' | 'connected' | 'offline';

export const DEFAULT_URL = 'http://127.0.0.1:8690';
const URL_KEY = 'jafari-nano.desktop.url';
const AUTOSTART_KEY = 'jafari-nano.desktop.autostart';
const POLL_MS = 5_000;

export interface ConnectionState {
  mode: 'tauri' | 'browser';
  phase: Phase;
  /** Native daemon state (Tauri only). */
  daemon: DaemonState | null;
  baseUrl: string;
  /** API key for a daemon with `api.require_auth`; kept in memory only. */
  apiKey: string | null;
  client: NanoClient | null;
  health: Health | null;
  ready: Ready | null;
  /** Why the last connection attempt failed (Russian, for the offline screen). */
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
  setAutoStart: (on: boolean) => void;
}

function browserUrl(): string {
  const env = import.meta.env.VITE_NANO_URL as string | undefined;
  return readJson<string | null>(URL_KEY, null) ?? env ?? DEFAULT_URL;
}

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
          ? 'Демон работает, но не разрешает запросы из Desktop (CORS).'
          : e instanceof NanoApiError && e.code === 'network'
            ? `Демон не отвечает по адресу ${baseUrl}.`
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

  return {
    mode: isTauri() ? 'tauri' : 'browser',
    phase: 'init',
    daemon: null,
    baseUrl: isTauri() ? DEFAULT_URL : browserUrl(),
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
            set({ phase: 'offline', error: `Оболочка Desktop: ${String(e)}`, daemon: null });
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
              error: daemon.error ?? 'Демон не запущен.',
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
            error: daemon.error ?? 'Не удалось запустить демон.',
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
          error: daemon.error ?? (daemon.status === 'running' ? null : 'Демон остановлен.'),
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
      set({ baseUrl: u });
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
