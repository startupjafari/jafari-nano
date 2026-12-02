import { invoke } from '@tauri-apps/api/core';

/**
 * The Desktop's only native surface: daemon (sidecar) management in the Tauri shell
 * (`src-tauri/src/daemon.rs`). Four commands, nothing else crosses IPC: all engine data
 * comes over HTTP from the daemon (`src/api`).
 */
export interface DaemonState {
  /** `running`: a daemon answers `/health` at `address`. */
  status: 'running' | 'stopped' | 'error';
  /** Base URL, e.g. `http://127.0.0.1:8690`. */
  address: string | null;
  /** `sidecar` = started by this Desktop (it stops it on exit); `external` = found running. */
  owner: 'sidecar' | 'external' | null;
  pid: number | null;
  version: string | null;
  authRequired: boolean;
  /** Data directory where `daemon.json` is looked for. */
  dataDir: string | null;
  /** Resolved `jafari-nano` binary (for starting a sidecar), if found. */
  binary: string | null;
  error: string | null;
  /** Last lines the sidecar wrote to stderr (diagnostics when it fails to start). */
  log: string[];
}

export const DAEMON_COMMANDS = [
  'daemon_status',
  'daemon_start',
  'daemon_stop',
  'daemon_log',
] as const;

export function isTauri(): boolean {
  return typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window;
}

export function daemonStatus(): Promise<DaemonState> {
  return invoke<DaemonState>('daemon_status');
}

/** Connect to a running daemon or start `jafari-nano serve` as a sidecar. */
export function daemonStart(): Promise<DaemonState> {
  return invoke<DaemonState>('daemon_start');
}

/** Stop the sidecar. Refused (error in the state) for a daemon this Desktop did not start. */
export function daemonStop(): Promise<DaemonState> {
  return invoke<DaemonState>('daemon_stop');
}

export function daemonLog(): Promise<string[]> {
  return invoke<string[]>('daemon_log');
}
