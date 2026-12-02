import { NanoClient } from '../api/client';
import type { Health, Ready } from '../api/types';
import { useConnection } from '../daemon/store';

export type Route = (url: URL, init: RequestInit) => Response | Promise<Response>;

export const jsonResponse = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

export const wireError = (code: string, message: string, status: number) =>
  jsonResponse(
    { error: { code, message, retryable: false, type: 'error', request_id: 'req-test' } },
    status,
  );

/** A request that never answers (to observe the loading state). */
export const pending: Route = () => new Promise<Response>(() => {});

/**
 * Put a connected client whose `fetch` is answered by `routes` (keyed by pathname) into
 * the connection store. Unknown paths answer 404 like the daemon.
 */
export function connectMock(
  routes: Record<string, Route | unknown>,
  ready: Ready,
  health?: Health,
) {
  const fetch = (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input));
    const r = routes[url.pathname];
    if (r === undefined)
      return Promise.resolve(wireError('not_found', `route ${url.pathname}`, 404));
    if (typeof r === 'function') return Promise.resolve((r as Route)(url, init ?? {}));
    return Promise.resolve(jsonResponse(r));
  };
  const client = new NanoClient({
    baseUrl: 'http://127.0.0.1:8690',
    fetch: fetch as typeof globalThis.fetch,
  });
  useConnection.setState({
    mode: 'browser',
    phase: 'connected',
    client,
    ready,
    health: health ?? { status: 'ok', version: '0.1.0', uptime_secs: 1 },
    error: null,
    corsBlocked: false,
  });
  return client;
}
