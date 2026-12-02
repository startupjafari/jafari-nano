import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';

import type { NanoClient } from '../api/client';
import { useConnection } from '../daemon/store';

export interface ApiState<T> {
  data: T | undefined;
  error: unknown;
  /** No data and no error yet: the first load is in progress. */
  loading: boolean;
  /** A refetch is in progress while older data is shown. */
  refreshing: boolean;
  refetch: () => void;
}

/**
 * Fetch from the API with the current connection. Keeps the last data while refetching,
 * aborts in-flight requests on unmount or when the inputs change, optionally polls.
 * Without a connection it stays idle (the shell shows the offline state).
 */
export function useApi<T>(
  fn: (client: NanoClient, signal: AbortSignal) => Promise<T>,
  deps: unknown[],
  opts: { intervalMs?: number; enabled?: boolean } = {},
): ApiState<T> {
  const client = useConnection((s) => s.client);
  const enabled = opts.enabled ?? true;
  const [state, setState] = useState<{
    key: unknown;
    tick: number;
    data: T | undefined;
    error: unknown;
  }>({
    key: null,
    tick: -1,
    data: undefined,
    error: null,
  });
  const [tick, setTick] = useState(0);
  const fnRef = useRef(fn);
  useLayoutEffect(() => {
    fnRef.current = fn;
  });
  // Results are tagged with the inputs they belong to: data of another connection or
  // other inputs is never shown.
  const key = JSON.stringify([client?.baseUrl ?? null, ...deps]);

  useEffect(() => {
    if (!client || !enabled) return;
    const ctl = new AbortController();
    const started = tick;
    fnRef
      .current(client, ctl.signal)
      .then((data) => {
        if (!ctl.signal.aborted) setState({ key, tick: started, data, error: null });
      })
      .catch((error: unknown) => {
        if (!ctl.signal.aborted) {
          setState((s) => ({
            key,
            tick: started,
            data: s.key === key ? s.data : undefined,
            error,
          }));
        }
      });
    return () => ctl.abort();
  }, [client, enabled, tick, key]);

  useEffect(() => {
    if (!client || !enabled || !opts.intervalMs) return;
    const t = setInterval(() => setTick((n) => n + 1), opts.intervalMs);
    return () => clearInterval(t);
  }, [client, enabled, opts.intervalMs]);

  const refetch = useCallback(() => setTick((n) => n + 1), []);
  const current = state.key === key;
  const data = current ? state.data : undefined;
  const error = current ? state.error : null;
  return {
    data,
    error,
    loading: data === undefined && !error && !!client && enabled,
    refreshing: data !== undefined && state.tick !== tick,
    refetch,
  };
}
