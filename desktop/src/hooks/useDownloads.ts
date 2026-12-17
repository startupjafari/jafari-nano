import { useCallback, useEffect, useReducer, useRef, useState } from 'react';

import { EMPTY_DOWNLOADS, downloadsList, downloadsReducer } from '../api/downloads';
import type { DownloadSettings, DownloadView } from '../api/platform';
import { useConnection } from '../daemon/store';

/** Reconnect delays of the event stream, ms (then the last one repeats). */
const BACKOFF_MS = [1_000, 2_000, 5_000, 10_000];
/**
 * How long an open stream may stay silent before the list is read with `GET` anyway (an older
 * daemon sends no snapshot, and an idle queue sends no events either). A current daemon writes
 * the snapshot right after the headers.
 */
const SNAPSHOT_WAIT_MS = 500;
/** The same, before the stream answered at all (a daemon slow to accept the connection). */
const OPEN_WAIT_MS = 3_000;

export interface DownloadsFeed {
  /** The queue in display order (`undefined` until the first snapshot). */
  downloads: DownloadView[] | undefined;
  settings: DownloadSettings | undefined;
  /** The SSE stream is open: progress is live. */
  live: boolean;
  /** The last snapshot or stream error (shown, data kept). */
  error: unknown;
  loading: boolean;
  /** Re-read the list (after an action). */
  refetch: () => void;
  /** Put a record returned by an action (pause/resume/enqueue) into the list at once. */
  upsert: (d: DownloadView) => void;
}

/**
 * The download queue, live: the events of `GET /api/v1/downloads/events` folded into a list
 * (`api/downloads.ts`). Current daemons open the stream (and answer `lagged`) with a snapshot,
 * so no `GET` is needed; the list is still read with `GET /api/v1/downloads` when the stream
 * sends no snapshot (an older daemon: its first frame is not one, or it stays silent for
 * a moment), when the stream cannot be opened (`503` — too many streams — or the
 * daemon is unreachable: the list is then re-read on every reconnect attempt), and whenever
 * the reducer asks for it (an unknown download, a finished one — its registration result comes
 * only with GET). A dropped stream reconnects with backoff; everything stops on unmount.
 */
export function useDownloads(): DownloadsFeed {
  const client = useConnection((s) => s.client);
  const [state, dispatch] = useReducer(downloadsReducer, EMPTY_DOWNLOADS);
  const [settings, setSettings] = useState<DownloadSettings | undefined>();
  const [loaded, setLoaded] = useState(false);
  const [live, setLive] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const fetching = useRef(false);
  const again = useRef(false);

  const refetch = useCallback(() => {
    if (!client) return;
    if (fetching.current) {
      // A snapshot is in flight and may predate what triggered this call: read once more.
      again.current = true;
      return;
    }
    fetching.current = true;
    void (async () => {
      do {
        again.current = false;
        try {
          const r = await client.downloads();
          dispatch({ type: 'snapshot', downloads: r.downloads });
          setSettings(r.settings);
          setLoaded(true);
          setError(null);
        } catch (e) {
          setError(e);
        }
      } while (again.current);
      fetching.current = false;
    })();
  }, [client]);

  // The stream, with reconnects.
  useEffect(() => {
    if (!client) return;
    const ctl = new AbortController();
    let attempt = 0;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let waitSnapshot: ReturnType<typeof setTimeout> | null = null;
    const stopWaiting = () => {
      if (waitSnapshot) clearTimeout(waitSnapshot);
      waitSnapshot = null;
    };
    const waitFor = (ms: number) => {
      stopWaiting();
      waitSnapshot = setTimeout(() => {
        waitSnapshot = null;
        refetch();
      }, ms);
    };
    const connect = () => {
      if (ctl.signal.aborted) return;
      let first = true;
      waitFor(OPEN_WAIT_MS);
      client
        .streamDownloadEvents({
          signal: ctl.signal,
          onOpen: () => {
            attempt = 0;
            setLive(true);
            dispatch({ type: 'opened' });
            if (waitSnapshot) waitFor(SNAPSHOT_WAIT_MS);
          },
          onEvent: (event) => {
            if (event.type === 'snapshot') {
              stopWaiting();
              setSettings(event.settings);
              setLoaded(true);
              setError(null);
            } else if (first && waitSnapshot) {
              // An older daemon: no snapshot on this stream.
              stopWaiting();
              refetch();
            }
            first = false;
            dispatch({ type: 'event', event });
          },
        })
        .catch((e: unknown) => {
          if (ctl.signal.aborted) return;
          setError(e);
          // No stream (cap reached, daemon gone): keep the list as fresh as a GET can.
          stopWaiting();
          refetch();
        })
        .finally(() => {
          if (ctl.signal.aborted) return;
          stopWaiting();
          setLive(false);
          const delay = BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)]!;
          attempt++;
          timer = setTimeout(connect, delay);
        });
    };
    connect();
    return () => {
      ctl.abort();
      if (timer) clearTimeout(timer);
      stopWaiting();
      setLive(false);
    };
  }, [client, refetch]);

  // The reducer asked for a fresh list.
  useEffect(() => {
    if (state.resync) refetch();
  }, [state.resync, refetch]);

  const upsert = useCallback((d: DownloadView) => dispatch({ type: 'upsert', download: d }), []);

  return {
    downloads: loaded ? downloadsList(state) : undefined,
    settings,
    live,
    error,
    loading: !loaded && !error,
    refetch,
    upsert,
  };
}
