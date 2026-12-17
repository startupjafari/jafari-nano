import type { DownloadEvent, DownloadState, DownloadView } from './platform';

/**
 * Live state of the download queue: a snapshot from `GET /api/v1/downloads` folded with the
 * events of `GET /api/v1/downloads/events`. The daemon sends no snapshot on the stream, and a
 * slow client gets a `lagged` frame instead of the events it missed — both are answered by a
 * fresh `GET` (`resync`), never by guessing.
 *
 * Pure: `(state, event) → state`, so it is tested without a network and used by a React
 * reducer as is.
 */
export interface DownloadsState {
  /** Download records by id, in the order the daemon listed them (new ones first). */
  byId: Record<string, DownloadView>;
  order: string[];
  /** A full `GET /api/v1/downloads` is needed: an event named an unknown download, or `lagged`. */
  resync: boolean;
}

export const EMPTY_DOWNLOADS: DownloadsState = { byId: {}, order: [], resync: false };

export type DownloadsAction =
  | { type: 'snapshot'; downloads: DownloadView[] }
  | { type: 'event'; event: DownloadEvent }
  | { type: 'upsert'; download: DownloadView };

/** States in which the daemon reports live speed/ETA (`progress` every 500 ms). */
export const ACTIVE_DOWNLOAD_STATES: readonly DownloadState[] = ['queued', 'running', 'verifying'];

export function isFinalDownload(state: DownloadState): boolean {
  return state === 'completed' || state === 'failed' || state === 'cancelled';
}

function upsert(s: DownloadsState, d: DownloadView): DownloadsState {
  const known = d.id in s.byId;
  return {
    ...s,
    byId: { ...s.byId, [d.id]: d },
    order: known ? s.order : [d.id, ...s.order],
  };
}

export function downloadsReducer(s: DownloadsState, a: DownloadsAction): DownloadsState {
  switch (a.type) {
    case 'snapshot': {
      const byId: Record<string, DownloadView> = {};
      for (const d of a.downloads) byId[d.id] = d;
      return { byId, order: a.downloads.map((d) => d.id), resync: false };
    }
    case 'upsert':
      return upsert(s, a.download);
    case 'event':
      return applyEvent(s, a.event);
  }
}

function applyEvent(s: DownloadsState, e: DownloadEvent): DownloadsState {
  if (e.type === 'lagged') return { ...s, resync: true };
  if (e.type === 'removed') {
    if (!(e.job in s.byId)) return s;
    const byId = { ...s.byId };
    delete byId[e.job];
    return { ...s, byId, order: s.order.filter((id) => id !== e.job) };
  }
  const d = s.byId[e.job];
  // A download this client has not seen yet (enqueued elsewhere): fetch the list.
  if (!d) return { ...s, resync: true };
  switch (e.type) {
    case 'state': {
      const final = isFinalDownload(e.state);
      const next: DownloadView = {
        ...d,
        state: e.state,
        error: e.error,
        error_code: e.error_code,
        error_params: e.error_params,
        // Speed and ETA are live values: they mean nothing once the download stopped.
        speed_bps: e.state === 'running' || e.state === 'verifying' ? d.speed_bps : null,
        eta_secs: e.state === 'running' || e.state === 'verifying' ? d.eta_secs : null,
      };
      // `completed` arrives after the registration hook ran; the event does not carry the
      // registration result, so the record is re-read.
      return { ...s, byId: { ...s.byId, [d.id]: next }, resync: s.resync || final };
    }
    case 'file_state': {
      const files = d.files.map((f) =>
        f.index === e.index
          ? {
              ...f,
              state: e.state,
              reused: e.reused,
              error: e.error,
              error_code: e.error_code,
              error_params: e.error_params,
              rel_path: e.rel_path,
            }
          : f,
      );
      return { ...s, byId: { ...s.byId, [d.id]: { ...d, files } } };
    }
    case 'progress': {
      const next: DownloadView = {
        ...d,
        bytes_done: e.bytes_done,
        total_bytes: e.total ?? d.total_bytes,
        // The first tick reports 0 B/s: it is "not measured yet", not "stalled".
        speed_bps: e.speed_bps > 0 ? e.speed_bps : d.speed_bps,
        eta_secs: e.eta_secs,
      };
      return { ...s, byId: { ...s.byId, [d.id]: next } };
    }
  }
}

/** The list in display order. */
export function downloadsList(s: DownloadsState): DownloadView[] {
  return s.order.map((id) => s.byId[id]).filter((d): d is DownloadView => d !== undefined);
}

/** Fraction done in [0, 1], or `null` when the total size is unknown. */
export function downloadFraction(
  d: Pick<DownloadView, 'bytes_done' | 'total_bytes'>,
): number | null {
  if (!d.total_bytes || d.total_bytes <= 0) return null;
  return Math.min(1, Math.max(0, d.bytes_done / d.total_bytes));
}
