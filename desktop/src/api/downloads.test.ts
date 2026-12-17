import { describe, expect, it } from 'vitest';

import { downloadRunning } from '../test/platform-fixtures';
import {
  EMPTY_DOWNLOADS,
  downloadFraction,
  downloadsList,
  downloadsReducer,
  type DownloadsState,
} from './downloads';
import type { DownloadEvent } from './platform';

const snap = (): DownloadsState =>
  downloadsReducer(EMPTY_DOWNLOADS, { type: 'snapshot', downloads: [downloadRunning] });
const ev = (s: DownloadsState, event: DownloadEvent) =>
  downloadsReducer(s, { type: 'event', event });

describe('downloads reducer (snapshot + SSE events)', () => {
  it('a snapshot replaces the state and clears resync', () => {
    const s = snap();
    expect(downloadsList(s).map((d) => d.id)).toEqual(['dl-1']);
    expect(s.resync).toBe(false);
  });

  it('progress updates bytes, total, speed and ETA', () => {
    const s = ev(snap(), {
      type: 'progress',
      job: 'dl-1',
      bytes_done: 600,
      total: 1000,
      speed_bps: 4096,
      eta_secs: 2,
    });
    const d = s.byId['dl-1']!;
    expect(d.bytes_done).toBe(600);
    expect(d.speed_bps).toBe(4096);
    expect(d.eta_secs).toBe(2);
    expect(downloadFraction(d)).toBeCloseTo(0.6);
  });

  it('the first tick (0 B/s) does not erase a measured speed', () => {
    let s = ev(snap(), {
      type: 'progress',
      job: 'dl-1',
      bytes_done: 200,
      total: 1000,
      speed_bps: 1000,
      eta_secs: 8,
    });
    s = ev(s, {
      type: 'progress',
      job: 'dl-1',
      bytes_done: 200,
      total: null,
      speed_bps: 0,
      eta_secs: null,
    });
    expect(s.byId['dl-1']!.speed_bps).toBe(1000);
    expect(s.byId['dl-1']!.total_bytes).toBe(1000);
  });

  it('state changes; a paused download has no live speed; completion asks for a re-read', () => {
    let s = ev(snap(), {
      type: 'progress',
      job: 'dl-1',
      bytes_done: 200,
      total: 1000,
      speed_bps: 1000,
      eta_secs: 8,
    });
    s = ev(s, { type: 'state', job: 'dl-1', state: 'paused', error: null });
    expect(s.byId['dl-1']!.state).toBe('paused');
    expect(s.byId['dl-1']!.speed_bps).toBeNull();
    expect(s.resync).toBe(false);
    s = ev(s, { type: 'state', job: 'dl-1', state: 'completed', error: null });
    expect(s.resync).toBe(true); // registration result comes only with GET
  });

  it('file_state updates one file', () => {
    const s = ev(snap(), {
      type: 'file_state',
      job: 'dl-1',
      index: 0,
      rel_path: 'model.safetensors',
      state: 'failed',
      reused: false,
      error: 'sha256 mismatch',
    });
    expect(s.byId['dl-1']!.files[0]).toMatchObject({ state: 'failed', error: 'sha256 mismatch' });
  });

  it('removed drops the record; an unknown removal is ignored', () => {
    expect(downloadsList(ev(snap(), { type: 'removed', job: 'dl-1' }))).toEqual([]);
    expect(ev(snap(), { type: 'removed', job: 'nope' })).toEqual(snap());
  });

  it('lagged and events for unknown downloads request a resync instead of guessing', () => {
    expect(ev(snap(), { type: 'lagged', missed: 3 }).resync).toBe(true);
    const s = ev(snap(), {
      type: 'progress',
      job: 'other',
      bytes_done: 1,
      total: 2,
      speed_bps: 1,
      eta_secs: 1,
    });
    expect(s.resync).toBe(true);
    expect(s.byId.other).toBeUndefined();
  });

  it('upsert adds a new download first (enqueued from this window)', () => {
    const s = downloadsReducer(snap(), {
      type: 'upsert',
      download: { ...downloadRunning, id: 'dl-2' },
    });
    expect(downloadsList(s).map((d) => d.id)).toEqual(['dl-2', 'dl-1']);
  });

  it('fraction is null when the size is unknown', () => {
    expect(downloadFraction({ bytes_done: 5, total_bytes: null })).toBeNull();
  });
});
