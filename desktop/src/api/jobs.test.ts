import { describe, expect, it, vi } from 'vitest';

import { NanoApiError } from './errors';
import { waitForJob } from './jobs';
import type { Job, JobEvent, JobLogEvent, JobState } from './types';

const job = (state: JobState, progress: number | null = null): Job => ({
  id: 'j1',
  kind: 'model_load',
  state,
  progress,
  message: null,
  created_at: 0,
  started_at: null,
  finished_at: null,
  cancel_requested: false,
  result: null,
  error: null,
});

describe('waitForJob', () => {
  it('polls with backoff until the job is final and reports every update', async () => {
    const seq = [job('running', 0.5), job('running', 0.9), job('succeeded', 1)];
    const client = { job: vi.fn(() => Promise.resolve(seq.shift()!)) };
    const delays: number[] = [];
    const updates: (number | null)[] = [];
    const done = await waitForJob(client, job('queued'), {
      sleep: (ms) => {
        delays.push(ms);
        return Promise.resolve();
      },
      onUpdate: (j) => updates.push(j.progress),
    });
    expect(done.state).toBe('succeeded');
    expect(delays).toEqual([250, 500, 1000]);
    expect(updates).toEqual([null, 0.5, 0.9, 1]);
    expect(client.job).toHaveBeenCalledTimes(3);
  });

  it('returns a final job at once', async () => {
    const client = { job: vi.fn() };
    await expect(waitForJob(client, job('failed'))).resolves.toMatchObject({ state: 'failed' });
    expect(client.job).not.toHaveBeenCalled();
  });

  it('stops watching when aborted', async () => {
    const ctl = new AbortController();
    ctl.abort();
    const client = { job: vi.fn() };
    await expect(waitForJob(client, job('running'), { signal: ctl.signal })).rejects.toMatchObject({
      code: 'aborted',
    });
  });
});

type StreamHandlers = {
  onEvent: (e: JobEvent, id: string | null) => void;
  onOpen?: () => void;
  signal?: AbortSignal;
  lastEventId?: string | null;
};

/** A fake `streamJobEvents`: each call plays the next script (frames, then an outcome). */
function streams(scripts: { frames: [JobEvent, string | null][]; end?: 'close' | NanoApiError }[]) {
  const seen: (string | null | undefined)[] = [];
  const fn = vi.fn((id: string, h: StreamHandlers) => {
    expect(id).toBe('j1');
    seen.push(h.lastEventId);
    const script = scripts.shift();
    if (!script) return Promise.reject(new Error('no more scripts'));
    if (script.end instanceof NanoApiError && script.frames.length === 0) {
      return Promise.reject(script.end);
    }
    h.onOpen?.();
    for (const [e, sid] of script.frames) h.onEvent(e, sid);
    return script.end instanceof NanoApiError ? Promise.reject(script.end) : Promise.resolve();
  });
  return { fn, seen };
}

const noSleep = () => Promise.resolve();

describe('waitForJob over the event stream', () => {
  it('follows snapshot → state → progress → done without polling', async () => {
    const s = streams([
      {
        frames: [
          [{ type: 'snapshot', job: job('queued') }, '1'],
          [{ type: 'state', job: job('running', 0) }, '2'],
          [
            {
              type: 'progress',
              id: 'j1',
              progress: 0.42,
              stage: { name: 'quantize', index: 1, count: 3, fraction: 0.26 },
              message: 'layer 7/28',
            },
            '3',
          ],
          [{ type: 'log', id: 'j1', seq: 4, ts: 1765000000, line: 'loaded 272 tensors' }, '4'],
          [{ type: 'done', job: job('succeeded', 1) }, '5'],
        ],
      },
    ]);
    const client = { job: vi.fn(), streamJobEvents: s.fn };
    const updates: Job[] = [];
    const logs: JobLogEvent[] = [];
    const done = await waitForJob(client, job('queued'), {
      onUpdate: (j) => updates.push(j),
      onLog: (l) => logs.push(l),
      sleep: noSleep,
    });
    expect(done.state).toBe('succeeded');
    expect(client.job).not.toHaveBeenCalled();
    expect(updates.map((j) => [j.state, j.progress])).toEqual([
      ['queued', null],
      ['queued', null],
      ['running', 0],
      ['running', 0.42],
      ['succeeded', 1],
    ]);
    // A progress frame is folded into the last full record.
    expect(updates[3]).toMatchObject({
      kind: 'model_load',
      message: 'layer 7/28',
      stage: { name: 'quantize', index: 1 },
    });
    expect(logs.map((l) => l.line)).toEqual(['loaded 272 tensors']);
  });

  it('a dropped stream is reopened with Last-Event-ID', async () => {
    const s = streams([
      {
        frames: [
          [{ type: 'snapshot', job: job('running', 0.1) }, '7'],
          [{ type: 'progress', id: 'j1', progress: 0.3, stage: null, message: null }, '8'],
        ],
        end: new NanoApiError('network', 'connection reset'),
      },
      {
        frames: [
          [{ type: 'snapshot', job: job('running', 0.5) }, '9'],
          [{ type: 'done', job: job('succeeded', 1) }, '10'],
        ],
      },
    ]);
    const client = { job: vi.fn(), streamJobEvents: s.fn };
    const done = await waitForJob(client, job('running'), { sleep: noSleep });
    expect(done.state).toBe('succeeded');
    expect(s.seen).toEqual([null, '8']);
    expect(client.job).not.toHaveBeenCalled();
  });

  it('503 (too many streams) falls back to polling at once', async () => {
    const s = streams([
      {
        frames: [],
        end: new NanoApiError('resource_exhausted', 'too many event streams', {
          status: 503,
          retryAfterMs: 5000,
        }),
      },
    ]);
    const seq = [job('running', 0.5), job('succeeded', 1)];
    const client = { job: vi.fn(() => Promise.resolve(seq.shift()!)), streamJobEvents: s.fn };
    const done = await waitForJob(client, job('queued'), { sleep: noSleep });
    expect(done.state).toBe('succeeded');
    expect(s.fn).toHaveBeenCalledTimes(1);
    expect(client.job).toHaveBeenCalledTimes(2);
  });

  it('an older daemon without the events route (404) is polled', async () => {
    const s = streams([
      {
        frames: [],
        end: new NanoApiError('not_found', 'route /api/v1/jobs/j1/events', { status: 404 }),
      },
    ]);
    const client = {
      job: vi.fn(() => Promise.resolve(job('failed'))),
      streamJobEvents: s.fn,
    };
    await expect(waitForJob(client, job('running'), { sleep: noSleep })).resolves.toMatchObject({
      state: 'failed',
    });
    expect(client.job).toHaveBeenCalledTimes(1);
  });

  it('a stream that keeps closing without `done` is given up after two reconnects', async () => {
    const running: { frames: [JobEvent, string | null][] } = {
      frames: [[{ type: 'snapshot', job: job('running') }, '1']],
    };
    const s = streams([running, running, running]);
    const client = {
      job: vi.fn(() => Promise.resolve(job('succeeded', 1))),
      streamJobEvents: s.fn,
    };
    const done = await waitForJob(client, job('running'), { sleep: noSleep });
    expect(done.state).toBe('succeeded');
    expect(s.fn).toHaveBeenCalledTimes(3);
    expect(client.job).toHaveBeenCalledTimes(1);
  });

  it('a final snapshot ends the wait even without `done`', async () => {
    const s = streams([{ frames: [[{ type: 'snapshot', job: job('cancelled') }, '1']] }]);
    const client = { job: vi.fn(), streamJobEvents: s.fn };
    await expect(waitForJob(client, job('running'), { sleep: noSleep })).resolves.toMatchObject({
      state: 'cancelled',
    });
    expect(client.job).not.toHaveBeenCalled();
  });

  it('aborting while the stream is open stops watching', async () => {
    const ctl = new AbortController();
    const client = {
      job: vi.fn(),
      streamJobEvents: vi.fn(
        (_id: string, h: StreamHandlers) =>
          new Promise<void>((_r, reject) => {
            h.signal?.addEventListener('abort', () =>
              reject(new NanoApiError('aborted', 'cancelled')),
            );
          }),
      ),
    };
    const p = waitForJob(client, job('running'), { signal: ctl.signal, sleep: noSleep });
    ctl.abort();
    await expect(p).rejects.toMatchObject({ code: 'aborted' });
    expect(client.job).not.toHaveBeenCalled();
  });
});

describe('waitForJob polling under rate limits', () => {
  const limited = (retryAfterMs: number | null) =>
    new NanoApiError('rate_limited', 'too many requests', { status: 429, retryAfterMs });

  it('429 waits Retry-After and goes on instead of aborting the watch', async () => {
    const answers: (Job | NanoApiError)[] = [
      job('running', 0.2),
      limited(3000),
      job('running', 0.6),
      job('succeeded', 1),
    ];
    const client = {
      job: vi.fn(() => {
        const a = answers.shift()!;
        return a instanceof NanoApiError ? Promise.reject(a) : Promise.resolve(a);
      }),
    };
    const delays: number[] = [];
    const done = await waitForJob(client, job('queued'), {
      sleep: (ms) => {
        delays.push(ms);
        return Promise.resolve();
      },
    });
    expect(done.state).toBe('succeeded');
    // 250 → poll, 500 → 429, Retry-After 3 s, 500 again → poll, 1000 → final.
    expect(delays).toEqual([250, 500, 3000, 500, 1000]);
    expect(client.job).toHaveBeenCalledTimes(4);
  });

  it('429 without Retry-After backs off 1 s, 2 s, … and resets after a success', async () => {
    const answers: (Job | NanoApiError)[] = [
      limited(null),
      limited(null),
      job('running', 0.5),
      limited(null),
      job('succeeded', 1),
    ];
    const client = {
      job: vi.fn(() => {
        const a = answers.shift()!;
        return a instanceof NanoApiError ? Promise.reject(a) : Promise.resolve(a);
      }),
    };
    const delays: number[] = [];
    await waitForJob(client, job('queued'), {
      sleep: (ms) => {
        delays.push(ms);
        return Promise.resolve();
      },
    });
    expect(delays).toEqual([250, 1000, 250, 2000, 250, 500, 1000, 500]);
  });

  it('other errors still end the watch', async () => {
    const client = {
      job: vi.fn(() => Promise.reject(new NanoApiError('not_found', 'no job', { status: 404 }))),
    };
    await expect(waitForJob(client, job('running'), { sleep: noSleep })).rejects.toMatchObject({
      code: 'not_found',
    });
  });

  it('a long Retry-After wait is cut short by abort', async () => {
    vi.useFakeTimers();
    try {
      const ctl = new AbortController();
      const client = { job: vi.fn(() => Promise.reject(limited(60_000))) };
      const p = waitForJob(client, job('running'), { signal: ctl.signal });
      const settled = expect(p).rejects.toMatchObject({ code: 'aborted' });
      await vi.advanceTimersByTimeAsync(250);
      expect(client.job).toHaveBeenCalledTimes(1);
      ctl.abort();
      await settled;
    } finally {
      vi.useRealTimers();
    }
  });
});
