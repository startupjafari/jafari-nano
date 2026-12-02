import { describe, expect, it, vi } from 'vitest';

import { waitForJob } from './jobs';
import type { Job, JobState } from './types';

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
