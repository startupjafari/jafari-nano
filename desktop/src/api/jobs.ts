import { translator } from '../shared/lib/i18n';
import type { NanoClient } from './client';
import { NanoApiError } from './errors';
import { apiMessages } from './messages';
import { isFinalJob, type Job } from './types';

/**
 * Poll a job until it reaches a final state (`succeeded | failed | cancelled`).
 * `onUpdate` sees every observed state; the final job is returned (not thrown on
 * `failed`: callers show `job.error`). Polling backs off from 250 ms to 1 s.
 */
export async function waitForJob(
  client: Pick<NanoClient, 'job'>,
  first: Job,
  opts: {
    onUpdate?: (j: Job) => void;
    signal?: AbortSignal;
    sleep?: (ms: number) => Promise<void>;
  } = {},
): Promise<Job> {
  const sleep = opts.sleep ?? ((ms: number) => new Promise<void>((r) => setTimeout(r, ms)));
  let job = first;
  opts.onUpdate?.(job);
  let delay = 250;
  while (!isFinalJob(job)) {
    if (opts.signal?.aborted) throw new NanoApiError('aborted', 'stopped watching the job');
    await sleep(delay);
    delay = Math.min(1000, delay * 2);
    job = await client.job(job.id);
    opts.onUpdate?.(job);
  }
  return job;
}

const t = translator;

/** Human name of a job kind; an unknown kind is shown as is. */
export function jobKindLabel(kind: string): string {
  const key = `job.${kind}` as keyof typeof apiMessages.ru;
  return key in apiMessages.ru ? t(apiMessages)(key) : kind;
}

export function jobStateLabel(state: string): string {
  const key = `state.${state}` as keyof typeof apiMessages.ru;
  return key in apiMessages.ru ? t(apiMessages)(key) : state;
}
