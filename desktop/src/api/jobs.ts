import { translator } from '../shared/lib/i18n';
import type { NanoClient } from './client';
import { NanoApiError } from './errors';
import { apiMessages } from './messages';
import { applyJobProgress, isFinalJob, type Job, type JobLogEvent } from './types';

/** Stream reconnects (with `Last-Event-ID`) before falling back to polling. */
const STREAM_RECONNECTS = 2;
/** Polling backs off from 250 ms to 1 s. */
const POLL_MIN_MS = 250;
const POLL_MAX_MS = 1_000;
/** Waits after `429 rate_limited` without a `Retry-After`: 1 s doubling up to 30 s. */
const RATE_LIMIT_MIN_MS = 1_000;
const RATE_LIMIT_MAX_MS = 30_000;

export interface WaitForJobOptions {
  /** Every observed state of the job (the first one included). */
  onUpdate?: (j: Job) => void;
  /** Status lines of the job (only while it is followed by the event stream). */
  onLog?: (line: JobLogEvent) => void;
  signal?: AbortSignal;
  /** Injected for tests. Should resolve early when `signal` aborts. */
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
}

function abortableSleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise<void>((resolve) => {
    if (signal?.aborted) return resolve();
    const done = () => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', done);
      resolve();
    };
    const timer = setTimeout(done, ms);
    signal?.addEventListener('abort', done, { once: true });
  });
}

const aborted = () => new NanoApiError('aborted', 'stopped watching the job');

/**
 * Follow a job until it reaches a final state (`succeeded | failed | cancelled`).
 *
 * The job is followed by its event stream (`GET /api/v1/jobs/{id}/events`) when the client
 * has one: a dropped stream is reopened with `Last-Event-ID` up to twice. When the stream is
 * not available — `503 resource_exhausted` (too many streams), `404` (an older daemon without
 * the route), repeated network drops — the job is polled instead (250 ms → 1 s); a
 * `429 rate_limited` while polling waits `Retry-After` (or backs off) and goes on.
 *
 * `onUpdate` sees every observed state; the final job is returned (not thrown on `failed`:
 * callers show `job.error`).
 */
export async function waitForJob(
  client: Pick<NanoClient, 'job'> & Partial<Pick<NanoClient, 'streamJobEvents'>>,
  first: Job,
  opts: WaitForJobOptions = {},
): Promise<Job> {
  const sleep = opts.sleep ?? abortableSleep;
  let job = first;
  const update = (j: Job) => {
    job = j;
    opts.onUpdate?.(j);
  };
  update(first);
  if (isFinalJob(job)) return job;
  if (client.streamJobEvents) {
    const final = await followStream(client as Pick<NanoClient, 'streamJobEvents'>, job, update, {
      ...opts,
      sleep,
    });
    if (final) return final;
  }
  return poll(client, job, update, { ...opts, sleep });
}

/**
 * The stream part of `waitForJob`: the final job, or `null` when the caller should poll.
 * Throws only `aborted`.
 */
async function followStream(
  client: Pick<NanoClient, 'streamJobEvents'>,
  first: Job,
  update: (j: Job) => void,
  opts: WaitForJobOptions & { sleep: NonNullable<WaitForJobOptions['sleep']> },
): Promise<Job | null> {
  let job = first;
  let lastEventId: string | null = null;
  for (let attempt = 0; attempt <= STREAM_RECONNECTS; attempt++) {
    if (opts.signal?.aborted) throw aborted();
    if (attempt > 0) {
      await opts.sleep(500 * attempt, opts.signal);
      if (opts.signal?.aborted) throw aborted();
    }
    // Assigned from the event callback (a box: flow analysis does not see closures).
    const seen: { final: Job | null } = { final: null };
    try {
      await client.streamJobEvents(job.id, {
        signal: opts.signal,
        lastEventId,
        onEvent: (e, id) => {
          if (id) lastEventId = id;
          switch (e.type) {
            case 'snapshot':
            case 'state':
              job = e.job;
              update(job);
              break;
            case 'progress':
              if (e.id === job.id) {
                job = applyJobProgress(job, e);
                update(job);
              }
              break;
            case 'log':
              opts.onLog?.(e);
              break;
            case 'done':
              job = e.job;
              seen.final = e.job;
              update(job);
              break;
            case 'lagged':
              // A fresh snapshot follows.
              break;
          }
        },
      });
    } catch (e) {
      if (opts.signal?.aborted || (e instanceof NanoApiError && e.code === 'aborted')) {
        throw aborted();
      }
      // The server refused the stream (cap reached, no such route, …): reopening would get the
      // same answer, so poll right away. Only dropped connections are worth reopening.
      if (e instanceof NanoApiError && e.status !== null) return null;
    }
    if (seen.final) return seen.final;
    // Closed without `done` (or dropped). A final snapshot still ends the wait.
    if (isFinalJob(job)) return job;
  }
  return null;
}

async function poll(
  client: Pick<NanoClient, 'job'>,
  from: Job,
  update: (j: Job) => void,
  opts: WaitForJobOptions & { sleep: NonNullable<WaitForJobOptions['sleep']> },
): Promise<Job> {
  let job = from;
  let delay = POLL_MIN_MS;
  let throttled = RATE_LIMIT_MIN_MS;
  while (!isFinalJob(job)) {
    if (opts.signal?.aborted) throw aborted();
    await opts.sleep(delay, opts.signal);
    if (opts.signal?.aborted) throw aborted();
    try {
      job = await client.job(job.id, { signal: opts.signal });
    } catch (e) {
      if (opts.signal?.aborted) throw aborted();
      if (e instanceof NanoApiError && e.isRateLimited) {
        const wait = e.retryAfterMs ?? throttled;
        throttled = Math.min(RATE_LIMIT_MAX_MS, throttled * 2);
        await opts.sleep(wait, opts.signal);
        continue;
      }
      throw e;
    }
    throttled = RATE_LIMIT_MIN_MS;
    delay = Math.min(POLL_MAX_MS, delay * 2);
    update(job);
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
