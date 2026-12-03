import type { NanoClient } from './client';
import { NanoApiError } from './errors';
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

const KIND_LABELS: Record<string, string> = {
  benchmark_run: 'Бенчмарк',
  knowledge_ingest: 'Индексация документов',
  model_add: 'Импорт модели',
  model_load: 'Загрузка модели',
};

export function jobKindLabel(kind: string): string {
  return KIND_LABELS[kind] ?? kind;
}

const STATE_LABELS: Record<string, string> = {
  queued: 'в очереди',
  running: 'выполняется',
  succeeded: 'готово',
  failed: 'ошибка',
  cancelled: 'отменено',
};

export function jobStateLabel(state: string): string {
  return STATE_LABELS[state] ?? state;
}
