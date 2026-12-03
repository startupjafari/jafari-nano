import { useCallback, useEffect, useRef, useState } from 'react';
import { CircleCheck, CircleX, Loader2, Square } from 'lucide-react';
import { toast } from 'sonner';

import { describeError } from '../api/errors';
import { jobKindLabel, jobStateLabel, waitForJob } from '../api/jobs';
import { isFinalJob, type Job } from '../api/types';
import { useConnection } from '../daemon/store';
import { cn } from '../shared/lib/utils';
import { Button } from '../shared/ui/button';

/**
 * Run a job-returning action (`POST` → 202 + Job) and follow the job until it ends.
 * Cancel calls `POST /api/v1/jobs/{id}/cancel`; the final state says what happened.
 */
export function useJobRunner(onDone?: (job: Job) => void) {
  const client = useConnection((s) => s.client);
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [starting, setStarting] = useState(false);
  const alive = useRef(new AbortController());
  const onDoneRef = useRef(onDone);
  useEffect(() => {
    onDoneRef.current = onDone;
  });
  useEffect(() => {
    const ctl = alive.current;
    return () => ctl.abort();
  }, []);

  const run = useCallback(
    async (start: () => Promise<Job>) => {
      if (!client) return;
      setError(null);
      setStarting(true);
      try {
        const first = await start();
        setStarting(false);
        const final = await waitForJob(client, first, {
          onUpdate: (j) => setJob(j),
          signal: alive.current.signal,
        });
        onDoneRef.current?.(final);
      } catch (e) {
        if (!alive.current.signal.aborted) setError(e);
      } finally {
        setStarting(false);
      }
    },
    [client],
  );

  const cancel = useCallback(async () => {
    if (!client || !job || isFinalJob(job)) return;
    try {
      setJob(await client.cancelJob(job.id));
    } catch (e) {
      toast.error(describeError(e));
    }
  }, [client, job]);

  const active = starting || (job !== null && !isFinalJob(job));
  return { job, error, starting, active, run, cancel, reset: () => setJob(null) };
}

/** One job: kind, state, progress, message, error, cancel. */
export function JobCard({
  job,
  onCancel,
  className,
}: {
  job: Job;
  onCancel?: () => void;
  className?: string;
}) {
  const final = isFinalJob(job);
  const pct = job.progress === null ? null : Math.round(job.progress * 100);
  return (
    <div
      data-job={job.state}
      className={cn('flex flex-col gap-2 rounded-lg border border-border p-3', className)}
      aria-live="polite"
    >
      <div className="flex items-center gap-2">
        {job.state === 'succeeded' ? (
          <CircleCheck className="size-4 text-success" aria-hidden />
        ) : job.state === 'failed' || job.state === 'cancelled' ? (
          <CircleX
            className={cn(
              'size-4',
              job.state === 'failed' ? 'text-destructive' : 'text-muted-foreground',
            )}
            aria-hidden
          />
        ) : (
          <Loader2 className="size-4 animate-spin text-primary" aria-hidden />
        )}
        <span className="text-label">{jobKindLabel(job.kind)}</span>
        <span className="text-caption text-muted-foreground">
          {jobStateLabel(job.state)}
          {job.cancel_requested && !final ? ' · отмена запрошена' : ''}
        </span>
        <span className="ml-auto font-mono text-mono text-muted-foreground" data-selectable>
          {job.id}
        </span>
        {!final && onCancel && (
          <Button size="sm" variant="ghost" onClick={onCancel} disabled={job.cancel_requested}>
            <Square aria-hidden />
            Отменить
          </Button>
        )}
      </div>
      {!final && (
        <div
          className="h-1.5 overflow-hidden rounded-full bg-muted"
          role="progressbar"
          aria-label="Прогресс задачи"
          aria-valuenow={pct ?? undefined}
          aria-valuemin={0}
          aria-valuemax={100}
        >
          {pct === null ? (
            <div className="h-full w-1/3 animate-pulse rounded-full bg-primary/60" />
          ) : (
            <div
              className="h-full rounded-full bg-primary transition-[width]"
              style={{ width: `${pct}%` }}
            />
          )}
        </div>
      )}
      {job.message && (
        <p className="text-caption break-words text-muted-foreground">{job.message}</p>
      )}
      {job.error && (
        <p className="text-caption break-words text-destructive">
          {job.error.message} <span className="font-mono">({job.error.code})</span>
        </p>
      )}
    </div>
  );
}
