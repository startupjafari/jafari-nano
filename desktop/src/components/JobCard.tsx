import { useCallback, useEffect, useRef, useState } from 'react';
import { CircleCheck, CircleX, Loader2, Square } from 'lucide-react';

import { jobKindLabel, jobStateLabel, waitForJob } from '../api/jobs';
import { isFinalJob, type Job } from '../api/types';
import { useConnection } from '../daemon/store';
import { useT } from '../shared/lib/i18n';
import { cn } from '../shared/lib/utils';
import { Badge } from '../shared/ui/badge';
import { Button } from '../shared/ui/button';
import { Card } from '../shared/ui/card';
import { Progress } from '../shared/ui/progress';
import { Skeleton } from '../shared/ui/skeleton';
import { useApiErrorToast } from './errors';
import { componentMessages } from './messages';

/**
 * Run a job-returning action (`POST` → 202 + Job) and follow the job until it ends.
 * Cancel calls `POST /api/v1/jobs/{id}/cancel`; the final state says what happened.
 */
export function useJobRunner(onDone?: (job: Job) => void) {
  const client = useConnection((s) => s.client);
  const { show: showError } = useApiErrorToast('job-cancel');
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
      showError(e);
    }
  }, [client, job, showError]);

  const active = starting || (job !== null && !isFinalJob(job));
  return { job, error, starting, active, run, cancel, reset: () => setJob(null) };
}

/**
 * One job as a row-card (StudentHub DESIGN_SYSTEM §10.2): a status icon in a rounded square,
 * kind and state, the job id (technical, monospace), a cancel action; a progress bar while it
 * runs. Not clickable — no chevron. Status = colour AND text (§1 p. 5): the badge says it.
 */
export function JobCard({
  job,
  onCancel,
  className,
}: {
  job: Job;
  onCancel?: () => void;
  className?: string;
}) {
  const t = useT(componentMessages);
  const final = isFinalJob(job);
  const pct = job.progress === null ? null : Math.round(job.progress * 100);
  const tone =
    job.state === 'succeeded'
      ? 'success'
      : job.state === 'failed'
        ? 'destructive'
        : job.state === 'cancelled'
          ? 'secondary'
          : 'default';
  const Icon =
    job.state === 'succeeded'
      ? CircleCheck
      : job.state === 'failed' || job.state === 'cancelled'
        ? CircleX
        : Loader2;
  return (
    <Card data-job={job.state} className={cn('gap-3 p-4', className)} aria-live="polite">
      <div className="flex items-center gap-3">
        <span
          className={cn(
            'flex size-10 shrink-0 items-center justify-center rounded-lg',
            tone === 'success' && 'bg-success/10 text-success',
            tone === 'destructive' && 'bg-destructive/10 text-destructive',
            tone === 'secondary' && 'bg-muted text-muted-foreground',
            tone === 'default' && 'bg-primary/10 text-primary',
          )}
        >
          <Icon className={cn('size-5', !final && 'animate-spin')} aria-hidden />
        </span>
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <span className="truncate font-medium">{jobKindLabel(job.kind)}</span>
          <span className="truncate font-mono text-xs text-muted-foreground" data-selectable>
            {job.id}
          </span>
        </div>
        <Badge variant={tone}>
          {jobStateLabel(job.state)}
          {job.cancel_requested && !final ? ` · ${t('cancelRequested')}` : ''}
        </Badge>
        {!final && onCancel && (
          <Button size="sm" variant="ghost" onClick={onCancel} disabled={job.cancel_requested}>
            <Square aria-hidden />
            {t('cancel')}
          </Button>
        )}
      </div>
      {!final &&
        (pct === null ? (
          <Skeleton
            role="progressbar"
            className="h-2 w-full rounded-full"
            aria-label={t('jobProgress')}
          />
        ) : (
          <Progress value={pct} aria-label={t('jobProgress')} />
        ))}
      {job.message && <p className="text-xs break-words text-muted-foreground">{job.message}</p>}
      {job.error && (
        <p className="text-xs break-words text-destructive">
          {job.error.message}{' '}
          <span className="font-mono" data-selectable>
            ({job.error.code})
          </span>
        </p>
      )}
    </Card>
  );
}
