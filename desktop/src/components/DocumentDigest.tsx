import { useState } from 'react';
import { BookOpenText, CircleCheck, CircleX, Copy, Loader2, Square } from 'lucide-react';

import {
  isFinalJob,
  type DigestProgress,
  type DigestResult,
  type Job,
  type Mode,
} from '../api/types';
import { useConnection } from '../daemon/store';
import { duration, num } from '../lib/format';
import { useLocale, useT } from '../shared/lib/i18n';
import { cn } from '../shared/lib/utils';
import { Button } from '../shared/ui/button';
import { Card } from '../shared/ui/card';
import { Label } from '../shared/ui/label';
import { Modal } from '../shared/ui/modal';
import { Progress } from '../shared/ui/progress';
import { SegmentedTabs } from '../shared/ui/segmented-tabs';
import { Skeleton } from '../shared/ui/skeleton';
import { Textarea } from '../shared/ui/textarea';
import { useJobRunner } from './JobCard';
import { componentMessages } from './messages';

/*
 * «Прочитать целиком» (docs/platform/long-documents.md): the daemon reads a whole knowledge
 * document part by part with a local model (`knowledge_digest` job) and answers. Two pieces:
 *
 * - `DigestStatus` — progress and result of one such job (reusable: the knowledge screen and
 *   the chat's attachment chips show the same thing);
 * - `DigestDialog` — the dialog that asks what to do, starts the job and shows its status.
 *
 * The result is model output from untrusted file content: it is shown as plain text (React
 * escapes it), never as HTML or Markdown with links.
 */

/** Whether the connected daemon can read whole documents (`/ready` capability). */
export function useDigestAvailable(): boolean {
  return useConnection((s) => s.ready?.capabilities.knowledge_digest === true);
}

const MAX_INSTRUCTION = 2000;

function asProgress(v: unknown): DigestProgress | null {
  return v && typeof v === 'object' && 'phase' in v ? (v as DigestProgress) : null;
}

function asResult(v: unknown): DigestResult | null {
  return v && typeof v === 'object' && 'text' in v ? (v as DigestResult) : null;
}

/** Progress and result of one `knowledge_digest` job. */
export function DigestStatus({
  job,
  onCancel,
  className,
}: {
  job: Job;
  onCancel?: () => void;
  className?: string;
}) {
  const t = useT(componentMessages);
  const [copied, setCopied] = useState(false);
  const final = isFinalJob(job);
  const p = asProgress(job.details);
  const r = job.state === 'succeeded' ? asResult(job.result) : null;

  let line: string;
  if (!p || job.state === 'queued') line = t('digest.phase.queued');
  else if (p.phase === 'loading') line = t('digest.phase.loading', { model: p.model });
  else if (p.phase === 'planning') line = t('digest.phase.planning');
  else if (p.phase === 'map')
    line = t('digest.phase.map', { n: Math.min(p.done + 1, p.parts), parts: p.parts });
  else if (p.phase === 'reduce') line = t('digest.phase.reduce', { level: p.level });
  else line = t('digest.phase.final');
  const pct = p && p.total > 0 ? Math.round((p.done / p.total) * 100) : null;

  return (
    <Card
      data-digest={job.state}
      className={cn('gap-3 p-4', className)}
      aria-live="polite"
      aria-busy={!final}
    >
      {!final && (
        <>
          <div className="flex items-center gap-3">
            <Loader2 className="size-5 shrink-0 animate-spin text-primary" aria-hidden />
            <div className="flex min-w-0 flex-1 flex-col gap-0.5">
              <span className="truncate text-sm font-medium">{line}</span>
              {p && p.total > 0 && (
                <span className="text-xs text-muted-foreground tabular-nums">
                  {t('digest.calls', { done: p.done, total: p.total })}
                  {p.eta_ms ? ` · ${t('digest.eta', { eta: duration(p.eta_ms / 1000) })}` : ''}
                </span>
              )}
            </div>
            {onCancel && (
              <Button size="sm" variant="ghost" onClick={onCancel} disabled={job.cancel_requested}>
                <Square aria-hidden />
                {t('cancel')}
              </Button>
            )}
          </div>
          {pct === null ? (
            <Skeleton
              role="progressbar"
              className="h-2 w-full rounded-full"
              aria-label={t('jobProgress')}
            />
          ) : (
            <Progress value={pct} aria-label={t('jobProgress')} />
          )}
        </>
      )}

      {r && (
        <>
          <div className="flex items-center gap-2">
            <CircleCheck className="size-5 shrink-0 text-success" aria-hidden />
            <span className="flex-1 font-medium">{t('digest.result')}</span>
            <Button
              size="sm"
              variant="ghost"
              onClick={() => {
                void navigator.clipboard?.writeText(r.text).then(
                  () => setCopied(true),
                  () => setCopied(false),
                );
              }}
            >
              <Copy aria-hidden />
              {copied ? t('digest.copied') : t('digest.copy')}
            </Button>
          </div>
          <div
            className="max-h-[50vh] overflow-y-auto rounded-md bg-muted/40 p-3 text-sm break-words whitespace-pre-wrap"
            data-selectable
            data-testid="digest-text"
          >
            {r.text}
          </div>
          <p className="text-xs text-muted-foreground tabular-nums">
            {t('digest.stats', {
              parts: r.parts,
              calls: r.calls,
              elapsed: duration(r.elapsed_ms / 1000),
              model: r.model,
            })}
            {' · '}
            {t('digest.tokens', { tokens_in: num(r.tokens_in), tokens_out: num(r.tokens_out) })}
          </p>
          {r.answer_truncated && <p className="text-xs text-warning">{t('digest.answerCut')}</p>}
          {r.truncated_calls > (r.answer_truncated ? 1 : 0) && (
            <p className="text-xs text-warning">
              {t('digest.truncated', {
                count: r.truncated_calls - (r.answer_truncated ? 1 : 0),
              })}
            </p>
          )}
          <p className="text-xs text-muted-foreground">{t('digest.untrusted')}</p>
        </>
      )}

      {job.state === 'cancelled' && (
        <p className="flex items-center gap-2 text-sm text-muted-foreground">
          <CircleX className="size-4 shrink-0" aria-hidden />
          {p?.cancel?.runtime_restarted ? t('digest.cancelledRestart') : t('digest.cancelled')}
        </p>
      )}
      {job.state === 'failed' && job.error && (
        <p className="text-sm break-words text-destructive">
          {job.error.message}{' '}
          <span className="font-mono text-xs" data-selectable>
            ({job.error.code})
          </span>
        </p>
      )}
    </Card>
  );
}

/**
 * Ask what to do with a document, start `POST /api/v1/knowledge/documents/{id}/digest` and
 * follow the job. The answer is written in the interface language. Closing the dialog leaves
 * a running job running (it is in the jobs list); «Cancel» stops it.
 */
export function DigestDialog({
  documentId,
  source,
  onClose,
}: {
  documentId: string;
  source: string;
  onClose: () => void;
}) {
  const t = useT(componentMessages);
  const locale = useLocale();
  const client = useConnection((s) => s.client);
  const runner = useJobRunner();
  const [instruction, setInstruction] = useState('');
  const [mode, setMode] = useState<Extract<Mode, 'fast' | 'standard'>>('fast');
  const tooLong = instruction.length > MAX_INSTRUCTION;

  const start = () => {
    if (!client || tooLong || runner.active) return;
    void runner.run(() =>
      client.digestDocument(documentId, {
        instruction: instruction.trim() || undefined,
        mode,
        lang: locale,
      }),
    );
  };

  return (
    <Modal size="xl" title={t('digest.title', { source })} onClose={onClose}>
      <form
        className="flex flex-col gap-4"
        noValidate
        onSubmit={(e) => {
          e.preventDefault();
          start();
        }}
      >
        <p className="text-sm text-muted-foreground">{t('digest.intro')}</p>
        <div className="flex flex-col gap-2">
          <Label htmlFor="digest-instruction">{t('digest.instruction')}</Label>
          <Textarea
            id="digest-instruction"
            value={instruction}
            onChange={(e) => setInstruction(e.target.value)}
            placeholder={t('digest.instructionPlaceholder')}
            rows={3}
            maxLength={MAX_INSTRUCTION}
            disabled={runner.active}
          />
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-sm font-medium">{t('digest.mode')}</span>
          <SegmentedTabs
            aria-label={t('digest.mode')}
            value={mode}
            onChange={(v) => setMode(v)}
            collapsible={false}
            items={[
              { value: 'fast', label: t('digest.mode.fast') },
              { value: 'standard', label: t('digest.mode.standard') },
            ]}
          />
          <Button
            type="submit"
            className="ml-auto"
            loading={runner.starting}
            disabled={!client || tooLong || runner.active}
          >
            <BookOpenText aria-hidden />
            {runner.job && isFinalJob(runner.job) ? t('digest.again') : t('digest.start')}
          </Button>
        </div>
        {runner.job && <DigestStatus job={runner.job} onCancel={() => void runner.cancel()} />}
        {!!runner.error && !runner.job && (
          <p className="text-sm break-words text-destructive" role="alert">
            {runner.error instanceof Error ? runner.error.message : String(runner.error)}
          </p>
        )}
      </form>
    </Modal>
  );
}
