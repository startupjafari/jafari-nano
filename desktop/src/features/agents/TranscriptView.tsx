import {
  ChevronRight,
  CircleCheck,
  CircleStop,
  CircleX,
  LoaderCircle,
  Sparkles,
  TriangleAlert,
  Wrench,
} from 'lucide-react';

import { NanoApiError, describeError } from '../../api/errors';
import { ms } from '../../lib/format';
import { useT } from '../../shared/lib/i18n';
import { Alert, AlertDescription, AlertTitle } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { CodeBlock } from '../../shared/ui/code-block';
import { agentsMessages } from './messages';
import { prettyJson, stepText, type ToolBlock, type Transcript } from './transcript';

/**
 * How a turn is going on the client side: `streaming` — the stream is open; `done` — the
 * stream ended with the run's own outcome (final / error / cancelled); `interrupted` — it
 * ended without one; `failed` — the request was refused before the stream (`clientError`).
 */
export type TurnPhase = 'streaming' | 'done' | 'interrupted' | 'failed';

/** One task and the agent's work on it: steps with text and tool calls, then the outcome. */
export function TurnView({
  input,
  transcript: tr,
  phase,
  clientError,
}: {
  input: string;
  transcript: Transcript;
  phase: TurnPhase;
  clientError?: unknown;
}) {
  const t = useT(agentsMessages);
  const last = tr.steps[tr.steps.length - 1];
  const waiting =
    phase === 'streaming' &&
    !tr.final &&
    !tr.error &&
    !tr.cancelled &&
    (!last || (last.text === '' && last.tools.every((x) => x.result !== null)));
  return (
    <div className="flex flex-col gap-3" data-turn="" data-phase={phase}>
      <div className="flex justify-end" data-role="user">
        <div className="max-w-[85%] rounded-xl bg-primary px-3 py-2 whitespace-pre-wrap text-primary-foreground">
          {input}
        </div>
      </div>

      {(tr.runId || tr.model) && (
        <p className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground">
          {tr.model && <span>{t('run.model', { model: tr.model })}</span>}
          {tr.runId && (
            <span className="font-mono" data-selectable>
              {t('run.id', { id: tr.runId })}
            </span>
          )}
        </p>
      )}

      {tr.steps.map((s) => {
        const text = stepText(tr, s);
        if (!text && s.tools.length === 0 && tr.steps.length > 1) return null;
        return (
          <div key={s.step} className="flex flex-col gap-2" data-step={s.step}>
            <p className="text-xs font-medium text-muted-foreground">
              {t('run.step', { step: s.step })}
            </p>
            {text && (
              <div className="max-w-[95%] self-start rounded-xl bg-card px-3 py-2 whitespace-pre-wrap ring-1 ring-foreground/10">
                {text}
              </div>
            )}
            {s.tools.map((x) => (
              <ToolCall key={x.id} tool={x} />
            ))}
          </div>
        );
      })}

      {waiting && (
        <p
          className="flex items-center gap-2 text-sm text-muted-foreground"
          role="status"
          data-waiting=""
        >
          <LoaderCircle className="size-4 animate-spin motion-reduce:animate-none" aria-hidden />
          {t('run.waiting')}
        </p>
      )}

      {tr.final && (
        <div
          className="flex max-w-[95%] flex-col gap-2 self-start rounded-xl bg-primary/5 px-3 py-2 ring-1 ring-primary/30"
          data-final=""
          data-finish={tr.final.finishReason}
        >
          <p className="flex items-center gap-1.5 text-xs font-semibold text-primary">
            <Sparkles className="size-3.5" aria-hidden />
            {t('run.final')}
          </p>
          <div className="whitespace-pre-wrap">{tr.final.content}</div>
          <p className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            {t('run.finalMeta', {
              steps: tr.final.steps,
              reason: t(`run.finish.${tr.final.finishReason}`),
            })}
            {tr.final.finishReason !== 'stop' && (
              <Badge variant="warning">{t(`run.finish.${tr.final.finishReason}`)}</Badge>
            )}
          </p>
        </div>
      )}

      {tr.error && (
        <Alert variant="destructive" data-run-error="">
          <TriangleAlert aria-hidden />
          <AlertTitle className="break-words">
            {t('run.error')}: {tr.error.message}
          </AlertTitle>
          <AlertDescription>
            <p className="font-mono text-xs" data-selectable>
              {t('run.code', { code: tr.error.code })}
            </p>
          </AlertDescription>
        </Alert>
      )}

      {phase === 'failed' && clientError !== undefined && (
        <Alert variant="destructive" data-run-error="">
          <TriangleAlert aria-hidden />
          <AlertTitle className="break-words">
            {t('run.error')}: {describeError(clientError)}
          </AlertTitle>
          {clientError instanceof NanoApiError && (
            <AlertDescription>
              <p className="font-mono text-xs" data-selectable>
                {t('run.code', { code: clientError.code })}
              </p>
            </AlertDescription>
          )}
        </Alert>
      )}

      {tr.cancelled && (
        <Alert data-run-cancelled="">
          <CircleStop aria-hidden />
          <AlertTitle>{t('run.cancelled')}</AlertTitle>
        </Alert>
      )}

      {phase === 'interrupted' && (
        <Alert variant="warning" data-run-interrupted="">
          <TriangleAlert aria-hidden />
          <AlertTitle>{t('run.interrupted')}</AlertTitle>
          <AlertDescription>{t('run.interruptedDesc')}</AlertDescription>
        </Alert>
      )}
    </div>
  );
}

/** A tool call, collapsed to one line: name, status, time; arguments and result inside. */
function ToolCall({ tool }: { tool: ToolBlock }) {
  const t = useT(agentsMessages);
  const r = tool.result;
  const status = !r ? 'pending' : r.ok ? 'ok' : 'error';
  return (
    <details
      className="group max-w-[95%] self-start rounded-xl ring-1 ring-foreground/10"
      data-tool-call={tool.name}
      data-status={status}
    >
      <summary className="flex cursor-default flex-wrap items-center gap-2 rounded-xl px-3 py-2 text-sm outline-none hover:bg-muted/40 focus-visible:ring-4 focus-visible:ring-ring/20">
        <ChevronRight
          className="size-3.5 text-muted-foreground transition-transform group-open:rotate-90 motion-reduce:transition-none"
          aria-hidden
        />
        <Wrench className="size-3.5 text-muted-foreground" aria-hidden />
        <span>{t('run.tool')}</span>
        <code className="font-mono text-xs" data-selectable>
          {tool.name}
        </code>
        {status === 'pending' && (
          <Badge variant="secondary">
            <LoaderCircle className="size-3 animate-spin motion-reduce:animate-none" aria-hidden />
            {t('run.toolPending')}
          </Badge>
        )}
        {status === 'ok' && (
          <Badge variant="success">
            <CircleCheck className="size-3" aria-hidden />
            {t('run.toolOk')}
          </Badge>
        )}
        {status === 'error' && (
          <Badge variant="destructive">
            <CircleX className="size-3" aria-hidden />
            {t('run.toolFailed')}
          </Badge>
        )}
        {r && <span className="text-xs text-muted-foreground tabular-nums">{ms(r.ms)}</span>}
      </summary>
      <div className="flex flex-col gap-2 border-t border-border px-3 py-2">
        {tool.arguments !== undefined && (
          <div className="flex flex-col gap-1">
            <p className="text-xs text-muted-foreground">{t('run.arguments')}</p>
            <CodeBlock className="max-h-48">{prettyJson(tool.arguments)}</CodeBlock>
          </div>
        )}
        {r && (
          <div className="flex flex-col gap-1">
            <p className="text-xs text-muted-foreground">{t('run.result')}</p>
            {r.error && (
              <p className="text-sm break-words text-destructive" data-selectable>
                {r.error}
              </p>
            )}
            {r.result !== null && r.result !== undefined && (
              <CodeBlock className="max-h-64">{prettyJson(r.result)}</CodeBlock>
            )}
          </div>
        )}
      </div>
    </details>
  );
}
