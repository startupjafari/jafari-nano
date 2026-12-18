import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Bot, History, LoaderCircle, Play, Plus, Square } from 'lucide-react';

import {
  cancelRun,
  getRun,
  listRuns,
  streamRun,
  type Agent,
  type Run,
  type RunStatus,
} from '../../api/agents';
import { NanoApiError } from '../../api/errors';
import { useApiErrorToast } from '../../components/errors';
import { QueryView } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { unixTime } from '../../lib/format';
import { useT } from '../../shared/lib/i18n';
import { cn } from '../../shared/lib/utils';
import { Alert, AlertDescription, AlertTitle } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Card } from '../../shared/ui/card';
import { EmptyState } from '../../shared/ui/empty-state';
import { SectionPanel } from '../../shared/ui/section-panel';
import { Skeleton } from '../../shared/ui/skeleton';
import { Textarea } from '../../shared/ui/textarea';
import { agentsMessages } from './messages';
import {
  EMPTY_TRANSCRIPT,
  applyEvent,
  buildTranscript,
  conversationOf,
  transcriptStatus,
  type Transcript,
} from './transcript';
import { TurnView, type TurnPhase } from './TranscriptView';

interface Turn {
  key: number;
  input: string;
  transcript: Transcript;
  phase: TurnPhase;
  clientError?: unknown;
}

interface InFlight {
  key: number;
  ctl: AbortController;
  runId: string | null;
}

const RUN_STATUS_VARIANT: Record<RunStatus, 'info' | 'success' | 'destructive' | 'secondary'> = {
  running: 'info',
  completed: 'success',
  failed: 'destructive',
  cancelled: 'secondary',
};

const MAX_INPUT = 16_000;

/**
 * Run an agent: a conversation of tasks streamed from `POST /api/v1/agents/{id}/runs` (SSE),
 * each rendered from its events; the next task carries the previous (task, final answer)
 * pairs as `conversation`. «Stop» aborts the stream and asks the daemon to cancel the run.
 * The side list is the agent's run history; a saved run opens in the same transcript view.
 */
export function RunPanel({ agent }: { agent: Agent }) {
  const t = useT(agentsMessages);
  const client = useConnection((s) => s.client);
  const cancelToast = useApiErrorToast('agents-cancel');
  const openToast = useApiErrorToast('agents-open-run');
  const runs = useApi((c, signal) => listRuns(c, agent.id, { signal }), [agent.id]);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [viewing, setViewing] = useState<Run | null>(null);
  const [opening, setOpening] = useState<string | null>(null);
  const inflight = useRef<InFlight | null>(null);
  const nextKey = useRef(1);
  const listRef = useRef<HTMLDivElement>(null);

  // Leaving the panel drops the stream (the daemon sees the disconnect).
  useEffect(() => () => inflight.current?.ctl.abort(), []);

  // Follow the stream: keep the newest output in view.
  useLayoutEffect(() => {
    const el = listRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [turns, viewing]);

  const update = (key: number, f: (x: Turn) => Turn) =>
    setTurns((ts) => ts.map((x) => (x.key === key ? f(x) : x)));

  async function run() {
    const text = input.trim();
    if (!client || !text || busy || text.length > MAX_INPUT) return;
    const conversation = conversationOf(turns);
    const key = nextKey.current++;
    const ctl = new AbortController();
    inflight.current = { key, ctl, runId: null };
    setTurns((ts) => [
      ...ts,
      { key, input: text, transcript: EMPTY_TRANSCRIPT, phase: 'streaming' },
    ]);
    setInput('');
    setViewing(null);
    setBusy(true);
    try {
      await streamRun(
        client,
        agent.id,
        { input: text, ...(conversation.length > 0 ? { conversation } : {}) },
        {
          signal: ctl.signal,
          onRunId: (id) => {
            if (inflight.current?.key === key) inflight.current.runId = id;
          },
          onEvent: (ev) => update(key, (x) => ({ ...x, transcript: applyEvent(x.transcript, ev) })),
        },
      );
      update(key, (x) => ({
        ...x,
        phase: transcriptStatus(x.transcript) === 'running' ? 'interrupted' : 'done',
      }));
    } catch (e) {
      if (e instanceof NanoApiError && e.code === 'aborted') {
        update(key, (x) => ({
          ...x,
          phase: 'done',
          transcript: x.transcript.cancelled
            ? x.transcript
            : applyEvent(x.transcript, { type: 'cancelled' }),
        }));
      } else {
        update(key, (x) =>
          // Events already arrived: the stream broke in the middle.
          x.transcript.steps.length > 0 || x.transcript.runId
            ? { ...x, phase: 'interrupted' }
            : { ...x, phase: 'failed', clientError: e },
        );
      }
    } finally {
      if (inflight.current?.key === key) inflight.current = null;
      setBusy(false);
      runs.refetch();
    }
  }

  async function stop() {
    const f = inflight.current;
    if (!f || !client) return;
    f.ctl.abort();
    if (!f.runId) return;
    try {
      await cancelRun(client, agent.id, f.runId);
    } catch (e) {
      cancelToast.show(e);
    }
  }

  async function open(id: string) {
    if (!client) return;
    setOpening(id);
    try {
      setViewing(await getRun(client, agent.id, id));
    } catch (e) {
      openToast.show(e);
    } finally {
      setOpening(null);
    }
  }

  const followUp = turns.some((x) => x.transcript.final);
  const viewedTranscript = viewing ? savedTranscript(viewing) : null;

  return (
    <div className="grid min-h-0 flex-1 grid-rows-1 gap-4 lg:grid-cols-[minmax(0,1fr)_20rem]">
      <Card className="min-h-0 gap-0 py-0" data-run-panel="">
        <section className="flex min-h-0 flex-1 flex-col" aria-label={t('run.conversation')}>
          <div className="flex items-start gap-3 border-b border-border px-4 py-3">
            <div className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
              <Bot className="size-5" aria-hidden />
            </div>
            <div className="flex min-w-0 flex-1 flex-col gap-1">
              <p className="truncate text-sm font-semibold">{agent.name}</p>
              <p className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground">
                <span>
                  {agent.model ? t('run.model', { model: agent.model }) : t('run.autoModel')}
                </span>
                {agent.tools.length > 0 && (
                  <span className="min-w-0 truncate">
                    {t('run.tools', { list: agent.tools.join(', ') })}
                  </span>
                )}
              </p>
            </div>
            <Button
              size="sm"
              variant="outline"
              disabled={busy || turns.length === 0}
              onClick={() => {
                setTurns([]);
                setViewing(null);
              }}
            >
              <Plus aria-hidden />
              {t('run.newConversation')}
            </Button>
          </div>

          <div
            ref={listRef}
            className="sh-scroll min-h-0 flex-1 overflow-y-auto p-4"
            data-selectable
            data-transcript=""
          >
            <div className="mx-auto flex min-h-full max-w-3xl flex-col gap-6">
              {viewing && viewedTranscript ? (
                <>
                  <Alert variant="info" data-viewing={viewing.id}>
                    <History aria-hidden />
                    <AlertTitle className="flex flex-wrap items-center gap-2">
                      {t('runs.viewing')}
                      <Badge variant={RUN_STATUS_VARIANT[viewing.status]}>
                        {t(`runs.status.${viewing.status}`)}
                      </Badge>
                    </AlertTitle>
                    <AlertDescription>
                      <p>
                        {t('runs.viewingDesc', {
                          id: viewing.id,
                          time: unixTime(viewing.started_at),
                        })}
                      </p>
                      <Button size="sm" variant="outline" onClick={() => setViewing(null)}>
                        {t('runs.back')}
                      </Button>
                    </AlertDescription>
                  </Alert>
                  <TurnView input={viewing.input} transcript={viewedTranscript} phase="done" />
                </>
              ) : turns.length === 0 ? (
                <EmptyState
                  icon={<Bot className="size-6" aria-hidden />}
                  title={t('run.empty')}
                  description={t('run.emptyDesc')}
                />
              ) : (
                turns.map((x) => (
                  <TurnView
                    key={x.key}
                    input={x.input}
                    transcript={x.transcript}
                    phase={x.phase}
                    clientError={x.clientError}
                  />
                ))
              )}
            </div>
          </div>

          {!viewing && (
            <form
              className="flex items-end gap-2 border-t border-border p-3"
              onSubmit={(e) => {
                e.preventDefault();
                void run();
              }}
            >
              <Textarea
                aria-label={t('run.input')}
                placeholder={followUp ? t('run.placeholderNext') : t('run.placeholder')}
                value={input}
                maxLength={MAX_INPUT}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    void run();
                  }
                }}
                rows={2}
                className="max-h-48 min-h-16 resize-none"
              />
              {busy ? (
                <Button type="button" variant="destructive" onClick={() => void stop()}>
                  <Square aria-hidden />
                  {t('run.stop')}
                </Button>
              ) : (
                <Button type="submit" disabled={!input.trim()}>
                  <Play aria-hidden />
                  {t('run.run')}
                </Button>
              )}
            </form>
          )}
        </section>
      </Card>

      <SectionPanel
        title={t('runs.title')}
        subtitle={t('runs.subtitle')}
        className="min-h-0"
        bodyClassName="sh-scroll flex min-h-0 flex-1 flex-col overflow-y-auto p-2"
      >
        <QueryView
          state={runs}
          isEmpty={(d) => d.length === 0}
          skeleton={
            <div className="flex flex-col gap-2">
              {[0, 1, 2, 3].map((i) => (
                <Skeleton key={i} className="h-14 rounded-lg" />
              ))}
            </div>
          }
          empty={{ icon: <History className="size-6" aria-hidden />, title: t('runs.empty') }}
        >
          {(list) => (
            <ul className="flex flex-col gap-1" data-runs="">
              {list.map((r) => {
                const current = viewing?.id === r.id;
                return (
                  <li key={r.id}>
                    <div
                      role="button"
                      tabIndex={0}
                      aria-label={t('runs.open', { input: r.input })}
                      aria-current={current ? 'true' : undefined}
                      aria-busy={opening === r.id || undefined}
                      data-run={r.id}
                      className={cn(
                        'flex flex-col gap-1 rounded-lg px-2 py-2 outline-none hover:bg-muted/40 focus-visible:ring-2 focus-visible:ring-ring/40',
                        current && 'bg-primary/10 hover:bg-primary/10',
                      )}
                      onClick={() => void open(r.id)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          void open(r.id);
                        }
                      }}
                    >
                      <span className="line-clamp-2 text-sm">{r.input}</span>
                      <span className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                        {opening === r.id ? (
                          <LoaderCircle
                            className="size-3.5 animate-spin motion-reduce:animate-none"
                            aria-hidden
                          />
                        ) : null}
                        <Badge variant={RUN_STATUS_VARIANT[r.status]}>
                          {t(`runs.status.${r.status}`)}
                        </Badge>
                        <span className="tabular-nums">{unixTime(r.started_at)}</span>
                        <span className="tabular-nums">{t('runs.steps', { count: r.steps })}</span>
                      </span>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </QueryView>
      </SectionPanel>
    </div>
  );
}

/** A saved run as a transcript; the run's own error is used when no error event was stored. */
function savedTranscript(run: Run): Transcript {
  const tr = buildTranscript(run.events);
  return !tr.error && run.error ? { ...tr, error: run.error } : tr;
}
