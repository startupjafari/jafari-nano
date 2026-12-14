import { useEffect, useRef, useState, type ComponentProps, type ReactNode } from 'react';
import {
  CircleStop,
  MessageSquare,
  Plus,
  Scissors,
  Send,
  Square,
  StepForward,
  Trash2,
  TriangleAlert,
  type LucideIcon,
} from 'lucide-react';

import { NanoApiError, describeError } from '../../api/errors';
import type { ChatMessage, Mode } from '../../api/types';
import { Unavailable } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { num, plural } from '../../lib/format';
import { sectionById } from '../../app/sections';
import { cn } from '../../shared/lib/utils';
import { Button } from '../../shared/ui/button';
import { PageHeader } from '../../shared/ui/page-header';
import { SegmentedTabs } from '../../shared/ui/segmented-tabs';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '../../shared/ui/select';
import { Textarea } from '../../shared/ui/textarea';
import { ToggleSwitch } from '../../shared/ui/toggle-switch';
import { MessageMeta } from './MessageMeta';
import {
  ANSWER_LENGTHS,
  maxTokensOf,
  readAnswerLength,
  usePlayground,
  writeAnswerLength,
  type AnswerLength,
  type PlayMessage,
} from './store';

const MODES: { value: Mode; label: string }[] = [
  { value: 'fast', label: 'Fast' },
  { value: 'standard', label: 'Standard' },
  { value: 'deep', label: 'Deep' },
];

/** Radix Select forbids `''`: "no model to choose" is a sentinel. */
const NONE = '__none__';

/** What «Продолжить» sends after an answer cut by the length limit (`finish_reason: length`). */
const CONTINUE_PROMPT = 'Продолжи с того места, где остановился.';

/** In-flight streams by assistant message id (abort + server-side cancel). */
const inflight = new Map<string, { ctl: AbortController; requestId: string }>();

export function PlaygroundView() {
  const client = useConnection((s) => s.client);
  const ready = useConnection((s) => s.ready);
  const { sessions, activeId, newSession, select, remove } = usePlayground();
  const active = sessions.find((s) => s.id === activeId) ?? null;
  const models = useApi((c, signal) => c.models({ signal }), []);
  const [model, setModel] = useState('auto');
  const [mode, setMode] = useState<Mode>('standard');
  const [useMemory, setUseMemory] = useState(false);
  const [answerLength, setAnswerLength] = useState<AnswerLength>(readAnswerLength);
  const [input, setInput] = useState('');
  const streaming = active?.messages.some((m) => m.status === 'streaming') ?? false;
  const listRef = useRef<HTMLDivElement>(null);
  const chat = ready?.capabilities.chat ?? false;
  // Without the Nano Router (`pinned-model` engine) `model: auto` is unsupported: a
  // registered model must be named.
  const routing = ready?.capabilities.router === true;
  const modelIds = (models.data ?? []).map((m) => m.record.spec.id);
  const effectiveModel = routing || model !== 'auto' ? model : (modelIds[0] ?? null);
  const canSend = chat && !!client && effectiveModel !== null;
  const canStart = canSend && !streaming;

  const last = active?.messages.at(-1);
  const lastLen = last?.content.length ?? 0;
  useEffect(() => {
    const el = listRef.current;
    if (el) el.scrollTop = el.scrollHeight;
    // The status too: a notice (cut by the limit, stopped, failed) appears when a stream ends.
  }, [active?.messages.length, lastLen, last?.status]);

  /**
   * One turn: the session's finished history plus `text`, with the header's model, mode,
   * answer length and memory flag, under the session's `nano.session_id`. Both the input
   * and «Продолжить» go through here.
   */
  async function send(text: string) {
    if (!client || effectiveModel === null) return;
    const sid = active?.id ?? newSession();
    const st = usePlayground.getState();
    const prior = st.sessions.find((s) => s.id === sid)?.messages ?? [];
    // The store, not this render's `streaming`: a double click must not start two streams.
    if (prior.some((m) => m.status === 'streaming')) return;
    const history: ChatMessage[] = prior
      .filter((m) => m.status === 'done' && m.content)
      .map((m) => ({ role: m.role, content: m.content }));
    st.addMessage(sid, { role: 'user', content: text, status: 'done' });
    const aid = st.addMessage(sid, { role: 'assistant', content: '', status: 'streaming' });
    const maxTokens = maxTokensOf(answerLength);
    const ctl = new AbortController();
    const requestId = `desk-${aid.slice(4, 40)}`;
    inflight.set(aid, { ctl, requestId });
    try {
      const r = await client.streamChat(
        {
          model: effectiveModel,
          messages: [...history, { role: 'user', content: text }],
          max_tokens: maxTokens,
          nano: { mode, session_id: sid.slice(0, 128), use_memory: useMemory || undefined },
        },
        {
          signal: ctl.signal,
          requestId,
          onDelta: (d) => usePlayground.getState().appendDelta(sid, aid, d),
        },
      );
      usePlayground.getState().patchMessage(sid, aid, {
        content: r.text,
        status: 'done',
        meta: {
          requestId: r.requestId,
          model: r.model,
          finishReason: r.finishReason,
          nano: r.nano,
          usage: r.usage,
          clientMs: r.clientMs,
          clientTtftMs: r.clientTtftMs,
          mode,
          pinnedModel: effectiveModel,
          maxTokens,
        },
      });
    } catch (e) {
      const cancelled =
        e instanceof NanoApiError && (e.code === 'aborted' || e.code === 'cancelled');
      usePlayground.getState().patchMessage(sid, aid, {
        status: cancelled ? 'cancelled' : 'error',
        error: cancelled
          ? undefined
          : { code: e instanceof NanoApiError ? e.code : 'error', message: describeError(e) },
      });
    } finally {
      inflight.delete(aid);
    }
  }

  function submit() {
    const text = input.trim();
    if (!text || !canStart) return;
    setInput('');
    void send(text);
  }

  function continueAnswer() {
    if (canStart) void send(CONTINUE_PROMPT);
  }

  async function cancel() {
    for (const m of active?.messages ?? []) {
      const f = inflight.get(m.id);
      if (!f) continue;
      // Ask the daemon to stop generating, then drop the stream (disconnect cancels too).
      await client?.cancelRequest(f.requestId).catch(() => undefined);
      f.ctl.abort();
    }
  }

  const s = sectionById('playground');
  return (
    <div className="flex min-h-0 flex-1 flex-col" data-page="playground">
      <PageHeader
        title={s.label}
        subtitle={s.subtitle}
        bleed={false}
        className="min-h-(--header-height) shrink-0"
        actions={
          <Button size="md" variant="outline" onClick={() => newSession()}>
            <Plus aria-hidden />
            Новый диалог
          </Button>
        }
      />
      <div className="flex min-h-0 flex-1">
        <aside
          aria-label="История диалогов"
          className="hidden w-60 shrink-0 flex-col border-r border-border @container min-[1000px]:flex"
        >
          <p className="px-3 pt-3 pb-1 text-caption text-muted-foreground">
            История на этом устройстве
          </p>
          <ul className="flex min-h-0 flex-1 flex-col gap-0.5 overflow-y-auto p-2">
            {sessions.length === 0 && (
              <li className="px-2 py-1 text-caption text-muted-foreground">Диалогов пока нет.</li>
            )}
            {sessions.map((x) => (
              <li key={x.id} className="group flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => select(x.id)}
                  aria-current={x.id === activeId ? 'true' : undefined}
                  className={cn(
                    'flex h-(--h-md) min-w-0 flex-1 items-center gap-2 rounded-lg px-2 text-left text-body',
                    x.id === activeId ? 'bg-sidebar-accent font-medium' : 'hover:bg-muted',
                  )}
                >
                  <MessageSquare className="size-4 shrink-0 text-muted-foreground" aria-hidden />
                  <span className="truncate">{x.title}</span>
                </button>
                <Button
                  size="sm"
                  variant="ghost"
                  icon
                  aria-label={`Удалить «${x.title}»`}
                  className="opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
                  onClick={() => remove(x.id)}
                >
                  <Trash2 aria-hidden />
                </Button>
              </li>
            ))}
          </ul>
        </aside>

        <section className="flex min-w-0 flex-1 flex-col" aria-label="Диалог">
          <div className="flex flex-wrap items-center gap-3 border-b border-border px-4 py-2">
            <div className="flex items-center gap-2">
              <label className="text-label" htmlFor="pg-model">
                Модель
              </label>
              <Select
                value={effectiveModel ?? NONE}
                onValueChange={setModel}
                disabled={effectiveModel === null}
              >
                <SelectTrigger id="pg-model" size="md" className="w-56">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {routing && <SelectItem value="auto">auto — решает маршрутизатор</SelectItem>}
                  {effectiveModel === null && (
                    <SelectItem value={NONE} disabled>
                      нет зарегистрированных моделей
                    </SelectItem>
                  )}
                  {modelIds.map((id) => (
                    <SelectItem key={id} value={id}>
                      {id}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <SegmentedTabs
              items={MODES}
              value={mode}
              onChange={setMode}
              aria-label="Режим Adaptive Compute"
              compact
            />
            <div className="flex items-center gap-2">
              <label className="text-label" htmlFor="pg-length">
                Длина ответа
              </label>
              <Select
                value={answerLength}
                onValueChange={(v) => {
                  setAnswerLength(v as AnswerLength);
                  writeAnswerLength(v as AnswerLength);
                }}
              >
                <SelectTrigger
                  id="pg-length"
                  size="md"
                  className="w-24"
                  title="Авто — длину выбирает движок по типу вопроса. Число — до скольких токенов отвечать; движок ограничит его потолком режима."
                >
                  {/* The list says «до N токенов»; the trigger stays narrow in the toolbar. */}
                  <SelectValue>
                    {ANSWER_LENGTHS.find((l) => l.value === answerLength)?.short}
                  </SelectValue>
                </SelectTrigger>
                <SelectContent>
                  {ANSWER_LENGTHS.map((l) => (
                    <SelectItem key={l.value} value={l.value}>
                      {l.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <label className="flex items-center gap-2 text-label">
              <ToggleSwitch checked={useMemory} onChange={setUseMemory} label="Память сессии" />
              Память сессии
            </label>
          </div>

          {!chat ? (
            <div className="p-4">
              <Unavailable
                title="Чат недоступен"
                reason={
                  ready
                    ? `Демон работает без движка: эндпоинты /v1/chat/completions не смонтированы. ${ready.notes.join(' ')}`
                    : 'Нет данных о готовности демона.'
                }
                endpoints={['POST /v1/chat/completions']}
                cli="jafari-nano serve (с подключённым движком)"
              />
            </div>
          ) : (
            <div ref={listRef} className="min-h-0 flex-1 overflow-y-auto px-4 py-4" data-selectable>
              <div className="mx-auto flex max-w-3xl flex-col gap-4">
                {!routing && (
                  <p
                    className="rounded-lg border border-border bg-muted/40 px-3 py-2 text-caption text-muted-foreground"
                    data-no-router
                  >
                    Nano Router не подключён (движок pinned-model):{' '}
                    <code className="font-mono">model: auto</code> недоступен, отвечает выбранная
                    модель без маршрутизации.
                    {effectiveModel === null && ' Зарегистрируйте модель в разделе «Модели».'}
                  </p>
                )}
                {!active || active.messages.length === 0 ? (
                  <p className="py-10 text-center text-body text-muted-foreground">
                    {routing
                      ? 'Задайте вопрос. Под ответом будет видно, какой маршрут выбрал маршрутизатор и почему, сколько это заняло времени и ресурсов.'
                      : 'Задайте вопрос. Под ответом будут время, токены и модель, которая ответила.'}
                  </p>
                ) : (
                  active.messages.map((m, i, all) => (
                    <Bubble
                      key={m.id}
                      m={m}
                      // Only the latest answer continues: the request carries the whole history.
                      onContinue={i === all.length - 1 ? continueAnswer : undefined}
                      continueDisabled={!canStart}
                    />
                  ))
                )}
              </div>
            </div>
          )}

          <form
            className="flex items-end gap-2 border-t border-border p-3"
            onSubmit={(e) => {
              e.preventDefault();
              submit();
            }}
          >
            <Textarea
              aria-label="Сообщение"
              placeholder={
                chat
                  ? 'Сообщение… (Enter — отправить, Shift+Enter — новая строка)'
                  : 'Чат недоступен'
              }
              value={input}
              disabled={!canSend}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  submit();
                }
              }}
              rows={2}
              className="max-h-48 min-h-16 resize-none"
            />
            {streaming ? (
              <Button type="button" size="md" variant="destructive" onClick={() => void cancel()}>
                <Square aria-hidden />
                Стоп
              </Button>
            ) : (
              <Button type="submit" size="md" disabled={!canSend || !input.trim()}>
                <Send aria-hidden />
                Отправить
              </Button>
            )}
          </form>
        </section>
      </div>
    </div>
  );
}

function Bubble({
  m,
  onContinue,
  continueDisabled = false,
}: {
  m: PlayMessage;
  /** Set on the latest message only: «Продолжить» under an answer cut by the length limit. */
  onContinue?: () => void;
  continueDisabled?: boolean;
}) {
  if (m.role === 'user') {
    return (
      <div className="flex justify-end" data-role="user">
        <div className="max-w-[85%] rounded-xl bg-primary px-3 py-2 whitespace-pre-wrap text-primary-foreground">
          {m.content}
        </div>
      </div>
    );
  }
  const truncated = m.status === 'done' && m.meta?.finishReason === 'length';
  const tokens = m.meta?.usage?.completion_tokens || m.meta?.nano?.stats?.completion_tokens || 0;
  return (
    <div
      className="flex flex-col gap-2"
      data-role="assistant"
      data-status={m.status}
      data-finish={m.meta?.finishReason ?? undefined}
    >
      {(m.content || m.status === 'streaming') && (
        <div
          className={cn(
            'max-w-[95%] rounded-xl border bg-card px-3 py-2 whitespace-pre-wrap',
            m.status === 'error'
              ? 'border-destructive/40'
              : m.status === 'cancelled'
                ? 'border-dashed border-border'
                : 'border-border',
          )}
        >
          {m.content || <span className="animate-pulse text-muted-foreground">…</span>}
        </div>
      )}
      {truncated && (
        <Notice
          tone="warning"
          icon={Scissors}
          data-truncated=""
          action={
            onContinue && (
              <Button
                size="sm"
                variant="outline"
                disabled={continueDisabled}
                onClick={onContinue}
                title={`Отправить в этот диалог: «${CONTINUE_PROMPT}»`}
              >
                <StepForward aria-hidden />
                Продолжить
              </Button>
            )
          }
        >
          <span className="font-medium">Ответ обрезан по лимиту длины</span>
          {tokens > 0 && (
            <span className="text-muted-foreground">
              {' '}
              · {num(tokens)} {plural(tokens, 'токен', 'токена', 'токенов')}
            </span>
          )}
        </Notice>
      )}
      {m.status === 'cancelled' && (
        <Notice tone="muted" icon={CircleStop} data-cancelled="">
          {m.content
            ? 'Генерация остановлена, ответ неполный.'
            : 'Генерация остановлена до начала ответа.'}
        </Notice>
      )}
      {m.status === 'error' && (
        <Notice tone="destructive" icon={TriangleAlert} role="alert" data-error="">
          <p className="break-words">
            {m.content ? 'Ответ прерван ошибкой' : 'Ответ не получен'}
            {m.error ? `: ${m.error.message}` : '.'}
          </p>
          {m.error && (
            <p className="font-mono text-mono text-muted-foreground">код: {m.error.code}</p>
          )}
        </Notice>
      )}
      {m.meta && <MessageMeta meta={m.meta} />}
    </div>
  );
}

const NOTICE_TONE = {
  warning: { box: 'border-warning/40 bg-warning/10', icon: 'text-warning' },
  muted: { box: 'border-border bg-muted/50', icon: 'text-muted-foreground' },
  destructive: { box: 'border-destructive/30 bg-destructive/5', icon: 'text-destructive' },
} as const;

/** A strip under an answer: how it ended when that was not a normal stop. */
function Notice({
  tone,
  icon: Icon,
  action,
  children,
  className,
  ...props
}: ComponentProps<'div'> & {
  tone: keyof typeof NOTICE_TONE;
  icon: LucideIcon;
  action?: ReactNode;
}) {
  return (
    <div
      className={cn(
        'flex max-w-[95%] items-center gap-3 rounded-lg border px-3 py-2 text-body',
        NOTICE_TONE[tone].box,
        className,
      )}
      {...props}
    >
      <Icon className={cn('size-4 shrink-0', NOTICE_TONE[tone].icon)} aria-hidden />
      <div className="min-w-0 flex-1">{children}</div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}
