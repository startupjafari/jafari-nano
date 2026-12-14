import { useEffect, useRef, useState } from 'react';
import {
  CircleStop,
  Info,
  MessageSquare,
  Plus,
  Scissors,
  Send,
  Square,
  StepForward,
  Trash2,
  TriangleAlert,
} from 'lucide-react';

import { NanoApiError, describeError } from '../../api/errors';
import type { ChatMessage, Mode } from '../../api/types';
import { Page } from '../../components/Page';
import { Unavailable } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { num, plural } from '../../lib/format';
import { cn } from '../../shared/lib/utils';
import { Alert, AlertDescription, AlertTitle } from '../../shared/ui/alert';
import { Button } from '../../shared/ui/button';
import { Card } from '../../shared/ui/card';
import { useConfirm } from '../../shared/ui/confirm-dialog';
import { EmptyState } from '../../shared/ui/empty-state';
import { Label } from '../../shared/ui/label';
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
import { Tooltip, TooltipContent, TooltipTrigger } from '../../shared/ui/tooltip';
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
  const confirm = useConfirm();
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

  async function removeSession(id: string, title: string) {
    const ok = await confirm({
      title: 'Удалить диалог?',
      description: `«${title}» и все его сообщения будут удалены с этого устройства.`,
      confirmLabel: 'Удалить',
      destructive: true,
    });
    if (ok) remove(id);
  }

  const lengthTitle = ANSWER_LENGTHS.find((l) => l.value === answerLength)?.short;
  return (
    <Page
      id="playground"
      fill
      actions={
        <Button size="md" variant="outline" onClick={() => newSession()}>
          <Plus aria-hidden />
          Новый диалог
        </Button>
      }
    >
      <Card className="min-h-0 flex-1 flex-row gap-0 py-0">
        <aside
          aria-label="История диалогов"
          className="hidden w-60 shrink-0 flex-col border-r border-border lg:flex"
        >
          <p className="px-4 pt-3 pb-1 text-xs text-muted-foreground">История на этом устройстве</p>
          <ul className="sh-scroll flex min-h-0 flex-1 flex-col gap-1 overflow-y-auto p-2">
            {sessions.length === 0 && (
              <li className="px-2 py-1 text-xs text-muted-foreground">Диалогов пока нет.</li>
            )}
            {sessions.map((x) => {
              const current = x.id === activeId;
              return (
                <li key={x.id} className="group flex items-center gap-1">
                  <Button
                    variant="ghost"
                    size="md"
                    onClick={() => select(x.id)}
                    aria-current={current ? 'true' : undefined}
                    className={cn(
                      'min-w-0 flex-1 justify-start px-2 font-normal',
                      current
                        ? 'bg-primary/10 font-medium text-primary hover:bg-primary/10 hover:text-primary'
                        : 'text-foreground',
                    )}
                  >
                    <MessageSquare
                      className={cn(!current && 'text-muted-foreground')}
                      aria-hidden
                    />
                    <span className="truncate">{x.title}</span>
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    icon
                    aria-label={`Удалить «${x.title}»`}
                    className="text-muted-foreground opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
                    onClick={() => void removeSession(x.id, x.title)}
                  >
                    <Trash2 aria-hidden />
                  </Button>
                </li>
              );
            })}
          </ul>
        </aside>

        <section className="flex min-w-0 flex-1 flex-col" aria-label="Диалог">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-border px-4 py-2">
            <div className="flex items-center gap-2">
              <Label htmlFor="pg-model">Модель</Label>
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
              <Label htmlFor="pg-length">Длина ответа</Label>
              <Select
                value={answerLength}
                onValueChange={(v) => {
                  setAnswerLength(v as AnswerLength);
                  writeAnswerLength(v as AnswerLength);
                }}
              >
                <Tooltip>
                  <TooltipTrigger asChild>
                    <SelectTrigger id="pg-length" size="md" className="w-24">
                      {/* The list says «до N токенов»; the trigger stays narrow in the toolbar. */}
                      <SelectValue>{lengthTitle}</SelectValue>
                    </SelectTrigger>
                  </TooltipTrigger>
                  <TooltipContent>
                    Авто — длину выбирает движок по типу вопроса. Число — до скольких токенов
                    отвечать; движок ограничит его потолком режима.
                  </TooltipContent>
                </Tooltip>
                <SelectContent>
                  {ANSWER_LENGTHS.map((l) => (
                    <SelectItem key={l.value} value={l.value}>
                      {l.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="flex items-center gap-2">
              <ToggleSwitch id="pg-memory" checked={useMemory} onChange={setUseMemory} />
              <Label htmlFor="pg-memory">Память сессии</Label>
            </div>
          </div>

          {!chat ? (
            <div className="flex min-h-0 flex-1 flex-col p-4">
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
            <div
              ref={listRef}
              className="sh-scroll min-h-0 flex-1 overflow-y-auto p-4"
              data-selectable
            >
              <div className="mx-auto flex min-h-full max-w-3xl flex-col gap-4">
                {!routing && (
                  <Alert variant="info" data-no-router="">
                    <Info />
                    <AlertTitle>Nano Router не подключён</AlertTitle>
                    <AlertDescription>
                      <p>
                        Движок pinned-model: <code className="font-mono text-xs">model: auto</code>{' '}
                        недоступен, отвечает выбранная модель без маршрутизации.
                        {effectiveModel === null && ' Зарегистрируйте модель в разделе «Модели».'}
                      </p>
                    </AlertDescription>
                  </Alert>
                )}
                {!active || active.messages.length === 0 ? (
                  <EmptyState
                    icon={<MessageSquare className="size-6" aria-hidden />}
                    title="Задайте вопрос"
                    description={
                      routing
                        ? 'Под ответом будет видно, какой маршрут выбрал маршрутизатор и почему, сколько это заняло времени и ресурсов.'
                        : 'Под ответом будут время, токены и модель, которая ответила.'
                    }
                  />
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
              <Button type="button" variant="destructive" onClick={() => void cancel()}>
                <Square aria-hidden />
                Стоп
              </Button>
            ) : (
              <Button type="submit" disabled={!canSend || !input.trim()}>
                <Send aria-hidden />
                Отправить
              </Button>
            )}
          </form>
        </section>
      </Card>
    </Page>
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
            'max-w-[95%] self-start rounded-xl bg-card px-3 py-2 whitespace-pre-wrap',
            m.status === 'error'
              ? 'ring-1 ring-destructive/40'
              : m.status === 'cancelled'
                ? 'border border-dashed border-foreground/20'
                : 'ring-1 ring-foreground/10',
          )}
        >
          {m.content || (
            <span className="animate-pulse text-muted-foreground motion-reduce:animate-none">
              …
            </span>
          )}
        </div>
      )}
      {truncated && (
        <Alert variant="warning" className={NOTICE} data-truncated="">
          <Scissors />
          <AlertTitle>Ответ обрезан по лимиту длины</AlertTitle>
          <AlertDescription>
            <p>
              {tokens > 0 &&
                `Получено ${num(tokens)} ${plural(tokens, 'токен', 'токена', 'токенов')}. `}
              Поднимите «Длину ответа» или попросите модель продолжить.
            </p>
            {onContinue && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    size="sm"
                    variant="outline"
                    className="mt-1"
                    disabled={continueDisabled}
                    onClick={onContinue}
                  >
                    <StepForward aria-hidden />
                    Продолжить
                  </Button>
                </TooltipTrigger>
                <TooltipContent>Отправить в этот диалог: «{CONTINUE_PROMPT}»</TooltipContent>
              </Tooltip>
            )}
          </AlertDescription>
        </Alert>
      )}
      {m.status === 'cancelled' && (
        <Alert className={NOTICE} data-cancelled="">
          <CircleStop />
          <AlertTitle>
            {m.content
              ? 'Генерация остановлена, ответ неполный.'
              : 'Генерация остановлена до начала ответа.'}
          </AlertTitle>
        </Alert>
      )}
      {m.status === 'error' && (
        <Alert variant="destructive" className={NOTICE} data-error="">
          <TriangleAlert />
          <AlertTitle className="break-words">
            {m.content ? 'Ответ прерван ошибкой' : 'Ответ не получен'}
            {m.error ? `: ${m.error.message}` : '.'}
          </AlertTitle>
          {m.error && (
            <AlertDescription>
              <p className="font-mono text-xs">код: {m.error.code}</p>
            </AlertDescription>
          )}
        </Alert>
      )}
      {m.meta && <MessageMeta meta={m.meta} />}
    </div>
  );
}

/** A notice under an answer (how it ended when that was not a normal stop): the answer's width. */
const NOTICE = 'max-w-[95%] self-start';
