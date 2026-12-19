import { useEffect, useRef, useState } from 'react';
import {
  BookOpenText,
  CircleStop,
  EyeOff,
  Info,
  MessageSquare,
  Paperclip,
  Plus,
  Scale,
  Scissors,
  Send,
  Square,
  StepForward,
  Trash2,
  TriangleAlert,
} from 'lucide-react';

import { NanoApiError, describeError } from '../../api/errors';
import { waitForJob } from '../../api/jobs';
import type { ChatMessage, Mode, NanoOptions } from '../../api/types';
import { useUi } from '../../app/ui-store';
import { Page } from '../../components/Page';
import { Unavailable } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { getLocale, translator, useT } from '../../shared/lib/i18n';
import { cn } from '../../shared/lib/utils';
import { Alert, AlertDescription, AlertTitle } from '../../shared/ui/alert';
import { Button } from '../../shared/ui/button';
import { Card } from '../../shared/ui/card';
import { useConfirm } from '../../shared/ui/confirm-dialog';
import { EmptyState } from '../../shared/ui/empty-state';
import { Input } from '../../shared/ui/input';
import { Label } from '../../shared/ui/label';
import { Progress } from '../../shared/ui/progress';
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
import {
  AttachmentChip,
  toMessageAttachment,
  useDraftAttachments,
  type Draft,
} from './AttachmentChips';
import {
  ACCEPT,
  PASTE_AS_FILE_CHARS,
  attachmentIds,
  digestSupported,
  digestText,
  startDigest,
  userContent,
  visionAvailable,
  type MessageAttachment,
} from './attachments';
import { Markdown } from './Markdown';
import { MessageMeta } from './MessageMeta';
import { playgroundMessages } from './messages';
import { withNodes } from './rich';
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

/**
 * What «Продолжить» sends after an answer cut by the length limit (`finish_reason: length`):
 * in the interface language, the language the user is writing in.
 */
const continuePrompt = () => translator(playgroundMessages)('continuePrompt');

/** In-flight streams by assistant message id (abort + server-side cancel). */
const inflight = new Map<string, { ctl: AbortController; requestId: string }>();
/** «Read the whole file» jobs by assistant message id (stop watching + cancel the job). */
const digests = new Map<string, { ctl: AbortController; jobId: string | null }>();

/** Files pasted as text are numbered per app run. */
let pasted = 0;

/** `knowledge.max_file_mb` default (shown in the hint; the daemon enforces its own value). */
const MAX_FILE_MB = 50;

const nowS = () => Math.floor(Date.now() / 1000);

export function PlaygroundView() {
  const client = useConnection((s) => s.client);
  const ready = useConnection((s) => s.ready);
  const { sessions, activeId, newSession, select, remove } = usePlayground();
  const confirm = useConfirm();
  const t = useT(playgroundMessages);
  const active = sessions.find((s) => s.id === activeId) ?? null;
  const models = useApi((c, signal) => c.models({ signal }), []);
  const [model, setModel] = useState('auto');
  const [mode, setMode] = useState<Mode>('standard');
  const [useMemory, setUseMemory] = useState(false);
  const [answerLength, setAnswerLength] = useState<AnswerLength>(readAnswerLength);
  const [input, setInput] = useState('');
  const streaming = active?.messages.some((m) => m.status === 'streaming') ?? false;
  const listRef = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const att = useDraftAttachments(client, mode);
  const [dragging, setDragging] = useState(false);
  const [canDigest, setCanDigest] = useState(false);
  useEffect(() => {
    let live = true;
    if (client) void digestSupported(client).then((ok) => live && setCanDigest(ok));
    return () => {
      live = false;
    };
  }, [client]);
  const chat = ready?.capabilities.chat ?? false;
  // Without the Nano Router (`pinned-model` engine) `model: auto` is unsupported: a
  // registered model must be named.
  const routing = ready?.capabilities.router === true;
  const modelIds = (models.data ?? []).map((m) => m.record.spec.id);
  // Models the router skips until their license is accepted (TD-004): a refusal for this
  // reason offers their terms instead of the daemon's English detail.
  const licensePending: LicensePending[] = (models.data ?? [])
    .filter((m) => m.record.spec.license?.requires_acceptance && !m.record.license_accepted)
    .map((m) => ({ id: m.record.spec.id, name: m.record.spec.display_name || m.record.spec.id }));
  const openModel = useUi((s) => s.openModel);
  const effectiveModel = routing || model !== 'auto' ? model : (modelIds[0] ?? null);
  const canSend = chat && !!client && effectiveModel !== null;
  const canStart = canSend && !streaming;
  const hasImages = att.drafts.some((d) => d.kind === 'image');
  const noVision = hasImages && !visionAvailable(models.data ?? [], effectiveModel);
  const readyDrafts = att.drafts.filter((d) => d.status === 'ready').length;
  // Files of earlier messages that are still sent with every new one.
  const carried = (active?.messages ?? [])
    .flatMap((m) => m.attachments ?? [])
    .filter((a) => a.kind === 'file' && (a.expiresAt ?? 0) > nowS() + 120)
    .map((a) => a.name);
  const sendBlocked = att.uploading || noVision;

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
  async function send(text: string, drafts: Draft[] = []) {
    if (!client || effectiveModel === null) return;
    const sid = active?.id ?? newSession();
    const st = usePlayground.getState();
    const prior = st.sessions.find((s) => s.id === sid)?.messages ?? [];
    // The store, not this render's `streaming`: a double click must not start two streams.
    if (prior.some((m) => m.status === 'streaming')) return;
    const history: ChatMessage[] = prior
      .filter((m) => m.status === 'done' && m.content)
      .map((m) => ({ role: m.role, content: m.content }));
    const fresh = drafts.flatMap((d) => (d.kind === 'file' && d.info ? [d.info.id] : []));
    const ids = attachmentIds(
      fresh,
      prior.map((m) => m.attachments),
      nowS(),
    );
    const images = drafts.flatMap((d) => (d.kind === 'image' && d.dataUrl ? [d.dataUrl] : []));
    const attachments: MessageAttachment[] | undefined =
      drafts.length > 0 ? drafts.map(toMessageAttachment) : undefined;
    st.addMessage(sid, { role: 'user', content: text, status: 'done', attachments });
    const aid = st.addMessage(sid, { role: 'assistant', content: '', status: 'streaming' });
    const maxTokens = maxTokensOf(answerLength);
    const ctl = new AbortController();
    const requestId = `desk-${aid.slice(4, 40)}`;
    inflight.set(aid, { ctl, requestId });
    // Images go as OpenAI content parts (`image_url`); the shared `ChatMessage` type is text-only.
    const last = { role: 'user', content: userContent(text, images) } as unknown as ChatMessage;
    const nano: NanoOptions & { attachments?: string[] } = {
      mode,
      session_id: sid.slice(0, 128),
      use_memory: useMemory || undefined,
      attachments: ids.length > 0 ? ids : undefined,
    };
    try {
      const r = await client.streamChat(
        {
          model: effectiveModel,
          messages: [...history, last],
          max_tokens: maxTokens,
          nano,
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
      // `not_found` naming an attachment: it expired or was deleted on the daemon.
      const expired =
        e instanceof NanoApiError &&
        e.code === 'not_found' &&
        ids.length > 0 &&
        /attachment/.test(e.message);
      usePlayground.getState().patchMessage(sid, aid, {
        status: cancelled ? 'cancelled' : 'error',
        error: cancelled
          ? undefined
          : {
              code: e instanceof NanoApiError ? e.code : 'error',
              message: expired ? t('attachExpired') : describeError(e),
            },
      });
    } finally {
      inflight.delete(aid);
    }
  }

  function submit() {
    const text = input.trim();
    if ((!text && readyDrafts === 0) || !canStart || sendBlocked) return;
    setInput('');
    const drafts = att.take();
    // Files without a question: ask for a summary (the engine needs a user text).
    void send(text || t('attachOnlyPrompt'), drafts);
  }

  /** «Прочитать целиком»: a digest job of the daemon, shown as an assistant message. */
  async function readWhole(a: MessageAttachment) {
    if (!client || !a.id || !canStart) return;
    const sid = active?.id ?? newSession();
    const st = usePlayground.getState();
    const aid = st.addMessage(sid, {
      role: 'assistant',
      content: '',
      status: 'streaming',
      digest: { jobId: '', documentId: a.id, name: a.name, progress: null, note: null },
    });
    const ctl = new AbortController();
    digests.set(aid, { ctl, jobId: null });
    const patchDigest = (p: { jobId?: string; progress?: number | null; note?: string | null }) => {
      const cur = usePlayground
        .getState()
        .sessions.find((x) => x.id === sid)
        ?.messages.find((m) => m.id === aid);
      if (cur?.digest)
        usePlayground.getState().patchMessage(sid, aid, { digest: { ...cur.digest, ...p } });
    };
    try {
      const job = await startDigest(client, a.id, {
        mode: mode === 'fast' ? 'fast' : 'standard',
        lang: getLocale(),
      });
      digests.set(aid, { ctl, jobId: job.id });
      patchDigest({ jobId: job.id });
      const final = await waitForJob(client, job, {
        signal: ctl.signal,
        onUpdate: (j) => patchDigest({ progress: j.progress, note: j.message }),
      });
      if (final.state === 'succeeded') {
        usePlayground
          .getState()
          .patchMessage(sid, aid, { status: 'done', content: digestText(final) });
      } else if (final.state === 'cancelled') {
        usePlayground.getState().patchMessage(sid, aid, { status: 'cancelled' });
      } else {
        usePlayground.getState().patchMessage(sid, aid, {
          status: 'error',
          error: {
            code: final.error?.code ?? 'failed',
            message: final.error?.message ?? t('digestFailed'),
          },
        });
      }
    } catch (e) {
      const stopped = e instanceof NanoApiError && e.code === 'aborted';
      usePlayground.getState().patchMessage(sid, aid, {
        status: stopped ? 'cancelled' : 'error',
        error: stopped
          ? undefined
          : { code: e instanceof NanoApiError ? e.code : 'error', message: describeError(e) },
      });
    } finally {
      digests.delete(aid);
    }
  }

  /** Paste: files (screenshots) are attached; a very long text becomes a `.txt` attachment. */
  function onPaste(e: React.ClipboardEvent<HTMLTextAreaElement>) {
    const files = Array.from(e.clipboardData.files);
    if (files.length > 0) {
      e.preventDefault();
      att.add(files);
      return;
    }
    const text = e.clipboardData.getData('text/plain');
    if (text.length > PASTE_AS_FILE_CHARS) {
      e.preventDefault();
      pasted += 1;
      att.add([new File([text], t('attachPastedName', { n: pasted }), { type: 'text/plain' })]);
    }
  }

  function continueAnswer() {
    if (canStart) void send(continuePrompt());
  }

  async function cancel() {
    for (const m of active?.messages ?? []) {
      const d = digests.get(m.id);
      if (d) {
        if (d.jobId) await client?.cancelJob(d.jobId).catch(() => undefined);
        d.ctl.abort();
      }
      const f = inflight.get(m.id);
      if (!f) continue;
      // Ask the daemon to stop generating, then drop the stream (disconnect cancels too).
      await client?.cancelRequest(f.requestId).catch(() => undefined);
      f.ctl.abort();
    }
  }

  async function removeSession(id: string, title: string) {
    const ok = await confirm({
      title: t('deleteTitle'),
      description: t('deleteDesc', { title }),
      confirmLabel: t('delete'),
      destructive: true,
    });
    if (ok) remove(id);
  }

  const lengthTitle = answerLength === 'auto' ? t('length.auto') : answerLength;
  const lengthLabel = (l: AnswerLength) =>
    l === 'auto' ? t('length.auto') : t('length.upTo', { count: l });
  return (
    <Page
      id="playground"
      fill
      actions={
        <Button size="md" variant="outline" onClick={() => newSession()}>
          <Plus aria-hidden />
          {t('newDialog')}
        </Button>
      }
    >
      <Card className="min-h-0 flex-1 flex-row gap-0 py-0">
        <aside
          aria-label={t('history')}
          className="hidden w-60 shrink-0 flex-col border-r border-border lg:flex"
        >
          <p className="px-4 pt-3 pb-1 text-xs text-muted-foreground">{t('historyHint')}</p>
          <ul className="sh-scroll flex min-h-0 flex-1 flex-col gap-1 overflow-y-auto p-2">
            {sessions.length === 0 && (
              <li className="px-2 py-1 text-xs text-muted-foreground">{t('noDialogs')}</li>
            )}
            {sessions.map((x) => {
              const current = x.id === activeId;
              const title = x.title || t('newDialog');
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
                    <span className="truncate">{title}</span>
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    icon
                    aria-label={t('deleteAria', { title })}
                    className="text-muted-foreground opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
                    onClick={() => void removeSession(x.id, title)}
                  >
                    <Trash2 aria-hidden />
                  </Button>
                </li>
              );
            })}
          </ul>
        </aside>

        <section
          className={cn(
            'relative flex min-w-0 flex-1 flex-col',
            dragging && 'ring-2 ring-primary/40 ring-inset',
          )}
          aria-label={t('dialog')}
          onDragOver={(e) => {
            if (!canSend || !e.dataTransfer.types.includes('Files')) return;
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false);
          }}
          onDrop={(e) => {
            setDragging(false);
            if (!canSend || e.dataTransfer.files.length === 0) return;
            e.preventDefault();
            att.add(Array.from(e.dataTransfer.files));
          }}
        >
          {dragging && (
            <div
              className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center bg-background/70 text-sm font-medium text-primary"
              data-drop-hint=""
            >
              {t('attachDrop')}
            </div>
          )}
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-border px-4 py-2">
            <div className="flex items-center gap-2">
              <Label htmlFor="pg-model">{t('model')}</Label>
              <Select
                value={effectiveModel ?? NONE}
                onValueChange={setModel}
                disabled={effectiveModel === null}
              >
                <SelectTrigger id="pg-model" size="md" className="w-56">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {routing && <SelectItem value="auto">{t('modelAuto')}</SelectItem>}
                  {effectiveModel === null && (
                    <SelectItem value={NONE} disabled>
                      {t('noModels')}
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
              aria-label={t('modeAria')}
              compact
            />
            <div className="flex items-center gap-2">
              <Label htmlFor="pg-length">{t('length')}</Label>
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
                  <TooltipContent>{t('lengthTip')}</TooltipContent>
                </Tooltip>
                <SelectContent>
                  {ANSWER_LENGTHS.map((l) => (
                    <SelectItem key={l} value={l}>
                      {lengthLabel(l)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="flex items-center gap-2">
              <ToggleSwitch id="pg-memory" checked={useMemory} onChange={setUseMemory} />
              <Label htmlFor="pg-memory">{t('memory')}</Label>
            </div>
          </div>

          {!chat ? (
            <div className="flex min-h-0 flex-1 flex-col p-4">
              <Unavailable
                title={t('chatUnavailable')}
                reason={ready ? t('noEngine', { notes: ready.notes.join(' ') }) : t('noReadiness')}
                endpoints={['POST /v1/chat/completions']}
                cli={t('cliWithEngine')}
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
                    <AlertTitle>{t('noRouterTitle')}</AlertTitle>
                    <AlertDescription>
                      <p>
                        {withNodes(t('noRouterBody'), {
                          auto: <code className="font-mono text-xs">model: auto</code>,
                        })}
                        {effectiveModel === null && t('noRouterRegister')}
                      </p>
                    </AlertDescription>
                  </Alert>
                )}
                {!active || active.messages.length === 0 ? (
                  <EmptyState
                    icon={<MessageSquare className="size-6" aria-hidden />}
                    title={t('askTitle')}
                    description={routing ? t('askRouted') : t('askPinned')}
                  />
                ) : (
                  active.messages.map((m, i, all) => (
                    <Bubble
                      key={m.id}
                      m={m}
                      onReadWhole={canDigest && canStart ? (a) => void readWhole(a) : undefined}
                      // Only the latest answer continues: the request carries the whole history.
                      onContinue={i === all.length - 1 ? continueAnswer : undefined}
                      continueDisabled={!canStart}
                      licensePending={licensePending}
                      onOpenLicense={(id) => openModel(id, 'license')}
                    />
                  ))
                )}
              </div>
            </div>
          )}

          {(att.drafts.length > 0 || att.notice || noVision || carried.length > 0) && (
            <div className="flex flex-col gap-2 border-t border-border px-3 pt-2">
              {att.drafts.length > 0 && (
                <ul className="flex flex-wrap gap-2" aria-label={t('attachList')}>
                  {att.drafts.map((d) => (
                    <AttachmentChip
                      key={d.key}
                      name={d.name}
                      size={d.size}
                      kind={d.kind}
                      status={d.status}
                      progress={d.progress}
                      tokens={d.info?.tokens}
                      fit={d.info?.kind}
                      limit={d.info?.inline_limit}
                      preview={d.dataUrl}
                      error={d.error}
                      onRemove={() => att.remove(d.key)}
                    />
                  ))}
                </ul>
              )}
              {att.notice && (
                <p className="text-xs text-destructive" role="alert">
                  {att.notice}
                </p>
              )}
              {noVision && (
                <Alert variant="warning" data-no-vision="">
                  <EyeOff />
                  <AlertTitle>{t('noVisionTitle')}</AlertTitle>
                  <AlertDescription>
                    <p>{t('noVisionBody')}</p>
                  </AlertDescription>
                </Alert>
              )}
              {carried.length > 0 && att.drafts.length === 0 && (
                <p className="truncate text-xs text-muted-foreground" data-carried="">
                  {t('attachCarried', { names: [...new Set(carried)].join(', ') })}
                </p>
              )}
            </div>
          )}
          <form
            className="flex items-end gap-2 border-t border-border p-3"
            onSubmit={(e) => {
              e.preventDefault();
              submit();
            }}
          >
            <Input
              ref={fileRef}
              type="file"
              multiple
              accept={ACCEPT}
              className="hidden"
              tabIndex={-1}
              aria-hidden
              data-testid="attach-input"
              onChange={(e) => {
                att.add(Array.from(e.target.files ?? []));
                e.target.value = '';
              }}
            />
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  type="button"
                  variant="ghost"
                  icon
                  aria-label={t('attach')}
                  disabled={!canSend}
                  onClick={() => fileRef.current?.click()}
                >
                  <Paperclip aria-hidden />
                </Button>
              </TooltipTrigger>
              <TooltipContent>{t('attachTip', { mb: MAX_FILE_MB })}</TooltipContent>
            </Tooltip>
            <Textarea
              aria-label={t('message')}
              placeholder={chat ? t('placeholder') : t('chatUnavailable')}
              value={input}
              disabled={!canSend}
              onChange={(e) => setInput(e.target.value)}
              onPaste={onPaste}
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
                {t('stop')}
              </Button>
            ) : (
              <Button
                type="submit"
                disabled={!canSend || (!input.trim() && readyDrafts === 0) || sendBlocked}
                title={att.uploading ? t('attachWait') : undefined}
              >
                <Send aria-hidden />
                {t('send')}
              </Button>
            )}
          </form>
        </section>
      </Card>
    </Page>
  );
}

/** A model waiting for its license to be accepted. */
interface LicensePending {
  id: string;
  name: string;
}

function Bubble({
  m,
  onContinue,
  continueDisabled = false,
  licensePending = [],
  onOpenLicense,
  onReadWhole,
}: {
  m: PlayMessage;
  /** «Прочитать целиком» on indexed file chips (set when the daemon has the digest route). */
  onReadWhole?: (a: MessageAttachment) => void;
  /** Set on the latest message only: «Продолжить» under an answer cut by the length limit. */
  onContinue?: () => void;
  continueDisabled?: boolean;
  /** Models blocked by an unaccepted license; a `permission_denied` answer offers their terms. */
  licensePending?: LicensePending[];
  onOpenLicense?: (id: string) => void;
}) {
  const t = useT(playgroundMessages);
  if (m.role === 'user') {
    return (
      <div className="flex flex-col items-end gap-1" data-role="user">
        {m.attachments && m.attachments.length > 0 && (
          <ul className="flex max-w-[85%] flex-wrap justify-end gap-2" aria-label={t('attachList')}>
            {m.attachments.map((a, i) => (
              <AttachmentChip
                key={`${a.id ?? a.name}-${i}`}
                name={a.name}
                size={a.size}
                kind={a.kind}
                tokens={a.tokens}
                fit={a.fit}
                limit={a.limit}
                onReadWhole={
                  a.kind === 'file' && a.fit === 'indexed' && a.id && onReadWhole
                    ? () => onReadWhole(a)
                    : undefined
                }
              />
            ))}
          </ul>
        )}
        <div className="max-w-[85%] rounded-xl bg-primary px-3 py-2 whitespace-pre-wrap text-primary-foreground">
          {m.content}
        </div>
      </div>
    );
  }
  const truncated = m.status === 'done' && m.meta?.finishReason === 'length';
  const licenseBlocked =
    m.error?.code === 'permission_denied' && licensePending.length > 0 && !!onOpenLicense;
  const tokens = m.meta?.usage?.completion_tokens || m.meta?.nano?.stats?.completion_tokens || 0;
  const digestPercent =
    m.digest?.progress === null || m.digest?.progress === undefined
      ? null
      : Math.round(m.digest.progress * 100);
  return (
    <div
      className="flex flex-col gap-2"
      data-role="assistant"
      data-status={m.status}
      data-finish={m.meta?.finishReason ?? undefined}
      data-digest={m.digest ? '' : undefined}
    >
      {m.digest && (
        <div className="flex max-w-[95%] flex-col gap-1 self-start text-xs text-muted-foreground">
          <span className="flex items-center gap-1 font-medium">
            <BookOpenText className="size-4" aria-hidden />
            {t('digestTitle', { name: m.digest.name })}
          </span>
          {m.status === 'streaming' && (
            <>
              <Progress
                value={digestPercent ?? 0}
                className="h-1 w-64"
                aria-label={t('digestTitle', { name: m.digest.name })}
              />
              <span>
                {digestPercent !== null && t('digestProgress', { percent: digestPercent })}
                {m.digest.note ? ` · ${m.digest.note}` : ''}
              </span>
            </>
          )}
        </div>
      )}
      {(m.content || m.status === 'streaming') && (
        <div
          className={cn(
            'max-w-[95%] self-start rounded-xl bg-card px-3 py-2',
            m.status === 'error'
              ? 'ring-1 ring-destructive/40'
              : m.status === 'cancelled'
                ? 'border border-dashed border-foreground/20'
                : 'ring-1 ring-foreground/10',
          )}
        >
          {m.content ? (
            <Markdown text={m.content} />
          ) : (
            <span className="animate-pulse text-muted-foreground motion-reduce:animate-none">
              …
            </span>
          )}
        </div>
      )}
      {truncated && (
        <Alert variant="warning" className={NOTICE} data-truncated="">
          <Scissors />
          <AlertTitle>{t('truncatedTitle')}</AlertTitle>
          <AlertDescription>
            <p>
              {tokens > 0 && t('truncatedGot', { count: tokens })}
              {t('truncatedHint')}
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
                    {t('continue')}
                  </Button>
                </TooltipTrigger>
                <TooltipContent>{t('continueTip', { prompt: continuePrompt() })}</TooltipContent>
              </Tooltip>
            )}
          </AlertDescription>
        </Alert>
      )}
      {m.status === 'cancelled' && (
        <Alert className={NOTICE} data-cancelled="">
          <CircleStop />
          <AlertTitle>{m.content ? t('stoppedPartial') : t('stoppedEarly')}</AlertTitle>
        </Alert>
      )}
      {m.status === 'error' && licenseBlocked && (
        <Alert variant="warning" className={NOTICE} data-error="" data-license-required="">
          <Scale />
          <AlertTitle>{t('licenseTitle')}</AlertTitle>
          <AlertDescription>
            <p>{t('licenseHint')}</p>
            <div className="mt-1 flex flex-wrap gap-2">
              {licensePending.map((p) => (
                <Button
                  key={p.id}
                  size="sm"
                  variant="outline"
                  onClick={() => onOpenLicense?.(p.id)}
                >
                  {t('licenseOpen', { name: p.name })}
                </Button>
              ))}
            </div>
          </AlertDescription>
        </Alert>
      )}
      {m.status === 'error' && !licenseBlocked && (
        <Alert variant="destructive" className={NOTICE} data-error="">
          <TriangleAlert />
          <AlertTitle className="break-words">
            {m.content ? t('errorPartial') : t('errorNone')}
            {m.error ? `: ${m.error.message}` : '.'}
          </AlertTitle>
          {m.error && (
            <AlertDescription>
              <p className="font-mono text-xs">{t('code', { code: m.error.code })}</p>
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
