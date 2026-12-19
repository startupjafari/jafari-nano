import { useCallback, useEffect, useRef, useState } from 'react';
import {
  BookOpenText,
  FileText,
  Image as ImageIcon,
  LoaderCircle,
  TriangleAlert,
  X,
} from 'lucide-react';

import type { NanoClient } from '../../api/client';
import { NanoApiError, describeError } from '../../api/errors';
import type { Mode } from '../../api/types';
import { bytes as formatBytes, num } from '../../lib/format';
import { useT } from '../../shared/lib/i18n';
import { cn } from '../../shared/lib/utils';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Progress } from '../../shared/ui/progress';
import { Tooltip, TooltipContent, TooltipTrigger } from '../../shared/ui/tooltip';
import {
  MAX_ATTACHMENTS,
  MAX_IMAGE_BYTES,
  deleteAttachment,
  isImage,
  readImage,
  uploadAttachment,
  type AttachmentInfo,
  type MessageAttachment,
} from './attachments';
import { playgroundMessages } from './messages';

/** An attachment in the composer, before the message is sent. */
export interface Draft {
  key: string;
  kind: 'file' | 'image';
  name: string;
  size: number;
  status: 'uploading' | 'ready' | 'error';
  /** Sent share of the bytes (0..1); `null` once the daemon is extracting and indexing. */
  progress: number | null;
  info?: AttachmentInfo;
  /** Image as a (downscaled) data URL. */
  dataUrl?: string;
  error?: string;
}

let seq = 0;
const nextKey = () => `att-${++seq}`;

/** The daemon's refusal of a format reads as the hint what to attach instead. */
function errorText(e: unknown, unsupported: string): string {
  if (e instanceof NanoApiError && e.code === 'unsupported' && !/image/i.test(e.message)) {
    return unsupported;
  }
  return describeError(e);
}

/**
 * Composer attachments: documents upload as soon as they are added (progress, then
 * «обработка…» while the daemon extracts and indexes), images are read locally. Removing an
 * uploaded document deletes it on the daemon; `take()` hands the ready ones to a message.
 */
export function useDraftAttachments(client: NanoClient | null, mode: Mode) {
  const t = useT(playgroundMessages);
  const [drafts, setDrafts] = useState<Draft[]>([]);
  const [notice, setNotice] = useState<string | null>(null);
  const controllers = useRef(new Map<string, AbortController>());
  const patch = useCallback((key: string, p: Partial<Draft>) => {
    setDrafts((ds) => ds.map((d) => (d.key === key ? { ...d, ...p } : d)));
  }, []);

  // Uploads in flight are abandoned when the screen goes away.
  useEffect(() => {
    const ctls = controllers.current;
    return () => {
      for (const c of ctls.values()) c.abort();
    };
  }, []);

  const add = useCallback(
    (files: File[]) => {
      if (files.length === 0) return;
      setNotice(null);
      const room = MAX_ATTACHMENTS - drafts.length;
      if (files.length > room) setNotice(t('attachTooMany', { count: MAX_ATTACHMENTS }));
      for (const file of files.slice(0, Math.max(0, room))) {
        const key = nextKey();
        if (isImage(file)) {
          if (file.size > MAX_IMAGE_BYTES) {
            setNotice(
              t('attachImageTooLarge', { name: file.name, mb: MAX_IMAGE_BYTES / 1024 / 1024 }),
            );
            continue;
          }
          const d: Draft = {
            key,
            kind: 'image',
            name: file.name,
            size: file.size,
            status: 'uploading',
            progress: null,
          };
          setDrafts((ds) => [...ds, d]);
          readImage(file).then(
            (dataUrl) => patch(key, { status: 'ready', dataUrl }),
            (e: unknown) => patch(key, { status: 'error', error: describeError(e) }),
          );
          continue;
        }
        const d: Draft = {
          key,
          kind: 'file',
          name: file.name,
          size: file.size,
          status: 'uploading',
          progress: 0,
        };
        setDrafts((ds) => [...ds, d]);
        if (!client) {
          patch(key, {
            status: 'error',
            error: describeError(new NanoApiError('network', 'no daemon')),
          });
          continue;
        }
        const ctl = new AbortController();
        controllers.current.set(key, ctl);
        uploadAttachment(client, file, mode, {
          signal: ctl.signal,
          onProgress: (share) => patch(key, { progress: share >= 1 ? null : share }),
        })
          .then(
            (info) => patch(key, { status: 'ready', progress: null, info, name: info.name }),
            (e: unknown) => {
              if (ctl.signal.aborted) return;
              patch(key, {
                status: 'error',
                progress: null,
                error: errorText(e, t('attachUnsupported')),
              });
            },
          )
          .finally(() => controllers.current.delete(key));
      }
    },
    [client, drafts.length, mode, patch, t],
  );

  const remove = useCallback(
    (key: string) => {
      controllers.current.get(key)?.abort();
      setDrafts((ds) => {
        const d = ds.find((x) => x.key === key);
        // Not sent yet: nobody needs it on the daemon (it would expire anyway).
        if (d?.info && client) void deleteAttachment(client, d.info.id).catch(() => undefined);
        return ds.filter((x) => x.key !== key);
      });
    },
    [client],
  );

  /** The ready attachments for a message; the composer is emptied. */
  const take = useCallback((): Draft[] => {
    const ready = drafts.filter((d) => d.status === 'ready');
    setDrafts([]);
    setNotice(null);
    return ready;
  }, [drafts]);

  const uploading = drafts.some((d) => d.status === 'uploading');
  return { drafts, add, remove, take, uploading, notice, setNotice };
}

/** What a sent message keeps of a draft. */
export function toMessageAttachment(d: Draft): MessageAttachment {
  return d.kind === 'image'
    ? { kind: 'image', name: d.name, size: d.size }
    : {
        kind: 'file',
        name: d.name,
        size: d.size,
        id: d.info?.id,
        tokens: d.info?.tokens,
        fit: d.info?.kind,
        limit: d.info?.inline_limit,
        expiresAt: d.info?.expires_at,
      };
}

interface ChipProps {
  name: string;
  size: number;
  kind: 'file' | 'image';
  status?: Draft['status'];
  progress?: number | null;
  tokens?: number;
  fit?: 'inline' | 'indexed';
  limit?: number;
  preview?: string;
  error?: string;
  onRemove?: () => void;
  /** «Прочитать целиком» (indexed files, when the daemon has the digest route). */
  onReadWhole?: () => void;
  readWholeDisabled?: boolean;
}

/** One attachment: name, size, tokens and how it goes to the model; progress while uploading. */
export function AttachmentChip(p: ChipProps) {
  const t = useT(playgroundMessages);
  const status = p.status ?? 'ready';
  const percent =
    p.progress === null || p.progress === undefined ? null : Math.round(p.progress * 100);
  return (
    <li
      className={cn(
        'flex max-w-full min-w-0 items-center gap-2 rounded-lg border bg-card px-2 py-1 text-xs',
        status === 'error' ? 'border-destructive/50' : 'border-border',
      )}
      data-attachment={p.name}
      data-status={status}
      data-fit={p.fit}
    >
      {p.preview ? (
        <img src={p.preview} alt="" className="size-8 shrink-0 rounded object-cover" />
      ) : p.kind === 'image' ? (
        <ImageIcon className="size-4 shrink-0 text-muted-foreground" aria-hidden />
      ) : status === 'error' ? (
        <TriangleAlert className="size-4 shrink-0 text-destructive" aria-hidden />
      ) : (
        <FileText className="size-4 shrink-0 text-muted-foreground" aria-hidden />
      )}
      <div className="flex min-w-0 flex-col gap-1">
        <span className="truncate font-medium" title={p.name}>
          {p.name}
        </span>
        <span className="flex flex-wrap items-center gap-1 text-muted-foreground">
          <span>{formatBytes(p.size)}</span>
          {p.kind === 'image' && <span>· {t('attachImage')}</span>}
          {p.tokens !== undefined && <span>· {t('attachTokens', { count: num(p.tokens) })}</span>}
          {status === 'uploading' && p.kind === 'file' && (
            <span className="flex items-center gap-1">
              <LoaderCircle
                className="size-3 animate-spin motion-reduce:animate-none"
                aria-hidden
              />
              {percent === null ? t('attachProcessing') : t('attachUploading', { percent })}
            </span>
          )}
          {p.fit && (
            <Tooltip>
              <TooltipTrigger asChild>
                <Badge variant={p.fit === 'inline' ? 'success' : 'info'} tabIndex={0}>
                  {p.fit === 'inline' ? t('attachInline') : t('attachIndexed')}
                </Badge>
              </TooltipTrigger>
              <TooltipContent>
                {t(p.fit === 'inline' ? 'attachInlineTip' : 'attachIndexedTip', {
                  tokens: num(p.tokens ?? 0),
                  limit: num(p.limit ?? 0),
                })}
              </TooltipContent>
            </Tooltip>
          )}
        </span>
        {status === 'uploading' && p.kind === 'file' && percent !== null && (
          <Progress
            value={percent}
            className="h-1"
            aria-label={t('attachUploading', { percent })}
          />
        )}
        {status === 'error' && p.error && (
          <span className="text-destructive break-words" role="alert">
            {t('attachFailed', { name: p.name, error: p.error })}
          </span>
        )}
      </div>
      {p.onReadWhole && (
        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              size="sm"
              variant="ghost"
              onClick={p.onReadWhole}
              disabled={p.readWholeDisabled}
              data-read-whole=""
            >
              <BookOpenText aria-hidden />
              {t('readWhole')}
            </Button>
          </TooltipTrigger>
          <TooltipContent>{t('readWholeTip')}</TooltipContent>
        </Tooltip>
      )}
      {p.onRemove && (
        <Button
          size="sm"
          variant="ghost"
          icon
          aria-label={t('attachRemove', { name: p.name })}
          onClick={p.onRemove}
          className="shrink-0 text-muted-foreground"
        >
          <X aria-hidden />
        </Button>
      )}
    </li>
  );
}
