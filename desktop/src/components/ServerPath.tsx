import { useEffect, useState, type ReactNode } from 'react';
import { Server } from 'lucide-react';

import type { NanoClient } from '../api/client';
import type { StorageDir } from '../api/types';
import { useConnection } from '../daemon/store';
import { bytes } from '../lib/format';
import { useT, type Translate } from '../shared/lib/i18n';
import { cn } from '../shared/lib/utils';
import { FieldError } from '../shared/ui/field-error';
import { Input } from '../shared/ui/input';
import { Label } from '../shared/ui/label';
import { Tooltip, TooltipContent, TooltipTrigger } from '../shared/ui/tooltip';
import { componentMessages } from './messages';

/** Host of the daemon (`192.168.0.68:8690`) — where every path in the UI lives. */
export function useServerHost(): string {
  return useConnection((s) => s.baseUrl.replace(/^https?:\/\//, ''));
}

/**
 * A path on the SERVER, i.e. the machine where Jafari Nano Core (the daemon) runs — never a
 * file of the computer that shows this page (TD-050: in the Web UI they differ; in the
 * Desktop they usually coincide, but a remote daemon is possible). Monospace and selectable
 * (DESIGN_RULES D8) with a server mark and the host in the tooltip.
 */
export function ServerPath({ path, className }: { path: string; className?: string }) {
  const t = useT(componentMessages);
  const host = useServerHost();
  return (
    <span className={cn('inline-flex min-w-0 items-center gap-1', className)}>
      <Tooltip>
        <TooltipTrigger asChild>
          <Server
            className="size-3.5 shrink-0 text-muted-foreground"
            aria-label={t('serverPathAria', { host })}
            role="img"
          />
        </TooltipTrigger>
        <TooltipContent>{t('serverPathAria', { host })}</TooltipContent>
      </Tooltip>
      <code className="min-w-0 truncate font-mono text-xs" title={path} data-selectable>
        {path}
      </code>
    </span>
  );
}

/** Directory lists are shared by every path field of a screen and kept this long, ms. */
const DIRS_TTL_MS = 30_000;
const dirsCache = new WeakMap<NanoClient, { at: number; dirs: Promise<StorageDir[]> }>();

/**
 * The server directories where server paths are allowed (`GET /api/v1/storage/dirs`), or an
 * empty list when the daemon does not tell: the call is admin-only (`403`) and missing on
 * older daemons (`404`) — then the field is simply a text field.
 */
export function useStorageDirs(enabled = true): StorageDir[] {
  const client = useConnection((s) => s.client);
  const [dirs, setDirs] = useState<{ client: NanoClient; list: StorageDir[] } | null>(null);
  useEffect(() => {
    if (!client || !enabled) return;
    let entry = dirsCache.get(client);
    if (!entry || Date.now() - entry.at > DIRS_TTL_MS) {
      entry = {
        at: Date.now(),
        dirs: client.storageDirs().then(
          (r) => (Array.isArray(r.dirs) ? r.dirs : []),
          () => [],
        ),
      };
      dirsCache.set(client, entry);
    }
    let alive = true;
    void entry.dirs.then((list) => {
      if (alive) setDirs({ client, list });
    });
    return () => {
      alive = false;
    };
  }, [client, enabled]);
  return dirs && dirs.client === client ? dirs.list : [];
}

/**
 * Text field for a path on the server: the label says so explicitly, the hint names the
 * server. The daemon checks that the path is absolute and inside its allowed directories
 * (`403 permission_denied` otherwise). When the daemon lists those directories (admin key),
 * they are offered as suggestions with their free space.
 */
export function ServerPathField({
  id,
  label,
  value,
  onChange,
  placeholder,
  error,
  hint,
  disabled,
  suggestDirs = true,
}: {
  id: string;
  label: ReactNode;
  value: string;
  onChange: (v: string) => void;
  placeholder?: string;
  error?: ReactNode;
  /** Extra line under the field (what the directory is for, the default). */
  hint?: ReactNode;
  disabled?: boolean;
  /** Offer the server's allowed directories (`GET /api/v1/storage/dirs`) as suggestions. */
  suggestDirs?: boolean;
}) {
  const t = useT(componentMessages);
  const host = useServerHost();
  const dirs = useStorageDirs(suggestDirs && !disabled);
  const listId = dirs.length > 0 ? `${id}-dirs` : undefined;
  return (
    <div className="flex flex-col gap-2" data-server-path="">
      <Label htmlFor={id}>
        <Server className="size-4 text-muted-foreground" aria-hidden />
        {label}
      </Label>
      <Input
        id={id}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className="font-mono"
        spellCheck={false}
        autoComplete="off"
        aria-invalid={error ? true : undefined}
        aria-describedby={`${id}-hint`}
        disabled={disabled}
        list={listId}
      />
      {listId && (
        <datalist id={listId} data-storage-dirs="">
          {dirs.map((d) => (
            <option key={d.path} value={d.path} label={dirLabel(t, d)} />
          ))}
        </datalist>
      )}
      <FieldError>{error}</FieldError>
      <p id={`${id}-hint`} className="text-xs text-muted-foreground">
        {t('serverPathHint', { host })}
        {hint ? <> {hint}</> : null}
      </p>
    </div>
  );
}

/** `models directory · 12 GiB free of 100 GiB` — what a suggested directory is. */
function dirLabel(t: Translate<typeof componentMessages.ru>, d: StorageDir): string {
  const kindKey = `dirs.kind.${d.kind}`;
  const parts = [
    kindKey in componentMessages.ru ? t(kindKey as keyof typeof componentMessages.ru) : d.kind,
  ];
  if (!d.exists) parts.push(t('dirs.missing'));
  else if (d.free_bytes !== null && d.total_bytes !== null)
    parts.push(t('dirs.freeOf', { free: bytes(d.free_bytes), total: bytes(d.total_bytes) }));
  else if (d.free_bytes !== null) parts.push(t('dirs.free', { free: bytes(d.free_bytes) }));
  return parts.join(' · ');
}
