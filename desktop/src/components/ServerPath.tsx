import type { ReactNode } from 'react';
import { Server } from 'lucide-react';

import { useConnection } from '../daemon/store';
import { useT } from '../shared/lib/i18n';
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

/**
 * Text field for a path on the server: the label says so explicitly, the hint names the
 * server. The daemon checks that the path is absolute and inside its allowed directories
 * (`403 permission_denied` otherwise) — the UI does not pretend to know them.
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
}) {
  const t = useT(componentMessages);
  const host = useServerHost();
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
      />
      <FieldError>{error}</FieldError>
      <p id={`${id}-hint`} className="text-xs text-muted-foreground">
        {t('serverPathHint', { host })}
        {hint ? <> {hint}</> : null}
      </p>
    </div>
  );
}
