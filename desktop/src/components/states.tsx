import type { ReactNode } from 'react';
import { CircleOff, Plug, RefreshCw, TriangleAlert } from 'lucide-react';

import { NanoApiError, describeError } from '../api/errors';
import { cn } from '../shared/lib/utils';
import { Button } from '../shared/ui/button';
import { EmptyState } from '../shared/ui/empty-state';
import { Skeleton } from '../shared/ui/skeleton';

/** Loading placeholder: a few skeleton lines (no spinner over empty space). */
export function LoadingBlock({ lines = 3, className }: { lines?: number; className?: string }) {
  return (
    <div className={cn('flex flex-col gap-2', className)} role="status" aria-label="Загрузка">
      {Array.from({ length: lines }, (_, i) => (
        <Skeleton key={i} className={cn('h-4', i === lines - 1 ? 'w-2/3' : 'w-full')} />
      ))}
    </div>
  );
}

/** An error from the API, with the stable code and a retry. */
export function ErrorState({
  error,
  onRetry,
  compact = false,
  className,
}: {
  error: unknown;
  onRetry?: () => void;
  compact?: boolean;
  className?: string;
}) {
  const code = error instanceof NanoApiError ? error.code : null;
  return (
    <div
      role="alert"
      className={cn(
        'flex items-start gap-3 rounded-lg border border-destructive/30 bg-destructive/5 text-body',
        compact ? 'px-3 py-2' : 'p-4',
        className,
      )}
    >
      <TriangleAlert className="mt-0.5 size-4 shrink-0 text-destructive" aria-hidden />
      <div className="min-w-0 flex-1">
        <p className="break-words">{describeError(error)}</p>
        {code && <p className="font-mono text-mono text-muted-foreground">код: {code}</p>}
      </div>
      {onRetry && (
        <Button size="sm" variant="ghost" onClick={onRetry} className="shrink-0">
          <RefreshCw aria-hidden />
          Повторить
        </Button>
      )}
    </div>
  );
}

/**
 * The API does not expose this yet. Says honestly what is missing and how to get the
 * same information today (CLI), instead of showing invented numbers.
 */
export function Unavailable({
  title,
  reason,
  endpoints,
  cli,
  className,
}: {
  title: string;
  reason: string;
  /** Endpoints that would make it available. */
  endpoints?: string[];
  /** A CLI command that shows it now. */
  cli?: string;
  className?: string;
}) {
  return (
    <div
      data-unavailable=""
      className={cn(
        'flex flex-col gap-2 rounded-lg border border-dashed border-border p-4 text-body',
        className,
      )}
    >
      <div className="flex items-center gap-2">
        <CircleOff className="size-4 shrink-0 text-muted-foreground" aria-hidden />
        <p className="text-heading">{title}</p>
      </div>
      <p className="text-muted-foreground">{reason}</p>
      {endpoints && endpoints.length > 0 && (
        <p className="text-caption text-muted-foreground">
          Нужно в API:{' '}
          {endpoints.map((e, i) => (
            <span key={e}>
              {i > 0 && ', '}
              <code className="font-mono text-mono text-foreground">{e}</code>
            </span>
          ))}
        </p>
      )}
      {cli && (
        <p className="text-caption text-muted-foreground">
          Сейчас:{' '}
          <code className="font-mono text-mono text-foreground" data-selectable>
            {cli}
          </code>
        </p>
      )}
    </div>
  );
}

/**
 * The standard asynchronous block: skeleton while loading, error with retry, an honest
 * empty state, otherwise the content.
 */
export function QueryView<T>({
  state,
  empty,
  isEmpty,
  lines,
  children,
}: {
  state: { data: T | undefined; error: unknown; loading: boolean; refetch: () => void };
  empty?: { title: string; description?: string; icon?: ReactNode; action?: ReactNode };
  isEmpty?: (d: T) => boolean;
  lines?: number;
  children: (data: T) => ReactNode;
}) {
  if (state.error && state.data === undefined) {
    return <ErrorState error={state.error} onRetry={state.refetch} />;
  }
  if (state.loading || state.data === undefined) return <LoadingBlock lines={lines} />;
  if (empty && isEmpty?.(state.data)) {
    return (
      <EmptyState
        icon={empty.icon ?? <CircleOff className="size-5" />}
        title={empty.title}
        description={empty.description}
        action={empty.action}
        className="p-6"
      />
    );
  }
  return (
    <>
      {state.error ? (
        <ErrorState error={state.error} onRetry={state.refetch} compact className="mb-3" />
      ) : null}
      {children(state.data)}
    </>
  );
}

/** Whole-page state when the daemon is not connected. */
export function OfflineHint({ children }: { children?: ReactNode }) {
  return (
    <EmptyState
      icon={<Plug className="size-5" />}
      title="Нет связи с демоном"
      description="Desktop — клиент HTTP API. Запустите демон, чтобы увидеть данные этого раздела."
      action={children}
    />
  );
}
