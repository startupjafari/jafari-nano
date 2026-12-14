import type { ReactNode } from 'react';
import { CircleOff, Plug, RefreshCw, TriangleAlert } from 'lucide-react';

import { NanoApiError, describeError } from '../api/errors';
import { cn } from '../shared/lib/utils';
import { Alert, AlertDescription, AlertTitle } from '../shared/ui/alert';
import { Button } from '../shared/ui/button';
import { EmptyState } from '../shared/ui/empty-state';
import { ErrorState as KitErrorState } from '../shared/ui/error-state';
import { Skeleton } from '../shared/ui/skeleton';

/*
 * Асинхронная область Desktop (StudentHub DESIGN_SYSTEM §10.4) поверх кита: loading —
 * скелетон формы будущего контента, error — причина + «Повторить», empty — текст + следующий
 * шаг. Здесь — то, что знает домен Desktop (ошибки демона `NanoApiError`, «нет в API»,
 * «нет связи с демоном»); сами состояния нарисованы компонентами `shared/ui`.
 */

/**
 * Скелетон-заглушка: строки той же высоты, что текст, на всю высоту блока не тянется.
 * Метка `role="status"` + «Загрузка» — по ней тесты и e2e ждут конца загрузки.
 * Экран, у которого известна форма контента (плитки, строки списка, таблица), рисует
 * скелетон этой формы сам: `Skeleton fill`, `TableSkeletonRows` (§10.4).
 */
export function LoadingBlock({ lines = 3, className }: { lines?: number; className?: string }) {
  return (
    <div className={cn('flex flex-col gap-2', className)} role="status" aria-label="Загрузка">
      {Array.from({ length: lines }, (_, i) => (
        <Skeleton key={i} className={cn('h-4', i === lines - 1 ? 'w-2/3' : 'w-full')} />
      ))}
    </div>
  );
}

/**
 * Ошибка API в области: текст по коду демона, сам код и «Повторить» (`ErrorState` кита).
 * `compact` — данные уже есть, не удалось только обновить: не заменяем их состоянием ошибки,
 * а ставим над ними постоянную плашку `Alert` (§9: статус экрана в потоке).
 */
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
  if (compact) {
    return (
      <Alert variant="destructive" className={className}>
        <TriangleAlert aria-hidden />
        <AlertTitle className="break-words">{describeError(error)}</AlertTitle>
        {(code || onRetry) && (
          <AlertDescription>
            {code && (
              <span className="font-mono text-xs" data-selectable>
                код: {code}
              </span>
            )}
            {onRetry && (
              <Button size="sm" variant="outline" onClick={onRetry}>
                <RefreshCw aria-hidden />
                Повторить
              </Button>
            )}
          </AlertDescription>
        )}
      </Alert>
    );
  }
  return (
    <KitErrorState
      title={describeError(error)}
      code={code}
      onRetry={onRetry}
      className={className}
    />
  );
}

/**
 * В API этого пока нет. Честно говорит, чего не хватает и как увидеть то же сейчас (CLI),
 * вместо придуманных чисел (Phase 12: пустые состояния, а не фальшивые цифры). Геометрия —
 * `EmptyState` кита; список эндпоинтов и команда — технические значения, моноширинным.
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
  /** Эндпоинты, которые сделали бы это доступным. */
  endpoints?: string[];
  /** Команда CLI, которая показывает это сейчас. */
  cli?: string;
  className?: string;
}) {
  const hasDetails = (endpoints && endpoints.length > 0) || cli;
  return (
    <div data-unavailable="" className={cn('flex min-h-0 flex-1 flex-col', className)}>
      <EmptyState
        icon={<CircleOff className="size-6" aria-hidden />}
        title={title}
        description={reason}
        className="p-6"
        action={
          hasDetails ? (
            <div className="flex max-w-lg flex-col gap-1 text-xs text-muted-foreground">
              {endpoints && endpoints.length > 0 && (
                <p>
                  Нужно в API:{' '}
                  {endpoints.map((e, i) => (
                    <span key={e}>
                      {i > 0 && ', '}
                      <code className="font-mono text-foreground" data-selectable>
                        {e}
                      </code>
                    </span>
                  ))}
                </p>
              )}
              {cli && (
                <p>
                  Сейчас:{' '}
                  <code className="font-mono text-foreground" data-selectable>
                    {cli}
                  </code>
                </p>
              )}
            </div>
          ) : undefined
        }
      />
    </div>
  );
}

/**
 * Стандартная асинхронная область: скелетон, ошибка с «Повторить», честное пустое состояние,
 * иначе содержимое. Порядок ветвления — §10.4.
 */
export function QueryView<T>({
  state,
  empty,
  isEmpty,
  lines,
  skeleton,
  children,
}: {
  state: { data: T | undefined; error: unknown; loading: boolean; refetch: () => void };
  empty?: { title: string; description?: string; icon?: ReactNode; action?: ReactNode };
  isEmpty?: (d: T) => boolean;
  lines?: number;
  /** Скелетон формы будущего контента; по умолчанию — строки текста. */
  skeleton?: ReactNode;
  children: (data: T) => ReactNode;
}) {
  if (state.error && state.data === undefined) {
    return <ErrorState error={state.error} onRetry={state.refetch} />;
  }
  if (state.loading || state.data === undefined) {
    return skeleton ? (
      <div role="status" aria-label="Загрузка" className="contents">
        {skeleton}
      </div>
    ) : (
      <LoadingBlock lines={lines} />
    );
  }
  if (empty && isEmpty?.(state.data)) {
    return (
      <EmptyState
        icon={empty.icon ?? <CircleOff className="size-6" aria-hidden />}
        title={empty.title}
        description={empty.description}
        action={empty.action}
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

/** Весь раздел, когда демон не подключён. */
export function OfflineHint({ children }: { children?: ReactNode }) {
  return (
    <EmptyState
      icon={<Plug className="size-6" aria-hidden />}
      title="Нет связи с демоном"
      description="Desktop — клиент HTTP API. Запустите демон, чтобы увидеть данные этого раздела."
      action={children}
    />
  );
}
