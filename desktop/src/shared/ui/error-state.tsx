import type { ReactNode } from 'react';
import { RefreshCw, TriangleAlert } from 'lucide-react';

import { cn } from '../lib/utils';
import { useTranslations } from '../lib/i18n';
import { Button } from './button';

/**
 * Состояние области «не загрузилось»: причина + «Повторить» (StudentHub DESIGN_SYSTEM §10.4).
 *
 * В StudentHub это локальная сборка на `EmptyState` (`ErrorState` в create-wizard); Desktop
 * поднял её в кит, потому что ошибка загрузки есть у каждого экрана. Та же геометрия, что у
 * `EmptyState` (пунктирная рамка, иконка в круге, на всю высоту блока), но иконка и круг —
 * в паре `bg-destructive/10 text-destructive` (§2.2), а не нейтральные: человек отличает «пусто»
 * от «сломалось» с первого взгляда, не читая текст.
 *
 * `code` — стабильный код ошибки API (`internal`, `not_found`): его ищут в логах демона,
 * поэтому он виден и выделяется. `role="alert"` — сообщение появляется без перезагрузки.
 */
export function ErrorState({
  title,
  description,
  code,
  onRetry,
  retryLabel,
  className,
}: {
  title: ReactNode;
  description?: ReactNode;
  code?: string | null;
  onRetry?: () => void;
  retryLabel?: string;
  className?: string;
}) {
  const t = useTranslations('Common');
  return (
    <div
      role="alert"
      data-error-state=""
      className={cn(
        'flex min-h-0 flex-1 flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-border p-10 text-center',
        className,
      )}
    >
      <div className="flex size-12 items-center justify-center rounded-full bg-destructive/10 text-destructive">
        <TriangleAlert className="size-6" aria-hidden />
      </div>
      <div className="flex max-w-md flex-col gap-1">
        <h3 className="font-semibold break-words">{title}</h3>
        {description && <p className="text-sm text-muted-foreground">{description}</p>}
        {code && (
          <p className="font-mono text-xs text-muted-foreground" data-selectable>
            {t('code', { code })}
          </p>
        )}
      </div>
      {onRetry && (
        <Button variant="outline" onClick={onRetry}>
          <RefreshCw aria-hidden />
          {retryLabel ?? t('retry')}
        </Button>
      )}
    </div>
  );
}
