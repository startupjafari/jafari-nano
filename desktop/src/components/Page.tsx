import type { ReactNode } from 'react';

import { appMessages } from '../app/messages';
import { useSectionText, type SectionId } from '../app/sections';
import { ApiKeyPrompt } from '../daemon/ApiKeyPrompt';
import { useT } from '../shared/lib/i18n';
import { cn } from '../shared/lib/utils';
import { PageHeader } from '../shared/ui/page-header';

/**
 * Страница раздела — каркас StudentHub (DESIGN_SYSTEM §4, §10.1):
 *
 *   <div className="flex w-full flex-1 flex-col gap-4">
 *     <PageHeader title subtitle tabs actions />
 *     …секции…
 *   </div>
 *
 * Единственное, что `Page` добавляет к этому каркасу, — заголовок и подзаголовок берутся из
 * реестра разделов (app/sections.ts), чтобы шапка и пункт навигации не расходились, и метка
 * `data-page` для e2e. Внешние отступы задаёт `main` в AppShell (`p-4 md:p-6`); шапка гасит
 * их сама (`bleed`). `min-h-0` корню не ставится (§4) — кроме экрана с таблицей во всю
 * высоту (`fill`, §10.7).
 */
export function Page({
  id,
  tabs,
  actions,
  onBack,
  fill = false,
  children,
  className,
}: {
  id: SectionId;
  /** Разделы самой страницы — `SegmentedTabs` (§10.1). */
  tabs?: ReactNode;
  /** Управление содержимым: «Обновить», «Импорт», фильтр периода. Контролы — `size="md"`. */
  actions?: ReactNode;
  /** Вложенное состояние раздела (детали записи) — стрелка «назад» в шапке. */
  onBack?: () => void;
  /** Таблица во всю высоту (`Table fill`): держит flex-цепочку до `tbody` (§10.7 п. 9). */
  fill?: boolean;
  children: ReactNode;
  className?: string;
}) {
  const s = useSectionText()(id);
  const t = useT(appMessages);
  return (
    <div
      data-page={id}
      className={cn('flex w-full flex-1 flex-col gap-4', fill && 'min-h-0', className)}
    >
      <PageHeader
        title={s.title}
        subtitle={s.subtitle}
        tabs={tabs}
        actions={actions}
        onBack={onBack}
        backLabel={t('back')}
      />
      <ApiKeyPrompt />
      {children}
    </div>
  );
}
