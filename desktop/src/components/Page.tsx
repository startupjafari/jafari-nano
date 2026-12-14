import type { ReactNode } from 'react';

import { sectionById, type SectionId } from '../app/sections';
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
  const s = sectionById(id);
  return (
    <div
      data-page={id}
      className={cn('flex w-full flex-1 flex-col gap-4', fill && 'min-h-0', className)}
    >
      <PageHeader
        title={s.label}
        subtitle={s.subtitle}
        tabs={tabs}
        actions={actions}
        onBack={onBack}
        backLabel="Назад"
      />
      {children}
    </div>
  );
}

/**
 * @deprecated Сетка 12 колонок старого Desktop. Экраны, ещё не переведённые на StudentHub
 * (DESIGN_MIGRATION.md), оборачивают в неё содержимое страницы и раскладывают карточки
 * классами `SPAN`. Новый код раскладывает секции паттернами §10: колонка `flex flex-col
 * gap-4`, ряд плиток `grid gap-4 md:grid-cols-2 xl:grid-cols-4`. Удаляется с последним экраном.
 */
export function PageGrid({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div className={cn('@container grid grid-cols-12 content-start gap-4', className)}>
      {children}
    </div>
  );
}

/** @deprecated Ширины колонок `PageGrid` (container queries). Уходит вместе с `PageGrid`. */
export const SPAN = {
  full: 'col-span-12',
  half: 'col-span-12 @min-[760px]:col-span-6',
  third: 'col-span-12 @min-[760px]:col-span-6 @min-[1040px]:col-span-4',
  quarter: 'col-span-6 @min-[760px]:col-span-3',
  twoThirds: 'col-span-12 @min-[1040px]:col-span-8',
} as const;
