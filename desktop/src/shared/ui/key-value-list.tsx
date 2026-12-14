import type { ReactNode } from 'react';

import { cn } from '../lib/utils';
import { useTranslations } from '../lib/i18n';

/**
 * Список «подпись → значение» (дополнение Desktop, DESIGN_RULES.md §6.1, D13): характеристики
 * железа, действующая конфигурация, сведения о модели. В StudentHub такого элемента нет —
 * там нет экранов, которые показывают только справочные значения; Desktop без него собирал
 * бы `<dl>` на каждом экране заново.
 *
 * Язык — StudentHub: подпись `text-muted-foreground`, значение — основной текст `text-sm`,
 * зазоры из лестницы (`gap-x-4 gap-y-1.5`). Нет значения — слово «пусто» (как `TableEmpty`,
 * DESIGN_SYSTEM §10.7 п. 8), а не прочерк. Значение можно выделить (`data-selectable`):
 * пути, адреса и идентификаторы копируют.
 */
export function KeyValueList({
  items,
  className,
}: {
  items: readonly (readonly [string, ReactNode])[];
  className?: string;
}) {
  const t = useTranslations('Table');
  return (
    <dl
      data-slot="key-value-list"
      className={cn('grid grid-cols-[minmax(8rem,auto)_1fr] gap-x-4 gap-y-1.5 text-sm', className)}
    >
      {items.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="text-muted-foreground">{k}</dt>
          <dd className="min-w-0 break-words" data-selectable>
            {v === null || v === undefined || v === '' ? (
              <span className="text-muted-foreground">{t('empty')}</span>
            ) : (
              v
            )}
          </dd>
        </div>
      ))}
    </dl>
  );
}
