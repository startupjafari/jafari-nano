import type { ReactNode } from 'react';

import { cn } from '../lib/utils';

/**
 * Строка панели настроек (StudentHub DESIGN_SYSTEM §10.6; в StudentHub — приватный
 * `SettingRow` из widgets/account-settings, поднят в кит Desktop вместе с `ToggleSwitch`).
 *
 * Внутри одной `Card`/`SectionPanel` — строки: слева название и пояснение, справа контрол.
 * Разделитель — `border-b`, у последней строки его нет. Отдельная карточка на каждую
 * настройку — не наш язык.
 *
 * `htmlFor` — id контрола справа: подпись становится `<label>` и называет его (поле, селект).
 */
export function SettingRow({
  title,
  desc,
  htmlFor,
  children,
  className,
}: {
  title: ReactNode;
  desc?: ReactNode;
  htmlFor?: string;
  children: ReactNode;
  className?: string;
}) {
  const Title = htmlFor ? 'label' : 'p';
  return (
    <div
      data-slot="setting-row"
      className={cn(
        'flex items-center gap-4 border-b border-border py-3.5 last:border-b-0',
        className,
      )}
    >
      <div className="min-w-0 flex-1">
        <Title htmlFor={htmlFor} className="text-sm font-medium">
          {title}
        </Title>
        {desc && <p className="text-xs text-muted-foreground">{desc}</p>}
      </div>
      <div className="shrink-0">{children}</div>
    </div>
  );
}
