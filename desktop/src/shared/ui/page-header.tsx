import type { ReactNode } from 'react';
import { ArrowLeft } from 'lucide-react';
import { Button } from './button';
import { cn, titleIfTruncated } from '../lib/utils';

export interface PageHeaderProps {
  title: ReactNode;
  /** Подзаголовок под заголовком (мелкий, приглушённый). */
  subtitle?: ReactNode;
  /** Кнопка «назад» слева (детальные/вложенные страницы). */
  onBack?: () => void;
  backLabel?: string;
  /** Переключатель разделов — обычно `SegmentedTabs`. Стоит справа, перед действиями. */
  tabs?: ReactNode;
  /**
   * Длинная полоса выбора (например, камеры на стене). Стоит справа, перед действиями, и
   * шире половины шапки не растёт: лишнее прокручивается по горизонтали, а не переносится.
   */
  nav?: ReactNode;
  /** Действия справа (кнопки, поиск, скачивание). */
  actions?: ReactNode;
  /**
   * Растянуть шапку на всю ширину области контента, погасив внутренние отступы `main`
   * (по умолчанию). Выключать там, где шапка стоит не на верхнем уровне страницы —
   * например внутри колонки grid: отрицательные отступы вытащили бы её из колонки.
   */
  bleed?: boolean;
  className?: string;
}

// Шапка страницы — самостоятельная горизонтальная полоса в том же визуальном языке,
// что сайдбар: поверхность `bg-sidebar`, снизу разделительная линия. Внутри в одну
// строку: [назад] [полоса] Заголовок · описание … справа: табы + действия.
//
// Jafari Terminal: заголовок (`text-title`, 18/24) и описание (`text-caption`) стоят на одной
// базовой линии, а не столбиком. Столбик из двух строк в полосе 40 px держался только на
// `leading-tight` (22,5 px — мимо сетки) и упирался в линию шапки сверху и снизу; на полном
// межстрочном он бы раздвинул полосу до 41 px. В строку заголовок всегда целиком по высоте,
// а при нехватке ширины первым сжимается описание; заголовок получает многоточие, только
// если не влез сам, и тогда показывает полный текст в подсказке.
//
// Полоса идёт вплотную к сайдбару и к верху области контента, без скругления и внешних
// отступов. Если область контента задаёт свой padding (`p-6`), шапка с `bleed` гасит его
// отрицательными margin'ами — значения обязаны совпадать. В Jafari Terminal у `main` отступов нет,
// и обёртка components/PageHeader передаёт `bleed={false}`.
// Окно не уже 900 px, поэтому раскладка одна, без мобильных брейкпоинтов.
// Оформление задаётся здесь одним местом: все страницы уже используют PageHeader.
export function PageHeader({
  title,
  subtitle,
  onBack,
  backLabel,
  tabs,
  nav,
  actions,
  bleed = true,
  className,
}: PageHeaderProps) {
  return (
    <header
      className={cn(
        // Jafari Terminal: 16 px до краёв окна (Windows Content basics), а не 24 px веба; высоту полосы
        // держит min-h `--header-height` обёртки (components/PageHeader), а не отступы.
        'flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-border bg-sidebar px-4',
        // Значения зеркалят padding области контента: p-6.
        bleed && '-mx-6 -mt-6',
        className,
      )}
    >
      {onBack && (
        <Button
          variant="ghost"
          size="sm"
          icon
          className="-ml-1 shrink-0"
          onClick={onBack}
          aria-label={backLabel}
        >
          <ArrowLeft className="size-4" aria-hidden />
        </Button>
      )}
      {/* `flex-1`: блок заголовка забирает свободную ширину строки — в ней тянется описание;
          действия от этого прижаты вправо. Перенос действий на вторую строку решает ширина
          одного заголовка: описание в неё не входит (`w-0`) и просто сжимается первым. */}
      <div className="flex min-w-0 flex-1 items-center gap-3">
        {/* Вертикальная полоса вместо иконки раздела: та же опора для заголовка, но без
            картинки, которая на каждой странице своя и спорит с иконкой того же раздела
            в сайдбаре. Высота — строка заголовка. */}
        <span className="h-6 w-1 shrink-0 rounded-full bg-primary" aria-hidden />
        <div className="flex min-w-0 flex-1 items-baseline gap-2">
          {/* `shrink-0` + `max-w-full`: сжимается описание, заголовок — только когда не
              влез сам. */}
          <h1 className="max-w-full shrink-0 truncate text-title" onMouseEnter={titleIfTruncated}>
            {title}
          </h1>
          {subtitle && (
            <p
              className="w-0 min-w-0 flex-1 truncate text-caption text-muted-foreground"
              onMouseEnter={titleIfTruncated}
            >
              {subtitle}
            </p>
          )}
        </div>
      </div>
      {/* Полоса выбора — в строку справа, по ширине своих плашек, но не шире половины
          шапки: заголовку остаётся место, а длинный список прокручивается. Короткая полоса
          просто прижата вправо. */}
      {nav && <div className="ml-auto max-w-1/2 min-w-0 overflow-x-auto">{nav}</div>}
      {/* Табы и действия — одна правая зона: полоса читается как «слева кто я, справа чем
          управляю». `max-w-full` + `flex-wrap`: если набор из табов, поиска и кнопки не
          влезает в узкое окно, он переносится внутри шапки, а не вылезает за её край. */}
      {(tabs || actions) && (
        <div
          className={cn(
            'flex max-w-full shrink-0 flex-wrap items-center justify-end gap-2',
            // С полосой выбора вправо прижимает она — второй `ml-auto` поделил бы место пополам.
            !nav && 'ml-auto',
          )}
        >
          {tabs}
          {actions}
        </div>
      )}
    </header>
  );
}
