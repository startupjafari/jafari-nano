import { useTranslations } from '../../lib/i18n';
import { cn } from '../../lib/utils';
import { useChartTheme } from './use-chart-theme';

/**
 * Горизонтальные полосы «категория → количество» разметкой, без полотна (DESIGN_SYSTEM §12:
 * всё, что можно нарисовать разметкой, рисуется разметкой — так оно доступно с клавиатуры и
 * читается скринридером). Дополнение Desktop: маршруты и классы запросов маршрутизатора.
 * В StudentHub ту же задачу решает `bar-chart` на recharts; в Desktop recharts пока не нужен
 * (DESIGN_RULES.md §7), а одной серии полос полотно не требуется.
 *
 * Значение всегда цифрой справа: величина не держится на длине полосы и цвете (§1 п. 5).
 * Цвет полосы — первый слот палитры графиков, подпись и число — текстовыми токенами.
 */
export function BarList({
  items,
  className,
  emptyText,
}: {
  items: readonly { key: string; label: string; value: number }[];
  className?: string;
  emptyText?: string;
}) {
  const t = useTranslations('Common');
  const { palette } = useChartTheme();
  const sorted = [...items].sort((a, b) => b.value - a.value);
  const max = sorted[0]?.value ?? 0;
  if (sorted.length === 0)
    return <p className="text-sm text-muted-foreground">{emptyText ?? t('noData')}</p>;
  return (
    <ul className={cn('flex flex-col gap-2', className)}>
      {sorted.map((item) => (
        <li
          key={item.key}
          className="grid grid-cols-[minmax(7rem,10rem)_1fr_auto] items-center gap-3"
        >
          <span className="truncate text-sm">{item.label}</span>
          <span className="h-2 overflow-hidden rounded-full bg-muted" aria-hidden>
            <span
              className="block h-full rounded-full transition-[width] duration-(--motion-large)"
              style={{
                width: `${max ? (item.value / max) * 100 : 0}%`,
                backgroundColor: palette.series[0],
              }}
            />
          </span>
          <span className="text-xs text-muted-foreground tabular-nums">{item.value}</span>
        </li>
      ))}
    </ul>
  );
}
