import { cn } from '../../lib/utils';
import { sequentialStep } from './palette';
import { useChartTheme } from './use-chart-theme';

/**
 * Метр — одна доля против предела (StudentHub `Meter`, widgets/platform-dashboard/ui/
 * primitives.tsx; там приватный, в Desktop поднят в набор графиков — память, VRAM, очередь).
 *
 * Незаполненный трек — светлый шаг того же тона, чтобы состояние читалось по всей полосе,
 * а не только по заливке. Цвет — палитра графиков (§12), а не статус: доля 90 % памяти — это
 * величина, а «опасно» говорит текст рядом.
 *
 * Отличия от оригинала: `ratio` — доля 0…1 (как отдаёт API, а не проценты); `valueText`
 * необязателен — без него метр рисуется одной полосой под строкой, у которой значение уже есть.
 */
export function Meter({
  ratio,
  label,
  valueText,
  className,
}: {
  ratio: number;
  label: string;
  valueText?: string;
  className?: string;
}) {
  const { palette } = useChartTheme();
  const clamped = Math.round(Math.max(0, Math.min(1, ratio)) * 100);
  return (
    <div className={cn('flex flex-col gap-2', className)}>
      {valueText !== undefined && (
        <div className="flex items-baseline justify-between gap-3">
          <span className="text-xs text-muted-foreground">{label}</span>
          <span className="text-2xl leading-none font-semibold">{valueText}</span>
        </div>
      )}
      <div
        role="meter"
        aria-valuenow={clamped}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-label={label}
        className="h-2.5 w-full overflow-hidden rounded-full"
        style={{ backgroundColor: palette.sequential[0] }}
      >
        <div
          className="h-full rounded-full transition-[width] duration-(--motion-large)"
          style={{
            width: `${clamped}%`,
            backgroundColor: sequentialStep(palette, Math.max(0.35, clamped / 100)),
          }}
        />
      </div>
    </div>
  );
}
