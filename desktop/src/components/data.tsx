import { isValidElement, type ReactNode } from 'react';
import { Activity, type LucideIcon } from 'lucide-react';

import { BarList } from '../shared/ui/chart/bar-list';
import { Meter as KitMeter } from '../shared/ui/chart/meter';
import { KeyValueList } from '../shared/ui/key-value-list';
import { MetricTile } from '../shared/ui/metric-tile';
import {
  Table as KitTable,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '../shared/ui/table';

/*
 * @deprecated ВЕСЬ ФАЙЛ — переходные обёртки над китом (DESIGN_MIGRATION.md). Старые экраны
 * продолжают собираться, а выглядят уже как StudentHub. Новый код берёт компоненты кита
 * напрямую:
 *   Stat      → shared/ui/metric-tile (MetricTile)
 *   KeyValues → shared/ui/key-value-list (KeyValueList)
 *   Meter     → shared/ui/chart (Meter)
 *   Table     → shared/ui/table (Table + TableHeader/TableHead/TableBody/TableRow/TableCell)
 *   Bars      → shared/ui/chart (BarList)
 */

const VALUE_TONE = {
  ok: 'text-success',
  warn: 'text-warning',
  bad: 'text-destructive',
} as const;

/** @deprecated → `MetricTile`. `icon` — элемент lucide (`<Cpu />`), отсюда берётся его тип. */
export function Stat({
  label,
  value,
  caption,
  icon,
  className,
  tone,
}: {
  label: string;
  value: ReactNode | null;
  caption?: ReactNode;
  icon?: ReactNode;
  className?: string;
  tone?: 'ok' | 'warn' | 'bad';
}) {
  const Icon = (isValidElement(icon) ? icon.type : Activity) as LucideIcon;
  return (
    <div role="group" aria-label={label} data-stat={label} className={className}>
      <MetricTile
        icon={Icon}
        label={label}
        value={
          value === null ? null : typeof value === 'number' ? String(value) : (value as string)
        }
        valueTone={value === null ? 'text-muted-foreground' : tone && VALUE_TONE[tone]}
        hint={caption}
      />
    </div>
  );
}

/** @deprecated → `KeyValueList`. */
export function KeyValues({
  items,
  className,
}: {
  items: [string, ReactNode][];
  className?: string;
}) {
  return <KeyValueList items={items} className={className} />;
}

/** @deprecated → `Meter` из shared/ui/chart. Значение вне [0,1] зажимается; null — ничего. */
export function Meter({
  value,
  label,
  className,
}: {
  value: number | null;
  label: string;
  className?: string;
}) {
  if (value === null || !Number.isFinite(value)) return null;
  return <KitMeter ratio={value} label={label} className={className} />;
}

/** @deprecated → `Table` кита (§10.7): шапка `bg-muted`, ширины колонок, «пусто». */
export function Table({
  head,
  rows,
  className,
  empty,
}: {
  head: ReactNode[];
  rows: ReactNode[][];
  className?: string;
  empty?: string;
}) {
  return (
    <div className={className}>
      <KitTable>
        <TableHeader>
          <TableRow>
            {head.map((h, i) => (
              <TableHead key={i} className="whitespace-nowrap">
                {h}
              </TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.length === 0 && empty ? (
            <TableRow>
              <TableCell colSpan={head.length} className="py-4 text-center text-muted-foreground">
                {empty}
              </TableCell>
            </TableRow>
          ) : (
            rows.map((r, i) => (
              <TableRow key={i} className="hover:bg-muted/40">
                {r.map((c, j) => (
                  <TableCell key={j}>{c}</TableCell>
                ))}
              </TableRow>
            ))
          )}
        </TableBody>
      </KitTable>
    </div>
  );
}

/** @deprecated → `BarList` из shared/ui/chart. */
export function Bars({
  data,
  label,
}: {
  data: Record<string, number>;
  label: (k: string) => string;
}) {
  return (
    <BarList
      items={Object.entries(data).map(([key, value]) => ({ key, label: label(key), value }))}
    />
  );
}
