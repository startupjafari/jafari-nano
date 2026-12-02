import type { ReactNode } from 'react';

import { cn } from '../shared/lib/utils';
import { Card } from '../shared/ui/card';

/**
 * KPI tile: label, one number, a caption that says where it comes from. `value = null`
 * renders a dash and the caption must then explain why there is no number.
 */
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
  return (
    <Card
      role="group"
      aria-label={label}
      className={cn('justify-center gap-1 px-4', className)}
      data-stat={label}
    >
      <span className="flex h-4 items-center gap-2 text-caption text-muted-foreground">
        {icon && (
          <span aria-hidden className="grid size-4 place-items-center [&_svg]:size-4">
            {icon}
          </span>
        )}
        {label}
      </span>
      <span
        className={cn(
          'truncate text-display tabular-nums',
          value === null && 'text-muted-foreground',
          tone === 'ok' && 'text-success',
          tone === 'warn' && 'text-warning',
          tone === 'bad' && 'text-destructive',
        )}
      >
        {value === null ? '—' : value}
      </span>
      {caption && <span className="text-caption text-muted-foreground">{caption}</span>}
    </Card>
  );
}

/** Two-column definition list: label on the left, value on the right. */
export function KeyValues({
  items,
  className,
}: {
  items: [string, ReactNode][];
  className?: string;
}) {
  return (
    <dl
      className={cn(
        'grid grid-cols-[minmax(8rem,auto)_1fr] gap-x-4 gap-y-1.5 text-body',
        className,
      )}
    >
      {items.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="text-muted-foreground">{k}</dt>
          <dd className="min-w-0 break-words" data-selectable>
            {v === null || v === undefined || v === '' ? '—' : v}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** A horizontal meter (used/limit). Value outside [0,1] is clamped; null shows nothing. */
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
  const v = Math.max(0, Math.min(1, value));
  return (
    <div
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(v * 100)}
      className={cn('h-1.5 w-full overflow-hidden rounded-full bg-muted', className)}
    >
      <div
        className={cn(
          'h-full rounded-full transition-[width]',
          v > 0.9 ? 'bg-destructive' : v > 0.75 ? 'bg-warning' : 'bg-primary',
        )}
        style={{ width: `${v * 100}%` }}
      />
    </div>
  );
}

/** Compact table in the kit's language: 32 px rows, caption header, hairlines. */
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
    <div className={cn('w-full overflow-x-auto', className)}>
      <table className="w-full border-collapse text-body">
        <thead>
          <tr className="border-b border-border">
            {head.map((h, i) => (
              <th
                key={i}
                className="h-(--table-row-height) px-2 text-left text-caption font-medium whitespace-nowrap text-muted-foreground"
              >
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.length === 0 && empty ? (
            <tr>
              <td colSpan={head.length} className="px-2 py-4 text-center text-muted-foreground">
                {empty}
              </td>
            </tr>
          ) : (
            rows.map((r, i) => (
              <tr key={i} className="border-b border-border/60 last:border-0 hover:bg-muted/40">
                {r.map((c, j) => (
                  <td key={j} className="h-(--table-row-height) px-2 align-middle">
                    {c}
                  </td>
                ))}
              </tr>
            ))
          )}
        </tbody>
      </table>
    </div>
  );
}

/** Horizontal bars for a `name → count` map (router routes, classes). */
export function Bars({
  data,
  label,
}: {
  data: Record<string, number>;
  label: (k: string) => string;
}) {
  const entries = Object.entries(data).sort((a, b) => b[1] - a[1]);
  const total = entries.reduce((s, [, v]) => s + v, 0);
  if (entries.length === 0) return <p className="text-body text-muted-foreground">Нет данных.</p>;
  return (
    <ul className="flex flex-col gap-2">
      {entries.map(([k, v]) => (
        <li key={k} className="grid grid-cols-[minmax(7rem,10rem)_1fr_auto] items-center gap-3">
          <span className="truncate text-body">{label(k)}</span>
          <span className="h-2 overflow-hidden rounded-full bg-muted">
            <span
              className="block h-full rounded-full bg-primary"
              style={{ width: `${total ? (v / total) * 100 : 0}%` }}
            />
          </span>
          <span className="text-caption text-muted-foreground tabular-nums">{v}</span>
        </li>
      ))}
    </ul>
  );
}
