import type { BenchResultDoc } from '../../api/types';

export interface CompareRow {
  metric: string;
  unit: string;
  better: 'higher' | 'lower' | null;
  a: number | null;
  b: number | null;
  /** (b − a) / a, null when not comparable. */
  delta: number | null;
  /** b is better than a by the metric's own direction; null when unknown or equal. */
  improved: boolean | null;
  noisy: boolean;
}

/**
 * Compare two schema-v1 results metric by metric on the median. Only metrics with the
 * same unit are compared; a metric missing on one side keeps its value and no delta.
 */
export function compareResults(a: BenchResultDoc, b: BenchResultDoc): CompareRow[] {
  const ma = a.metrics ?? {};
  const mb = b.metrics ?? {};
  const names = [...new Set([...Object.keys(ma), ...Object.keys(mb)])].sort();
  return names.map((metric) => {
    const x = ma[metric];
    const y = mb[metric];
    const unit = x?.unit ?? y?.unit ?? '';
    const better = x?.better ?? y?.better ?? null;
    const av = typeof x?.median === 'number' ? x.median : null;
    const bv = typeof y?.median === 'number' ? y.median : null;
    const sameUnit = !x || !y || x.unit === y.unit;
    const delta =
      av !== null && bv !== null && av !== 0 && sameUnit ? (bv - av) / Math.abs(av) : null;
    const improved =
      delta === null || delta === 0 || better === null
        ? null
        : better === 'higher'
          ? delta > 0
          : delta < 0;
    return { metric, unit, better, a: av, b: bv, delta, improved, noisy: !!(x?.noisy || y?.noisy) };
  });
}

/** Pretty JSON file name for an export: `<suite>-<name>-<created>.json`. */
export function exportFileName(doc: BenchResultDoc, fallback: string): string {
  const base = [doc.suite, doc.name, doc.created_utc].filter(Boolean).join('-') || fallback;
  return `${base.replace(/[^A-Za-z0-9._-]+/g, '_')}.json`;
}
