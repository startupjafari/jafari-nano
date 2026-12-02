import { describe, expect, it } from 'vitest';

import { compareResults, exportFileName } from './compare';

describe('compareResults', () => {
  const a = {
    suite: 'micro',
    metrics: {
      'tok/s': { unit: 'tok/s', better: 'higher' as const, median: 100 },
      latency: { unit: 'ms', better: 'lower' as const, median: 20, noisy: true },
      only_a: { unit: 'ns', median: 5 },
    },
  };
  const b = {
    suite: 'micro',
    metrics: {
      'tok/s': { unit: 'tok/s', better: 'higher' as const, median: 110 },
      latency: { unit: 'ms', better: 'lower' as const, median: 25 },
      only_b: { unit: 'ns', median: 7 },
    },
  };

  it('computes relative deltas and judges them by the metric direction', () => {
    const rows = Object.fromEntries(compareResults(a, b).map((r) => [r.metric, r]));
    expect(rows['tok/s']).toMatchObject({ a: 100, b: 110, improved: true });
    expect(rows['tok/s']?.delta).toBeCloseTo(0.1);
    expect(rows.latency).toMatchObject({ improved: false, noisy: true });
    expect(rows.latency?.delta).toBeCloseTo(0.25);
  });

  it('leaves missing sides and unknown directions undecided', () => {
    const rows = Object.fromEntries(compareResults(a, b).map((r) => [r.metric, r]));
    expect(rows.only_a).toMatchObject({ a: 5, b: null, delta: null, improved: null });
    expect(rows.only_b).toMatchObject({ a: null, b: 7, delta: null, improved: null });
  });

  it('refuses to compare different units', () => {
    const rows = compareResults(
      { metrics: { m: { unit: 'ms', median: 1 } } },
      { metrics: { m: { unit: 's', median: 1 } } },
    );
    expect(rows[0]?.delta).toBeNull();
  });

  it('builds a safe export file name', () => {
    expect(
      exportFileName({ suite: 'micro', name: 'run 1/x', created_utc: '2026-12-02T10:00:00Z' }, 'r'),
    ).toBe('micro-run_1_x-2026-12-02T10_00_00Z.json');
    expect(exportFileName({}, 'fallback')).toBe('fallback.json');
  });
});
