import { describe, expect, it } from 'vitest';

import { bytes, duration, ms, num, plural, sig } from './format';

/** ru-RU uses a no-break space as the group separator. */
const n = (s: string) => s.replace(/[\u00a0\u202f]/g, ' ');

describe('format', () => {
  it('renders unknown values as a dash, never as zero', () => {
    for (const f of [num, sig, bytes, ms, duration]) {
      expect(f(null)).toBe('—');
      expect(f(undefined)).toBe('—');
      expect(f(Number.NaN)).toBe('—');
    }
  });

  it('keeps tiny scores visible instead of rounding them to 0', () => {
    expect(sig(0.000123456)).toBe('0,000123');
    expect(n(sig(12345.6))).toBe('12 300');
  });

  it('uses binary units and Russian number formatting', () => {
    expect(bytes(512)).toBe('512 Б');
    expect(n(bytes(1536))).toBe('1,5 КиБ');
    expect(n(bytes(6 * 1024 ** 3))).toBe('6 ГиБ');
    expect(ms(0.25)).toBe('0,25 мс');
    expect(ms(1500)).toBe('1,5 с');
  });

  it('formats durations and plurals', () => {
    expect(duration(59)).toBe('59 с');
    expect(duration(3725)).toBe('1 ч 2 мин');
    expect(duration(90061)).toBe('1 д 1 ч');
    expect([1, 2, 5, 11, 21, 22].map((x) => plural(x, 'ядро', 'ядра', 'ядер'))).toEqual([
      'ядро',
      'ядра',
      'ядер',
      'ядер',
      'ядро',
      'ядра',
    ]);
  });
});

describe('format in other languages', () => {
  it('follows the interface language', async () => {
    const { setLocale } = await import('../shared/lib/i18n');
    setLocale('en');
    expect(bytes(1536)).toBe('1.5 KiB');
    expect(ms(1500)).toBe('1.5 s');
    expect(duration(3725)).toBe('1 h 2 min');
    setLocale('kk');
    expect(duration(90061)).toBe('1 күн 1 сағ');
    setLocale('ru');
    expect(n(bytes(1536))).toBe('1,5 КиБ');
  });
});
