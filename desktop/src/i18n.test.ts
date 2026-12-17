import { describe, expect, it } from 'vitest';

import {
  KIT_MESSAGES,
  LOCALES,
  detectLocale,
  formatMessage,
  translator,
  defineMessages,
  type Dict,
  type Messages,
} from './shared/lib/i18n';

/**
 * Every dictionary of the app (`messages.ts` next to the code that reads it, plus the kit's
 * `KIT_MESSAGES`) exists in kk, ru and en with the same keys and the same placeholders.
 * TypeScript already rejects a missing or extra key in a `defineMessages` literal; this test
 * also catches a dictionary assembled some other way and a translation that lost `{name}`.
 */
const modules = import.meta.glob<Record<string, unknown>>('./**/messages.ts', { eager: true });

function isMessages(v: unknown): v is Messages<Dict> {
  return (
    typeof v === 'object' &&
    v !== null &&
    LOCALES.every((l) => typeof (v as Record<string, unknown>)[l] === 'object')
  );
}

const dictionaries: [string, Messages<Dict>][] = [
  ...Object.entries(KIT_MESSAGES).map(([ns, m]) => [`kit:${ns}`, m] as [string, Messages<Dict>]),
  ...Object.entries(modules).flatMap(([path, mod]) =>
    Object.entries(mod)
      .filter(([, v]) => isMessages(v))
      .map(([name, v]) => [`${path}:${name}`, v as Messages<Dict>] as [string, Messages<Dict>]),
  ),
];

/** Placeholder names a template uses: `{name}` and the variable of `{n, plural, …}`. */
function placeholders(template: string): string[] {
  const names = new Set<string>();
  for (const m of template.matchAll(/\{\s*(\w+)\s*(?:,\s*plural\s*,|\})/g)) names.add(m[1]!);
  return [...names].sort();
}

describe('i18n dictionaries', () => {
  it('finds the dictionaries of the app', () => {
    // The kit + at least the app shell; a broken glob must not pass vacuously.
    expect(dictionaries.length).toBeGreaterThan(2);
  });

  it.each(dictionaries)('%s: kk, ru and en have identical key sets', (_name, m) => {
    const ru = Object.keys(m.ru).sort();
    expect(Object.keys(m.en).sort()).toEqual(ru);
    expect(Object.keys(m.kk).sort()).toEqual(ru);
  });

  it.each(dictionaries)(
    '%s: every translation keeps the placeholders and is not empty',
    (_n, m) => {
      const problems: string[] = [];
      for (const [key, ru] of Object.entries(m.ru)) {
        for (const l of LOCALES) {
          const text = (m[l] as Dict)[key] ?? '';
          if (text.trim() === '' && ru.trim() !== '') problems.push(`${l}.${key}: empty`);
          if (placeholders(text).join() !== placeholders(ru).join())
            problems.push(`${l}.${key}: {${placeholders(text)}} ≠ ru {${placeholders(ru)}}`);
        }
      }
      expect(problems).toEqual([]);
    },
  );

  it('dictionary keys are unique across a module (no accidental shadowing in the glob)', () => {
    const names = dictionaries.map(([n]) => n);
    expect(new Set(names).size).toBe(names.length);
  });
});

describe('formatMessage', () => {
  it('substitutes variables and leaves unknown ones visible', () => {
    expect(formatMessage('{a} и {b}', { a: 1 }, 'ru')).toBe('1 и {b}');
  });

  it('does not re-parse substituted values', () => {
    expect(formatMessage('путь {p}', { p: '/a/{b}/c' }, 'ru')).toBe('путь /a/{b}/c');
  });

  it('chooses the plural form by the locale rules', () => {
    const t = '{n, plural, one {# файл} few {# файла} many {# файлов} other {# файла}}';
    expect(formatMessage(t, { n: 1 }, 'ru')).toBe('1 файл');
    expect(formatMessage(t, { n: 3 }, 'ru')).toBe('3 файла');
    expect(formatMessage(t, { n: 11 }, 'ru')).toBe('11 файлов');
    const en = '{n, plural, one {# file} other {# files}}';
    expect(formatMessage(en, { n: 1 }, 'en')).toBe('1 file');
    expect(formatMessage(en, { n: 2 }, 'en')).toBe('2 files');
    expect(formatMessage('{n, plural, one {# файл} other {# файл}}', { n: 5 }, 'kk')).toBe(
      '5 файл',
    );
  });

  it('supports exact matches and variables inside plural forms', () => {
    const t = '{n, plural, =0 {нет файлов в {dir}} one {# файл в {dir}} other {# файлов в {dir}}}';
    expect(formatMessage(t, { n: 0, dir: '/m' }, 'ru')).toBe('нет файлов в /m');
    expect(formatMessage(t, { n: 1, dir: '/m' }, 'ru')).toBe('1 файл в /m');
  });

  it('formats the plural number with the locale grouping', () => {
    expect(formatMessage('{n, plural, other {# B}}', { n: 12345 }, 'en')).toBe('12,345 B');
  });
});

describe('translator', () => {
  const m = defineMessages({
    ru: { hello: 'Привет, {name}' },
    en: { hello: 'Hello, {name}' },
    kk: { hello: 'Сәлем, {name}' },
  });

  it('uses the requested locale', () => {
    expect(translator(m, 'en')('hello', { name: 'Nano' })).toBe('Hello, Nano');
    expect(translator(m, 'kk')('hello', { name: 'Nano' })).toBe('Сәлем, Nano');
  });
});

describe('detectLocale', () => {
  it('takes the first supported language of the OS/browser list', () => {
    expect(detectLocale(['de-DE', 'kk-KZ', 'ru-RU'])).toBe('kk');
    expect(detectLocale(['en-US'])).toBe('en');
    expect(detectLocale(['ru'])).toBe('ru');
    expect(detectLocale(['EN_gb'])).toBe('en');
  });

  it('falls back to Russian', () => {
    expect(detectLocale(['de-DE', 'fr'])).toBe('ru');
    expect(detectLocale([])).toBe('ru');
    expect(detectLocale(undefined)).toBe('ru');
  });
});
