import { INTL_LOCALE, getLocale, translator, type Locale } from '../shared/lib/i18n';
import { formatMessages } from './messages';

/**
 * Formatting helpers in the current interface language (`shared/lib/i18n`). Binary units
 * (KiB/MiB/GiB) because the engine reports bytes. Unknown values are a dash, never zero.
 */

const cache = new Map<string, Intl.NumberFormat | Intl.DateTimeFormat>();

function nf(opts: Intl.NumberFormatOptions, key: string, locale: Locale = getLocale()) {
  const k = `n:${locale}:${key}`;
  let f = cache.get(k) as Intl.NumberFormat | undefined;
  if (!f) {
    f = new Intl.NumberFormat(INTL_LOCALE[locale], opts);
    cache.set(k, f);
  }
  return f;
}

const nf0 = () => nf({ maximumFractionDigits: 0 }, '0');
const nf1 = () => nf({ maximumFractionDigits: 1 }, '1');
const nf2 = () => nf({ maximumFractionDigits: 2 }, '2');
const t = (key: keyof typeof formatMessages.ru, vars?: Record<string, string | number>) =>
  translator(formatMessages)(key, vars);

export function num(v: number | null | undefined, digits: 0 | 1 | 2 = 0): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return (digits === 0 ? nf0() : digits === 1 ? nf1() : nf2()).format(v);
}

/** Three significant digits: scores that may be tiny (BM25 on a small corpus) or large. */
export function sig(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return nf({ maximumSignificantDigits: 3 }, 'sig').format(v);
}

const UNITS = ['B', 'KiB', 'MiB', 'GiB', 'TiB'] as const;

export function bytes(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  let x = v;
  let i = 0;
  while (Math.abs(x) >= 1024 && i < UNITS.length - 1) {
    x /= 1024;
    i++;
  }
  return `${i === 0 ? nf0().format(x) : nf1().format(x)} ${t(UNITS[i]!)}`;
}

/** Throughput in bytes per second (`12,3 МиБ/с`). */
export function rate(bps: number | null | undefined): string {
  if (bps === null || bps === undefined || !Number.isFinite(bps)) return '—';
  return t('perSecond', { value: bytes(bps) });
}

export function mib(v: number | null | undefined): string {
  if (v === null || v === undefined) return '—';
  return bytes(v * 1024 * 1024);
}

export function ms(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (v < 1) return t('ms', { value: nf2().format(v) });
  if (v < 1000) return t('ms', { value: nf0().format(v) });
  return t('s', { value: nf2().format(v / 1000) });
}

export function us(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (v < 1000) return t('us', { value: nf1().format(v) });
  return ms(v / 1000);
}

export function duration(secs: number | null | undefined): string {
  if (secs === null || secs === undefined || !Number.isFinite(secs)) return '—';
  const s = Math.floor(secs);
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (d > 0) return t('dh', { d, h });
  if (h > 0) return t('hm', { h, m });
  if (m > 0) return t('ms2', { m, s: s % 60 });
  return t('s', { value: s });
}

export function percent(v: number | null | undefined, digits: 0 | 1 = 0): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return `${digits === 0 ? nf0().format(v * 100) : nf1().format(v * 100)} %`;
}

function dtf(): Intl.DateTimeFormat {
  const locale = getLocale();
  const k = `d:${locale}`;
  let f = cache.get(k) as Intl.DateTimeFormat | undefined;
  if (!f) {
    f = new Intl.DateTimeFormat(INTL_LOCALE[locale], {
      day: '2-digit',
      month: '2-digit',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
    cache.set(k, f);
  }
  return f;
}

export function unixTime(secs: number | null | undefined): string {
  if (!secs) return '—';
  return dtf().format(new Date(secs * 1000));
}

export function isoTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : dtf().format(d);
}

export function routeLabel(route: string | null | undefined): string {
  if (!route) return '—';
  const key = `route.${route}` as keyof typeof formatMessages.ru;
  return key in formatMessages.ru ? t(key) : route;
}

const PROFILE_LABELS: Record<string, string> = {
  low_resource: 'Low Resource',
  balanced: 'Balanced',
  performance: 'Performance',
  custom: 'Custom',
};

/** Resource profile names are product terms (config values), the same in every language. */
export function resourceProfileLabel(p: string | null | undefined): string {
  if (!p) return '—';
  return PROFILE_LABELS[p] ?? p;
}

export function modelStateLabel(state: string): string {
  const key = `state.${state}` as keyof typeof formatMessages.ru;
  return key in formatMessages.ru ? t(key) : state;
}

/** @deprecated Russian-only; use an ICU plural in a `messages.ts`. Russian plural: plural(5, 'модель', 'модели', 'моделей'). */
export function plural(n: number, one: string, few: string, many: string): string {
  const a = Math.abs(n) % 100;
  const b = a % 10;
  if (a > 10 && a < 20) return many;
  if (b > 1 && b < 5) return few;
  if (b === 1) return one;
  return many;
}

