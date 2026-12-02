/** Formatting helpers. Binary units (КиБ/МиБ/ГиБ) because the engine reports bytes. */

const nf0 = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 0 });
const nf1 = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 1 });
const nf2 = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 2 });

export function num(v: number | null | undefined, digits: 0 | 1 | 2 = 0): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return (digits === 0 ? nf0 : digits === 1 ? nf1 : nf2).format(v);
}

const nfSig = new Intl.NumberFormat('ru-RU', { maximumSignificantDigits: 3 });

/** Three significant digits: scores that may be tiny (BM25 on a small corpus) or large. */
export function sig(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return nfSig.format(v);
}

export function bytes(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  const units = ['Б', 'КиБ', 'МиБ', 'ГиБ', 'ТиБ'];
  let x = v;
  let i = 0;
  while (Math.abs(x) >= 1024 && i < units.length - 1) {
    x /= 1024;
    i++;
  }
  return `${i === 0 ? nf0.format(x) : nf1.format(x)} ${units[i]}`;
}

export function mib(v: number | null | undefined): string {
  if (v === null || v === undefined) return '—';
  return bytes(v * 1024 * 1024);
}

export function ms(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (v < 1) return `${nf2.format(v)} мс`;
  if (v < 1000) return `${nf0.format(v)} мс`;
  return `${nf2.format(v / 1000)} с`;
}

export function us(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (v < 1000) return `${nf1.format(v)} мкс`;
  return ms(v / 1000);
}

export function duration(secs: number | null | undefined): string {
  if (secs === null || secs === undefined || !Number.isFinite(secs)) return '—';
  const s = Math.floor(secs);
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (d > 0) return `${d} д ${h} ч`;
  if (h > 0) return `${h} ч ${m} мин`;
  if (m > 0) return `${m} мин ${s % 60} с`;
  return `${s} с`;
}

export function percent(v: number | null | undefined, digits: 0 | 1 = 0): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return `${digits === 0 ? nf0.format(v * 100) : nf1.format(v * 100)} %`;
}

const dtf = new Intl.DateTimeFormat('ru-RU', {
  day: '2-digit',
  month: '2-digit',
  year: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
});

export function unixTime(secs: number | null | undefined): string {
  if (!secs) return '—';
  return dtf.format(new Date(secs * 1000));
}

export function isoTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : dtf.format(d);
}

/** Russian plural: plural(5, 'модель', 'модели', 'моделей'). */
export function plural(n: number, one: string, few: string, many: string): string {
  const a = Math.abs(n) % 100;
  const b = a % 10;
  if (a > 10 && a < 20) return many;
  if (b > 1 && b < 5) return few;
  if (b === 1) return one;
  return many;
}

const ROUTE_LABELS: Record<string, string> = {
  cache: 'Кэш',
  algorithmic: 'Алгоритм',
  specialist: 'Специалист',
  retrieval: 'Поиск по знаниям',
  neural: 'Нейросеть',
  hybrid: 'Гибрид',
};

export function routeLabel(route: string | null | undefined): string {
  if (!route) return '—';
  return ROUTE_LABELS[route] ?? route;
}

const PROFILE_LABELS: Record<string, string> = {
  low_resource: 'Low Resource',
  balanced: 'Balanced',
  performance: 'Performance',
  custom: 'Custom',
};

export function resourceProfileLabel(p: string | null | undefined): string {
  if (!p) return '—';
  return PROFILE_LABELS[p] ?? p;
}

const MODEL_STATE_LABELS: Record<string, string> = {
  not_installed: 'не установлена',
  downloading: 'загружается',
  verifying: 'проверяется',
  ready: 'готова',
  loading: 'загружается в память',
  loaded: 'загружена',
  busy: 'занята',
  unloading: 'выгружается',
  error: 'ошибка',
};

export function modelStateLabel(state: string): string {
  return MODEL_STATE_LABELS[state] ?? state;
}
