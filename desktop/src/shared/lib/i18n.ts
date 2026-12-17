import { useMemo, useSyncExternalStore } from 'react';

/*
 * Три языка интерфейса — казахский, русский, английский (правило всех проектов Jafari).
 *
 * Без библиотеки: словари — обычные объекты TypeScript рядом с кодом, который их читает
 * (`messages.ts` в каталоге экрана или модуля), подключаются `useT(messages)`. Форма словаря
 * задаётся русским (`ru` — исходный язык и запасной), `en` и `kk` типизированы её ключами:
 * лишний или пропущенный ключ — ошибка компиляции, а тест `i18n.test.ts` дополнительно
 * сверяет ключи и подстановки во всех словарях приложения.
 *
 * Синтаксис строк — подмножество ICU MessageFormat, как у `next-intl` в StudentHub:
 * `{name}` — подстановка, `{count, plural, one {# файл} few {# файла} other {# файлов}}` —
 * форма по `Intl.PluralRules` текущего языка (`=0 {…}` — точное число), `#` — само число.
 *
 * Кит `shared/ui` по-прежнему зовёт `useTranslations('Table')` — сигнатура `next-intl`, чтобы
 * файлы кита сравнивались с оригиналом диффом; его строки — `KIT_MESSAGES` ниже.
 */

export type Locale = 'kk' | 'ru' | 'en';

/** Порядок в переключателе языка. */
export const LOCALES: readonly Locale[] = ['kk', 'ru', 'en'];

/** Язык, на который падает всё, чего нет в выбранном (и язык, если ОС не подсказала). */
export const FALLBACK_LOCALE: Locale = 'ru';

/** Название языка на нём самом — так его ищут в переключателе. */
export const LOCALE_NAMES: Record<Locale, string> = {
  kk: 'Қазақша',
  ru: 'Русский',
  en: 'English',
};

/** Тег BCP 47 для `Intl` (числа, даты, плюрализация). */
export const INTL_LOCALE: Record<Locale, string> = { kk: 'kk-KZ', ru: 'ru-RU', en: 'en-US' };

export function isLocale(v: unknown): v is Locale {
  return v === 'kk' || v === 'ru' || v === 'en';
}

/**
 * Язык по списку языков ОС/браузера (`navigator.languages`): первый, чей основной подтег —
 * `kk`, `ru` или `en`. Иначе — русский.
 */
export function detectLocale(languages: readonly string[] | null | undefined): Locale {
  for (const tag of languages ?? []) {
    const primary = tag.toLowerCase().split(/[-_]/)[0];
    if (isLocale(primary)) return primary;
  }
  return FALLBACK_LOCALE;
}

// ── Текущий язык ──────────────────────────────────────────────────────────────────────────

let current: Locale = FALLBACK_LOCALE;
const listeners = new Set<() => void>();

export function getLocale(): Locale {
  return current;
}

/** Сменить язык: `<html lang>` и все подписчики `useLocale`/`useT` перерисуются. */
export function setLocale(locale: Locale): void {
  if (typeof document !== 'undefined') document.documentElement.lang = locale;
  if (locale === current) return;
  current = locale;
  for (const l of listeners) l();
}

function subscribe(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function useLocale(): Locale {
  return useSyncExternalStore(subscribe, getLocale, getLocale);
}

// ── Словари ───────────────────────────────────────────────────────────────────────────────

export type Dict = Record<string, string>;

/** Словарь модуля на трёх языках; `en`/`kk` обязаны иметь ровно ключи `ru`. */
export interface Messages<T extends Dict> {
  ru: T;
  en: { [K in keyof T]: string };
  kk: { [K in keyof T]: string };
}

/** Объявить словарь модуля. Ничего не делает во время выполнения — только проверка типов. */
export function defineMessages<T extends Dict>(m: {
  ru: T;
  en: { [K in keyof T]: string };
  kk: { [K in keyof T]: string };
}): Messages<T> {
  return m;
}

export type Vars = Record<string, string | number>;
export type Translate<T extends Dict> = (key: keyof T & string, vars?: Vars) => string;

const pluralRules = new Map<Locale, Intl.PluralRules>();
const numberFormats = new Map<Locale, Intl.NumberFormat>();

function rules(locale: Locale): Intl.PluralRules {
  let r = pluralRules.get(locale);
  if (!r) {
    r = new Intl.PluralRules(INTL_LOCALE[locale]);
    pluralRules.set(locale, r);
  }
  return r;
}

function numberFormat(locale: Locale): Intl.NumberFormat {
  let f = numberFormats.get(locale);
  if (!f) {
    f = new Intl.NumberFormat(INTL_LOCALE[locale], { maximumFractionDigits: 2 });
    numberFormats.set(locale, f);
  }
  return f;
}

/** Индекс закрывающей `}` для `{` в позиции `open` (с учётом вложенности), или -1. */
function matching(s: string, open: number): number {
  let depth = 0;
  for (let i = open; i < s.length; i++) {
    if (s[i] === '{') depth++;
    else if (s[i] === '}') {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

/** `one {…} few {…} =0 {…}` → { one: '…', few: '…', '=0': '…' }. */
function pluralCases(body: string): Record<string, string> {
  const out: Record<string, string> = {};
  let i = 0;
  while (i < body.length) {
    const m = /\s*(=?\w+)\s*\{/y;
    m.lastIndex = i;
    const hit = m.exec(body);
    if (!hit) break;
    const open = m.lastIndex - 1;
    const close = matching(body, open);
    if (close === -1) break;
    out[hit[1]!] = body.slice(open + 1, close);
    i = close + 1;
  }
  return out;
}

/**
 * Подставить переменные в шаблон: `{name}` и `{n, plural, …}`. Значения переменных не
 * разбираются повторно (путь с фигурными скобками не сломает строку). Неизвестная
 * переменная остаётся как есть — так пропуск виден, а не прячется.
 */
export function formatMessage(template: string, vars: Vars = {}, locale: Locale = current): string {
  let out = '';
  let i = 0;
  while (i < template.length) {
    const open = template.indexOf('{', i);
    if (open === -1) {
      out += template.slice(i);
      break;
    }
    out += template.slice(i, open);
    const close = matching(template, open);
    if (close === -1) {
      out += template.slice(open);
      break;
    }
    const inner = template.slice(open + 1, close);
    const plural = /^\s*(\w+)\s*,\s*plural\s*,([\s\S]*)$/.exec(inner);
    if (plural) {
      const n = Number(vars[plural[1]!] ?? 0);
      const cases = pluralCases(plural[2]!);
      const form = cases[`=${n}`] ?? cases[rules(locale).select(n)] ?? cases.other ?? '';
      out += formatMessage(form.replace(/#/g, numberFormat(locale).format(n)), vars, locale);
    } else if (/^\s*\w+\s*$/.test(inner) && inner.trim() in vars) {
      out += String(vars[inner.trim()]);
    } else {
      out += template.slice(open, close + 1);
    }
    i = close + 1;
  }
  return out;
}

/** Переводчик словаря на заданный язык (по умолчанию — текущий); для кода вне React. */
export function translator<T extends Dict>(m: Messages<T>, locale: Locale = current): Translate<T> {
  const dict = m[locale] as Dict;
  const base = m.ru as Dict;
  return (key, vars) => formatMessage(dict[key] ?? base[key] ?? key, vars, locale);
}

/** `const t = useT(messages); t('title', { count })` — перерисуется при смене языка. */
export function useT<T extends Dict>(m: Messages<T>): Translate<T> {
  const locale = useLocale();
  return useMemo(() => translator(m, locale), [m, locale]);
}

// ── Строки кита (StudentHub `messages/*.json`, пространства Common и Table) ───────────────

export const KIT_MESSAGES = {
  Common: defineMessages({
    ru: {
      close: 'Закрыть',
      empty: 'Пусто',
      cancel: 'Отмена',
      confirmTitle: 'Подтвердите действие',
      confirmOk: 'Подтвердить',
      back: 'Назад',
      retry: 'Повторить',
      loading: 'Загрузка',
      code: 'код: {code}',
      noData: 'Нет данных',
    },
    en: {
      close: 'Close',
      empty: 'Empty',
      cancel: 'Cancel',
      confirmTitle: 'Confirm the action',
      confirmOk: 'Confirm',
      back: 'Back',
      retry: 'Retry',
      loading: 'Loading',
      code: 'code: {code}',
      noData: 'No data',
    },
    kk: {
      close: 'Жабу',
      empty: 'Бос',
      cancel: 'Бас тарту',
      confirmTitle: 'Әрекетті растаңыз',
      confirmOk: 'Растау',
      back: 'Артқа',
      retry: 'Қайталау',
      loading: 'Жүктелуде',
      code: 'код: {code}',
      noData: 'Дерек жоқ',
    },
  }),
  Table: defineMessages({
    ru: {
      rows: '{count, plural, one {# строка} few {# строки} many {# строк} other {# строки}}',
      page: 'Страница {page} из {pages}',
      prev: 'Предыдущая страница',
      next: 'Следующая страница',
      goToPage: 'Страница {page}',
      copy: 'Копировать',
      copied: 'Скопировано',
      copyFailed: 'Не удалось скопировать',
      empty: 'пусто',
      perPage: 'На странице',
    },
    en: {
      rows: '{count, plural, one {# row} other {# rows}}',
      page: 'Page {page} of {pages}',
      prev: 'Previous page',
      next: 'Next page',
      goToPage: 'Page {page}',
      copy: 'Copy',
      copied: 'Copied',
      copyFailed: 'Could not copy',
      empty: 'empty',
      perPage: 'Per page',
    },
    kk: {
      rows: '{count, plural, one {# жол} other {# жол}}',
      page: '{pages} беттің {page}-беті',
      prev: 'Алдыңғы бет',
      next: 'Келесі бет',
      goToPage: '{page}-бет',
      copy: 'Көшіру',
      copied: 'Көшірілді',
      copyFailed: 'Көшіру мүмкін болмады',
      empty: 'бос',
      perPage: 'Беттегі саны',
    },
  }),
};

type Namespace = keyof typeof KIT_MESSAGES;

export function translate(ns: Namespace, key: string, vars: Vars = {}): string {
  return (translator(KIT_MESSAGES[ns] as Messages<Dict>) as (k: string, v?: Vars) => string)(
    key,
    vars,
  );
}

/** Та же форма, что у `next-intl`: `const t = useTranslations('Table'); t('rows', { count })`. */
export function useTranslations(ns: Namespace) {
  return useT(KIT_MESSAGES[ns] as Messages<Dict>) as (key: string, vars?: Vars) => string;
}
