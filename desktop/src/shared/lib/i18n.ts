// Тексты кита на русском — замена `next-intl` в портированных компонентах StudentHub.
//
// Desktop одноязычный (DESIGN_RULES.md, отклонение D5): словаря приложения нет, строки экранов
// пишутся по-русски прямо в разметке. Но компоненты `shared/ui` перенесены из StudentHub почти
// дословно, и в них остаётся `useTranslations(ns)` — так файлы кита сравниваются с оригиналом
// диффом. Этот модуль отдаёт ту же сигнатуру: `t(key, vars)` с подстановкой `{name}` и
// ICU-плюралом `{count, plural, one {...} few {...} many {...} other {...}}`. Строки — ровно
// те, что в `apps/web/messages/ru.json` StudentHub.

const RU = {
  Common: {
    close: 'Закрыть',
    empty: 'Пусто',
    cancel: 'Отмена',
    confirmTitle: 'Подтвердите действие',
    confirmOk: 'Подтвердить',
    back: 'Назад',
    retry: 'Повторить',
    loading: 'Загрузка',
  },
  Table: {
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
} as const;

type Namespace = keyof typeof RU;
type Vars = Record<string, string | number>;

const plural = new Intl.PluralRules('ru');

/** `{count, plural, one {...} few {...}}` → нужная форма с `#` = число. */
function formatPlural(template: string, vars: Vars): string {
  return template.replace(
    /\{(\w+), plural,((?:\s*\w+\s*\{[^}]*\})+)\s*\}/g,
    (_, name: string, cases: string) => {
      const n = Number(vars[name] ?? 0);
      const forms = Object.fromEntries(
        [...cases.matchAll(/(\w+)\s*\{([^}]*)\}/g)].map((m) => [m[1], m[2]]),
      );
      const form = forms[plural.select(n)] ?? forms.other ?? '';
      return form.replace(/#/g, String(n));
    },
  );
}

export function translate(ns: Namespace, key: string, vars: Vars = {}): string {
  const dict = RU[ns] as Record<string, string>;
  const template = dict[key] ?? key;
  return formatPlural(template, vars).replace(/\{(\w+)\}/g, (m, name: string) =>
    name in vars ? String(vars[name]) : m,
  );
}

/** Та же форма, что у `next-intl`: `const t = useTranslations('Table'); t('rows', { count })`. */
export function useTranslations(ns: Namespace) {
  return (key: string, vars?: Vars) => translate(ns, key, vars);
}
