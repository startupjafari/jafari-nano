import { useMemo } from 'react';

import {
  formatMessage,
  getLocale,
  useLocale,
  type Dict,
  type Locale,
  type Messages,
} from '../../shared/lib/i18n';
import {
  compatReasonMessages,
  downloadReasonMessages,
  fitReasonMessages,
  fusionReasonMessages,
  licenseReasonMessages,
  visionReasonMessages,
} from './messages';

/*
 * Localized text of a server reason: a stable `code` + string `params`, with the server's
 * English `message` as the fallback (docs/platform/ui.md §4, gap 6).
 *
 * Rules (the server side lives in nano_core::reason and the per-crate template catalogs):
 * - a known code renders its template in the current locale with `params`;
 * - a template placeholder the params lack switches to the `<code>.no_<param>` variant; when
 *   no variant covers it, the English message is shown (never a raw `{name}`);
 * - a param value with a `@<param>.<value>` entry is shown translated (closed value sets:
 *   license operation, storage kind, rate source);
 * - `rel_path` that the template does not use prefixes the text (`<rel_path>: …`: a download
 *   job failed by one of its files);
 * - `error.*` codes carry the whole error text in `detail` and stay English, as do unknown
 *   codes and reasons without a code (older servers).
 */

/** A reason as the API sends it; `code`/`params` are absent on older servers. */
export interface ReasonLike {
  code?: string | null;
  message: string;
  params?: Readonly<Record<string, string>> | null;
}

const CATALOGS: readonly Messages<Dict>[] = [
  licenseReasonMessages,
  fusionReasonMessages,
  compatReasonMessages,
  fitReasonMessages,
  downloadReasonMessages,
  visionReasonMessages,
];

function lookup(locale: Locale, key: string): string | undefined {
  for (const m of CATALOGS) {
    const dict = m[locale] as Dict;
    if (Object.prototype.hasOwnProperty.call(dict, key)) return dict[key];
  }
  return undefined;
}

function placeholders(template: string): string[] {
  return [...template.matchAll(/\{\s*(\w+)\s*\}/g)].map((m) => m[1]!);
}

/** Whether `code` has a translation (the `<code>` template itself, not only variants). */
export function isKnownReason(code: string | null | undefined): boolean {
  return !!code && !code.startsWith('error.') && lookup('ru', code) !== undefined;
}

/**
 * The reason in `locale` (default: the current one). `overrides` replace param values after
 * the `@param.value` translation, e.g. a label the caller already localized.
 */
export function describeReason(
  reason: ReasonLike,
  locale: Locale = getLocale(),
  overrides: Readonly<Record<string, string>> = {},
): string {
  const code = reason.code;
  if (!code || code.startsWith('error.')) return reason.message;
  const params = reason.params ?? {};
  let template = lookup(locale, code);
  if (template === undefined) return reason.message;

  const has = (name: string) => name in params || name in overrides;
  const missing = placeholders(template).filter((p) => !has(p));
  if (missing.length > 0) {
    const variant = lookup(locale, `${code}.no_${missing[0]}`);
    if (variant === undefined || placeholders(variant).some((p) => !has(p))) return reason.message;
    template = variant;
  }

  const vars: Record<string, string> = {};
  for (const [name, value] of Object.entries(params)) {
    vars[name] = lookup(locale, `@${name}.${value}`) ?? value;
  }
  Object.assign(vars, overrides);

  const text = formatMessage(template, vars, locale);
  const relPath = params.rel_path;
  return relPath !== undefined && !placeholders(template).includes('rel_path')
    ? `${relPath}: ${text}`
    : text;
}

/** `describeReason` bound to the current locale; re-renders on a locale switch. */
export function useDescribeReason(): (
  reason: ReasonLike,
  overrides?: Readonly<Record<string, string>>,
) => string {
  const locale = useLocale();
  return useMemo(
    () => (reason: ReasonLike, overrides?: Readonly<Record<string, string>>) =>
      describeReason(reason, locale, overrides),
    [locale],
  );
}

/** A nullable error string + its code/params (downloads), as a reason, or null. */
export function errorReason(
  message: string | null | undefined,
  code?: string | null,
  params?: Readonly<Record<string, string>> | null,
): ReasonLike | null {
  return message == null ? null : { message, code: code ?? null, params: params ?? null };
}

/**
 * Pair a list of English texts with its parallel structured list (`blockers` +
 * `blocker_details` of a model CompatibilityReport): the details when they match one-to-one,
 * otherwise the texts alone (an older server, or a list the server built without codes).
 */
export function pairedReasons(
  messages: readonly string[],
  details: readonly ReasonLike[] | null | undefined,
): ReasonLike[] {
  if (details && details.length === messages.length) return [...details];
  return messages.map((message) => ({ message }));
}
