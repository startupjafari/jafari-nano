import { useCallback, useRef, useState, type ReactNode } from 'react';
import { Ban, Scale } from 'lucide-react';

import type { NanoApiError } from '../api/errors';
import { useDescribeReason } from '../api/reasons/describe';
import { verdictConditions, verdictReasons } from '../api/license';
import type { Combined, LicenseCondition, LicenseReason, Verdict } from '../api/platform';
import { useT, type Translate } from '../shared/lib/i18n';
import { cn } from '../shared/lib/utils';
import { Alert, AlertDescription, AlertTitle } from '../shared/ui/alert';
import { Badge } from '../shared/ui/badge';
import { Button } from '../shared/ui/button';
import { Checkbox } from '../shared/ui/checkbox';
import { Label } from '../shared/ui/label';
import { Modal } from '../shared/ui/modal';
import { componentMessages } from './messages';

/*
 * Лицензионные вердикты nano-license (TD-049) на экранах Каталога, Оптимизации, Слияния и
 * Моих моделей. Вердикт — статус «цвет + текст»; причины приходят с сервера с устойчивым
 * `code` и `params` и переводятся по коду (api/reasons; неизвестный код — английский текст
 * сервера), код показан под текстом; условия переводятся по `kind`.
 */

type T = Translate<typeof componentMessages.ru>;

const VERDICT_TONE = {
  allowed: 'success',
  allowed_with_conditions: 'info',
  requires_confirmation: 'warning',
  forbidden: 'destructive',
} as const;

export function LicenseVerdictBadge({ verdict }: { verdict: Verdict }) {
  const t = useT(componentMessages);
  return (
    <Badge variant={VERDICT_TONE[verdict.verdict]} data-verdict={verdict.verdict}>
      {t(`license.verdict.${verdict.verdict}`)}
    </Badge>
  );
}

export function licenseOperationLabel(t: T, op: string): string {
  const key = `license.op.${op}` as keyof typeof componentMessages.ru;
  return key in componentMessages.ru ? t(key) : op;
}

export function conditionText(t: T, c: LicenseCondition): string {
  switch (c.kind) {
    case 'notice_text':
    case 'other':
      return t(`license.cond.${c.kind}`, { text: c.text });
    case 'attribution':
      return c.or_phrase
        ? t('license.cond.attribution_or', { phrase: c.phrase, or: c.or_phrase })
        : t('license.cond.attribution', { phrase: c.phrase });
    case 'derivative_name_prefix':
      return t('license.cond.derivative_name_prefix', { prefix: c.prefix });
    case 'acceptable_use_policy':
      return t('license.cond.acceptable_use_policy', { url: c.url });
    case 'user_count_threshold':
      return t('license.cond.user_count_threshold', { count: c.monthly_active_users });
    case 'revenue_threshold':
      return t('license.cond.revenue_threshold', { usd: c.annual_usd });
    case 'share_alike':
      return t('license.cond.share_alike', { license: c.license });
    default:
      return t(`license.cond.${c.kind}`);
  }
}

function ReasonList({ reasons }: { reasons: LicenseReason[] }) {
  const describe = useDescribeReason();
  return (
    <ul className="flex flex-col gap-1 text-sm">
      {reasons.map((r, i) => (
        <li key={`${r.code}-${i}`} className="flex flex-col">
          <span className="break-words">{describe(r)}</span>
          <code className="font-mono text-xs text-muted-foreground" data-selectable>
            {r.code}
          </code>
        </li>
      ))}
    </ul>
  );
}

function Block({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-2">
      <p className="text-sm font-semibold">{title}</p>
      {children}
    </div>
  );
}

/** One verdict: reasons and conditions. */
export function VerdictDetails({ verdict }: { verdict: Verdict }) {
  const t = useT(componentMessages);
  const reasons = verdictReasons(verdict);
  const conditions = verdictConditions(verdict);
  if (reasons.length === 0 && conditions.length === 0) return null;
  return (
    <div className="flex flex-col gap-3">
      {reasons.length > 0 && (
        <Block title={t('license.reasons')}>
          <ReasonList reasons={reasons} />
        </Block>
      )}
      {conditions.length > 0 && (
        <Block title={t('license.conditions')}>
          <ul className="flex list-disc flex-col gap-1 pl-5 text-sm">
            {conditions.map((c, i) => (
              <li key={`${c.kind}-${i}`} className="break-words" data-selectable>
                {conditionText(t, c)}
              </li>
            ))}
          </ul>
        </Block>
      )}
    </div>
  );
}

/**
 * The full combination verdict: operation and context, overall verdict, reasons, conditions,
 * conflicts between the inputs' licenses and the verdict per input model.
 */
export function CombinedLicense({ license, className }: { license: Combined; className?: string }) {
  const t = useT(componentMessages);
  const use = [
    license.context.commercial ? t('license.context.commercial') : t('license.context.personal'),
    ...(license.context.will_distribute ? [t('license.context.distribute')] : []),
  ].join(', ');
  return (
    <div className={cn('flex flex-col gap-4', className)} data-license-combined="">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <LicenseVerdictBadge verdict={license.verdict} />
        <span>{t('license.operation', { op: licenseOperationLabel(t, license.operation) })}</span>
        <span className="text-muted-foreground">{t('license.context', { use })}</span>
      </div>
      <VerdictDetails verdict={license.verdict} />
      {license.conflicts.length > 0 && (
        <Block title={t('license.conflicts')}>
          <ReasonList reasons={license.conflicts} />
        </Block>
      )}
      {license.inputs.length > 0 && (
        <Block title={t('license.inputs')}>
          <ul className="flex flex-col gap-2">
            {license.inputs.map((input) => (
              <li
                key={`${input.label}-${input.license_hash}`}
                className="flex flex-col gap-1 rounded-lg bg-muted/40 p-3"
              >
                <div className="flex min-w-0 flex-wrap items-center gap-2">
                  <span className="min-w-0 truncate font-mono text-xs" data-selectable>
                    {input.label}
                  </span>
                  <span className="text-sm">{input.license}</span>
                  <LicenseVerdictBadge verdict={input.verdict} />
                </div>
                <VerdictDetails verdict={input.verdict} />
              </li>
            ))}
          </ul>
        </Block>
      )}
      <p className="text-xs text-muted-foreground">
        {t('license.reasonsNote')} {t('license.matrix', { version: license.matrix_version })}
      </p>
    </div>
  );
}

/** A license `403` (forbidden): shown in the flow of the form, it cannot be overridden. */
export function LicenseForbidden({ license }: { license: Combined }) {
  const t = useT(componentMessages);
  return (
    <Alert variant="destructive" data-license-forbidden="">
      <Ban aria-hidden />
      <AlertTitle>{t('license.forbiddenTitle')}</AlertTitle>
      <AlertDescription>
        <CombinedLicense license={license} className="w-full" />
      </AlertDescription>
    </Alert>
  );
}

/**
 * The confirmation dialog of the license gate. `confirm(license)` opens a modal with the full
 * verdict and resolves `true` only after the user ticked "I have read the terms" and pressed
 * "Accept and continue"; closing resolves `false`. Use with `withLicenseConfirmation`:
 *
 *   const lic = useLicenseConfirmation();
 *   await withLicenseConfirmation((accept) => client.genomeConvert({ ...b, accept_license: accept }), lic.confirm);
 *   return <>{form}{lic.dialog}</>;
 */
export function useLicenseConfirmation() {
  const [license, setLicense] = useState<Combined | null>(null);
  const resolver = useRef<((ok: boolean) => void) | null>(null);
  const confirm = useCallback(
    (l: Combined, _e?: NanoApiError) =>
      new Promise<boolean>((resolve) => {
        resolver.current?.(false);
        resolver.current = resolve;
        setLicense(l);
      }),
    [],
  );
  const finish = useCallback((ok: boolean) => {
    resolver.current?.(ok);
    resolver.current = null;
    setLicense(null);
  }, []);
  const dialog = license ? (
    <LicenseConfirmDialog license={license} onDone={finish} key={license.operation} />
  ) : null;
  return { confirm, dialog };
}

function LicenseConfirmDialog({
  license,
  onDone,
}: {
  license: Combined;
  onDone: (ok: boolean) => void;
}) {
  const t = useT(componentMessages);
  const [checked, setChecked] = useState(false);
  return (
    <Modal onClose={() => onDone(false)} title={t('license.confirmTitle')} size="2xl">
      <div className="flex flex-col gap-4" data-license-confirm="">
        <div className="flex items-start gap-3">
          <span className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-warning/15 text-warning">
            <Scale className="size-5" aria-hidden />
          </span>
          <p className="text-sm text-muted-foreground">{t('license.confirmIntro')}</p>
        </div>
        <CombinedLicense license={license} />
        <div className="flex items-center gap-2">
          <Checkbox
            id="license-confirm-check"
            checked={checked}
            onCheckedChange={(v) => setChecked(v === true)}
          />
          <Label htmlFor="license-confirm-check">{t('license.confirmCheck')}</Label>
        </div>
        <div className="flex items-center justify-between gap-2">
          <Button variant="outline" onClick={() => onDone(false)}>
            {t('cancel')}
          </Button>
          <Button onClick={() => onDone(true)} disabled={!checked}>
            {t('license.confirmOk')}
          </Button>
        </div>
      </div>
    </Modal>
  );
}
