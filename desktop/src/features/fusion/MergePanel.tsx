import { useState, type ReactNode } from 'react';
import { Combine, Info, Plus, Trash2 } from 'lucide-react';

import type { NanoClient } from '../../api/client';
import { NanoApiError } from '../../api/errors';
import { withLicenseConfirmation } from '../../api/license';
import { describeReason } from '../../api/reasons/describe';
import type {
  Combined,
  FusionCompatibilityReport,
  FusionMergeResult,
  LicenseOperation,
  MethodKind,
} from '../../api/platform';
import { useApiErrorToast } from '../../components/errors';
import { JobCard, useJobRunner } from '../../components/JobCard';
import {
  CombinedLicense,
  LicenseForbidden,
  useLicenseConfirmation,
} from '../../components/License';
import { ServerPathField } from '../../components/ServerPath';
import { QueryView } from '../../components/states';
import { useJobErrorToast } from '../../components/useJobErrorToast';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { useT, type Translate } from '../../shared/lib/i18n';
import { Alert, AlertDescription } from '../../shared/ui/alert';
import { Button } from '../../shared/ui/button';
import { Checkbox } from '../../shared/ui/checkbox';
import { FieldError } from '../../shared/ui/field-error';
import { Input } from '../../shared/ui/input';
import { Label } from '../../shared/ui/label';
import { SectionPanel } from '../../shared/ui/section-panel';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '../../shared/ui/select';
import { Skeleton } from '../../shared/ui/skeleton';
import { methodLabel } from './AnalysisReport';
import {
  FORM_METHODS,
  NEEDS_BASE,
  buildMergeBody,
  defaultForm,
  mergeInputs,
  structuralIssue,
  type FieldIssue,
  type FormErrors,
  type FormMethod,
  type MergeForm,
} from './merge-body';
import { MergeResult } from './MergeResult';
import { fusionMessages } from './messages';

type T = Translate<typeof fusionMessages.ru>;

/** Why a form method cannot be used now, or null. */
export function methodUnavailable(
  t: T,
  report: FusionCompatibilityReport,
  ids: readonly string[],
  base: string | null,
  m: FormMethod,
): string | null {
  const s = structuralIssue(ids, base, m);
  if (s) return t(s.key, s.vars);
  const kinds: MethodKind[] = m === 'dare' ? ['dare', 'dare_ties'] : [m];
  if (kinds.some((k) => report.compatible_methods.includes(k))) return null;
  const msgs = report.blockers
    .filter((b) => b.blocks?.some((k) => kinds.includes(k)))
    .map((b) => describeReason(b));
  return msgs.length ? msgs.join('; ') : t('why.notCompatible');
}

function Field({
  id,
  label,
  error,
  children,
  hint,
}: {
  id: string;
  label: ReactNode;
  error?: string;
  hint?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="flex flex-col gap-1.5">
      <Label htmlFor={id}>{label}</Label>
      {children}
      <FieldError>{error}</FieldError>
      {hint && !error ? <p className="text-xs text-muted-foreground">{hint}</p> : null}
    </div>
  );
}

function CheckField({
  id,
  label,
  checked,
  onChange,
  disabled,
}: {
  id: string;
  label: ReactNode;
  checked: boolean;
  onChange: (v: boolean) => void;
  disabled?: boolean;
}) {
  return (
    <div className="flex items-center gap-2">
      <Checkbox
        id={id}
        checked={checked}
        disabled={disabled}
        onCheckedChange={(v) => onChange(v === true)}
      />
      <Label htmlFor={id}>{label}</Label>
    </div>
  );
}

/** Merge form for an analysed selection. Re-mounted (key) when the selection changes. */
export function MergePanel({
  report,
  ids,
  base,
}: {
  report: FusionCompatibilityReport;
  ids: readonly string[];
  base: string | null;
}) {
  const t = useT(fusionMessages);
  const client = useConnection((s) => s.client);
  const { show } = useApiErrorToast('fusion-merge');
  const lic = useLicenseConfirmation();
  const [form, setForm] = useState<MergeForm>(() => {
    const f = defaultForm();
    const first = FORM_METHODS.find((m) => !methodUnavailable(t, report, ids, base, m));
    f.method = first ?? 'linear';
    f.ties = !report.compatible_methods.includes('dare');
    return f;
  });
  const [errors, setErrors] = useState<FormErrors>({});
  const [submitting, setSubmitting] = useState(false);
  const [forbidden, setForbidden] = useState<Combined | null>(null);
  const [result, setResult] = useState<FusionMergeResult | null>(null);
  const runner = useJobRunner((job) => {
    if (job.state === 'succeeded') setResult(job.result as FusionMergeResult);
  });
  useJobErrorToast('fusion-merge-job', runner.error);

  const set = <K extends keyof MergeForm>(k: K, v: MergeForm[K]) =>
    setForm((f) => ({ ...f, [k]: v }));
  const err = (field: string) => {
    const e: FieldIssue | undefined = errors[field];
    return e ? t(e.key, e.vars) : undefined;
  };

  const inputs = mergeInputs(ids, base, form.method);
  const licenseModels = [...inputs.models, ...(inputs.base ? [inputs.base] : [])];
  const licDeps = [licenseModels.join('\n'), form.commercial];
  const evaluate = (operation: LicenseOperation) => (c: NanoClient, signal: AbortSignal) =>
    c.licenseEvaluate(
      { models: licenseModels, operation, commercial: form.commercial },
      { signal },
    );
  const mergeLic = useApi(evaluate('merge'), licDeps);
  const derivLic = useApi(evaluate('create_derivative'), licDeps);

  const layersKey = report.dims.find((d) => d.key === 'num_hidden_layers');
  const layersOf = (id: string) => {
    const i = ids.indexOf(id);
    return i >= 0 ? (layersKey?.values[i] ?? null) : null;
  };

  function chooseMethod(m: FormMethod) {
    setErrors({});
    setForm((f) => {
      const next = { ...f, method: m };
      if (m === 'passthrough' && f.slices.length === 0) {
        const first = mergeInputs(ids, base, m).models[0] ?? '';
        const layers = layersOf(first);
        next.slices = [{ model: first, start: '0', end: layers === null ? '' : String(layers) }];
        next.nonLayerFrom = first;
      }
      return next;
    });
  }

  const tiesAllowed = report.compatible_methods.includes('dare_ties');
  const plainDareAllowed = report.compatible_methods.includes('dare');
  const unavailable = FORM_METHODS.map(
    (m) => [m, methodUnavailable(t, report, ids, base, m)] as const,
  );
  const currentUnavailable = unavailable.find(([m]) => m === form.method)?.[1] ?? null;

  async function submit() {
    if (!client) return;
    const built = buildMergeBody(ids, base, form);
    setErrors(built.errors);
    if (!built.body) return;
    const body = built.body;
    setForbidden(null);
    setResult(null);
    setSubmitting(true);
    try {
      const job = await withLicenseConfirmation(
        (accept) => client.fusionMerge(accept ? { ...body, accept_license: true } : body),
        lic.confirm,
      );
      if (job) void runner.run(() => Promise.resolve(job));
    } catch (e) {
      if (e instanceof NanoApiError && e.licenseForbidden && e.license) setForbidden(e.license);
      else show(e);
    } finally {
      setSubmitting(false);
    }
  }

  const perModelLambda = form.method === 'task_arithmetic';
  const perModelWeight =
    form.method === 'linear' || form.method === 'ties' || form.method === 'dare';
  const weightRange = form.method === 'linear' ? { min: -100, max: 100 } : { min: 0, max: 100 };

  return (
    <div className="flex flex-col gap-4" data-merge-panel="">
      <SectionPanel title={t('merge.title')} subtitle={t('merge.subtitle')}>
        <form
          className="flex flex-col gap-6"
          noValidate
          onSubmit={(e) => {
            e.preventDefault();
            void submit();
          }}
        >
          <div className="grid gap-4 lg:grid-cols-2">
            <div className="flex flex-col gap-3">
              <Field id="fusion-method" label={t('merge.method')} error={err('method')}>
                <Select value={form.method} onValueChange={(v) => chooseMethod(v as FormMethod)}>
                  <SelectTrigger id="fusion-method" className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {unavailable.map(([m, why]) => (
                      <SelectItem key={m} value={m} disabled={why !== null}>
                        {methodLabel(t, m)}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </Field>
              <p className="text-xs text-muted-foreground">
                {NEEDS_BASE.has(form.method)
                  ? base
                    ? t('merge.usesBase', { base })
                    : null
                  : base
                    ? t('merge.ignoresBase')
                    : null}
              </p>
              {unavailable.some(([, why]) => why) && (
                <div className="flex flex-col gap-1" data-unavailable-methods="">
                  <p className="text-xs font-medium">{t('merge.unavailable')}</p>
                  <ul className="flex flex-col gap-1 text-xs text-muted-foreground">
                    {unavailable
                      .filter(([, why]) => why)
                      .map(([m, why]) => (
                        <li key={m} data-method-unavailable={m}>
                          {t('merge.unavailableItem', { method: methodLabel(t, m), reason: why! })}
                        </li>
                      ))}
                  </ul>
                </div>
              )}
            </div>

            <div className="flex flex-col gap-3">
              {form.method === 'slerp' && (
                <Field id="fusion-t" label={t('merge.t')} error={err('t')}>
                  <Input
                    id="fusion-t"
                    inputMode="decimal"
                    value={form.t}
                    onChange={(e) => set('t', e.target.value)}
                  />
                </Field>
              )}
              {form.method === 'linear' && (
                <CheckField
                  id="fusion-normalize"
                  label={t('merge.normalize')}
                  checked={form.normalize}
                  onChange={(v) => set('normalize', v)}
                />
              )}
              {form.method === 'ties' && (
                <Field id="fusion-density" label={t('merge.density')} error={err('density')}>
                  <Input
                    id="fusion-density"
                    inputMode="decimal"
                    value={form.density}
                    onChange={(e) => set('density', e.target.value)}
                  />
                </Field>
              )}
              {form.method === 'dare' && (
                <>
                  <Field id="fusion-drop" label={t('merge.drop')} error={err('drop')}>
                    <Input
                      id="fusion-drop"
                      inputMode="decimal"
                      value={form.drop}
                      onChange={(e) => set('drop', e.target.value)}
                    />
                  </Field>
                  <CheckField
                    id="fusion-ties"
                    label={tiesAllowed ? t('merge.tiesFlag') : t('merge.tiesUnavailable')}
                    checked={form.ties}
                    disabled={!tiesAllowed || !plainDareAllowed}
                    onChange={(v) => set('ties', v)}
                  />
                </>
              )}
              {(form.method === 'ties' || form.method === 'dare') && (
                <Field id="fusion-lambda" label={t('merge.lambda')} error={err('lambda')}>
                  <Input
                    id="fusion-lambda"
                    inputMode="decimal"
                    value={form.lambda}
                    onChange={(e) => set('lambda', e.target.value)}
                  />
                </Field>
              )}
            </div>
          </div>

          {(perModelWeight || perModelLambda) && (
            <div className="flex flex-col gap-2" data-per-model="">
              <p className="text-sm font-semibold">{t('merge.inputs')}</p>
              <div className="grid gap-3 md:grid-cols-2">
                {inputs.models.map((m) => {
                  const field = `${perModelLambda ? 'lambda' : 'weight'}:${m}`;
                  const src = perModelLambda ? form.lambdas : form.weights;
                  return (
                    <Field
                      key={m}
                      id={`fusion-${field}`}
                      label={
                        <span className="flex min-w-0 flex-col">
                          <span className="truncate font-mono text-xs">{m}</span>
                          <span className="text-xs font-normal text-muted-foreground">
                            {perModelLambda
                              ? t('merge.lambdaRange', { min: -10, max: 10 })
                              : t('merge.weightRange', weightRange)}
                          </span>
                        </span>
                      }
                      error={err(field)}
                    >
                      <Input
                        id={`fusion-${field}`}
                        inputMode="decimal"
                        value={src[m] ?? '1'}
                        onChange={(e) =>
                          set(perModelLambda ? 'lambdas' : 'weights', {
                            ...src,
                            [m]: e.target.value,
                          })
                        }
                      />
                    </Field>
                  );
                })}
              </div>
            </div>
          )}

          {form.method === 'passthrough' && (
            <PassthroughFields
              form={form}
              set={set}
              inputs={inputs.models}
              err={err}
              layers={inputs.models.map((m) => `${m}: ${layersOf(m) ?? '?'}`).join(', ')}
            />
          )}

          <Alert>
            <Info aria-hidden />
            <AlertDescription>{t('merge.numbersNote')}</AlertDescription>
          </Alert>

          <div className="flex flex-col gap-3">
            <p className="text-sm font-semibold">{t('merge.outTitle')}</p>
            <div className="grid gap-4 md:grid-cols-2">
              <Field
                id="fusion-name"
                label={t('merge.name')}
                error={err('name')}
                hint={t('merge.nameHint')}
              >
                <Input
                  id="fusion-name"
                  value={form.name}
                  onChange={(e) => set('name', e.target.value)}
                  autoComplete="off"
                />
              </Field>
              <Field id="fusion-display" label={t('merge.displayName')}>
                <Input
                  id="fusion-display"
                  value={form.displayName}
                  onChange={(e) => set('displayName', e.target.value)}
                />
              </Field>
              <ServerPathField
                id="fusion-destination"
                label={t('merge.destination')}
                value={form.destination}
                onChange={(v) => set('destination', v)}
                error={err('destination')}
                hint={t('merge.destinationHint')}
              />
              <Field
                id="fusion-seed"
                label={t('merge.seed')}
                error={err('seed')}
                hint={t('merge.seedHint')}
              >
                <Input
                  id="fusion-seed"
                  inputMode="numeric"
                  value={form.seed}
                  onChange={(e) => set('seed', e.target.value)}
                />
              </Field>
            </div>
            <CheckField
              id="fusion-commercial"
              label={t('merge.commercial')}
              checked={form.commercial}
              onChange={(v) => set('commercial', v)}
            />
          </div>

          {forbidden && <LicenseForbidden license={forbidden} />}

          <div className="flex flex-wrap items-center justify-end gap-3">
            <p className="mr-auto text-xs text-muted-foreground">{t('merge.progressNote')}</p>
            <Button
              type="submit"
              loading={submitting || runner.starting}
              disabled={runner.active || currentUnavailable !== null}
            >
              <Combine aria-hidden />
              {t('merge.run')}
            </Button>
          </div>
        </form>
      </SectionPanel>

      <div className="grid gap-4 lg:grid-cols-2">
        {(
          [
            ['lic.mergeTitle', mergeLic],
            ['lic.derivTitle', derivLic],
          ] as const
        ).map(([title, state]) => (
          <SectionPanel key={title} title={t(title)} subtitle={t('lic.subtitle')}>
            <QueryView
              state={state}
              skeleton={
                <div className="flex flex-col gap-3">
                  <Skeleton className="h-6 w-48" />
                  <Skeleton className="h-16" />
                  <Skeleton className="h-12" />
                </div>
              }
            >
              {(d) => <CombinedLicense license={d.combined} />}
            </QueryView>
          </SectionPanel>
        ))}
      </div>
      <p className="text-xs text-muted-foreground">{t('lic.note')}</p>

      {runner.job && <JobCard job={runner.job} onCancel={() => void runner.cancel()} />}
      {result && <MergeResult result={result} />}
      {lic.dialog}
    </div>
  );
}

function PassthroughFields({
  form,
  set,
  inputs,
  err,
  layers,
}: {
  form: MergeForm;
  set: <K extends keyof MergeForm>(k: K, v: MergeForm[K]) => void;
  inputs: string[];
  err: (field: string) => string | undefined;
  layers: string;
}) {
  const t = useT(fusionMessages);
  const update = (i: number, patch: Partial<MergeForm['slices'][number]>) =>
    set(
      'slices',
      form.slices.map((s, j) => (j === i ? { ...s, ...patch } : s)),
    );
  return (
    <div className="flex flex-col gap-3" data-slices="">
      <div className="flex flex-col gap-1">
        <p className="text-sm font-semibold">{t('merge.slices')}</p>
        <p className="text-xs text-muted-foreground">{t('merge.slicesHint', { list: layers })}</p>
        <FieldError>{err('slices')}</FieldError>
      </div>
      {form.slices.map((s, i) => (
        <div key={i} className="flex flex-col gap-1">
          <div className="grid items-end gap-3 md:grid-cols-[minmax(0,1fr)_8rem_8rem_auto]">
            <Field id={`fusion-slice-model-${i}`} label={t('merge.sliceModel')}>
              <Select value={s.model} onValueChange={(v) => update(i, { model: v })}>
                <SelectTrigger id={`fusion-slice-model-${i}`} className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {inputs.map((m) => (
                    <SelectItem key={m} value={m}>
                      {m}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Field>
            <Field id={`fusion-slice-start-${i}`} label={t('merge.sliceStart')}>
              <Input
                id={`fusion-slice-start-${i}`}
                inputMode="numeric"
                value={s.start}
                onChange={(e) => update(i, { start: e.target.value })}
              />
            </Field>
            <Field id={`fusion-slice-end-${i}`} label={t('merge.sliceEnd')}>
              <Input
                id={`fusion-slice-end-${i}`}
                inputMode="numeric"
                value={s.end}
                onChange={(e) => update(i, { end: e.target.value })}
              />
            </Field>
            <Button
              type="button"
              variant="ghost"
              icon
              aria-label={t('merge.removeSlice', { index: i + 1 })}
              onClick={() =>
                set(
                  'slices',
                  form.slices.filter((_, j) => j !== i),
                )
              }
            >
              <Trash2 aria-hidden />
            </Button>
          </div>
          <FieldError>{err(`slice:${i}`)}</FieldError>
        </div>
      ))}
      <div>
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={() =>
            set('slices', [...form.slices, { model: inputs[0] ?? '', start: '0', end: '' }])
          }
        >
          <Plus aria-hidden />
          {t('merge.addSlice')}
        </Button>
      </div>
      <Field id="fusion-nonlayer" label={t('merge.nonLayerFrom')} error={err('nonLayerFrom')}>
        <Select
          value={form.nonLayerFrom || inputs[0]}
          onValueChange={(v) => set('nonLayerFrom', v)}
        >
          <SelectTrigger id="fusion-nonlayer" className="w-full md:w-1/2">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {inputs.map((m) => (
              <SelectItem key={m} value={m}>
                {m}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </Field>
    </div>
  );
}
