import { useMemo, useState } from 'react';
import { FileSearch, Layers, ShieldCheck, Sparkles, Wand2 } from 'lucide-react';
import { toast } from 'sonner';

import { NanoApiError } from '../../api/errors';
import type { Combined, GenomeVerifyResult, ModelRecordWire } from '../../api/platform';
import { withLicenseConfirmation } from '../../api/license';
import type { ModelStatus } from '../../api/types';
import { JobCard, useJobRunner } from '../../components/JobCard';
import {
  LicenseForbidden,
  licenseOperationLabel,
  useLicenseConfirmation,
} from '../../components/License';
import { componentMessages } from '../../components/messages';
import { Page } from '../../components/Page';
import { ServerPath, ServerPathField } from '../../components/ServerPath';
import { useApiErrorToast } from '../../components/errors';
import { ErrorState, LoadingBlock, QueryView } from '../../components/states';
import { useJobErrorToast } from '../../components/useJobErrorToast';
import { useConnection } from '../../daemon/store';
import { useApi, type ApiState } from '../../hooks/useApi';
import { bytes, num } from '../../lib/format';
import { useT } from '../../shared/lib/i18n';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Checkbox } from '../../shared/ui/checkbox';
import { EmptyState } from '../../shared/ui/empty-state';
import { FieldError } from '../../shared/ui/field-error';
import { Input } from '../../shared/ui/input';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { Label } from '../../shared/ui/label';
import { SectionPanel } from '../../shared/ui/section-panel';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '../../shared/ui/select';
import { GenomeReport, VerifyResult } from './GenomeReport';
import {
  BITS_MAX,
  BITS_MIN,
  DEFAULT_CODEC,
  GROUP_MAX,
  POLICIES,
  SEARCH_MAX,
  codecPolicy,
  hasParams,
  isLossy,
  isPlainName,
  licenseOperation,
  suggestName,
  validateCodec,
  type CodecForm,
  type PolicyName,
} from './codec';
import { optimizationMessages } from './messages';

/** `model2_vec` (serde) and `model2vec` (openapi) are one format; the rest as is. */
function formatOf(m: ModelStatus): string {
  const f = String(m.record.spec.format).toLowerCase();
  return f === 'model2_vec' ? 'model2vec' : f;
}

/** An absolute server path (POSIX, `C:\…`, `\\host\share`); the daemon checks allowed dirs. */
function isAbsolutePath(p: string): boolean {
  return p.startsWith('/') || /^[A-Za-z]:[\\/]/.test(p) || p.startsWith('\\\\');
}

/**
 * Jafari Nano Optimization — what the daemon really does today: convert a registered
 * safetensors model into a `.jng` set with one codec policy (`genome_convert` job), read the
 * contents of any `.jng` (`genome/inspect`) and verify a model's files (`genome_verify` job).
 * There is no multi-stage pipeline, calibration or quality guard in the API: the screen does
 * not pretend there is.
 */
export function OptimizationView() {
  const models = useApi((c, signal) => c.models({ signal }), []);
  return (
    <Page id="optimization">
      <ConvertPanel models={models} />
      <InspectPanel models={models} />
      <ComingLater />
    </Page>
  );
}

type ModelsState = ApiState<ModelStatus[]>;

function ConvertPanel({ models }: { models: ModelsState }) {
  const t = useT(optimizationMessages);
  const tc = useT(componentMessages);
  const client = useConnection((s) => s.client);
  const { show } = useApiErrorToast('genome-convert');
  const license = useLicenseConfirmation();
  const [source, setSource] = useState('');
  const [codec, setCodec] = useState<CodecForm>(DEFAULT_CODEC);
  const [name, setName] = useState('');
  const [nameTouched, setNameTouched] = useState(false);
  const [displayName, setDisplayName] = useState('');
  const [destination, setDestination] = useState('');
  const [commercial, setCommercial] = useState(false);
  const [submitted, setSubmitted] = useState(false);
  const [starting, setStarting] = useState(false);
  const [forbidden, setForbidden] = useState<Combined | null>(null);
  const [result, setResult] = useState<ModelRecordWire | null>(null);
  const runner = useJobRunner((job) => {
    models.refetch();
    if (job.state === 'succeeded' && job.result) {
      setResult(job.result as ModelRecordWire);
      toast.success(t('convert.done'));
    }
  });
  useJobErrorToast('genome-convert-job', runner.error);

  const sources = useMemo(
    () => (models.data ?? []).filter((m) => formatOf(m) === 'safetensors'),
    [models.data],
  );
  const src = source || sources[0]?.record.spec.id || '';
  const effectiveName = nameTouched ? name : src ? suggestName(src, codec) : '';
  const codecErrors = validateCodec(codec);
  const errors = {
    source: !src ? t('convert.sourceRequired') : null,
    name: !effectiveName.trim()
      ? t('convert.nameRequired')
      : !isPlainName(effectiveName.trim())
        ? t('convert.nameInvalid')
        : null,
    displayName: displayName.trim().length > 200 ? t('convert.displayNameTooLong') : null,
    destination:
      destination.trim() && !isAbsolutePath(destination.trim()) ? t('convert.destAbsolute') : null,
    bits: codecErrors.bits ? t('convert.bitsError', { min: BITS_MIN, max: BITS_MAX }) : null,
    group: codecErrors.group ? t('convert.groupError', { max: GROUP_MAX }) : null,
    search: codecErrors.search ? t('convert.searchError', { max: SEARCH_MAX }) : null,
  };
  const invalid = Object.values(errors).some(Boolean);
  const err = (k: keyof typeof errors) => (submitted ? errors[k] : null);
  const busy = starting || runner.active;

  async function submit() {
    setSubmitted(true);
    if (invalid || !client || busy) return;
    setForbidden(null);
    setResult(null);
    setStarting(true);
    const body = {
      model: src,
      codec: codecPolicy(codec),
      name: effectiveName.trim(),
      display_name: displayName.trim() || null,
      destination: destination.trim() || null,
      commercial,
    };
    try {
      const job = await withLicenseConfirmation(
        (accept) => client.genomeConvert({ ...body, accept_license: accept }),
        license.confirm,
      );
      if (job) void runner.run(() => Promise.resolve(job));
    } catch (e) {
      if (e instanceof NanoApiError && e.licenseForbidden && e.license) setForbidden(e.license);
      else show(e);
    } finally {
      setStarting(false);
    }
  }

  const setPolicy = (policy: PolicyName) => setCodec((c) => ({ ...c, policy }));
  const lossy = isLossy(codec.policy);

  return (
    <SectionPanel
      title={t('convert.title')}
      subtitle={t('convert.subtitle')}
      bodyClassName="flex flex-col gap-6"
    >
      {models.error && !models.data ? (
        <ErrorState error={models.error} onRetry={models.refetch} />
      ) : !models.data ? (
        <LoadingBlock lines={6} />
      ) : sources.length === 0 ? (
        <EmptyState
          className="flex-none"
          icon={<Layers className="size-6" aria-hidden />}
          title={t('convert.noSourcesTitle')}
          description={t('convert.noSourcesBody')}
        />
      ) : (
        <form
          className="flex flex-col gap-6"
          noValidate
          onSubmit={(e) => {
            e.preventDefault();
            void submit();
          }}
        >
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="flex flex-col gap-2">
              <Label htmlFor="cv-source">{t('convert.source')}</Label>
              <Select value={src} onValueChange={setSource}>
                <SelectTrigger id="cv-source" aria-invalid={err('source') ? true : undefined}>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {sources.map((m) => (
                    <SelectItem key={m.record.spec.id} value={m.record.spec.id}>
                      {m.record.spec.display_name || m.record.spec.id}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <FieldError>{err('source')}</FieldError>
            </div>
            <div className="flex flex-col gap-2">
              <Label htmlFor="cv-policy">{t('convert.policy')}</Label>
              <Select value={codec.policy} onValueChange={(v) => setPolicy(v as PolicyName)}>
                <SelectTrigger id="cv-policy">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {POLICIES.map((p) => (
                    <SelectItem key={p} value={p}>
                      {t(`policy.${p}`)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>

          <div
            className="flex flex-col gap-2 rounded-xl border border-border p-4"
            data-policy={codec.policy}
          >
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant={lossy ? 'warning' : 'success'}>
                {lossy ? t('kind.lossy') : t('kind.lossless')}
              </Badge>
              <Badge variant="secondary">
                {t('policy.licenseOp', {
                  op: licenseOperationLabel(tc, licenseOperation(codec.policy)),
                })}
              </Badge>
            </div>
            <p className="text-sm text-muted-foreground">{t(`policy.${codec.policy}.about`)}</p>
            <p className="text-xs text-muted-foreground">{t('policy.vectors')}</p>
          </div>

          {hasParams(codec.policy) && (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
              <NumberField
                id="cv-bits"
                label={t('convert.bits')}
                hint={t('convert.bitsHint', { min: BITS_MIN, max: BITS_MAX })}
                value={codec.bits}
                onChange={(bits) => setCodec((c) => ({ ...c, bits }))}
                error={err('bits')}
              />
              <NumberField
                id="cv-group"
                label={t('convert.group')}
                hint={t('convert.groupHint', { max: GROUP_MAX })}
                value={codec.group}
                onChange={(group) => setCodec((c) => ({ ...c, group }))}
                error={err('group')}
              />
              <NumberField
                id="cv-search"
                label={t('convert.search')}
                hint={t('convert.searchHint', { max: SEARCH_MAX })}
                value={codec.search}
                onChange={(search) => setCodec((c) => ({ ...c, search }))}
                error={err('search')}
              />
              <div className="flex flex-col gap-2">
                <span className="text-sm font-medium">{t('convert.scale')}</span>
                <div className="flex h-10 items-center gap-2">
                  <Checkbox
                    id="cv-symmetric"
                    checked={codec.symmetric}
                    onCheckedChange={(v) => setCodec((c) => ({ ...c, symmetric: v === true }))}
                  />
                  <Label htmlFor="cv-symmetric">{t('convert.symmetric')}</Label>
                </div>
                <p className="text-xs text-muted-foreground">{t('convert.symmetricHint')}</p>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="flex flex-col gap-2">
              <Label htmlFor="cv-name">{t('convert.name')}</Label>
              <Input
                id="cv-name"
                value={effectiveName}
                onChange={(e) => {
                  setNameTouched(true);
                  setName(e.target.value);
                }}
                spellCheck={false}
                className="font-mono"
                aria-invalid={err('name') ? true : undefined}
              />
              <FieldError>{err('name')}</FieldError>
            </div>
            <div className="flex flex-col gap-2">
              <Label htmlFor="cv-display">{t('convert.displayName')}</Label>
              <Input
                id="cv-display"
                value={displayName}
                onChange={(e) => setDisplayName(e.target.value)}
                placeholder={t('optional')}
                aria-invalid={err('displayName') ? true : undefined}
              />
              <FieldError>{err('displayName')}</FieldError>
            </div>
          </div>
          <ServerPathField
            id="cv-dest"
            label={t('convert.destination')}
            value={destination}
            onChange={setDestination}
            placeholder={t('convert.destinationPlaceholder')}
            error={err('destination')}
            hint={t('convert.destinationHint', { name: effectiveName.trim() || '<name>' })}
          />
          <div className="flex items-center gap-2">
            <Checkbox
              id="cv-commercial"
              checked={commercial}
              onCheckedChange={(v) => setCommercial(v === true)}
            />
            <Label htmlFor="cv-commercial">{t('convert.commercial')}</Label>
          </div>

          {forbidden && <LicenseForbidden license={forbidden} />}

          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-xs text-muted-foreground">{t('convert.adminNote')}</p>
            <Button type="submit" loading={starting} disabled={busy}>
              <Wand2 aria-hidden />
              {t('convert.submit')}
            </Button>
          </div>
        </form>
      )}
      {runner.job && <JobCard job={runner.job} onCancel={() => void runner.cancel()} />}
      {runner.job && !runner.job.progress && runner.active && (
        <p className="text-xs text-muted-foreground">{t('convert.progressNote')}</p>
      )}
      {result && <ConvertResult record={result} />}
      {license.dialog}
    </SectionPanel>
  );
}

function NumberField({
  id,
  label,
  hint,
  value,
  onChange,
  error,
}: {
  id: string;
  label: string;
  hint: string;
  value: string;
  onChange: (v: string) => void;
  error: string | null;
}) {
  return (
    <div className="flex flex-col gap-2">
      <Label htmlFor={id}>{label}</Label>
      <Input
        id={id}
        inputMode="numeric"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        aria-invalid={error ? true : undefined}
        className="tabular-nums"
      />
      {error ? (
        <FieldError>{error}</FieldError>
      ) : (
        <p className="text-xs text-muted-foreground">{hint}</p>
      )}
    </div>
  );
}

/** The new model of a finished conversion and, automatically, the contents of its `.jng`. */
function ConvertResult({ record }: { record: ModelRecordWire }) {
  const t = useT(optimizationMessages);
  const id = record.spec.id;
  const inspect = useApi((c, signal) => c.genomeInspect(id, { signal }), [id]);
  return (
    <section className="flex flex-col gap-4" aria-label={t('result.title')} data-result={id}>
      <h3 className="text-base font-semibold">{t('result.title')}</h3>
      <KeyValueList
        className="grid-cols-[12rem_1fr]"
        items={[
          [
            t('result.id'),
            <code key="i" className="font-mono text-xs">
              {id}
            </code>,
          ],
          [t('result.name'), record.spec.display_name],
          [t('result.format'), String(record.spec.format).toUpperCase()],
          [t('result.path'), record.path ? <ServerPath path={record.path} /> : null],
          [t('result.size'), record.spec.size_bytes ? bytes(record.spec.size_bytes) : null],
          [t('result.params'), record.spec.parameters ? num(record.spec.parameters) : null],
          [t('result.install'), t('result.derived')],
        ]}
      />
      <p className="text-xs text-muted-foreground">{t('result.pending')}</p>
      <QueryView state={inspect} lines={8}>
        {(d) => <GenomeReport data={d} />}
      </QueryView>
    </section>
  );
}

/** Contents (`genome/inspect`, `.jng` only) and integrity (`genome_verify` job) of a model. */
function InspectPanel({ models }: { models: ModelsState }) {
  const t = useT(optimizationMessages);
  const client = useConnection((s) => s.client);
  const local = useMemo(
    () =>
      (models.data ?? []).filter(
        (m) => m.record.install !== 'endpoint' && m.record.spec.source.kind !== 'endpoint',
      ),
    [models.data],
  );
  const [picked, setPicked] = useState('');
  const [inspected, setInspected] = useState<string | null>(null);
  const [verified, setVerified] = useState<GenomeVerifyResult | null>(null);
  const firstJng = local.find((m) => formatOf(m) === 'jng')?.record.spec.id;
  const id = picked || firstJng || local[0]?.record.spec.id || '';
  const model = local.find((m) => m.record.spec.id === id);
  const jng = model ? formatOf(model) === 'jng' : false;
  const runner = useJobRunner((job) => {
    if (job.state === 'succeeded' && job.result) setVerified(job.result as GenomeVerifyResult);
  });
  useJobErrorToast('genome-verify-job', runner.error);
  const inspect = useApi((c, signal) => c.genomeInspect(inspected ?? '', { signal }), [inspected], {
    enabled: inspected !== null,
  });

  return (
    <SectionPanel
      title={t('inspect.title')}
      subtitle={t('inspect.subtitle')}
      bodyClassName="flex flex-col gap-6"
    >
      {models.error && !models.data ? (
        <ErrorState error={models.error} onRetry={models.refetch} />
      ) : !models.data ? (
        <LoadingBlock lines={3} />
      ) : local.length === 0 ? (
        <EmptyState
          className="flex-none"
          icon={<FileSearch className="size-6" aria-hidden />}
          title={t('inspect.noModelsTitle')}
          description={t('inspect.noModelsBody')}
        />
      ) : (
        <div className="flex flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <div className="flex min-w-64 flex-1 flex-col gap-2">
              <Label htmlFor="gi-model">{t('inspect.model')}</Label>
              <Select
                value={id}
                onValueChange={(v) => {
                  setPicked(v);
                  setVerified(null);
                  setInspected(null);
                }}
              >
                <SelectTrigger id="gi-model" size="md">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {local.map((m) => (
                    <SelectItem key={m.record.spec.id} value={m.record.spec.id}>
                      {m.record.spec.id} · {formatOf(m)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <Button
              size="md"
              variant="outline"
              disabled={!jng || !client}
              onClick={() => setInspected(id)}
            >
              <FileSearch aria-hidden />
              {t('inspect.run')}
            </Button>
            <Button
              size="md"
              variant="outline"
              disabled={!client || runner.active}
              loading={runner.starting}
              onClick={() => {
                setVerified(null);
                if (client) void runner.run(() => client.genomeVerify(id));
              }}
            >
              <ShieldCheck aria-hidden />
              {t('verify.run')}
            </Button>
          </div>
          <p className="text-xs text-muted-foreground">
            {jng ? t('inspect.hintJng') : t('inspect.hintOther')}
          </p>
        </div>
      )}
      {runner.job && <JobCard job={runner.job} onCancel={() => void runner.cancel()} />}
      {verified && <VerifyResult result={verified} />}
      {inspected !== null && (
        <QueryView state={inspect} lines={8}>
          {(d) => <GenomeReport data={d} />}
        </QueryView>
      )}
    </SectionPanel>
  );
}

/** The multi-stage optimization is not in the API yet: a labelled note, no controls. */
function ComingLater() {
  const t = useT(optimizationMessages);
  return (
    <div
      className="flex items-start gap-3 rounded-xl border border-dashed border-border p-4"
      data-coming-later=""
    >
      <Sparkles className="mt-0.5 size-4 shrink-0 text-muted-foreground" aria-hidden />
      <div className="flex flex-col gap-1">
        <span className="flex items-center gap-2 text-sm font-medium">
          {t('later.title')} <Badge variant="secondary">{t('later.badge')}</Badge>
        </span>
        <p className="text-xs text-muted-foreground">{t('later.body')}</p>
      </div>
    </div>
  );
}
