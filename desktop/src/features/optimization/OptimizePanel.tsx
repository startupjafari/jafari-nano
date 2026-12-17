import { useMemo, useState } from 'react';
import { Circle, CircleCheck, CircleX, Gauge, Layers, Loader2 } from 'lucide-react';
import { toast } from 'sonner';

import { NanoApiError } from '../../api/errors';
import { withLicenseConfirmation } from '../../api/license';
import {
  OPTIMIZE_STAGES,
  type Combined,
  type GenomeOptimizeResult,
  type LicenseOperation,
  type OptimizeEmbeddings,
  type OptimizeProfile,
} from '../../api/platform';
import { isFinalJob, type Job, type ModelStatus } from '../../api/types';
import { JobCard, useJobRunner } from '../../components/JobCard';
import {
  LicenseForbidden,
  licenseOperationLabel,
  useLicenseConfirmation,
} from '../../components/License';
import { componentMessages } from '../../components/messages';
import { ServerPathField } from '../../components/ServerPath';
import { useApiErrorToast } from '../../components/errors';
import { ErrorState, LoadingBlock } from '../../components/states';
import { useJobErrorToast } from '../../components/useJobErrorToast';
import { useConnection } from '../../daemon/store';
import type { ApiState } from '../../hooks/useApi';
import { num, percent } from '../../lib/format';
import { useT, type Translate } from '../../shared/lib/i18n';
import { cn } from '../../shared/lib/utils';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Checkbox } from '../../shared/ui/checkbox';
import { EmptyState } from '../../shared/ui/empty-state';
import { FieldError } from '../../shared/ui/field-error';
import { Input } from '../../shared/ui/input';
import { Label } from '../../shared/ui/label';
import { Progress } from '../../shared/ui/progress';
import { SectionPanel } from '../../shared/ui/section-panel';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '../../shared/ui/select';
import { optimizationMessages } from './messages';
import {
  DEFAULT_CALIBRATION,
  DEFAULT_CUSTOM,
  DEFAULT_EVALUATION,
  EMBEDDINGS,
  PROFILES,
  PROFILE_TARGETS,
  TARGET_BITS_MAX,
  TARGET_BITS_MIN,
  TOKENS_DEFAULT,
  TOKENS_MAX,
  TOKENS_MIN,
  optimizeBody,
  suggestOptimizeName,
  validateOptimize,
  type CustomForm,
  type OptimizeError,
  type OptimizeForm,
} from './optimize';
import { OptimizeResult } from './OptimizeResult';

type T = Translate<typeof optimizationMessages.ru>;

/** The license operations the daemon checks before an optimization. */
const OPTIMIZE_OPERATIONS: LicenseOperation[] = ['quantize', 'modify_weights', 'create_derivative'];

function isSafetensors(m: ModelStatus): boolean {
  return String(m.record.spec.format).toLowerCase() === 'safetensors';
}

/**
 * Multi-stage optimization (`genome_optimize` job, nano-pipeline): a registered safetensors
 * model, a profile (or custom targets), calibration / held-out evaluation texts on the
 * server; the job reports its stage, the Quality Guard decides whether the result is kept and
 * registered. The result carries the full report (§27).
 */
export function OptimizePanel({ models }: { models: ApiState<ModelStatus[]> }) {
  const t = useT(optimizationMessages);
  const tc = useT(componentMessages);
  const client = useConnection((s) => s.client);
  const { show } = useApiErrorToast('genome-optimize');
  const license = useLicenseConfirmation();
  const [model, setModel] = useState('');
  const [profile, setProfile] = useState<OptimizeProfile>('maximum-performance');
  const [custom, setCustom] = useState<CustomForm>(DEFAULT_CUSTOM);
  const [calibration, setCalibration] = useState('');
  const [evaluation, setEvaluation] = useState('');
  const [calibrationTokens, setCalibrationTokens] = useState('');
  const [evaluationTokens, setEvaluationTokens] = useState('');
  const [name, setName] = useState('');
  const [nameTouched, setNameTouched] = useState(false);
  const [displayName, setDisplayName] = useState('');
  const [destination, setDestination] = useState('');
  const [commercial, setCommercial] = useState(false);
  const [submitted, setSubmitted] = useState(false);
  const [starting, setStarting] = useState(false);
  const [forbidden, setForbidden] = useState<Combined | null>(null);
  const [result, setResult] = useState<GenomeOptimizeResult | null>(null);
  const runner = useJobRunner((job) => {
    models.refetch();
    if (job.state === 'succeeded' && job.result) {
      const r = job.result as GenomeOptimizeResult;
      setResult(r);
      if (r.passed) toast.success(t('opt.donePassed'));
      else toast.warning(t('opt.doneFailed'));
    }
  });
  useJobErrorToast('genome-optimize-job', runner.error);

  const sources = useMemo(() => (models.data ?? []).filter(isSafetensors), [models.data]);
  const src = model || sources[0]?.record.spec.id || '';
  const effectiveName = nameTouched ? name : src ? suggestOptimizeName(src, profile) : '';
  const form: OptimizeForm = {
    model: src,
    profile,
    custom,
    calibration,
    evaluation,
    calibrationTokens,
    evaluationTokens,
    name: effectiveName,
    displayName,
    destination,
    commercial,
  };
  const errors = validateOptimize(form);
  const bad = (k: OptimizeError) => submitted && errors.has(k);
  const err = (k: OptimizeError, text: string) => (bad(k) ? text : null);
  const busy = starting || runner.active;

  async function submit() {
    setSubmitted(true);
    if (errors.size > 0 || !client || busy) return;
    setForbidden(null);
    setResult(null);
    setStarting(true);
    const body = optimizeBody(form);
    try {
      const job = await withLicenseConfirmation(
        (accept) => client.genomeOptimize({ ...body, accept_license: accept }),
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

  const setC = (patch: Partial<CustomForm>) => setCustom((c) => ({ ...c, ...patch }));
  const sameTexts = err('sameTexts', t('opt.sameTexts'));

  return (
    <SectionPanel
      title={t('opt.title')}
      subtitle={t('opt.subtitle')}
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
          description={t('opt.noSourcesBody')}
        />
      ) : (
        <form
          className="flex flex-col gap-6"
          noValidate
          data-optimize-form=""
          onSubmit={(e) => {
            e.preventDefault();
            void submit();
          }}
        >
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="flex flex-col gap-2">
              <Label htmlFor="op-source">{t('opt.source')}</Label>
              <Select value={src} onValueChange={setModel}>
                <SelectTrigger id="op-source" aria-invalid={bad('model') ? true : undefined}>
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
              <FieldError>{err('model', t('convert.sourceRequired'))}</FieldError>
            </div>
            <div className="flex flex-col gap-2">
              <Label htmlFor="op-profile">{t('opt.profile')}</Label>
              <Select value={profile} onValueChange={(v) => setProfile(v as OptimizeProfile)}>
                <SelectTrigger id="op-profile">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {PROFILES.map((p) => (
                    <SelectItem key={p} value={p}>
                      {t(`profile.${p}`)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>

          <ProfileCard profile={profile} t={t} tc={tc} />

          {profile === 'custom' && (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-3" data-custom="">
              <TextField
                id="op-bits"
                label={t('opt.targetBits')}
                hint={t('opt.targetBitsHint', { min: TARGET_BITS_MIN, max: TARGET_BITS_MAX })}
                value={custom.targetBits}
                onChange={(targetBits) => setC({ targetBits })}
                error={err(
                  'targetBits',
                  t('opt.targetBitsError', { min: TARGET_BITS_MIN, max: TARGET_BITS_MAX }),
                )}
              />
              <TextField
                id="op-kl"
                label={t('opt.maxKl')}
                hint={t('opt.maxKlHint')}
                value={custom.maxKl}
                onChange={(maxKl) => setC({ maxKl })}
                error={err('maxKl', t('opt.maxKlError'))}
              />
              <TextField
                id="op-ppl"
                label={t('opt.maxPpl')}
                hint={t('opt.maxPplHint')}
                value={custom.maxPplRatio}
                onChange={(maxPplRatio) => setC({ maxPplRatio })}
                error={err('maxPplRatio', t('opt.maxPplError'))}
              />
              <TextField
                id="op-top1"
                label={t('opt.minTop1')}
                hint={t('opt.minTop1Hint')}
                value={custom.minTop1}
                onChange={(minTop1) => setC({ minTop1 })}
                error={err('minTop1', t('opt.minTop1Error'))}
              />
              <div className="flex flex-col gap-2">
                <Label htmlFor="op-emb">{t('opt.embeddings')}</Label>
                <Select
                  value={custom.embeddings}
                  onValueChange={(v) => setC({ embeddings: v as OptimizeEmbeddings })}
                >
                  <SelectTrigger id="op-emb">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {EMBEDDINGS.map((e) => (
                      <SelectItem key={e} value={e}>
                        {t(`emb.${e}`)}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <p className="text-xs text-muted-foreground">{t('opt.embeddingsHint')}</p>
              </div>
              <div className="flex flex-col gap-2">
                <span className="text-sm font-medium">{t('opt.encodings')}</span>
                <div className="flex h-10 items-center gap-2">
                  <Checkbox
                    id="op-native"
                    checked={custom.nativeOnly}
                    onCheckedChange={(v) => setC({ nativeOnly: v === true })}
                  />
                  <Label htmlFor="op-native">{t('opt.nativeOnly')}</Label>
                </div>
                <p className="text-xs text-muted-foreground">{t('opt.nativeOnlyHint')}</p>
              </div>
            </div>
          )}

          <div className="flex flex-col gap-4">
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <ServerPathField
                id="op-calibration"
                label={t('opt.calibration')}
                value={calibration}
                onChange={setCalibration}
                placeholder={t('opt.defaultText')}
                error={err('calibration', t('convert.destAbsolute')) ?? sameTexts}
                hint={t('opt.calibrationHint', { path: DEFAULT_CALIBRATION })}
              />
              <ServerPathField
                id="op-evaluation"
                label={t('opt.evaluation')}
                value={evaluation}
                onChange={setEvaluation}
                placeholder={t('opt.defaultText')}
                error={err('evaluation', t('convert.destAbsolute')) ?? sameTexts}
                hint={t('opt.evaluationHint', { path: DEFAULT_EVALUATION })}
              />
            </div>
            <p className="text-xs text-muted-foreground">{t('opt.textsNote')}</p>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <TextField
                id="op-cal-tokens"
                label={t('opt.calibrationTokens')}
                hint={t('opt.tokensHint', {
                  min: TOKENS_MIN,
                  max: TOKENS_MAX,
                  def: TOKENS_DEFAULT,
                })}
                placeholder={String(TOKENS_DEFAULT)}
                value={calibrationTokens}
                onChange={setCalibrationTokens}
                error={err(
                  'calibrationTokens',
                  t('opt.tokensError', { min: TOKENS_MIN, max: TOKENS_MAX }),
                )}
              />
              <TextField
                id="op-eval-tokens"
                label={t('opt.evaluationTokens')}
                hint={t('opt.tokensHint', {
                  min: TOKENS_MIN,
                  max: TOKENS_MAX,
                  def: TOKENS_DEFAULT,
                })}
                placeholder={String(TOKENS_DEFAULT)}
                value={evaluationTokens}
                onChange={setEvaluationTokens}
                error={err(
                  'evaluationTokens',
                  t('opt.tokensError', { min: TOKENS_MIN, max: TOKENS_MAX }),
                )}
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="flex flex-col gap-2">
              <Label htmlFor="op-name">{t('opt.name')}</Label>
              <Input
                id="op-name"
                value={effectiveName}
                onChange={(e) => {
                  setNameTouched(true);
                  setName(e.target.value);
                }}
                spellCheck={false}
                className="font-mono"
                aria-invalid={bad('name') || bad('nameInvalid') ? true : undefined}
              />
              <FieldError>
                {err('name', t('convert.nameRequired')) ??
                  err('nameInvalid', t('convert.nameInvalid'))}
              </FieldError>
            </div>
            <div className="flex flex-col gap-2">
              <Label htmlFor="op-display">{t('opt.displayName')}</Label>
              <Input
                id="op-display"
                value={displayName}
                onChange={(e) => setDisplayName(e.target.value)}
                placeholder={t('optional')}
                aria-invalid={bad('displayName') ? true : undefined}
              />
              <FieldError>{err('displayName', t('convert.displayNameTooLong'))}</FieldError>
            </div>
          </div>
          <ServerPathField
            id="op-dest"
            label={t('opt.destination')}
            value={destination}
            onChange={setDestination}
            placeholder={t('convert.destinationPlaceholder')}
            error={err('destination', t('convert.destAbsolute'))}
            hint={t('opt.destinationHint')}
          />
          <div className="flex items-center gap-2">
            <Checkbox
              id="op-commercial"
              checked={commercial}
              onCheckedChange={(v) => setCommercial(v === true)}
            />
            <Label htmlFor="op-commercial">{t('opt.commercial')}</Label>
          </div>

          {forbidden && <LicenseForbidden license={forbidden} />}

          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-xs text-muted-foreground">{t('opt.adminNote')}</p>
            <Button type="submit" loading={starting} disabled={busy}>
              <Gauge aria-hidden />
              {t('opt.submit')}
            </Button>
          </div>
        </form>
      )}
      {runner.job && (
        <div className="flex flex-col gap-3">
          <JobCard job={runner.job} onCancel={() => void runner.cancel()} />
          <StageList job={runner.job} />
          {runner.job.state === 'cancelled' && (
            <p className="text-xs text-muted-foreground">{t('opt.cancelledNote')}</p>
          )}
        </div>
      )}
      {result && <OptimizeResult result={result} />}
      {license.dialog}
    </SectionPanel>
  );
}

/** The chosen profile: its targets (nano-pipeline.md §2), what it means, license operations. */
function ProfileCard({
  profile,
  t,
  tc,
}: {
  profile: OptimizeProfile;
  t: T;
  tc: Translate<typeof componentMessages.ru>;
}) {
  const targets = PROFILE_TARGETS[profile];
  return (
    <div className="flex flex-col gap-2 rounded-xl border border-border p-4" data-profile={profile}>
      {targets && (
        <div className="flex flex-wrap items-center gap-2">
          <Badge variant={profile === 'lossless' ? 'success' : 'warning'}>
            {targets.bits === null
              ? t('kind.lossless')
              : t('opt.badgeBits', { bits: num(targets.bits, 2) })}
          </Badge>
          {profile === 'maximum-performance' && (
            <Badge variant="info">{t('opt.badgeNative')}</Badge>
          )}
          <Badge variant="secondary">
            {t('opt.badgeKl', { v: num(targets.thresholds.max_kl, 2) })}
          </Badge>
          <Badge variant="secondary">
            {t('opt.badgePpl', { v: num(targets.thresholds.max_ppl_ratio, 2) })}
          </Badge>
          <Badge variant="secondary">
            {t('opt.badgeTop1', { v: num(targets.thresholds.min_top1, 2) })}
          </Badge>
        </div>
      )}
      <p className="text-sm text-muted-foreground">{t(`profile.${profile}.about`)}</p>
      <p className="text-xs text-muted-foreground">
        {t('opt.licenseOps', {
          ops: OPTIMIZE_OPERATIONS.map((op) => licenseOperationLabel(tc, op)).join(', '),
        })}
      </p>
    </div>
  );
}

function TextField({
  id,
  label,
  hint,
  value,
  onChange,
  error,
  placeholder,
}: {
  id: string;
  label: string;
  hint: string;
  value: string;
  onChange: (v: string) => void;
  error: string | null;
  placeholder?: string;
}) {
  return (
    <div className="flex flex-col gap-2">
      <Label htmlFor={id}>{label}</Label>
      <Input
        id={id}
        inputMode="decimal"
        value={value}
        placeholder={placeholder}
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

type StageState = 'done' | 'current' | 'pending' | 'stopped';

/** Where each pipeline stage is, from the job's reported `stage`. */
export function stageStates(job: Job): StageState[] {
  if (job.state === 'succeeded') return OPTIMIZE_STAGES.map(() => 'done');
  const s = job.stage;
  if (!s) return OPTIMIZE_STAGES.map(() => 'pending');
  const byName = (OPTIMIZE_STAGES as readonly string[]).indexOf(s.name);
  const at = byName >= 0 ? byName : s.index;
  const final = isFinalJob(job);
  return OPTIMIZE_STAGES.map((_, i) =>
    i < at ? 'done' : i === at ? (final ? 'stopped' : 'current') : 'pending',
  );
}

/** The eleven pipeline stages: done ones checked, the current one highlighted with its share. */
function StageList({ job }: { job: Job }) {
  const t = useT(optimizationMessages);
  const states = stageStates(job);
  const fraction = job.stage?.fraction ?? null;
  return (
    <ol
      className="grid grid-cols-1 gap-2 md:grid-cols-2 xl:grid-cols-3"
      aria-label={t('opt.stages')}
      data-stages=""
    >
      {OPTIMIZE_STAGES.map((name, i) => {
        const state = states[i]!;
        const Icon =
          state === 'done'
            ? CircleCheck
            : state === 'current'
              ? Loader2
              : state === 'stopped'
                ? CircleX
                : Circle;
        return (
          <li
            key={name}
            data-stage={name}
            data-stage-state={state}
            aria-current={state === 'current' ? 'step' : undefined}
            className={cn(
              'flex flex-col gap-2 rounded-lg px-3 py-2 text-sm',
              state === 'current' && 'bg-primary/10 text-primary ring-1 ring-primary/30',
              state === 'pending' && 'text-muted-foreground',
              state === 'stopped' &&
                (job.state === 'failed'
                  ? 'bg-destructive/10 text-destructive'
                  : 'bg-muted text-muted-foreground'),
            )}
          >
            <div className="flex items-center gap-2">
              <Icon
                className={cn(
                  'size-4 shrink-0',
                  state === 'done' && 'text-success',
                  state === 'current' && 'animate-spin',
                )}
                aria-hidden
              />
              <span className="tabular-nums">{i + 1}.</span>
              <span className="min-w-0 flex-1 truncate">{t(`stage.${name}`)}</span>
              {state === 'done' && <span className="sr-only">{t('opt.stageDone')}</span>}
              {state === 'current' && fraction !== null && (
                <span className="text-xs tabular-nums">{percent(fraction)}</span>
              )}
            </div>
            {state === 'current' && fraction !== null && (
              <Progress
                value={Math.round(fraction * 100)}
                aria-label={t(`stage.${name}`)}
                className="h-1"
              />
            )}
          </li>
        );
      })}
    </ol>
  );
}
