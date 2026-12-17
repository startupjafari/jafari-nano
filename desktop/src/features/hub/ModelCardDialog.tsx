import { useMemo, useState } from 'react';
import { Download, KeyRound, Server } from 'lucide-react';
import { toast } from 'sonner';

import { NanoApiError } from '../../api/errors';
import { withLicenseConfirmation } from '../../api/license';
import type {
  Combined,
  Components,
  EnqueueDownloadBody,
  HardwareReportV1,
  HubFileKind,
  HubModelResponse,
  HubVariant,
  Identified,
  ParamCount,
  PlanBody,
} from '../../api/platform';
import { useUi } from '../../app/ui-store';
import {
  LicenseForbidden,
  LicenseVerdictBadge,
  VerdictDetails,
  useLicenseConfirmation,
} from '../../components/License';
import { ServerPath, ServerPathField } from '../../components/ServerPath';
import { useApiErrorToast } from '../../components/errors';
import { QueryView } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi, type ApiState } from '../../hooks/useApi';
import { bytes, isoTime, num } from '../../lib/format';
import { volumeFor } from '../../lib/volumes';
import { useT } from '../../shared/lib/i18n';
import { Alert, AlertDescription } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Checkbox } from '../../shared/ui/checkbox';
import { Input } from '../../shared/ui/input';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { Label } from '../../shared/ui/label';
import { Modal } from '../../shared/ui/modal';
import { SectionPanel } from '../../shared/ui/section-panel';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '../../shared/ui/select';
import { Skeleton } from '../../shared/ui/skeleton';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
  TableSkeletonRows,
  TableText,
} from '../../shared/ui/table';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '../../shared/ui/tabs';
import type { HubT } from './HubView';
import { hubMessages } from './messages';

/** `134515008` → `134,5 млн` / `134.5 M`. */
export function paramsText(t: HubT, n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return '—';
  if (n >= 1e9) return t('params.b', { value: num(n / 1e9, 1) });
  if (n >= 1e6) return t('params.m', { value: num(n / 1e6, 1) });
  if (n >= 1e3) return t('params.k', { value: num(n / 1e3, 1) });
  return num(n);
}

export type RoughFit = 'likely' | 'tight' | 'no' | 'unknown';

/**
 * A ROUGH fit of weights in the server RAM, for the Hub only (the daemon's recommendation
 * needs a registered model): within 80 % of the available RAM — likely; within the effective
 * RAM — tight; above — no. No KV cache, no context, no runtime overhead.
 */
export function roughFit(
  weightBytes: number | null | undefined,
  availableBytes: number | null | undefined,
  effectiveBytes: number | null | undefined,
): RoughFit {
  const avail = availableBytes ?? effectiveBytes;
  if (!weightBytes || !avail) return 'unknown';
  if (weightBytes <= avail * 0.8) return 'likely';
  if (weightBytes <= (effectiveBytes ?? avail)) return 'tight';
  return 'no';
}

const FIT_TONE = {
  likely: 'success',
  tight: 'warning',
  no: 'destructive',
  unknown: 'secondary',
} as const;

/** Default components of a plan (nano-hub `Components::default`). */
const DEFAULT_COMPONENTS: Required<Components> = {
  config: true,
  generation_config: true,
  tokenizer: true,
  license: true,
  readme: false,
  projector: false,
};

/** The variant a download starts with: the only one, else a complete GGUF Q4_K_M, else the first complete. */
export function defaultVariant(variants: readonly HubVariant[]): string {
  if (variants.length === 0) return 'none';
  if (variants.length === 1) return variants[0]!.id;
  const complete = variants.filter((v) => v.complete);
  return (
    complete.find((v) => v.format === 'gguf' && /Q4_K_M/i.test(v.quantization ?? ''))?.id ??
    complete[0]?.id ??
    variants[0]!.id
  );
}

function kindText(t: HubT, k: HubFileKind): string {
  if (typeof k === 'object') return t('kind.weights', { format: k.weights });
  return t(`kind.${k}`);
}

function identText(t: HubT, i: Identified): string {
  const id = i.identification;
  if (id.kind === 'known') return t('ident.known', { confidence: t(`confidence.${i.confidence}`) });
  if (id.kind === 'ambiguous')
    return t('ident.ambiguous', { candidates: id.candidates.join(', ') });
  return t('ident.unknown');
}

function Params({ t, p }: { t: HubT; p: ParamCount }) {
  return (
    <span className="inline-flex flex-wrap items-center gap-2" data-param-source={p.source}>
      <span className="tabular-nums">{paramsText(t, p.value)}</span>
      {p.source === 'estimate' ? (
        <Badge variant="warning">{t('estimateBadge')}</Badge>
      ) : (
        <span className="text-xs text-muted-foreground">{t(`paramSource.${p.source}`)}</span>
      )}
    </span>
  );
}

/**
 * Карточка модели хаба: обзор (факты, лицензия, грубая оценка памяти), варианты и файлы,
 * загрузка (план → очередь Download Manager'а с проверкой лицензии).
 */
export function ModelCardDialog({
  source,
  id,
  tokenConfigured,
  onClose,
}: {
  source: string;
  id: string;
  tokenConfigured: boolean | null;
  onClose: () => void;
}) {
  const t = useT(hubMessages);
  const model = useApi((c, signal) => c.hubModel(source, id, null, { signal }), [source, id]);
  const hw = useApi((c, signal) => c.hardwareReport({}, { signal }), []);
  const [tab, setTab] = useState('overview');
  const name = model.data?.card.name ?? id;

  return (
    <Modal onClose={onClose} title={t('cardTitle', { name })} size="3xl" height="tall">
      <QueryView
        state={model}
        skeleton={
          <div className="flex flex-col gap-3">
            <Skeleton className="h-8 w-64" />
            <Skeleton className="h-64 w-full rounded-xl" />
          </div>
        }
      >
        {(m) => (
          <Tabs value={tab} onValueChange={setTab}>
            <TabsList>
              <TabsTrigger value="overview">{t('tabOverview')}</TabsTrigger>
              <TabsTrigger value="variants">{t('tabVariants')}</TabsTrigger>
              <TabsTrigger value="download">{t('tabDownload')}</TabsTrigger>
            </TabsList>
            <TabsContent value="overview">
              <Overview m={m} hw={hw} tokenConfigured={tokenConfigured} />
            </TabsContent>
            <TabsContent value="variants">
              <Variants m={m} />
            </TabsContent>
            <TabsContent value="download">
              <DownloadPanel
                m={m}
                source={source}
                hw={hw.data}
                tokenConfigured={tokenConfigured}
                onDone={onClose}
              />
            </TabsContent>
          </Tabs>
        )}
      </QueryView>
    </Modal>
  );
}

function Overview({
  m,
  hw,
  tokenConfigured,
}: {
  m: HubModelResponse;
  hw: ApiState<HardwareReportV1>;
  tokenConfigured: boolean | null;
}) {
  const t = useT(hubMessages);
  const c = m.card;
  const pending = c.runnable_by.length > 0 && !c.runnable_by.includes('llama_cpp');
  return (
    <div className="flex flex-col gap-4" data-hub-card={c.id}>
      {c.description && <p className="text-sm text-muted-foreground">{c.description}</p>}
      {c.requires_auth && (
        <Alert variant="warning">
          <KeyRound aria-hidden />
          <AlertDescription>
            {t('authNeeded')} {tokenConfigured === false ? t('tokenMissing') : null}
          </AlertDescription>
        </Alert>
      )}
      <div className="grid gap-4 lg:grid-cols-2">
        <KeyValueList
          items={[
            [t('author2'), c.author],
            [
              t('revision'),
              <span key="rev" className="flex flex-col">
                <code className="font-mono text-xs">{c.revision}</code>
                {c.sha && (
                  <span className="font-mono text-xs text-muted-foreground">
                    {t('resolved', { sha: c.sha.slice(0, 12) })}
                  </span>
                )}
              </span>,
            ],
            [
              t('architecture'),
              c.architecture || c.model_type
                ? [c.architecture, c.model_type].filter(Boolean).join(' · ')
                : null,
            ],
            [t('params'), <Params key="p" t={t} p={c.params} />],
            ...(c.active_params
              ? ([[t('activeParams'), <Params key="a" t={t} p={c.active_params} />]] as const)
              : []),
            [t('formats'), c.formats.join(', ') || null],
            [t('repoBytes'), c.repo_bytes !== null ? bytes(c.repo_bytes) : t('sizeUnknown')],
            [
              t('context'),
              c.context_length ? t('contextTokens', { value: num(c.context_length) }) : null,
            ],
            [t('languages'), c.languages.join(', ') || null],
            [t('task2'), c.task],
            [t('baseModels'), c.base_models.join(', ') || null],
            [t('access'), `${t(`gate.${c.gate}`)}${c.private ? ` · ${t('private')}` : ''}`],
            [t('colUpdated'), c.updated ? isoTime(c.updated) : null],
          ]}
        />
        <div className="flex flex-col gap-4">
          <SectionPanel title={t('license')} subtitle={t('licenseLocal')}>
            <div className="flex flex-col gap-3">
              <div className="flex flex-wrap items-center gap-2 text-sm">
                <span className="font-medium">{m.license.name}</span>
                <LicenseVerdictBadge verdict={m.license.local_use} />
              </div>
              <p className="text-xs text-muted-foreground">
                {identText(t, m.license.identification)}
                {c.license ? (
                  <>
                    {' · '}
                    <code className="font-mono">{c.license}</code>
                  </>
                ) : null}
              </p>
              <VerdictDetails verdict={m.license.local_use} />
            </div>
          </SectionPanel>
          <FitPanel m={m} hw={hw} />
        </div>
      </div>
      <KeyValueList
        items={[
          [
            t('capabilities'),
            c.capabilities.length > 0 ? (
              <span key="caps" className="flex flex-wrap gap-1">
                {c.capabilities.map((x) => (
                  <Badge key={x} variant="secondary">
                    {t(`cap.${x}`)}
                  </Badge>
                ))}
              </span>
            ) : null,
          ],
          [
            t('runnable'),
            c.runnable_by.length > 0 ? (
              <span key="run" className="flex flex-wrap items-center gap-1">
                {c.runnable_by.map((r) => (
                  <Badge key={r} variant={r === 'nano_runtime' ? 'warning' : 'success'}>
                    {t(`runner.${r}`)}
                    {r === 'nano_runtime' ? ` · ${t('runtimePending')}` : ''}
                  </Badge>
                ))}
                {pending && (
                  <span className="text-xs text-muted-foreground">{t('runtimePending')}</span>
                )}
              </span>
            ) : (
              t('notRunnable')
            ),
          ],
          [t('optimizable'), c.optimizable ? t('optimizableYes') : t('optimizableNo')],
          [
            t('mergeable'),
            c.merge_family ? t('mergeFamily', { family: c.merge_family }) : t('mergeNo'),
          ],
        ]}
      />
    </div>
  );
}

function FitPanel({ m, hw }: { m: HubModelResponse; hw: ApiState<HardwareReportV1> }) {
  const t = useT(hubMessages);
  const mem = hw.data?.memory;
  return (
    <SectionPanel title={t('fitTitle')} subtitle={t('fitSubtitle')}>
      {hw.error && !hw.data ? (
        <p className="text-sm text-muted-foreground">{t('fitUnavailable')}</p>
      ) : !mem ? (
        <div role="status" aria-label={t('loading')} className="flex flex-col gap-2">
          <Skeleton className="h-4 w-2/3" />
          <Skeleton className="h-4 w-full" />
        </div>
      ) : (
        <div className="flex flex-col gap-2 text-sm">
          <p className="text-xs text-muted-foreground">
            {t('fitRam', {
              available: bytes(mem.available_bytes),
              effective: bytes(mem.effective_bytes ?? mem.total_bytes),
            })}
          </p>
          {m.card.variants.length === 0 ? (
            <p className="text-muted-foreground">{t('noVariants')}</p>
          ) : (
            <ul className="flex flex-col gap-1">
              {m.card.variants.map((v) => {
                const fit = roughFit(v.total_bytes, mem.available_bytes, mem.effective_bytes);
                return (
                  <li key={v.id} className="flex items-center gap-2" data-fit={fit}>
                    <code className="min-w-0 flex-1 truncate font-mono text-xs">{v.id}</code>
                    <span className="text-xs text-muted-foreground tabular-nums">
                      {bytes(v.total_bytes)}
                    </span>
                    <Badge variant={FIT_TONE[fit]}>
                      {fit === 'likely'
                        ? t('fitLikely')
                        : fit === 'tight'
                          ? t('fitTight')
                          : fit === 'no'
                            ? t('fitNo')
                            : t('fitUnknown')}
                    </Badge>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}
    </SectionPanel>
  );
}

const VARIANT_COLS = ['auto', '7rem', '9rem', '11rem', '7rem', '11rem'] as const;
const FILE_COLS = ['auto', '7rem', '12rem'] as const;

function Variants({ m }: { m: HubModelResponse }) {
  const t = useT(hubMessages);
  const variants = m.card.variants;
  const files = m.details.files;
  return (
    <div className="flex flex-col gap-4">
      <SectionPanel title={t('variants')} subtitle={t('variantsSubtitle')} bodyClassName="p-0">
        {variants.length === 0 ? (
          <p className="px-4 py-3 text-sm text-muted-foreground">{t('noVariants')}</p>
        ) : (
          <Table fixed cols={VARIANT_COLS}>
            <TableHeader>
              <TableRow>
                <TableHead className="truncate">{t('colVariant')}</TableHead>
                <TableHead className="truncate">{t('format')}</TableHead>
                <TableHead className="truncate">{t('colQuant')}</TableHead>
                <TableHead numeric className="truncate">
                  {t('colBits')}
                </TableHead>
                <TableHead numeric className="truncate">
                  {t('colSize')}
                </TableHead>
                <TableHead className="truncate">{t('colState')}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {variants.map((v) => (
                <TableRow key={v.id}>
                  <TableCell>
                    <TableText value={v.id} className="font-mono text-xs" />
                  </TableCell>
                  <TableCell>{v.format}</TableCell>
                  <TableCell>
                    <TableText value={v.quantization} />
                  </TableCell>
                  <TableCell className="text-right tabular-nums">
                    {num(v.nominal_bits)} / {num(v.bits_per_weight, 2)}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{bytes(v.total_bytes)}</TableCell>
                  <TableCell>
                    <span className="flex flex-wrap gap-1">
                      <Badge variant={v.complete ? 'success' : 'warning'}>
                        {v.complete ? t('complete') : t('incomplete')}
                      </Badge>
                      {v.float_weights && <Badge variant="info">{t('floatWeights')}</Badge>}
                    </span>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </SectionPanel>
      <SectionPanel
        title={t('files')}
        subtitle={t('filesSubtitle', { count: files.length })}
        bodyClassName="p-0"
      >
        <Table fixed cols={FILE_COLS}>
          <TableHeader>
            <TableRow>
              <TableHead className="truncate">{t('colPath')}</TableHead>
              <TableHead numeric className="truncate">
                {t('colSize')}
              </TableHead>
              <TableHead className="truncate">{t('colSha')}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {files.map((f) => (
              <TableRow key={f.path}>
                <TableCell>
                  <TableText value={f.path} className="font-mono text-xs" />
                </TableCell>
                <TableCell className="text-right tabular-nums">{bytes(f.size)}</TableCell>
                <TableCell>
                  <TableText value={f.sha256} className="font-mono text-xs" />
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </SectionPanel>
    </div>
  );
}

/** `a, b ,, c` → `['a', 'b', 'c']`. */
function globs(s: string): string[] {
  return s
    .split(',')
    .map((x) => x.trim())
    .filter(Boolean);
}

/** The default registry id the daemon picks: the last repository segment, lower-cased. */
function defaultName(id: string): string {
  const last = id.split(/[/\\]/).filter(Boolean).pop() ?? id;
  return last.replace(/\.(gguf|jng)$/i, '').toLowerCase();
}

function DownloadPanel({
  m,
  source,
  hw,
  tokenConfigured,
  onDone,
}: {
  m: HubModelResponse;
  source: string;
  hw: HardwareReportV1 | undefined;
  tokenConfigured: boolean | null;
  onDone: () => void;
}) {
  const t = useT(hubMessages);
  const client = useConnection((s) => s.client);
  const go = useUi((s) => s.go);
  const lic = useLicenseConfirmation();
  const { show } = useApiErrorToast('hub-download');
  const [variant, setVariant] = useState(() => defaultVariant(m.card.variants));
  const [components, setComponents] = useState<Required<Components>>(DEFAULT_COMPONENTS);
  const [include, setInclude] = useState('');
  const [exclude, setExclude] = useState('');
  const [name, setName] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [destination, setDestination] = useState('');
  const [commercial, setCommercial] = useState(false);
  const [busy, setBusy] = useState(false);
  const [forbidden, setForbidden] = useState<Combined | null>(null);

  const planBody: PlanBody = useMemo(
    () => ({
      source: source as PlanBody['source'],
      id: m.card.id,
      revision: m.card.sha ?? m.card.revision,
      variant: variant === 'none' ? null : variant,
      components,
      ...(globs(include).length ? { include: globs(include) } : {}),
      ...(globs(exclude).length ? { exclude: globs(exclude) } : {}),
    }),
    [source, m.card.id, m.card.sha, m.card.revision, variant, components, include, exclude],
  );
  const plan = useApi((c, signal) => c.hubPlan(planBody, { signal }), [JSON.stringify(planBody)], {
    enabled: source !== 'local',
  });

  if (source === 'local') {
    return (
      <Alert variant="info">
        <Server aria-hidden />
        <AlertDescription>{t('localNoDownload')}</AlertDescription>
      </Alert>
    );
  }

  const dest = destination.trim();
  const volume = dest && hw ? volumeFor(dest, hw.storage) : null;
  const shownName = name.trim() || defaultName(m.card.id);

  async function enqueue(e: React.FormEvent) {
    e.preventDefault();
    if (!client) return;
    setBusy(true);
    setForbidden(null);
    const body: EnqueueDownloadBody = {
      ...planBody,
      name: name.trim() || null,
      display_name: displayName.trim() || null,
      destination: dest || null,
      commercial,
    };
    try {
      const d = await withLicenseConfirmation(
        (accept) => client.enqueueDownload({ ...body, accept_license: accept }),
        lic.confirm,
      );
      if (d) {
        toast.success(t('queued', { name: d.name }), {
          action: { label: t('goDownloads'), onClick: () => go('downloads') },
        });
        onDone();
      }
    } catch (err) {
      if (err instanceof NanoApiError && err.licenseForbidden && err.license) {
        setForbidden(err.license);
      } else {
        show(err);
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="flex flex-col gap-4" onSubmit={(e) => void enqueue(e)} data-hub-download="">
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="flex flex-col gap-4">
          <div className="flex flex-col gap-2">
            <Label htmlFor="hub-variant">{t('variant')}</Label>
            <Select value={variant} onValueChange={setVariant}>
              <SelectTrigger id="hub-variant">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {m.card.variants.map((v) => (
                  <SelectItem key={v.id} value={v.id}>
                    {v.id} · {bytes(v.total_bytes)}
                  </SelectItem>
                ))}
                <SelectItem value="none">{t('variant.none')}</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <fieldset className="flex flex-col gap-2">
            <legend className="mb-2 text-sm font-medium">{t('components')}</legend>
            <div className="grid grid-cols-2 gap-2">
              {(Object.keys(DEFAULT_COMPONENTS) as (keyof Components)[]).map((k) => (
                <div key={k} className="flex items-center gap-2">
                  <Checkbox
                    id={`hub-comp-${k}`}
                    checked={components[k]}
                    onCheckedChange={(v) => setComponents((c) => ({ ...c, [k]: v === true }))}
                  />
                  <Label htmlFor={`hub-comp-${k}`} className="font-normal">
                    {t(`comp.${k}`)}
                  </Label>
                </div>
              ))}
            </div>
          </fieldset>
          <details className="text-sm">
            <summary className="cursor-default rounded-lg text-muted-foreground outline-none focus-visible:ring-4 focus-visible:ring-ring/20">
              {t('globs')}
            </summary>
            <div className="mt-3 grid gap-4 md:grid-cols-2">
              <div className="flex flex-col gap-2">
                <Label htmlFor="hub-include">{t('include')}</Label>
                <Input
                  id="hub-include"
                  className="font-mono"
                  placeholder="*.md"
                  value={include}
                  onChange={(e) => setInclude(e.target.value)}
                />
              </div>
              <div className="flex flex-col gap-2">
                <Label htmlFor="hub-exclude">{t('exclude')}</Label>
                <Input
                  id="hub-exclude"
                  className="font-mono"
                  placeholder="*.onnx"
                  value={exclude}
                  onChange={(e) => setExclude(e.target.value)}
                />
              </div>
            </div>
          </details>
        </div>
        <div className="flex flex-col gap-4">
          <div className="flex flex-col gap-2">
            <Label htmlFor="hub-name">{t('name')}</Label>
            <Input
              id="hub-name"
              className="font-mono"
              spellCheck={false}
              placeholder={defaultName(m.card.id)}
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
            <p className="text-xs text-muted-foreground">{t('nameHint')}</p>
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="hub-display">{t('displayName')}</Label>
            <Input
              id="hub-display"
              placeholder={m.card.name}
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
            />
          </div>
          <ServerPathField
            id="hub-dest"
            label={t('destination')}
            value={destination}
            onChange={setDestination}
            placeholder={plan.data?.destination}
            hint={
              <>
                {t('destinationHint', { dir: plan.data?.destination ?? '…' })}{' '}
                {dest
                  ? volume
                    ? t('destVolume', { mount: volume.mount_point, free: bytes(volume.free_bytes) })
                    : hw
                      ? t('destNoVolume')
                      : null
                  : null}
              </>
            }
          />
          <div className="flex items-center gap-2">
            <Checkbox
              id="hub-commercial"
              checked={commercial}
              onCheckedChange={(v) => setCommercial(v === true)}
            />
            <Label htmlFor="hub-commercial" className="font-normal">
              {t('commercial')}
            </Label>
            <span className="text-xs text-muted-foreground">{t('commercialHint')}</span>
          </div>
        </div>
      </div>

      <SectionPanel title={t('planTitle')} subtitle={t('planSubtitle')} bodyClassName="p-0">
        <QueryView
          state={plan}
          skeleton={
            <Table fixed cols={['auto', '10rem', '7rem']}>
              <TableBody>
                <TableSkeletonRows columns={3} rows={3} />
              </TableBody>
            </Table>
          }
        >
          {(p) => (
            <div className="flex flex-col" data-plan="">
              <Table fixed cols={['auto', '10rem', '7rem']}>
                <TableHeader>
                  <TableRow>
                    <TableHead className="truncate">{t('colPath')}</TableHead>
                    <TableHead className="truncate">{t('format')}</TableHead>
                    <TableHead numeric className="truncate">
                      {t('colSize')}
                    </TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {p.plan.files.map((f) => (
                    <TableRow key={f.path}>
                      <TableCell>
                        <TableText value={f.path} className="font-mono text-xs" />
                      </TableCell>
                      <TableCell>{kindText(t, f.kind)}</TableCell>
                      <TableCell className="text-right tabular-nums">{bytes(f.size)}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
              <div className="flex flex-col gap-1 px-4 py-3 text-sm">
                <p className="font-medium tabular-nums" data-plan-total="">
                  {t('planTotal', { size: bytes(p.plan.total_bytes) })}
                </p>
                {p.plan.unknown_sizes > 0 && (
                  <p className="text-xs text-warning">
                    {t('planUnknown', { count: p.plan.unknown_sizes })}
                  </p>
                )}
                {p.plan.requires_auth && (
                  <p className="text-xs text-warning">
                    {t('planAuth')} {tokenConfigured === false ? t('tokenMissing') : null}
                  </p>
                )}
                <p className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                  {t('defaultDest')}: <ServerPath path={p.destination} />
                  {p.free_bytes !== null && (
                    <span>{t('freeSpace', { free: bytes(p.free_bytes) })}</span>
                  )}
                  {p.enough_space !== null && (
                    <Badge variant={p.enough_space ? 'success' : 'destructive'}>
                      {p.enough_space ? t('enough') : t('notEnough')}
                    </Badge>
                  )}
                </p>
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="text-muted-foreground">{p.license.name}</span>
                  <LicenseVerdictBadge verdict={p.license.local_use} />
                </div>
              </div>
            </div>
          )}
        </QueryView>
      </SectionPanel>

      {forbidden && <LicenseForbidden license={forbidden} />}

      <div className="flex items-center justify-between gap-2">
        <span className="min-w-0 truncate font-mono text-xs text-muted-foreground">
          {shownName}
        </span>
        <Button type="submit" loading={busy}>
          <Download aria-hidden />
          {t('downloadOnServer')}
        </Button>
      </div>
      {lic.dialog}
    </form>
  );
}
