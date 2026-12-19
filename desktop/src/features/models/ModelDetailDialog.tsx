import { useState } from 'react';
import {
  CircleCheck,
  CircleX,
  FileQuestion,
  Files,
  GitFork,
  Scale,
  ScrollText,
  SlidersHorizontal,
  TriangleAlert,
} from 'lucide-react';

import type { LicenseEvaluation, LicenseOperation, LicenseProvenance } from '../../api/platform';
import { pairedReasons, useDescribeReason } from '../../api/reasons/describe';
import type { ModelDetail, ModelRecord, RuntimeLimits, RuntimePlan } from '../../api/types';
import { CombinedLicense, licenseOperationLabel } from '../../components/License';
import { componentMessages } from '../../components/messages';
import { ServerPath } from '../../components/ServerPath';
import { useApiErrorToast } from '../../components/errors';
import { ErrorState, LoadingBlock, QueryView } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, duration, modelStateLabel, ms, num, unixTime } from '../../lib/format';
import { useT, type Translate } from '../../shared/lib/i18n';
import { Alert, AlertDescription, AlertTitle } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Meter } from '../../shared/ui/chart';
import { Checkbox } from '../../shared/ui/checkbox';
import { CodeBlock } from '../../shared/ui/code-block';
import { EmptyState } from '../../shared/ui/empty-state';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { Label } from '../../shared/ui/label';
import { Modal } from '../../shared/ui/modal';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '../../shared/ui/select';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
  TableText,
} from '../../shared/ui/table';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '../../shared/ui/tabs';
import { RuntimePendingBadge, formatName } from './FormatBadges';
import { LicenseAcceptPanel } from './LicenseAccept';
import {
  isEndpoint,
  isRuntimePending,
  modelFormat,
  needsLicenseAcceptance,
  stateDetail,
} from './library';
import { modelsMessages } from './messages';
import { VisionPanel } from './Vision';

type T = Translate<typeof modelsMessages.ru>;

/** One label column for every list in the dialog: the values line up across sections. */
const KV_COLS = 'grid-cols-[11rem_1fr]';

function limitsItems(t: T, l: RuntimeLimits): [string, string][] {
  return [
    [t('rt.threads'), t('rt.threadsValue', { n: l.threads, batch: l.threads_batch })],
    [t('rt.context'), t('tokens', { count: l.context_tokens, n: num(l.context_tokens) })],
    [t('rt.slots'), String(l.parallel_slots)],
    [t('rt.cache'), l.cache_ram_mb ? `${num(l.cache_ram_mb)} MiB` : t('off')],
    [t('rt.gpuLayers'), l.gpu_layers === null ? t('rt.gpuAuto') : String(l.gpu_layers)],
    [t('rt.kv'), l.kv_cache_type ?? 'f16'],
    ['--no-repack', l.no_repack ? t('yes') : t('no')],
    [t('rt.ramLimit'), l.ram_limit_bytes ? bytes(l.ram_limit_bytes) : t('none')],
  ];
}

function installLabel(t: T, install: string): string {
  const key = `install.${install}` as keyof typeof modelsMessages.ru;
  return key in modelsMessages.ru ? t(key) : install;
}

export type DetailTab = 'overview' | 'files' | 'provenance' | 'license';

/**
 * Model detail: registry record and live state, compatibility, runtime settings (overview);
 * the files with their checksums; provenance (where the weights came from, what was done to
 * them, the parents of a derived model); license identification, stored decisions and a
 * check of any operation against the license, and the explicit acceptance of a license that
 * holds the model back (TD-004). `onChanged` is called after a change of the registry record
 * (an accepted license) so the list can refresh.
 */
export function ModelDetailDialog({
  id,
  onClose,
  initialTab = 'overview',
  onChanged,
}: {
  id: string;
  onClose: () => void;
  initialTab?: DetailTab;
  onChanged?: () => void;
}) {
  const t = useT(modelsMessages);
  const detail = useApi((c, signal) => c.model(id, { signal }), [id]);
  const [tab, setTab] = useState<DetailTab>(initialTab);
  const d = detail.data;
  const local = d ? !isEndpoint(d) : true;
  return (
    <Modal size="3xl" height="tall" title={id} onClose={onClose}>
      <div className="flex flex-col gap-4">
        <p className="text-sm text-muted-foreground">{t('detail.intro')}</p>
        {detail.error && !d ? (
          <ErrorState error={detail.error} onRetry={detail.refetch} />
        ) : !d ? (
          <LoadingBlock lines={9} />
        ) : (
          <Tabs value={tab} onValueChange={(v) => setTab(v as DetailTab)}>
            <TabsList aria-label={t('detail.tabs')}>
              <TabsTrigger value="overview">
                <SlidersHorizontal aria-hidden className="size-4" />
                {t('tab.overview')}
              </TabsTrigger>
              <TabsTrigger value="files" disabled={!local}>
                <Files aria-hidden className="size-4" />
                {t('tab.files')}
              </TabsTrigger>
              <TabsTrigger value="provenance">
                <GitFork aria-hidden className="size-4" />
                {t('tab.provenance')}
              </TabsTrigger>
              <TabsTrigger value="license">
                <ScrollText aria-hidden className="size-4" />
                {t('tab.license')}
              </TabsTrigger>
            </TabsList>
            <TabsContent value="overview" className="flex flex-col gap-6">
              <Overview
                d={d}
                onOpenLicense={() => setTab('license')}
                onChanged={() => {
                  detail.refetch();
                  onChanged?.();
                }}
              />
            </TabsContent>
            <TabsContent value="files">
              <FilesTab id={id} />
            </TabsContent>
            <TabsContent value="provenance">
              <ProvenanceTab id={id} />
            </TabsContent>
            <TabsContent value="license">
              <LicenseTab
                id={id}
                record={d.record}
                onAccepted={() => {
                  detail.refetch();
                  onChanged?.();
                }}
              />
            </TabsContent>
          </Tabs>
        )}
      </div>
    </Modal>
  );
}

function Overview({
  d,
  onOpenLicense,
  onChanged,
}: {
  d: ModelDetail;
  onOpenLicense: () => void;
  onChanged: () => void;
}) {
  const t = useT(modelsMessages);
  const describe = useDescribeReason();
  const sp = d.record.spec;
  const format = modelFormat(sp);
  const pending = isRuntimePending(d);
  const comp = d.compatibility ?? null;
  const error = stateDetail(d.state);
  const jng = format === 'jng';
  const genome = useApi((c, signal) => c.genomeInspect(sp.id, { signal }), [sp.id], {
    enabled: jng,
  });
  // Bits per weight when the files and the parameter count are known: an estimate from the
  // registry (container overhead, tokenizer and embeddings included), not a measurement.
  const approxBits =
    !jng && sp.size_bytes && sp.parameters ? (sp.size_bytes * 8) / sp.parameters : null;
  return (
    <>
      {needsLicenseAcceptance(d.record) && (
        <Alert variant="warning" data-license-gate="">
          <Scale aria-hidden />
          <AlertTitle>{t('lic.gate.title')}</AlertTitle>
          <AlertDescription>
            <p>{t('lic.gate.body', { id: sp.id, license: sp.license?.name ?? t('none') })}</p>
            <Button size="sm" variant="outline" className="mt-2" onClick={onOpenLicense}>
              {t('lic.gate.open')}
            </Button>
          </AlertDescription>
        </Alert>
      )}
      {pending && (
        <Alert variant="warning">
          <TriangleAlert aria-hidden />
          <AlertTitle>{t('pending.title')}</AlertTitle>
          <AlertDescription>
            <p>{t('pending.body', { format: formatName(t, format) })}</p>
          </AlertDescription>
        </Alert>
      )}
      <KeyValueList
        className={KV_COLS}
        items={[
          [
            t('field.state'),
            error ? `${modelStateLabel(d.state.state)}: ${error}` : modelStateLabel(d.state.state),
          ],
          [
            t('field.format'),
            <span key="f" className="inline-flex flex-wrap items-center gap-1">
              {formatName(t, format)}
              {pending && <RuntimePendingBadge />}
            </span>,
          ],
          [t('field.path'), d.record.path ? <ServerPath path={d.record.path} /> : null],
          [
            t('field.endpoint'),
            d.record.spec.source.url ? (
              <code className="font-mono text-xs break-all">{d.record.spec.source.url}</code>
            ) : null,
          ],
          [t('field.install'), installLabel(t, d.record.install)],
          [t('field.size'), sp.size_bytes ? bytes(sp.size_bytes) : null],
          [t('field.params'), sp.parameters ? num(sp.parameters) : null],
          [t('field.arch'), sp.architecture],
          [t('field.quant'), sp.quantization],
          [
            t('field.bits'),
            jng ? (
              genome.data ? (
                t('bits.measured', { value: num(genome.data.effective_bits_per_param, 2) })
              ) : genome.error ? (
                t('bits.unavailable')
              ) : (
                <span className="text-muted-foreground">{t('loading')}</span>
              )
            ) : approxBits ? (
              t('bits.approx', { value: num(approxBits, 2) })
            ) : null,
          ],
          [
            'SHA-256',
            sp.sha256 ? (
              <code className="font-mono text-xs break-all">{sp.sha256}</code>
            ) : (
              t('none')
            ),
          ],
          [
            t('field.context'),
            sp.context_length
              ? t('tokens', { count: sp.context_length, n: num(sp.context_length) })
              : null,
          ],
          [t('field.layers'), sp.n_layers ?? null],
          [t('field.tier'), sp.tier],
          [t('field.capabilities'), sp.capabilities.join(', ')],
          [t('field.license'), sp.license?.name ?? null],
          [t('field.added'), unixTime(d.record.added_at)],
          [t('field.lastError'), d.record.last_error ?? t('none')],
        ]}
      />

      <VisionPanel m={d} onChanged={onChanged} />

      <section className="flex flex-col gap-3" aria-label={t('compat.aria')}>
        <div className="flex items-center gap-2">
          <h3 className="text-sm font-semibold">{t('compat.title')}</h3>
          {comp &&
            (comp.compatible ? (
              <Badge variant="success">
                <CircleCheck className="size-3.5" aria-hidden /> {t('compat.ok')}
              </Badge>
            ) : (
              <Badge variant="destructive">
                <CircleX className="size-3.5" aria-hidden /> {t('compat.no')}
              </Badge>
            ))}
        </div>
        {d.compatibility_error ? (
          <Alert variant="destructive">
            <TriangleAlert aria-hidden />
            <AlertTitle>{t('compat.failed')}</AlertTitle>
            <AlertDescription>
              <p>
                {d.compatibility_error.message}{' '}
                <code className="font-mono text-xs" data-selectable>
                  ({d.compatibility_error.code})
                </code>
              </p>
            </AlertDescription>
          </Alert>
        ) : comp ? (
          <>
            <div className="flex flex-col gap-2">
              <KeyValueList
                className={KV_COLS}
                items={[
                  [
                    'RAM',
                    t('compat.need', {
                      need: bytes(comp.required_ram_bytes),
                      have: bytes(comp.available_ram_bytes),
                    }),
                  ],
                ]}
              />
              {comp.available_ram_bytes > 0 && (
                <Meter
                  label={t('compat.ramMeter')}
                  ratio={comp.required_ram_bytes / comp.available_ram_bytes}
                />
              )}
            </div>
            <KeyValueList
              className={KV_COLS}
              items={[
                ...(comp.required_vram_bytes > 0
                  ? ([
                      [
                        'VRAM',
                        t('compat.need', {
                          need: bytes(comp.required_vram_bytes),
                          have: bytes(comp.available_vram_bytes),
                        }),
                      ],
                    ] as const)
                  : []),
                ['Backend', comp.backend],
                [t('compat.runtime'), comp.runtime],
                [t('compat.device'), comp.device],
                [
                  t('compat.footprint'),
                  t('compat.footprintValue', {
                    w: bytes(comp.footprint.weights_bytes),
                    kv: bytes(comp.footprint.kv_bytes),
                    c: bytes(comp.footprint.compute_bytes),
                    o: bytes(comp.footprint.overhead_bytes),
                  }),
                ],
              ]}
            />
            {comp.runtime_plan && <RuntimePlanBlock plan={comp.runtime_plan} />}
            {comp.blockers.length > 0 && (
              <Alert variant="destructive">
                <CircleX aria-hidden />
                <AlertTitle>{t('compat.blockers')}</AlertTitle>
                <AlertDescription>
                  <ul className="list-disc pl-5">
                    {pairedReasons(comp.blockers, comp.blocker_details).map((b, i) => (
                      <li key={i} data-reason={b.code ?? undefined}>
                        {describe(b)}
                      </li>
                    ))}
                  </ul>
                </AlertDescription>
              </Alert>
            )}
            {comp.warnings.length > 0 && (
              <Alert variant="warning">
                <TriangleAlert aria-hidden />
                <AlertTitle>{t('compat.warnings')}</AlertTitle>
                <AlertDescription>
                  <ul className="list-disc pl-5">
                    {pairedReasons(comp.warnings, comp.warning_details).map((w, i) => (
                      <li key={i} data-reason={w.code ?? undefined}>
                        {describe(w)}
                      </li>
                    ))}
                  </ul>
                </AlertDescription>
              </Alert>
            )}
          </>
        ) : (
          <EmptyState
            className="flex-none p-6"
            icon={<FileQuestion className="size-6" aria-hidden />}
            title={t('compat.noneTitle')}
            description={t('compat.noneBody')}
          />
        )}
      </section>

      <section className="flex flex-col gap-3" aria-label={t('rt.aria')}>
        <h3 className="text-sm font-semibold">{t('rt.title')}</h3>
        {d.loaded ? (
          <>
            <p className="text-xs text-muted-foreground">
              {t('rt.loaded', {
                backend: d.loaded.backend,
                pid: d.loaded.pid ?? '—',
                load: ms(d.loaded.load_ms),
                up: duration(d.loaded.loaded_secs),
                idle: duration(d.loaded.idle_secs),
                gens: d.loaded.active_generations,
              })}
            </p>
            <KeyValueList className={KV_COLS} items={limitsItems(t, d.loaded.limits)} />
          </>
        ) : comp?.recommended ? (
          <>
            <p className="text-xs text-muted-foreground">{t('rt.recommended')}</p>
            <KeyValueList className={KV_COLS} items={limitsItems(t, comp.recommended)} />
          </>
        ) : (
          <EmptyState
            className="flex-none p-6"
            icon={<SlidersHorizontal className="size-6" aria-hidden />}
            title={t('rt.noneTitle')}
            description={t('rt.noneBody')}
          />
        )}
        <p className="text-xs text-muted-foreground">
          {t('rt.config', { section: '[inference]', cmd: 'jafari-nano config show' })}
        </p>
      </section>
    </>
  );
}

/**
 * The built-in runtime's weight plan (`CompatibilityReport.runtime_plan`): what stays in RAM,
 * which tensors are read as stored and which are decoded at load, per in-memory format.
 */
function RuntimePlanBlock({ plan }: { plan: RuntimePlan }) {
  const t = useT(modelsMessages);
  return (
    <div
      className="flex flex-col gap-2"
      role="group"
      data-runtime-plan=""
      aria-label={t('plan.aria')}
    >
      <div className="flex flex-col gap-0.5">
        <h4 className="text-sm font-medium">{t('plan.title')}</h4>
        <p className="text-xs text-muted-foreground">{t('plan.subtitle')}</p>
      </div>
      <KeyValueList
        className={KV_COLS}
        items={[
          [t('plan.weights'), bytes(plan.weights_bytes)],
          [
            t('plan.tensors'),
            t('plan.tensorsValue', {
              native: num(plan.native_tensors),
              decoded: num(plan.decoded_tensors),
            }),
          ],
          [
            t('plan.codecs'),
            plan.decoded_codecs.length > 0 ? (
              <code key="c" className="font-mono text-xs">
                {plan.decoded_codecs.join(', ')}
              </code>
            ) : (
              t('none')
            ),
          ],
          [t('plan.kv'), `${bytes(plan.kv_bytes_per_token)} · ${plan.kv_dtype}`],
          [
            t('plan.peak'),
            plan.peak_load_bytes === null ? t('plan.unknown') : bytes(plan.peak_load_bytes),
          ],
        ]}
      />
      {plan.formats.length > 0 && (
        <Table fixed cols={['40%', '25%', '35%']}>
          <TableHeader>
            <TableRow>
              <TableHead>{t('plan.format')}</TableHead>
              <TableHead numeric>{t('plan.count')}</TableHead>
              <TableHead numeric>{t('plan.bytes')}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {plan.formats.map((f) => (
              <TableRow key={f.format} data-plan-format={f.format}>
                <TableCell className="font-mono text-xs">{f.format}</TableCell>
                <TableCell className="text-right tabular-nums">{num(f.tensors)}</TableCell>
                <TableCell className="text-right tabular-nums">{bytes(f.bytes)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </div>
  );
}

function FilesTab({ id }: { id: string }) {
  const t = useT(modelsMessages);
  const files = useApi((c, signal) => c.modelFiles(id, { signal }), [id]);
  return (
    <QueryView
      state={files}
      lines={5}
      isEmpty={(d) => d.files.length === 0}
      empty={{
        icon: <Files className="size-6" aria-hidden />,
        title: t('files.empty'),
      }}
    >
      {(d) => (
        <div className="flex flex-col gap-3">
          <KeyValueList
            className={KV_COLS}
            items={[
              [t('field.path'), d.path ? <ServerPath path={d.path} /> : null],
              [
                t('files.total'),
                t('files.totalValue', { count: d.files.length, size: bytes(d.total_bytes) }),
              ],
            ]}
          />
          <Table fixed scrollBody cols={['46%', '14%', '40%']}>
            <TableHeader>
              <TableRow>
                <TableHead>{t('files.path')}</TableHead>
                <TableHead numeric>{t('files.size')}</TableHead>
                <TableHead>SHA-256</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody className="max-h-80">
              {d.files.map((f) => (
                <TableRow key={f.path}>
                  <TableCell className="font-mono text-xs" data-selectable>
                    <TableText value={f.path} />
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{bytes(f.size)}</TableCell>
                  <TableCell className="font-mono text-xs" data-selectable>
                    <TableText value={f.sha256} />
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}
    </QueryView>
  );
}

function ProvenanceTab({ id }: { id: string }) {
  const t = useT(modelsMessages);
  const prov = useApi((c, signal) => c.modelProvenance(id, { signal }), [id]);
  return (
    <QueryView
      state={prov}
      lines={6}
      isEmpty={(d) => d.provenance === null}
      empty={{
        icon: <GitFork className="size-6" aria-hidden />,
        title: t('prov.noneTitle'),
        description: t('prov.noneBody'),
      }}
    >
      {(d) => <ProvenanceNode node={d.provenance!} depth={0} />}
    </QueryView>
  );
}

function sourceText(t: T, s: LicenseProvenance['source']): string {
  switch (s.kind) {
    case 'hub':
      return t('prov.source.hub', { hub: s.hub });
    case 'url':
      return t('prov.source.url', { url: s.url });
    case 'local':
      return t('prov.source.local', { path: s.path });
    case 'derived':
      return t('prov.source.derived');
  }
}

/** A provenance record and, recursively, the records of its parents (derived models). */
function ProvenanceNode({ node, depth }: { node: LicenseProvenance; depth: number }) {
  const t = useT(modelsMessages);
  const tc = useT(componentMessages);
  return (
    <div
      className={
        depth === 0 ? 'flex flex-col gap-4' : 'flex flex-col gap-4 border-l-2 border-border pl-4'
      }
      data-provenance-depth={depth}
    >
      <KeyValueList
        className={KV_COLS}
        items={[
          [t('prov.source'), sourceText(t, node.source)],
          [t('prov.repo'), node.repo ?? null],
          [
            t('prov.revision'),
            node.revision ? <code className="font-mono text-xs">{node.revision}</code> : null,
          ],
          [
            t('prov.license'),
            [node.license.name, node.license.spdx ? `SPDX ${node.license.spdx}` : null]
              .filter(Boolean)
              .join(' · '),
          ],
          [
            t('prov.licenseSha'),
            node.license.sha256 ? (
              <code className="font-mono text-xs break-all">{node.license.sha256}</code>
            ) : null,
          ],
        ]}
      />
      {node.files.length > 0 && (
        <Table fixed cols={['46%', '14%', '40%']}>
          <TableHeader>
            <TableRow>
              <TableHead>{t('files.path')}</TableHead>
              <TableHead numeric>{t('files.size')}</TableHead>
              <TableHead>SHA-256</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {node.files.map((f) => (
              <TableRow key={f.path}>
                <TableCell className="font-mono text-xs" data-selectable>
                  <TableText value={f.path} />
                </TableCell>
                <TableCell className="text-right tabular-nums">{bytes(f.size)}</TableCell>
                <TableCell className="font-mono text-xs" data-selectable>
                  <TableText value={f.sha256} />
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      {node.operations.length > 0 && (
        <div className="flex flex-col gap-2">
          <p className="text-sm font-semibold">{t('prov.operations')}</p>
          <ul className="flex flex-col gap-2">
            {node.operations.map((op, i) => (
              <li
                key={`${op.kind}-${op.at}-${i}`}
                className="flex flex-col gap-1 rounded-lg bg-muted/40 p-3"
              >
                <span className="text-sm">
                  {licenseOperationLabel(tc, op.kind)} ·{' '}
                  <span className="text-muted-foreground">{unixTime(op.at)}</span> ·{' '}
                  <code className="font-mono text-xs">{op.tool_version}</code>
                </span>
                <CodeBlock className="max-h-40">
                  {JSON.stringify(op.params_json, null, 2)}
                </CodeBlock>
              </li>
            ))}
          </ul>
        </div>
      )}
      {node.license.text && (
        <div className="flex flex-col gap-2">
          <p className="text-sm font-semibold">{t('prov.licenseText')}</p>
          <CodeBlock className="max-h-72">{node.license.text}</CodeBlock>
        </div>
      )}
      {node.parents.length > 0 && (
        <div className="flex flex-col gap-3">
          <p className="text-sm font-semibold">
            {t('prov.parents', { count: node.parents.length })}
          </p>
          {node.parents.map((p, i) => (
            <ProvenanceNode key={`${p.repo ?? 'parent'}-${i}`} node={p} depth={depth + 1} />
          ))}
        </div>
      )}
    </div>
  );
}

const OPERATIONS: LicenseOperation[] = [
  'local_use',
  'commercial_use',
  'modify_weights',
  'quantize',
  'merge',
  'create_derivative',
  'distill',
  'redistribute',
  'redistribute_derivative',
];

function LicenseTab({
  id,
  record,
  onAccepted,
}: {
  id: string;
  record: ModelRecord;
  onAccepted: () => void;
}) {
  const t = useT(modelsMessages);
  const tc = useT(componentMessages);
  const client = useConnection((s) => s.client);
  const { show } = useApiErrorToast('license-evaluate');
  const prov = useApi((c, signal) => c.modelProvenance(id, { signal }), [id]);
  const acceptances = useApi((c, signal) => c.licenseAcceptances({ signal }), []);
  const needsAcceptance = needsLicenseAcceptance(record);
  const [operation, setOperation] = useState<LicenseOperation>('local_use');
  const [commercial, setCommercial] = useState(false);
  const [distribute, setDistribute] = useState(false);
  const [checking, setChecking] = useState(false);
  const [result, setResult] = useState<LicenseEvaluation | null>(null);

  async function evaluate() {
    if (!client) return;
    setChecking(true);
    try {
      setResult(
        await client.licenseEvaluate({
          models: [id],
          operation,
          commercial,
          will_distribute: distribute,
        }),
      );
    } catch (e) {
      show(e);
    } finally {
      setChecking(false);
    }
  }

  return (
    <div className="flex flex-col gap-6">
      <QueryView state={prov} lines={5}>
        {(d) => {
          const ident = d.identification;
          const mine = (acceptances.data?.acceptances ?? []).filter(
            (a) => a.license_hash === d.license_key,
          );
          return (
            <div className="flex flex-col gap-4">
              <KeyValueList
                className={KV_COLS}
                items={[
                  [t('lic.name'), d.license?.name ?? null],
                  [t('lic.spdx'), d.license?.spdx ?? null],
                  [
                    t('lic.identification'),
                    ident.identification.kind === 'known'
                      ? t('lic.known', { id: ident.identification.license })
                      : ident.identification.kind === 'ambiguous'
                        ? t('lic.ambiguous', { ids: ident.identification.candidates.join(', ') })
                        : t('lic.unknown', { raw: ident.identification.raw ?? '—' }),
                  ],
                  [t('lic.confidence'), t(`lic.confidence.${ident.confidence}`)],
                  [
                    t('lic.key'),
                    <code key="k" className="font-mono text-xs break-all">
                      {d.license_key}
                    </code>,
                  ],
                  [t('lic.file'), d.license_file],
                  [
                    t('lic.requiresAcceptance'),
                    d.license
                      ? d.license.requires_acceptance
                        ? `${t('yes')} · ${record.license_accepted ? t('lic.accepted') : t('lic.notAccepted')}`
                        : t('no')
                      : null,
                  ],
                ]}
              />
              {ident.signals.length > 0 && (
                <div className="flex flex-col gap-2">
                  <p className="text-sm font-semibold">{t('lic.signals')}</p>
                  <ul className="flex flex-col gap-1 text-sm">
                    {ident.signals.map((s, i) => (
                      <li key={`${s.source}-${i}`} className="flex flex-wrap items-center gap-2">
                        <Badge variant="secondary">{s.source}</Badge>
                        <code className="min-w-0 truncate font-mono text-xs" data-selectable>
                          {s.raw}
                        </code>
                        <span className="text-xs text-muted-foreground">
                          →{' '}
                          {s.matched.kind === 'license'
                            ? s.matched.license
                            : t(`lic.match.${s.matched.kind}`)}{' '}
                          · {t(`lic.confidence.${s.strength}`)}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              {needsAcceptance && (
                <LicenseAcceptPanel
                  id={id}
                  prov={d}
                  onAccepted={() => {
                    prov.refetch();
                    acceptances.refetch();
                    onAccepted();
                  }}
                />
              )}
              <div className="flex flex-col gap-2">
                <p className="text-sm font-semibold">{t('lic.acceptances')}</p>
                {acceptances.error && !acceptances.data ? (
                  <ErrorState error={acceptances.error} onRetry={acceptances.refetch} compact />
                ) : !acceptances.data ? (
                  <LoadingBlock lines={2} />
                ) : mine.length === 0 ? (
                  <p className="text-sm text-muted-foreground">{t('lic.noAcceptances')}</p>
                ) : (
                  <ul className="flex flex-col gap-1 text-sm">
                    {mine.map((a) => (
                      <li key={`${a.operation}-${a.accepted_at}-${a.by}`}>
                        {licenseOperationLabel(tc, a.operation)} ·{' '}
                        {a.context.commercial
                          ? tc('license.context.commercial')
                          : tc('license.context.personal')}{' '}
                        · {unixTime(a.accepted_at)} ·{' '}
                        <code className="font-mono text-xs">{a.by}</code>
                      </li>
                    ))}
                  </ul>
                )}
                <p className="text-xs text-muted-foreground">{t('lic.acceptancesNote')}</p>
              </div>
            </div>
          );
        }}
      </QueryView>

      <section className="flex flex-col gap-4" aria-label={t('lic.check')}>
        <h3 className="text-sm font-semibold">{t('lic.check')}</h3>
        <div className="flex flex-wrap items-end gap-4">
          <div className="flex min-w-56 flex-col gap-2">
            <Label htmlFor="lic-op">{t('lic.operation')}</Label>
            <Select value={operation} onValueChange={(v) => setOperation(v as LicenseOperation)}>
              <SelectTrigger id="lic-op" size="md">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {OPERATIONS.map((op) => (
                  <SelectItem key={op} value={op}>
                    {licenseOperationLabel(tc, op)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div className="flex h-9 items-center gap-2">
            <Checkbox
              id="lic-commercial"
              checked={commercial}
              onCheckedChange={(v) => setCommercial(v === true)}
            />
            <Label htmlFor="lic-commercial">{t('lic.commercial')}</Label>
          </div>
          <div className="flex h-9 items-center gap-2">
            <Checkbox
              id="lic-distribute"
              checked={distribute}
              onCheckedChange={(v) => setDistribute(v === true)}
            />
            <Label htmlFor="lic-distribute">{t('lic.distribute')}</Label>
          </div>
          <Button size="md" variant="outline" loading={checking} onClick={() => void evaluate()}>
            {t('lic.checkButton')}
          </Button>
        </div>
        {result && <CombinedLicense license={result.combined} />}
      </section>
    </div>
  );
}
