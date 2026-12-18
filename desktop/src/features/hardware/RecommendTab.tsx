import { useState, type ReactNode } from 'react';
import { Boxes, Calculator, Info } from 'lucide-react';

import type { Estimate, Fit, RecommendResponse } from '../../api/platform';
import { runtimePending } from '../../api/platform';
import { useDescribeReason } from '../../api/reasons/describe';
import { useUi } from '../../app/ui-store';
import { useApiErrorToast } from '../../components/errors';
import { QueryView } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, num, sig } from '../../lib/format';
import { useT } from '../../shared/lib/i18n';
import { Alert, AlertDescription } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Meter } from '../../shared/ui/chart/meter';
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
import { Skeleton } from '../../shared/ui/skeleton';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '../../shared/ui/table';
import { hardwareMessages } from './messages';
import { EstimateBadge } from './ReportTab';

const FIT_VARIANT: Record<Fit, 'success' | 'warning' | 'destructive' | 'secondary'> = {
  in_ram: 'success',
  offload: 'warning',
  cannot_run: 'destructive',
  unknown: 'secondary',
};

const OPTION_COLS = ['16%', '20%', '24%', '18%', '22%'] as const;

/** Parse the optional context field: empty → undefined, otherwise an integer ≥ 256. */
export function parseContext(raw: string): number | undefined | null {
  const s = raw.trim();
  if (!s) return undefined;
  if (!/^\d+$/.test(s)) return null;
  const n = Number(s);
  return n >= 256 && n <= 0xffff_ffff ? n : null;
}

/** Per-model recommendation (`GET /hardware/recommend`): everything in it is an estimate. */
export function RecommendTab() {
  const t = useT(hardwareMessages);
  const go = useUi((s) => s.go);
  const client = useConnection((s) => s.client);
  const { show } = useApiErrorToast('hardware-recommend');
  const models = useApi((c, signal) => c.models({ signal }), []);
  const [model, setModel] = useState('');
  const [context, setContext] = useState('');
  const [contextError, setContextError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<RecommendResponse | null>(null);

  async function run() {
    const ctx = parseContext(context);
    if (ctx === null) {
      setContextError(t('rec.contextInvalid'));
      return;
    }
    setContextError(null);
    if (!client || !model) return;
    setBusy(true);
    try {
      setResult(await client.hardwareRecommend(model, ctx));
    } catch (e) {
      show(e);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <SectionPanel title={t('rec.title')} subtitle={t('rec.subtitle')}>
        <QueryView
          state={models}
          skeleton={
            <div className="grid gap-4 md:grid-cols-[1fr_12rem_auto]">
              <Skeleton className="h-16" />
              <Skeleton className="h-16" />
              <Skeleton className="h-16 w-32" />
            </div>
          }
          isEmpty={(d) => d.length === 0}
          empty={{
            icon: <Boxes className="size-6" aria-hidden />,
            title: t('rec.noModels'),
            description: t('rec.noModelsDesc'),
            action: (
              <Button variant="outline" size="md" onClick={() => go('models')}>
                {t('rec.openModels')}
              </Button>
            ),
          }}
        >
          {(list) => (
            <form
              className="grid items-start gap-4 md:grid-cols-[minmax(0,1fr)_12rem_auto]"
              onSubmit={(e) => {
                e.preventDefault();
                void run();
              }}
            >
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="hardware-rec-model">{t('rec.model')}</Label>
                <Select value={model} onValueChange={setModel}>
                  <SelectTrigger id="hardware-rec-model" className="w-full">
                    <SelectValue placeholder={t('rec.modelPlaceholder')} />
                  </SelectTrigger>
                  <SelectContent>
                    {list.map((m) => (
                      <SelectItem key={m.record.spec.id} value={m.record.spec.id}>
                        {m.record.spec.display_name} · {m.record.spec.format}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="hardware-rec-context">{t('rec.context')}</Label>
                <Input
                  id="hardware-rec-context"
                  inputMode="numeric"
                  value={context}
                  onChange={(e) => setContext(e.target.value)}
                  placeholder="4096"
                  aria-invalid={contextError ? true : undefined}
                />
                {contextError ? (
                  <FieldError>{contextError}</FieldError>
                ) : (
                  <p className="text-xs text-muted-foreground">{t('rec.contextHint')}</p>
                )}
              </div>
              <Button type="submit" className="md:mt-6" loading={busy} disabled={!model}>
                <Calculator aria-hidden />
                {t('rec.run')}
              </Button>
            </form>
          )}
        </QueryView>
      </SectionPanel>
      {result ? (
        <RecommendationView r={result} />
      ) : (
        <EmptyState
          className="p-6"
          icon={<Calculator className="size-6" aria-hidden />}
          title={t('rec.idle')}
          description={t('rec.idleDesc')}
        />
      )}
    </div>
  );
}

function Labelled({ children }: { children: ReactNode }) {
  return (
    <span className="inline-flex flex-wrap items-center gap-1.5">
      {children}
      <EstimateBadge />
    </span>
  );
}

function EstimateLine({ e }: { e: Estimate }) {
  return (
    <span className="flex flex-col gap-1">
      <Labelled>
        <span className="tabular-nums">
          {sig(e.value)} {e.unit}
        </span>
      </Labelled>
      <span className="text-xs text-muted-foreground">{e.basis}</span>
    </span>
  );
}

function Reasoned({ value, reason }: { value: ReactNode; reason: string }) {
  return (
    <span className="flex flex-col gap-1">
      <Labelled>{value}</Labelled>
      <span className="text-xs text-muted-foreground">{reason}</span>
    </span>
  );
}

export function RecommendationView({ r }: { r: RecommendResponse }) {
  const t = useT(hardwareMessages);
  const describe = useDescribeReason();
  const rec = r.recommendation;
  const mem = rec.memory;
  const req = r.requirements;
  return (
    <div className="flex flex-col gap-4" data-recommendation="">
      <Alert variant="warning">
        <Info aria-hidden />
        <AlertDescription>
          {t('rec.estimateNote')}
          {runtimePending(r.format) ? ` ${t('rec.pendingNote', { format: r.format })}` : ''}
        </AlertDescription>
      </Alert>
      <div className="grid gap-4 lg:grid-cols-2">
        <SectionPanel title={r.model} subtitle={`${r.format} · GET /api/v1/hardware/recommend`}>
          <KeyValueList
            items={[
              [
                t('rec.fit'),
                <span key="fit" className="flex flex-col gap-1">
                  <span className="inline-flex flex-wrap items-center gap-1.5">
                    <Badge variant={FIT_VARIANT[rec.fit]}>{t(`fit.${rec.fit}`)}</Badge>
                    <EstimateBadge />
                  </span>
                  <span className="text-xs text-muted-foreground">
                    {describe({
                      code: rec.fit_reason_code,
                      message: rec.fit_reason,
                      params: rec.fit_reason_params,
                    })}
                  </span>
                </span>,
              ],
              ...(rec.offload_warning
                ? ([
                    [
                      t('rec.offloadWarning'),
                      describe({
                        code: rec.offload_warning_code,
                        message: rec.offload_warning,
                        params: rec.offload_warning_params,
                      }),
                    ],
                  ] as [string, ReactNode][])
                : []),
              [
                t('rec.threads'),
                <Reasoned key="th" value={num(rec.threads)} reason={rec.threads_reason} />,
              ],
              [
                t('rec.context2'),
                <Labelled key="ctx">
                  {t('rec.contextValue', {
                    context: num(rec.context),
                    max: num(rec.max_context_that_fits),
                  })}
                </Labelled>,
              ],
              [t('rec.parallel'), <Labelled key="par">{num(rec.parallel_requests)}</Labelled>],
              [
                t('rec.precision'),
                <Labelled key="prec">
                  <span className="font-mono text-xs uppercase">{rec.precision}</span>
                </Labelled>,
              ],
              [
                t('rec.profile'),
                <Reasoned
                  key="prof"
                  value={t(`profile.${rec.profile}`)}
                  reason={rec.profile_reason}
                />,
              ],
            ]}
          />
        </SectionPanel>
        <SectionPanel
          title={t('rec.memory')}
          subtitle={t('rec.memoryValue', {
            total: bytes(mem.total_bytes),
            usable: bytes(mem.usable_bytes),
          })}
          actions={<EstimateBadge />}
        >
          <div className="flex flex-col gap-3">
            {mem.usable_bytes > 0 ? (
              <Meter
                label={t('rec.memoryMeter')}
                ratio={mem.total_bytes / mem.usable_bytes}
                valueText={t('rec.memoryValue', {
                  total: bytes(mem.total_bytes),
                  usable: bytes(mem.usable_bytes),
                })}
              />
            ) : null}
            <KeyValueList
              items={[
                [t('rec.weights'), bytes(mem.weights_bytes)],
                [t('rec.kv'), bytes(mem.kv_bytes)],
                [t('rec.buffers'), bytes(mem.buffer_bytes)],
                [t('rec.budget'), bytes(mem.budget_bytes)],
              ]}
            />
          </div>
        </SectionPanel>
        <SectionPanel title={t('rec.decode')} subtitle={t('rec.estimateNote')}>
          <KeyValueList
            items={[
              [
                t('rec.decodeUpper'),
                rec.decode_tps_upper_bound ? (
                  <EstimateLine e={rec.decode_tps_upper_bound} />
                ) : (
                  t('rec.decodeNone')
                ),
              ],
              [
                t('rec.decodeFull'),
                rec.decode_tps_at_full_context ? (
                  <EstimateLine e={rec.decode_tps_at_full_context} />
                ) : (
                  t('rec.decodeNone')
                ),
              ],
            ]}
          />
        </SectionPanel>
        <SectionPanel title={t('rec.requirements')} subtitle={`${r.model} · ${r.format}`}>
          <KeyValueList
            items={[
              [t('rec.params'), req.params ? sig(req.params) : t('unknownValue')],
              [
                t('rec.weightBytes'),
                req.weight_bytes ? bytes(req.weight_bytes) : t('unknownValue'),
              ],
              [
                t('rec.kvPerToken'),
                req.kv_bytes_per_token ? bytes(req.kv_bytes_per_token) : t('unknownValue'),
              ],
              [t('rec.maxContext'), num(req.max_context)],
            ]}
          />
        </SectionPanel>
      </div>
      <SectionPanel
        title={t('rec.options')}
        subtitle={t('rec.estimateNote')}
        actions={<EstimateBadge />}
        bodyClassName="p-0"
      >
        <Table fixed cols={OPTION_COLS}>
          <TableHeader>
            <TableRow>
              <TableHead>{t('rec.optPrecision')}</TableHead>
              <TableHead numeric>{t('rec.optWeights')}</TableHead>
              <TableHead>{t('rec.optFit')}</TableHead>
              <TableHead>{t('rec.optKernel')}</TableHead>
              <TableHead numeric>{t('rec.optTps')}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rec.precision_options.map((o) => (
              <TableRow key={o.precision} data-precision={o.precision}>
                <TableCell className="font-mono text-xs uppercase">{o.precision}</TableCell>
                <TableCell className="text-right tabular-nums">{bytes(o.weight_bytes)}</TableCell>
                <TableCell>
                  <Badge variant={FIT_VARIANT[o.fit]}>{t(`fit.${o.fit}`)}</Badge>
                </TableCell>
                <TableCell>{t(`kernel.${o.kernel_support}`)}</TableCell>
                <TableCell className="text-right tabular-nums">
                  {o.decode_tps_upper_bound === null ? '—' : sig(o.decode_tps_upper_bound)}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </SectionPanel>
      {rec.notes.length + r.notes.length > 0 && (
        <SectionPanel title={t('rec.notes')} subtitle={t('rep.notes.subtitle')}>
          <ul className="flex list-disc flex-col gap-1 pl-5 text-xs text-muted-foreground">
            {[...r.notes, ...rec.notes].map((n, i) => (
              <li key={`${i}-${n}`}>{n}</li>
            ))}
          </ul>
        </SectionPanel>
      )}
    </div>
  );
}
