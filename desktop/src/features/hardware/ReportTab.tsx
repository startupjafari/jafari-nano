import { useState, type ReactNode } from 'react';
import { Gauge, HardDrive, TriangleAlert } from 'lucide-react';

import type {
  BandwidthMeasurement,
  CacheInfo,
  HardwareReportV1,
  ReadSpeedMeasurement,
  StorageKind,
} from '../../api/platform';
import { useApiErrorToast } from '../../components/errors';
import { ServerPath, ServerPathField } from '../../components/ServerPath';
import { ErrorState } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, ms, num, unixTime } from '../../lib/format';
import { useT, type Translate } from '../../shared/lib/i18n';
import { Alert, AlertTitle } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Card } from '../../shared/ui/card';
import { Meter } from '../../shared/ui/chart/meter';
import { useConfirm } from '../../shared/ui/confirm-dialog';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { SectionPanel } from '../../shared/ui/section-panel';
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

type T = Translate<typeof hardwareMessages.ru>;

/** «измерено» — значение получено замером на сервере, а не вычислено. */
export function MeasuredBadge() {
  const t = useT(hardwareMessages);
  return <Badge variant="success">{t('measured')}</Badge>;
}

/** «оценка» — расчёт по формуле, не замер (Phase 12: оценка подписана как оценка). */
export function EstimateBadge() {
  const t = useT(hardwareMessages);
  return (
    <Badge variant="warning" data-estimate="">
      {t('estimate')}
    </Badge>
  );
}

function mhz(t: T, v: number | null, source: string | null): string {
  // Not reported by the platform (often under a hypervisor) — say so instead of "empty".
  if (v === null) return t('unknownValue');
  return source
    ? t('rep.cpu.mhzSource', { mhz: num(v), source })
    : t('rep.cpu.mhz', { mhz: num(v) });
}

const CACHE_COLS = ['14%', '18%', '18%', '16%', '18%', '16%'] as const;
const VOLUME_COLS = ['30%', '12%', '12%', '28%', '18%'] as const;
const NUMA_COLS = ['14%', '46%', '20%', '20%'] as const;

export function ReportTab() {
  const t = useT(hardwareMessages);
  const report = useApi((c, signal) => c.hardwareReport({}, { signal }), []);
  const r = report.data;
  if (report.error && !r) return <ErrorState error={report.error} onRetry={report.refetch} />;
  if (!r) {
    return (
      <div role="status" aria-label={t('loading')} className="grid gap-4 lg:grid-cols-2">
        {[0, 1, 2, 3, 4, 5].map((i) => (
          <Skeleton key={i} className="min-h-56 rounded-xl" />
        ))}
      </div>
    );
  }
  return (
    <div className="flex flex-col gap-4" data-hardware-report="">
      {report.error ? <ErrorState error={report.error} onRetry={report.refetch} compact /> : null}
      <div className="grid gap-4 lg:grid-cols-2">
        <CpuPanel r={r} />
        <MemoryPanel r={r} />
        <CachesPanel caches={r.cpu.caches} source={r.cpu.cache_source} />
        <IsaPanel r={r} />
      </div>
      <StoragePanel r={r} />
      <div className="grid gap-4 lg:grid-cols-2">
        <DiskTestPanel initial={r.storage_read_test} />
        <NumaPanel r={r} />
        <AcceleratorsPanel r={r} />
        {r.notes.length > 0 || r.resources.unknown.length > 0 ? (
          <SectionPanel title={t('rep.notes.title')} subtitle={t('rep.notes.subtitle')}>
            <ul className="flex list-disc flex-col gap-1 pl-5 text-xs text-muted-foreground">
              {r.resources.unknown.map((u) => (
                <li key={u} className="text-warning">
                  {t('notes.unknown', { field: u })}
                </li>
              ))}
              {[...r.notes, ...r.resources.notes].map((n, i) => (
                <li key={`${i}-${n}`}>{n}</li>
              ))}
            </ul>
          </SectionPanel>
        ) : null}
      </div>
      <p className="text-xs text-muted-foreground">
        {t('rep.subtitleSource', { time: unixTime(Math.floor(r.generated_unix_ms / 1000)) })}
      </p>
    </div>
  );
}

function CpuPanel({ r }: { r: HardwareReportV1 }) {
  const t = useT(hardwareMessages);
  const c = r.cpu;
  return (
    <SectionPanel title={t('rep.cpu.title')} subtitle={t('cpu.subtitle')}>
      <KeyValueList
        items={[
          [t('rep.cpu.vendor'), c.vendor ?? c.vendor_id],
          [t('cpu.model'), c.model_name ?? t('cpu.undetected')],
          [t('cpu.arch'), c.architecture],
          [
            t('cpu.cores'),
            t('cpu.coresValue', { physical: c.physical_cores, logical: c.logical_threads }),
          ],
          [t('rep.cpu.sockets'), c.sockets === null ? null : String(c.sockets)],
          [t('rep.cpu.base'), mhz(t, c.frequency.base_mhz, c.frequency.base_source)],
          [t('rep.cpu.max'), mhz(t, c.frequency.max_mhz, c.frequency.max_source)],
          [t('rep.cpu.current'), mhz(t, c.frequency.current_mhz, c.frequency.current_source)],
        ]}
      />
    </SectionPanel>
  );
}

function CachesPanel({ caches, source }: { caches: CacheInfo[]; source: string }) {
  const t = useT(hardwareMessages);
  return (
    <SectionPanel
      title={t('rep.caches.title')}
      subtitle={t('rep.caches.subtitle', { source })}
      bodyClassName={caches.length ? 'p-0' : undefined}
    >
      {caches.length === 0 ? (
        <p className="text-sm text-muted-foreground">{t('rep.caches.empty')}</p>
      ) : (
        <Table fixed cols={CACHE_COLS}>
          <TableHeader>
            <TableRow>
              <TableHead>{t('rep.caches.level')}</TableHead>
              <TableHead>{t('rep.caches.kind')}</TableHead>
              <TableHead numeric>{t('rep.caches.size')}</TableHead>
              <TableHead numeric>{t('rep.caches.instances')}</TableHead>
              <TableHead numeric>{t('rep.caches.shared')}</TableHead>
              <TableHead numeric>{t('rep.caches.line')}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {caches.map((c, i) => (
              <TableRow key={`${c.level}-${c.kind}-${i}`} data-cache-level={c.level}>
                <TableCell>L{c.level}</TableCell>
                <TableCell>{t(`cache.${c.kind}`)}</TableCell>
                <TableCell className="text-right tabular-nums">{bytes(c.size_bytes)}</TableCell>
                <TableCell className="text-right tabular-nums">{num(c.instances)}</TableCell>
                <TableCell className="text-right tabular-nums">{num(c.shared_by_cpus)}</TableCell>
                <TableCell className="text-right tabular-nums">
                  {c.line_bytes === null ? '—' : bytes(c.line_bytes)}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </SectionPanel>
  );
}

function IsaPanel({ r }: { r: HardwareReportV1 }) {
  const t = useT(hardwareMessages);
  const c = r.cpu;
  return (
    <SectionPanel
      title={t('rep.isa.title')}
      subtitle={t('rep.isa.subtitle', { source: c.isa_source })}
    >
      <div className="flex flex-col gap-3">
        {c.isa.length === 0 ? (
          <p className="text-sm text-muted-foreground">{t('rep.isa.none')}</p>
        ) : (
          <div className="flex flex-wrap gap-1">
            {c.isa.map((f) => (
              <Badge key={f} variant="outline">
                {f}
              </Badge>
            ))}
          </div>
        )}
        {c.isa_undetectable.length > 0 && (
          <p className="text-xs text-warning">
            {t('rep.isa.unknown', { list: c.isa_undetectable.join(', ') })}
          </p>
        )}
      </div>
    </SectionPanel>
  );
}

function MemoryPanel({ r }: { r: HardwareReportV1 }) {
  const t = useT(hardwareMessages);
  const client = useConnection((s) => s.client);
  const { show } = useApiErrorToast('hardware-bandwidth');
  const [bw, setBw] = useState<BandwidthMeasurement | null>(r.memory.bandwidth);
  const [busy, setBusy] = useState(false);
  const m = r.memory;

  async function measure() {
    if (!client) return;
    setBusy(true);
    try {
      const fresh = await client.hardwareReport({ bandwidth: true });
      setBw(fresh.memory.bandwidth);
    } catch (e) {
      show(e);
    } finally {
      setBusy(false);
    }
  }

  return (
    <SectionPanel
      title={t('rep.mem.title')}
      subtitle={t('rep.mem.subtitle', { source: m.source })}
      actions={
        <Button size="sm" variant="outline" loading={busy} onClick={() => void measure()}>
          <Gauge aria-hidden />
          {t('rep.bw.measure')}
        </Button>
      }
    >
      <div className="flex flex-col gap-3">
        {m.effective_bytes && m.available_bytes !== null ? (
          <Meter
            label={t('mem.used')}
            ratio={1 - m.available_bytes / m.effective_bytes}
            valueText={t('mem.usedValue', {
              used: bytes(m.effective_bytes - m.available_bytes),
              total: bytes(m.effective_bytes),
            })}
          />
        ) : null}
        <KeyValueList
          items={[
            [t('rep.mem.total'), bytes(m.total_bytes)],
            [t('rep.mem.available'), bytes(m.available_bytes)],
            [t('rep.mem.effective'), bytes(m.effective_bytes)],
          ]}
        />
        {bw ? (
          <BandwidthView bw={bw} />
        ) : (
          <p className="text-xs text-muted-foreground">
            {t('rep.bw.notMeasured')} {t('rep.bw.hint')}
          </p>
        )}
      </div>
    </SectionPanel>
  );
}

function BandwidthView({ bw }: { bw: BandwidthMeasurement }) {
  const t = useT(hardwareMessages);
  const k = (r: BandwidthMeasurement['read']) =>
    t('rep.bw.value', { best: num(r.best_gbps, 1), median: num(r.median_gbps, 1) });
  return (
    <div className="flex flex-col gap-2" data-bandwidth="">
      <div className="flex items-center gap-2">
        <MeasuredBadge />
        <span className="font-mono text-xs text-muted-foreground" data-selectable>
          {bw.method}
        </span>
      </div>
      {!bw.optimized_build && (
        <Alert variant="warning">
          <TriangleAlert aria-hidden />
          <AlertTitle>{t('rep.bw.debug')}</AlertTitle>
        </Alert>
      )}
      {bw.noisy && <p className="text-xs text-warning">{t('rep.bw.noisy')}</p>}
      <KeyValueList
        items={[
          [t('rep.bw.read'), k(bw.read)],
          [t('rep.bw.copy'), k(bw.copy)],
          [t('rep.bw.triad'), k(bw.triad)],
          [t('rep.bw.threads'), String(bw.threads)],
          [t('rep.bw.workingSet'), bytes(bw.working_set_bytes)],
          [t('rep.bw.duration'), ms(bw.duration_ms)],
        ]}
      />
      {bw.notes.length > 0 && (
        <ul className="flex list-disc flex-col gap-1 pl-5 text-xs text-muted-foreground">
          {bw.notes.map((n, i) => (
            <li key={`${i}-${n}`}>{n}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

function kindLabel(t: T, k: StorageKind): string {
  return t(`kind.${k}`);
}

function StoragePanel({ r }: { r: HardwareReportV1 }) {
  const t = useT(hardwareMessages);
  return (
    <SectionPanel
      title={t('rep.storage.title')}
      subtitle={t('rep.storage.subtitle')}
      bodyClassName={r.storage.length ? 'p-0' : undefined}
    >
      {r.storage.length === 0 ? (
        <p className="text-sm text-muted-foreground">{t('rep.storage.empty')}</p>
      ) : (
        <Table fixed cols={VOLUME_COLS}>
          <TableHeader>
            <TableRow>
              <TableHead>{t('rep.storage.mount')}</TableHead>
              <TableHead>{t('rep.storage.fs')}</TableHead>
              <TableHead>{t('rep.storage.kind')}</TableHead>
              <TableHead>{t('rep.storage.free')}</TableHead>
              <TableHead>{t('rep.storage.flags')}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {r.storage.map((v) => (
              <TableRow key={`${v.mount_point}-${v.source}`} data-volume={v.mount_point}>
                <TableCell>
                  <div className="flex min-w-0 flex-col gap-1">
                    <ServerPath path={v.mount_point} />
                    <span
                      className="truncate font-mono text-xs text-muted-foreground"
                      title={v.source}
                    >
                      {v.source}
                    </span>
                  </div>
                </TableCell>
                <TableCell className="font-mono text-xs">{v.fs_type}</TableCell>
                <TableCell>{kindLabel(t, v.kind)}</TableCell>
                <TableCell>
                  {v.total_bytes && v.free_bytes !== null ? (
                    <div className="flex flex-col gap-1">
                      <span className="text-xs tabular-nums">
                        {t('rep.storage.freeOf', {
                          free: bytes(v.free_bytes),
                          total: bytes(v.total_bytes),
                        })}
                      </span>
                      <Meter
                        label={`${v.mount_point}: ${t('rep.storage.free')}`}
                        ratio={1 - v.free_bytes / v.total_bytes}
                      />
                    </div>
                  ) : (
                    <span className="text-xs text-muted-foreground">{t('unknownValue')}</span>
                  )}
                </TableCell>
                <TableCell>
                  <div className="flex flex-wrap gap-1">
                    {v.read_only && <Badge variant="secondary">{t('rep.storage.ro')}</Badge>}
                    {v.removable && <Badge variant="secondary">{t('rep.storage.removable')}</Badge>}
                    {v.note && (
                      <span className="text-xs text-muted-foreground" title={v.note}>
                        {v.note}
                      </span>
                    )}
                  </div>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </SectionPanel>
  );
}

function DiskTestPanel({ initial }: { initial: ReadSpeedMeasurement | null }) {
  const t = useT(hardwareMessages);
  const client = useConnection((s) => s.client);
  const confirm = useConfirm();
  const { show } = useApiErrorToast('hardware-disk');
  const [dir, setDir] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ReadSpeedMeasurement | null>(initial);

  async function run() {
    const d = dir.trim();
    if (!d.startsWith('/') && !/^[A-Za-z]:[\\/]/.test(d)) {
      setError(t('rep.disk.required'));
      return;
    }
    setError(null);
    const ok = await confirm({
      title: t('rep.disk.confirmTitle'),
      description: t('rep.disk.confirmDesc', { dir: d }),
      confirmLabel: t('rep.disk.confirmOk'),
    });
    if (!ok || !client) return;
    setBusy(true);
    try {
      const fresh = await client.hardwareReport({ disk: d });
      setResult(fresh.storage_read_test);
    } catch (e) {
      show(e);
    } finally {
      setBusy(false);
    }
  }

  return (
    <SectionPanel title={t('rep.disk.title')} subtitle={t('rep.disk.subtitle')}>
      <div className="flex flex-col gap-4">
        <form
          className="flex flex-col gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            void run();
          }}
        >
          <ServerPathField
            id="hardware-disk-dir"
            label={t('rep.disk.dir')}
            value={dir}
            onChange={setDir}
            placeholder="/srv/jafari-nano/models"
            error={error}
            hint={t('rep.disk.dirHint')}
          />
          <div className="flex justify-end">
            <Button type="submit" variant="outline" loading={busy}>
              <HardDrive aria-hidden />
              {t('rep.disk.run')}
            </Button>
          </div>
        </form>
        {result ? (
          <DiskResult m={result} />
        ) : (
          <p className="text-xs text-muted-foreground">{t('rep.disk.none')}</p>
        )}
      </div>
    </SectionPanel>
  );
}

function DiskResult({ m }: { m: ReadSpeedMeasurement }) {
  const t = useT(hardwareMessages);
  return (
    <div className="flex flex-col gap-2" data-disk-result="">
      <div className="flex flex-wrap items-center gap-2">
        <MeasuredBadge />
        <ServerPath path={m.dir} />
      </div>
      <KeyValueList
        items={[
          [t('rep.disk.write'), t('rep.disk.mbps', { value: num(m.write_mb_per_s) })],
          [t('rep.disk.read'), t('rep.disk.mbps', { value: num(m.read_mb_per_s) })],
          [t('rep.disk.cache'), t(`rep.disk.${m.cache}`)],
        ]}
      />
      {m.notes.length > 0 && (
        <ul className="flex list-disc flex-col gap-1 pl-5 text-xs text-muted-foreground">
          {m.notes.map((n, i) => (
            <li key={`${i}-${n}`}>{n}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

function NumaPanel({ r }: { r: HardwareReportV1 }) {
  const t = useT(hardwareMessages);
  const nodes = r.numa.nodes;
  return (
    <SectionPanel
      title={t('rep.numa.title')}
      subtitle={t('rep.numa.subtitle', { source: r.numa.source })}
      bodyClassName={nodes.length ? 'p-0' : undefined}
    >
      {nodes.length === 0 ? (
        <p className="text-sm text-muted-foreground">{t('rep.numa.none')}</p>
      ) : (
        <Table fixed cols={NUMA_COLS}>
          <TableHeader>
            <TableRow>
              <TableHead>{t('rep.numa.node')}</TableHead>
              <TableHead>{t('rep.numa.cpus')}</TableHead>
              <TableHead numeric>{t('rep.numa.total')}</TableHead>
              <TableHead numeric>{t('rep.numa.free')}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {nodes.map((n) => (
              <TableRow key={n.id}>
                <TableCell>{n.id}</TableCell>
                <TableCell className="truncate font-mono text-xs" title={n.cpus.join(', ')}>
                  {compactRanges(n.cpus)}
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  {bytes(n.mem_total_bytes)}
                </TableCell>
                <TableCell className="text-right tabular-nums">{bytes(n.mem_free_bytes)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </SectionPanel>
  );
}

/** `[0,1,2,3,8,9]` → `0-3, 8-9`. */
export function compactRanges(ids: number[]): string {
  const s = [...ids].sort((a, b) => a - b);
  const out: string[] = [];
  for (let i = 0; i < s.length;) {
    let j = i;
    while (j + 1 < s.length && s[j + 1] === s[j]! + 1) j++;
    out.push(i === j ? String(s[i]) : `${s[i]}-${s[j]}`);
    i = j + 1;
  }
  return out.join(', ');
}

function AcceleratorsPanel({ r }: { r: HardwareReportV1 }) {
  const t = useT(hardwareMessages);
  const a = r.accelerators;
  return (
    <SectionPanel title={t('rep.acc.title')} subtitle={t('rep.acc.subtitle')}>
      <div className="flex flex-col gap-4">
        <Group title={t('rep.acc.gpus')}>
          {a.gpus.length === 0 ? (
            <p className="text-sm text-muted-foreground">{t('rep.acc.noGpu')}</p>
          ) : (
            a.gpus.map((g) => (
              <Card key={g.index} size="sm" className="gap-1 p-3">
                <p className="text-sm font-medium">
                  #{g.index} {g.name}{' '}
                  <span className="text-xs font-normal text-muted-foreground">({g.vendor})</span>
                </p>
                <p className="text-xs text-muted-foreground">
                  {t('gpu.vram', {
                    free: bytes(g.vram_free_bytes),
                    total: bytes(g.vram_total_bytes),
                    apis: g.apis.join(', ') || t('gpu.noApis'),
                  })}
                </p>
              </Card>
            ))
          )}
        </Group>
        <Group title={t('rep.acc.npus')}>
          {a.npu_detection === 'not_implemented' ? (
            <p className="text-sm text-muted-foreground">{t('rep.acc.npuNotImplemented')}</p>
          ) : a.npus.length === 0 ? (
            <p className="text-sm text-muted-foreground">{t('rep.acc.noNpu')}</p>
          ) : (
            a.npus.map((n, i) => (
              <Card key={`${n.name}-${i}`} size="sm" className="gap-1 p-3">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-sm font-medium">{n.name}</span>
                  {!n.usable_by_nano && (
                    <Badge variant="secondary">{t('rep.acc.npuUnusable')}</Badge>
                  )}
                </div>
                <p className="font-mono text-xs text-muted-foreground" data-selectable>
                  {[n.vendor, n.driver, n.device, n.pci_id].filter(Boolean).join(' · ')}
                </p>
              </Card>
            ))
          )}
        </Group>
      </div>
    </SectionPanel>
  );
}

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-2">
      <p className="text-sm font-semibold">{title}</p>
      {children}
    </div>
  );
}
