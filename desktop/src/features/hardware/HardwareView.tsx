import { useState } from 'react';
import { Cpu, HardDrive, MemoryStick, MonitorCog, RefreshCw, Server } from 'lucide-react';

import type { HardwareReport } from '../../api/types';
import { useUi } from '../../app/ui-store';
import { Page } from '../../components/Page';
import { ErrorState, QueryView } from '../../components/states';
import { useApi, type ApiState } from '../../hooks/useApi';
import { bytes, mib, num, resourceProfileLabel } from '../../lib/format';
import { useT } from '../../shared/lib/i18n';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Meter } from '../../shared/ui/chart/meter';
import { EmptyState } from '../../shared/ui/empty-state';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { MetricTile } from '../../shared/ui/metric-tile';
import { SectionPanel } from '../../shared/ui/section-panel';
import { SegmentedTabs } from '../../shared/ui/segmented-tabs';
import { Skeleton } from '../../shared/ui/skeleton';
import { hardwareMessages } from './messages';
import { RecommendTab } from './RecommendTab';
import { ReportTab } from './ReportTab';

type Tab = 'overview' | 'report' | 'recommend';
type Msg = keyof typeof hardwareMessages.ru;

const PROFILES = ['A1', 'A', 'B', 'C', 'D'];

const TILES = [
  ['tile.class', MonitorCog],
  ['tile.cores', Cpu],
  ['tile.memory', MemoryStick],
  ['tile.gpu', HardDrive],
] as const;

/**
 * Оборудование сервера, где работает Jafari Nano Core. Три вкладки: «Обзор» — снимок
 * `GET /hardware` и лимиты движка; «Подробный отчёт» — Hardware Analyzer
 * (`GET /hardware/report`: кэши, ISA, NUMA, тома, ускорители, замеры по запросу);
 * «Рекомендации» — `GET /hardware/recommend` для зарегистрированной модели (оценки).
 */
export function HardwareView() {
  const t = useT(hardwareMessages);
  const [tab, setTab] = useState<Tab>('overview');
  const [reportKey, setReportKey] = useState(0);
  const hw = useApi((c, signal) => c.hardware({ signal }), [], { intervalMs: 15_000 });
  return (
    <Page
      id="hardware"
      tabs={
        <SegmentedTabs
          items={[
            { value: 'overview' as const, label: t('tab.overview') },
            { value: 'report' as const, label: t('tab.report') },
            { value: 'recommend' as const, label: t('tab.recommend') },
          ]}
          value={tab}
          onChange={setTab}
          aria-label={t('tab.overview')}
        />
      }
      actions={
        tab !== 'recommend' ? (
          <Button
            size="md"
            variant="outline"
            onClick={() => (tab === 'overview' ? hw.refetch() : setReportKey((k) => k + 1))}
          >
            <RefreshCw aria-hidden />
            {t('refresh')}
          </Button>
        ) : undefined
      }
    >
      {tab === 'overview' && <Overview hw={hw} />}
      {tab === 'report' && <ReportTab key={reportKey} />}
      {tab === 'recommend' && <RecommendTab />}
    </Page>
  );
}

function Overview({ hw }: { hw: ApiState<HardwareReport> }) {
  const t = useT(hardwareMessages);
  const go = useUi((s) => s.go);
  const system = useApi((c, signal) => c.system({ signal }), []);
  const runtimes = useApi((c, signal) => c.runtimes({ signal }), []);
  const h = hw.data;

  if (hw.error && !h) return <ErrorState error={hw.error} onRetry={hw.refetch} />;
  if (!h) {
    // Skeleton of the screen's shape: the tile row, then the panel pairs.
    return (
      <div role="status" aria-label={t('loading')} className="flex flex-col gap-4">
        <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
          {TILES.map(([label, icon], i) => (
            <MetricTile key={label} index={i} icon={icon} label={t(label)} value={null} loading />
          ))}
        </div>
        <div className="grid gap-4 lg:grid-cols-2">
          {[0, 1, 2, 3].map((i) => (
            <Skeleton key={i} className="min-h-48 rounded-xl" />
          ))}
        </div>
      </div>
    );
  }
  const snap = h.snapshot;
  return (
    <>
      {hw.error ? <ErrorState error={hw.error} onRetry={hw.refetch} compact /> : null}
      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        <MetricTile
          index={0}
          icon={MonitorCog}
          label={t('tile.class')}
          value={h.hardware_profile}
          hint={
            PROFILES.includes(h.hardware_profile)
              ? t(`profile.${h.hardware_profile}` as Msg)
              : t('profile.other')
          }
        />
        <MetricTile
          index={1}
          icon={Cpu}
          label={t('tile.cores')}
          value={num(h.usable_cores, 1)}
          hint={t('coresHint', {
            physical: snap.physical_cores,
            logical: snap.logical_cores,
            threads: h.default_threads,
          })}
        />
        <MetricTile
          index={2}
          icon={MemoryStick}
          label={t('tile.memory')}
          value={bytes(h.effective_ram_bytes)}
          hint={
            snap.ram_limit_bytes
              ? t('memHintCgroup', {
                  free: bytes(snap.ram_available_bytes),
                  limit: bytes(snap.ram_limit_bytes),
                })
              : t('memHint', { free: bytes(snap.ram_available_bytes) })
          }
        />
        <MetricTile
          index={3}
          icon={HardDrive}
          label={t('tile.gpu')}
          value={snap.gpus.length === 0 ? t('none') : String(snap.gpus.length)}
          hint={
            snap.gpus.length === 0 ? t('cpuInference') : snap.gpus.map((g) => g.name).join(', ')
          }
        />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <SectionPanel title={t('cpu.title')} subtitle={t('cpu.subtitle')}>
          <div className="flex flex-col gap-3">
            <KeyValueList
              items={[
                [t('cpu.model'), snap.cpu.model_name ?? t('cpu.undetected')],
                [t('cpu.arch'), snap.cpu.arch],
                [
                  t('cpu.cores'),
                  t('cpu.coresValue', {
                    physical: snap.physical_cores,
                    logical: snap.logical_cores,
                  }),
                ],
                [
                  t('cpu.affinity'),
                  t(h.topology.smt_in_affinity ? 'cpu.affinitySmt' : 'cpu.affinityValue', {
                    count: snap.affinity_cores,
                  }),
                ],
                [
                  t('cpu.quota'),
                  snap.cpu_quota_cores
                    ? t('cpu.quotaValue', { cores: num(snap.cpu_quota_cores, 1) })
                    : t('none'),
                ],
                [t('cpu.load'), snap.load_avg_1m === null ? null : num(snap.load_avg_1m, 2)],
                [t('cpu.method'), h.topology.method],
              ]}
            />
            {snap.cpu.features.length === 0 ? (
              <p className="text-xs text-muted-foreground">{t('cpu.noSimd')}</p>
            ) : (
              <div className="flex flex-wrap gap-1">
                {snap.cpu.features.map((f) => (
                  <Badge key={f} variant="outline">
                    {f}
                  </Badge>
                ))}
              </div>
            )}
          </div>
        </SectionPanel>

        <SectionPanel title={t('mem.title')} subtitle={t('mem.subtitle')}>
          <div className="flex flex-col gap-3">
            {h.effective_ram_bytes ? (
              <Meter
                label={t('mem.used')}
                ratio={1 - snap.ram_available_bytes / h.effective_ram_bytes}
                valueText={t('mem.usedValue', {
                  used: bytes(h.effective_ram_bytes - snap.ram_available_bytes),
                  total: bytes(h.effective_ram_bytes),
                })}
              />
            ) : null}
            <KeyValueList
              items={[
                [t('mem.host'), bytes(snap.host_ram_total_bytes)],
                [t('mem.available'), bytes(snap.ram_available_bytes)],
                [
                  'cgroup',
                  h.cgroup ? (
                    <span className="font-mono text-xs">
                      v{h.cgroup.version} {h.cgroup.path}
                    </span>
                  ) : (
                    t('none')
                  ),
                ],
                [
                  'memory.max',
                  h.cgroup?.memory_max_bytes
                    ? bytes(h.cgroup.memory_max_bytes)
                    : t('mem.unlimited'),
                ],
                ['memory.current', bytes(h.cgroup?.memory_current_bytes)],
                ['memory.peak', bytes(h.cgroup?.memory_peak_bytes)],
              ]}
            />
          </div>
        </SectionPanel>

        <SectionPanel
          title={t('gpu.title')}
          subtitle={t('gpu.subtitle')}
          bodyClassName="flex flex-1 flex-col"
        >
          {snap.gpus.length === 0 ? (
            <EmptyState
              className="p-6"
              icon={<MonitorCog className="size-6" aria-hidden />}
              title={t('gpu.none')}
              description={t('gpu.noneDesc')}
            />
          ) : (
            <div className="flex flex-col gap-4">
              {snap.gpus.map((g) => (
                <div key={g.index} className="flex flex-col gap-2">
                  <p className="text-sm font-medium">
                    #{g.index} {g.name}{' '}
                    <span className="text-xs font-normal text-muted-foreground">({g.vendor})</span>
                  </p>
                  {g.vram_total_bytes && g.vram_free_bytes !== null ? (
                    <Meter
                      label={t('gpu.vramUsed', { index: g.index })}
                      ratio={1 - g.vram_free_bytes / g.vram_total_bytes}
                    />
                  ) : null}
                  <p className="text-xs text-muted-foreground">
                    {t('gpu.vram', {
                      free: bytes(g.vram_free_bytes),
                      total: bytes(g.vram_total_bytes),
                      apis: g.apis.join(', ') || t('gpu.noApis'),
                    })}
                  </p>
                </div>
              ))}
            </div>
          )}
        </SectionPanel>

        <SectionPanel
          title={t('backends.title')}
          subtitle={t('backends.subtitle')}
          bodyClassName="flex flex-1 flex-col"
        >
          <QueryView
            state={runtimes}
            lines={4}
            isEmpty={(d) => !d.runtimes.some((r) => r.id === d.active)}
            empty={{
              icon: <Server className="size-6" aria-hidden />,
              title: t('backends.empty'),
              description: t('backends.emptyDesc'),
              action: (
                <Button variant="outline" size="md" onClick={() => go('runtimes')}>
                  {t('backends.open')}
                </Button>
              ),
            }}
          >
            {(d) => {
              const active = d.runtimes.find((r) => r.id === d.active);
              if (!active) return null;
              return (
                <KeyValueList
                  items={[
                    [t('backends.build'), active.version ?? active.id],
                    [t('backends.cpu'), active.cpu_variants.join(', ') || t('backends.cpuBase')],
                    [t('backends.gpu'), active.gpu_apis_built.join(', ') || t('backends.gpuNone')],
                    [t('backends.devices'), String(active.devices.length)],
                  ]}
                />
              );
            }}
          </QueryView>
        </SectionPanel>

        <SectionPanel title={t('limits.title')} subtitle={t('limits.subtitle')}>
          <QueryView state={system} lines={8}>
            {(sys) => (
              <KeyValueList
                items={[
                  [
                    t('limits.profile'),
                    `${sys.hardware_profile} · ${resourceProfileLabel(sys.resource_profile)}`,
                  ],
                  [t('limits.ram'), mib(sys.limits.ram_budget_mb)],
                  [t('limits.models'), String(sys.limits.max_loaded_models)],
                  [t('limits.parallel'), String(sys.limits.max_parallel_inference)],
                  [
                    t('limits.context'),
                    t('limits.contextValue', { count: sys.limits.max_context_tokens }),
                  ],
                  [t('limits.queue'), String(sys.limits.queue_capacity)],
                  [t('limits.tier'), sys.limits.max_neural_tier],
                  [t('limits.cache'), mib(sys.limits.runtime_cache_ram_mb)],
                ]}
              />
            )}
          </QueryView>
        </SectionPanel>

        {(h.notes.length > 0 || h.unknown.length > 0) && (
          <SectionPanel title={t('notes.title')} subtitle={t('notes.subtitle')}>
            <ul className="flex list-disc flex-col gap-1 pl-5 text-xs text-muted-foreground">
              {h.unknown.map((u) => (
                <li key={u} className="text-warning">
                  {t('notes.unknown', { field: u })}
                </li>
              ))}
              {h.notes.map((n) => (
                <li key={n}>{n}</li>
              ))}
            </ul>
          </SectionPanel>
        )}
      </div>
    </>
  );
}
