import { useState } from 'react';
import {
  Activity,
  Clock,
  Cpu,
  Gauge,
  HardDrive,
  Layers,
  ListOrdered,
  MemoryStick,
  MonitorCog,
  Server,
  Plug,
  Zap,
} from 'lucide-react';

import { inferenceTraffic, parsePrometheus } from '../../api/metrics';
import { normalizeRouterStats } from '../../api/router';
import type { ProcessSample } from '../../api/types';
import { JobCard } from '../../components/JobCard';
import { Page } from '../../components/Page';
import { ErrorState, LoadingBlock, QueryView } from '../../components/states';
import { useUi } from '../../app/ui-store';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, duration, mib, ms, num, percent } from '../../lib/format';
import { translator, useT } from '../../shared/lib/i18n';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { MetricTile } from '../../shared/ui/metric-tile';
import { SectionPanel } from '../../shared/ui/section-panel';
import { Skeleton } from '../../shared/ui/skeleton';
import { dashboardMessages } from './messages';

const POLL = 5_000;

/** CPU use of the daemon process between two samples, in cores (measured, not estimated). */
export function cpuCores(prev: ProcessSample | null, cur: ProcessSample | null): number | null {
  if (!prev || !cur || prev.cpu_time_us === null || cur.cpu_time_us === null) return null;
  const wallUs = (cur.elapsed_ms - prev.elapsed_ms) * 1000;
  if (wallUs <= 0) return null;
  return Math.max(0, (cur.cpu_time_us - prev.cpu_time_us) / wallUs);
}

export function DashboardView() {
  const ready = useConnection((s) => s.ready);
  const health = useConnection((s) => s.health);
  const go = useUi((s) => s.go);
  const t = useT(dashboardMessages);
  const system = useApi((c, signal) => c.system({ signal }), [], { intervalMs: POLL });
  const hardware = useApi((c, signal) => c.hardware({ signal }), [], { intervalMs: 15_000 });
  const metrics = useApi(
    async (c, signal) => inferenceTraffic(parsePrometheus(await c.metricsText({ signal }))),
    [],
    { intervalMs: POLL },
  );
  const chat = ready?.capabilities.chat ?? false;
  // `/api/v1/router/stats` answers 501 for the pinned-model engine: ask only the router.
  const routing = chat && ready?.capabilities.router === true;
  const router = useApi(
    async (c, signal) => normalizeRouterStats(await c.routerStats({ signal })),
    [],
    { intervalMs: POLL, enabled: routing },
  );
  const running = useApi((c, signal) => c.jobs(undefined, 5, { signal }), [], { intervalMs: POLL });

  // CPU between consecutive polls (two real samples of the daemon's own counters).
  // Derived state from the previous render (React: "storing information from previous renders").
  const cur = system.data?.process ?? null;
  const [samples, setSamples] = useState<{
    prev: ProcessSample | null;
    last: ProcessSample | null;
  }>({
    prev: null,
    last: null,
  });
  if (cur && cur !== samples.last) setSamples({ prev: samples.last, last: cur });
  const cores = cpuCores(samples.prev, samples.last);
  const usable = hardware.data?.usable_cores ?? null;

  const sys = system.data;
  const hw = hardware.data;
  const engine = router.data?.engine ?? null;
  const gpu = hw?.snapshot.gpus ?? [];
  const vramTotal = gpu.reduce((s, g) => s + (g.vram_total_bytes ?? 0), 0);
  const vramFree = gpu.reduce((s, g) => s + (g.vram_free_bytes ?? 0), 0);
  const ramBudget = sys ? sys.limits.ram_budget_mb * 1024 * 1024 : null;
  const rss = sys?.process?.rss_bytes ?? null;

  if (system.error && !sys) {
    return (
      <Page id="dashboard">
        <ErrorState error={system.error} onRetry={system.refetch} />
      </Page>
    );
  }

  // Each tile waits only for its own source; until then it shows a skeleton of the number
  // with its real label (StudentHub: `MetricTile loading`). The row is a status region
  // while anything in it is still loading — the e2e `settled()` waits for it to go away.
  const hwLoading = !hw && !hardware.error;
  const metricsLoading = !metrics.data && !metrics.error;
  const engineLoading = routing && !router.data && !router.error;
  const tilesLoading = !sys || hwLoading || metricsLoading || engineLoading;
  const latencyMs = engine?.latency.avg_ms ?? metrics.data?.avgLatencyMs ?? null;
  const toRouter = routing ? () => go('router') : undefined;
  const muted = (v: string | null) => (v === null ? 'text-muted-foreground' : undefined);

  const cpuValue =
    cores === null ? null : usable ? percent(cores / usable) : t('cores', { value: num(cores, 2) });
  const rssValue = rss === null ? null : bytes(rss);
  const requests = metrics.data ? num(metrics.data.requests ?? 0) : null;
  const hostRam = hw ? bytes(hw.snapshot.ram_available_bytes) : null;
  const gpuValue = !hw
    ? null
    : gpu.length === 0
      ? t('none')
      : vramTotal
        ? bytes(vramFree)
        : (gpu[0]?.name ?? null);
  const latency = latencyMs === null ? null : ms(latencyMs);
  const tps =
    engine?.decode_tokens_per_s_avg != null ? num(engine.decode_tokens_per_s_avg, 1) : null;

  return (
    <Page id="dashboard">
      {/* Three per row until the window is wide (2xl), not four from xl like a numeric KPI row
          (§9.8): half of these values are strings — a model id, a runtime build, an address.
          MetricTile no longer wraps them (ellipsis + `title`, D14), but at a quarter of a
          1280 px window the model id and the address are cut to "qwen3.5-…", "127.0.0.1:…". */}
      <div
        className="grid grid-cols-2 gap-4 xl:grid-cols-3 2xl:grid-cols-4"
        role={tilesLoading ? 'status' : undefined}
        aria-label={tilesLoading ? t('loading') : undefined}
      >
        <MetricTile
          index={0}
          icon={Gauge}
          label={t('engine')}
          loading={!sys}
          value={
            ready?.status === 'ready'
              ? t('engine.ready')
              : ready?.status === 'shutting_down'
                ? t('engine.stopping')
                : t('engine.notReady')
          }
          valueTone={ready?.ready ? 'text-success' : 'text-destructive'}
          hint={
            sys &&
            `v${sys.version} · ${engineLabel(sys.engine)} · ${duration(health?.uptime_secs ?? sys.uptime_secs)}`
          }
        />
        <MetricTile
          index={1}
          icon={Layers}
          label={t('loadedModel')}
          loading={!sys}
          value={sys?.models_loaded[0] ?? t('none')}
          hint={
            sys &&
            (sys.models_loaded.length > 1
              ? t('loadedModel.more', {
                  count: sys.models_loaded.length - 1,
                  limit: sys.limits.max_loaded_models,
                })
              : sys.models_loaded.length === 0
                ? t('loadedModel.none')
                : t('loadedModel.limit', { limit: sys.limits.max_loaded_models }))
          }
          onSelect={() => go('models')}
        />
        <MetricTile
          index={2}
          icon={Server}
          label={t('runtime')}
          loading={!sys}
          value={sys?.runtime ?? t('none')}
          hint={
            sys &&
            (sys.runtime
              ? (sys.local_backend ?? t('runtime.localBackend'))
              : (sys.runtime_note ?? t('runtime.unavailable')))
          }
          onSelect={() => go('runtimes')}
        />
        <MetricTile
          index={3}
          icon={Plug}
          label="API"
          loading={!sys}
          value={sys ? `${sys.api.bind}:${sys.api.port}` : null}
          hint={
            sys &&
            t('api.hint', {
              auth: sys.api.auth_required ? t('api.withKey') : t('api.noAuth'),
              chat: chat ? t('api.chatOn') : t('api.chatOff'),
            })
          }
          onSelect={() => go('api')}
        />

        <MetricTile
          index={4}
          icon={Cpu}
          label={t('cpu')}
          loading={!sys}
          value={cpuValue}
          valueTone={muted(cpuValue)}
          hint={
            cores === null
              ? t('cpu.secondSample')
              : t('cpu.hint', { cores: num(cores, 2), usable: num(usable, 1) })
          }
        />
        <MetricTile
          index={5}
          icon={MemoryStick}
          label={t('ram')}
          loading={!sys}
          value={rssValue}
          valueTone={muted(rssValue)}
          hint={
            sys &&
            (rss === null
              ? t('ram.unmeasured')
              : t('ram.hint', {
                  budget: mib(sys.limits.ram_budget_mb),
                  share: ramBudget ? ` (${percent(rss / ramBudget)})` : '',
                }))
          }
        />
        <MetricTile
          index={6}
          icon={HardDrive}
          label={t('hostRam')}
          loading={hwLoading}
          value={hostRam}
          valueTone={muted(hostRam)}
          hint={
            hw ? t('hostRam.hint', { total: bytes(hw.effective_ram_bytes) }) : t('hardwareError')
          }
          onSelect={() => go('hardware')}
        />
        <MetricTile
          index={7}
          icon={MonitorCog}
          label="GPU / VRAM"
          loading={hwLoading}
          value={gpuValue}
          valueTone={muted(gpuValue)}
          hint={
            !hw
              ? t('hardwareError')
              : gpu.length === 0
                ? t('gpu.none')
                : vramTotal
                  ? t('gpu.free', { total: bytes(vramTotal), count: gpu.length })
                  : t('gpu.unknown')
          }
          onSelect={() => go('hardware')}
        />

        <MetricTile
          index={8}
          icon={Activity}
          label={t('requests')}
          loading={metricsLoading}
          value={requests}
          valueTone={muted(requests)}
          hint={
            metrics.data
              ? t('requests.hint', { count: num(metrics.data.succeeded ?? 0) })
              : t('requests.noMetrics')
          }
        />
        <MetricTile
          index={9}
          icon={Clock}
          label={t('latency')}
          loading={metricsLoading || engineLoading}
          value={latency}
          valueTone={muted(latency)}
          hint={
            engine?.latency.avg_ms != null
              ? t('latency.engine', { p95: ms(engine.latency.p95_ms), count: engine.latency.n })
              : metrics.data?.avgLatencyMs != null
                ? t('latency.http')
                : t('latency.none')
          }
          onSelect={toRouter}
        />
        <MetricTile
          index={10}
          icon={Zap}
          label={t('tps')}
          loading={engineLoading}
          value={tps}
          valueTone={muted(tps)}
          hint={
            !chat ? (
              t('tps.noEngine')
            ) : engine ? (
              engine.decode_tokens_per_s_avg == null ? (
                t('tps.none')
              ) : (
                t('tps.decode', { count: num(engine.completion_tokens) })
              )
            ) : (
              <>
                {t('tps.noApi')} <code className="font-mono">GET /api/v1/stats</code>
              </>
            )
          }
          onSelect={toRouter}
        />
        <MetricTile
          index={11}
          icon={ListOrdered}
          label={t('queue')}
          loading={!sys}
          value={sys ? `${sys.inference_queue_depth} / ${sys.limits.queue_capacity}` : null}
          hint={
            sys &&
            t('queue.hint', {
              inFlight: sys.requests_in_flight,
              running: sys.jobs.running,
              queued: sys.jobs.queued,
            })
          }
        />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <SectionPanel title={t('readiness')} subtitle={t('readiness.subtitle')}>
          {ready && sys ? (
            <div className="flex flex-col gap-3">
              <KeyValueList
                items={[
                  [t('readiness.chat'), ready.capabilities.chat ? t('yes') : t('no')],
                  [
                    'Nano Router (model: auto)',
                    ready.capabilities.router ? t('yes') : t('readiness.routerNo'),
                  ],
                  [t('readiness.local'), ready.capabilities.local_inference ? t('yes') : t('no')],
                  [t('readiness.embeddings'), ready.capabilities.embeddings ? t('yes') : t('no')],
                  [
                    t('readiness.auth'),
                    ready.capabilities.auth_required
                      ? t('readiness.authRequired')
                      : t('readiness.authNotRequired'),
                  ],
                  [t('readiness.profile'), `${sys.hardware_profile} · ${sys.resource_profile}`],
                ]}
              />
              {ready.notes.length > 0 && (
                <ul className="flex list-disc flex-col gap-1 pl-5 text-xs text-muted-foreground">
                  {ready.notes.map((n) => (
                    <li key={n}>{n}</li>
                  ))}
                </ul>
              )}
            </div>
          ) : (
            <LoadingBlock lines={6} />
          )}
        </SectionPanel>
        <SectionPanel
          title={t('jobs')}
          subtitle={t('jobs.subtitle')}
          bodyClassName="flex flex-1 flex-col"
          className="flex flex-col"
        >
          <QueryView
            state={running}
            isEmpty={(jobs) => jobs.length === 0}
            empty={{
              icon: <ListOrdered className="size-6" aria-hidden />,
              title: t('jobs.empty'),
              description: t('jobs.emptyDesc'),
            }}
            skeleton={
              <div className="flex flex-col gap-2">
                {[0, 1, 2].map((i) => (
                  <Skeleton key={i} className="h-16 rounded-xl" />
                ))}
              </div>
            }
          >
            {(jobs) => (
              <div className="flex flex-col gap-2">
                {jobs.map((j) => (
                  <JobCard key={j.id} job={j} />
                ))}
              </div>
            )}
          </QueryView>
        </SectionPanel>
      </div>
    </Page>
  );
}

/** `System.engine`: which engine serves chat, if any. */
export function engineLabel(engine: string | null): string {
  const t = translator(dashboardMessages);
  if (engine === 'nano-engine') return t('engine.router');
  if (engine === 'pinned-model') return t('engine.pinned');
  return engine ?? t('engine.none');
}
