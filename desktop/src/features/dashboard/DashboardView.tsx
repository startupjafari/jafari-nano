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
import { bytes, duration, mib, ms, num, percent, plural } from '../../lib/format';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { MetricTile } from '../../shared/ui/metric-tile';
import { SectionPanel } from '../../shared/ui/section-panel';
import { Skeleton } from '../../shared/ui/skeleton';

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
    cores === null ? null : usable ? percent(cores / usable) : `${num(cores, 2)} ядра`;
  const rssValue = rss === null ? null : bytes(rss);
  const requests = metrics.data ? num(metrics.data.requests ?? 0) : null;
  const hostRam = hw ? bytes(hw.snapshot.ram_available_bytes) : null;
  const gpuValue = !hw
    ? null
    : gpu.length === 0
      ? 'нет'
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
        aria-label={tilesLoading ? 'Загрузка' : undefined}
      >
        <MetricTile
          index={0}
          icon={Gauge}
          label="Движок"
          loading={!sys}
          value={
            ready?.status === 'ready'
              ? 'Готов'
              : ready?.status === 'shutting_down'
                ? 'Останавливается'
                : 'Не готов'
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
          label="Загруженная модель"
          loading={!sys}
          value={sys?.models_loaded[0] ?? 'нет'}
          hint={
            sys &&
            (sys.models_loaded.length > 1
              ? `и ещё ${sys.models_loaded.length - 1} · лимит ${sys.limits.max_loaded_models}`
              : sys.models_loaded.length === 0
                ? 'загружается по запросу или вручную'
                : `лимит ${sys.limits.max_loaded_models}`)
          }
          onSelect={() => go('models')}
        />
        <MetricTile
          index={2}
          icon={Server}
          label="Рантайм"
          loading={!sys}
          value={sys?.runtime ?? 'нет'}
          hint={
            sys &&
            (sys.runtime
              ? (sys.local_backend ?? 'локальный backend')
              : (sys.runtime_note ?? 'локальный инференс недоступен'))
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
            `${sys.api.auth_required ? 'с ключом' : 'без авторизации'} · чат ${chat ? 'доступен' : 'не подключён'}`
          }
          onSelect={() => go('api')}
        />

        <MetricTile
          index={4}
          icon={Cpu}
          label="CPU демона"
          loading={!sys}
          value={cpuValue}
          valueTone={muted(cpuValue)}
          hint={
            cores === null
              ? 'нужен второй замер через 5 с'
              : `${num(cores, 2)} из ${num(usable, 1)} ядер за 5 с`
          }
        />
        <MetricTile
          index={5}
          icon={MemoryStick}
          label="RAM демона"
          loading={!sys}
          value={rssValue}
          valueTone={muted(rssValue)}
          hint={
            sys &&
            (rss === null
              ? 'RSS не измеряется на этой ОС'
              : `RSS · бюджет ${mib(sys.limits.ram_budget_mb)}${
                  ramBudget ? ` (${percent(rss / ramBudget)})` : ''
                }`)
          }
        />
        <MetricTile
          index={6}
          icon={HardDrive}
          label="Память хоста"
          loading={hwLoading}
          value={hostRam}
          valueTone={muted(hostRam)}
          hint={hw ? `доступно из ${bytes(hw.effective_ram_bytes)}` : 'ошибка запроса оборудования'}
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
              ? 'ошибка запроса оборудования'
              : gpu.length === 0
                ? 'GPU не обнаружен; инференс на CPU'
                : vramTotal
                  ? `свободно из ${bytes(vramTotal)} · ${gpu.length} ${plural(gpu.length, 'устройство', 'устройства', 'устройств')}`
                  : 'объём VRAM не определён'
          }
          onSelect={() => go('hardware')}
        />

        <MetricTile
          index={8}
          icon={Activity}
          label="Запросы инференса"
          loading={metricsLoading}
          value={requests}
          valueTone={muted(requests)}
          hint={
            metrics.data
              ? `успешных ${num(metrics.data.succeeded ?? 0)} · с запуска демона`
              : 'нет доступа к /metrics'
          }
        />
        <MetricTile
          index={9}
          icon={Clock}
          label="Средняя задержка"
          loading={metricsLoading || engineLoading}
          value={latency}
          valueTone={muted(latency)}
          hint={
            engine?.latency.avg_ms != null
              ? `движок · p95 ${ms(engine.latency.p95_ms)} · ${engine.latency.n} запросов`
              : metrics.data?.avgLatencyMs != null
                ? 'HTTP-обработчик, до начала ответа'
                : 'запросов инференса ещё не было'
          }
          onSelect={toRouter}
        />
        <MetricTile
          index={10}
          icon={Zap}
          label="Токенов в секунду"
          loading={engineLoading}
          value={tps}
          valueTone={muted(tps)}
          hint={
            !chat ? (
              'движок не подключён к API'
            ) : engine ? (
              engine.decode_tokens_per_s_avg == null ? (
                'нейросетевых ответов ещё не было'
              ) : (
                `декодирование · ${num(engine.completion_tokens)} токенов всего`
              )
            ) : (
              <>
                нет в API: <code className="font-mono">GET /api/v1/stats</code>
              </>
            )
          }
          onSelect={toRouter}
        />
        <MetricTile
          index={11}
          icon={ListOrdered}
          label="Очередь"
          loading={!sys}
          value={sys ? `${sys.inference_queue_depth} / ${sys.limits.queue_capacity}` : null}
          hint={
            sys &&
            `в работе ${sys.requests_in_flight} · задач ${sys.jobs.running} + ${sys.jobs.queued}`
          }
        />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <SectionPanel
          title="Готовность"
          subtitle="Что демон может обслужить сейчас и почему (GET /ready)"
        >
          {ready && sys ? (
            <div className="flex flex-col gap-3">
              <KeyValueList
                items={[
                  ['Чат и completions', ready.capabilities.chat ? 'да' : 'нет'],
                  [
                    'Nano Router (model: auto)',
                    ready.capabilities.router ? 'да' : 'нет: закреплённая модель',
                  ],
                  ['Локальный инференс', ready.capabilities.local_inference ? 'да' : 'нет'],
                  ['Эмбеддинги', ready.capabilities.embeddings ? 'да' : 'нет'],
                  ['Авторизация', ready.capabilities.auth_required ? 'требуется' : 'не требуется'],
                  ['Профиль', `${sys.hardware_profile} · ${sys.resource_profile}`],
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
          title="Последние задачи"
          subtitle="Долгие операции демона: загрузка моделей, индексация, бенчмарки"
          bodyClassName="flex flex-1 flex-col"
          className="flex flex-col"
        >
          <QueryView
            state={running}
            isEmpty={(jobs) => jobs.length === 0}
            empty={{
              icon: <ListOrdered className="size-6" aria-hidden />,
              title: 'Задач не было',
              description:
                'С запуска демона не было долгих операций. Загрузка модели, индексация или бенчмарк появятся здесь с прогрессом.',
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
  if (engine === 'nano-engine') return 'Nano Router';
  if (engine === 'pinned-model') return 'без роутера';
  return engine ?? 'без движка';
}
