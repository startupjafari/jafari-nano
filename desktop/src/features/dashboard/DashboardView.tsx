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
import { Page, PageGrid, SPAN } from '../../components/Page';
import { KeyValues, Stat } from '../../components/data';
import { ErrorState, LoadingBlock } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, duration, mib, ms, num, percent, plural } from '../../lib/format';
import { SectionPanel } from '../../shared/ui/section-panel';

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
        <PageGrid>
          <ErrorState className={SPAN.full} error={system.error} onRetry={system.refetch} />
        </PageGrid>
      </Page>
    );
  }

  return (
    <Page id="dashboard">
      <PageGrid>
        {!sys ? (
          <div className={SPAN.full}>
            <LoadingBlock lines={6} />
          </div>
        ) : (
          <>
            <Stat
              className={SPAN.quarter}
              icon={<Gauge />}
              label="Движок"
              value={
                ready?.status === 'ready'
                  ? 'Готов'
                  : ready?.status === 'shutting_down'
                    ? 'Останавливается'
                    : 'Не готов'
              }
              tone={ready?.ready ? 'ok' : 'bad'}
              caption={`v${sys.version} · ${engineLabel(sys.engine)} · работает ${duration(health?.uptime_secs ?? sys.uptime_secs)}`}
            />
            <Stat
              className={SPAN.quarter}
              icon={<Layers />}
              label="Загруженная модель"
              value={sys.models_loaded[0] ?? 'нет'}
              caption={
                sys.models_loaded.length > 1
                  ? `и ещё ${sys.models_loaded.length - 1} · лимит ${sys.limits.max_loaded_models}`
                  : sys.models_loaded.length === 0
                    ? 'модели загружаются по запросу или вручную'
                    : `лимит ${sys.limits.max_loaded_models}`
              }
            />
            <Stat
              className={SPAN.quarter}
              icon={<Server />}
              label="Рантайм"
              value={sys.runtime ?? 'нет'}
              caption={
                sys.runtime
                  ? (sys.local_backend ?? 'локальный backend')
                  : (sys.runtime_note ?? 'локальный инференс недоступен')
              }
            />
            <Stat
              className={SPAN.quarter}
              icon={<Plug />}
              label="API"
              value={`${sys.api.bind}:${sys.api.port}`}
              caption={`${sys.api.auth_required ? 'с ключом' : 'без авторизации'} · чат ${chat ? 'доступен' : 'не подключён'}`}
            />

            <Stat
              className={SPAN.quarter}
              icon={<Cpu />}
              label="CPU демона"
              value={
                cores === null ? null : usable ? percent(cores / usable) : `${num(cores, 2)} ядра`
              }
              caption={
                cores === null
                  ? 'нужно два замера с интервалом 5 с'
                  : `${num(cores, 2)} из ${num(usable, 1)} ядер, среднее за 5 с`
              }
            />
            <Stat
              className={SPAN.quarter}
              icon={<MemoryStick />}
              label="RAM демона"
              value={rss === null ? null : bytes(rss)}
              caption={
                rss === null
                  ? 'RSS не измеряется на этой ОС'
                  : `RSS; бюджет движка ${mib(sys.limits.ram_budget_mb)}${
                      ramBudget ? ` (${percent(rss / ramBudget)})` : ''
                    }`
              }
            />
            <Stat
              className={SPAN.quarter}
              icon={<HardDrive />}
              label="Память хоста"
              value={hw ? bytes(hw.snapshot.ram_available_bytes) : null}
              caption={
                hw
                  ? `доступно из ${bytes(hw.effective_ram_bytes)}`
                  : hardware.error
                    ? 'ошибка запроса оборудования'
                    : 'загрузка…'
              }
            />
            <Stat
              className={SPAN.quarter}
              icon={<MonitorCog />}
              label="GPU / VRAM"
              value={
                gpu.length === 0 ? 'нет' : vramTotal ? bytes(vramFree) : (gpu[0]?.name ?? null)
              }
              caption={
                !hw
                  ? 'загрузка…'
                  : gpu.length === 0
                    ? 'GPU не обнаружен; инференс на CPU'
                    : vramTotal
                      ? `свободно из ${bytes(vramTotal)} · ${gpu.length} ${plural(gpu.length, 'устройство', 'устройства', 'устройств')}`
                      : 'объём VRAM не определён'
              }
            />

            <Stat
              className={SPAN.quarter}
              icon={<Activity />}
              label="Запросы инференса"
              value={metrics.data ? num(metrics.data.requests ?? 0) : null}
              caption={
                metrics.error
                  ? 'нет доступа к /metrics'
                  : metrics.data
                    ? `успешных ${num(metrics.data.succeeded ?? 0)} · с запуска демона`
                    : 'загрузка…'
              }
            />
            <Stat
              className={SPAN.quarter}
              icon={<Clock />}
              label="Средняя задержка"
              value={
                engine?.latency.avg_ms != null
                  ? ms(engine.latency.avg_ms)
                  : metrics.data?.avgLatencyMs != null
                    ? ms(metrics.data.avgLatencyMs)
                    : null
              }
              caption={
                engine?.latency.avg_ms != null
                  ? `движок, p95 ${ms(engine.latency.p95_ms)} · ${engine.latency.n} запросов`
                  : metrics.data?.avgLatencyMs != null
                    ? 'HTTP-обработчик; для потока — до начала ответа'
                    : 'запросов инференса ещё не было'
              }
            />
            <Stat
              className={SPAN.quarter}
              icon={<Zap />}
              label="Токенов в секунду"
              value={
                engine?.decode_tokens_per_s_avg != null
                  ? num(engine.decode_tokens_per_s_avg, 1)
                  : null
              }
              caption={
                !chat
                  ? 'движок не подключён к API'
                  : engine
                    ? engine.decode_tokens_per_s_avg == null
                      ? 'нейросетевых ответов ещё не было'
                      : `среднее декодирование · ${num(engine.completion_tokens)} токенов всего`
                    : 'API не отдаёт статистику движка (нужен GET /api/v1/stats)'
              }
            />
            <Stat
              className={SPAN.quarter}
              icon={<ListOrdered />}
              label="Очередь"
              value={`${sys.inference_queue_depth} / ${sys.limits.queue_capacity}`}
              caption={`в работе ${sys.requests_in_flight} · задач ${sys.jobs.running} + ${sys.jobs.queued} в очереди`}
            />

            <SectionPanel
              className={SPAN.half}
              title="Готовность"
              subtitle="Что демон может обслужить сейчас и почему (GET /ready)"
            >
              {ready ? (
                <div className="flex flex-col gap-3">
                  <KeyValues
                    items={[
                      ['Чат и completions', ready.capabilities.chat ? 'да' : 'нет'],
                      [
                        'Nano Router (model: auto)',
                        ready.capabilities.router ? 'да' : 'нет: закреплённая модель',
                      ],
                      ['Локальный инференс', ready.capabilities.local_inference ? 'да' : 'нет'],
                      ['Эмбеддинги', ready.capabilities.embeddings ? 'да' : 'нет'],
                      [
                        'Авторизация',
                        ready.capabilities.auth_required ? 'требуется' : 'не требуется',
                      ],
                      ['Профиль', `${sys.hardware_profile} · ${sys.resource_profile}`],
                    ]}
                  />
                  {ready.notes.length > 0 && (
                    <ul className="flex list-disc flex-col gap-1 pl-5 text-caption text-muted-foreground">
                      {ready.notes.map((n) => (
                        <li key={n}>{n}</li>
                      ))}
                    </ul>
                  )}
                </div>
              ) : (
                <LoadingBlock />
              )}
            </SectionPanel>
            <SectionPanel
              className={SPAN.half}
              title="Последние задачи"
              subtitle="Долгие операции демона: загрузка моделей, индексация, бенчмарки"
            >
              {running.error ? (
                <ErrorState error={running.error} onRetry={running.refetch} compact />
              ) : !running.data ? (
                <LoadingBlock />
              ) : running.data.length === 0 ? (
                <p className="text-body text-muted-foreground">Задач не было с запуска демона.</p>
              ) : (
                <div className="flex flex-col gap-2">
                  {running.data.map((j) => (
                    <JobCard key={j.id} job={j} />
                  ))}
                </div>
              )}
            </SectionPanel>
          </>
        )}
      </PageGrid>
    </Page>
  );
}

/** `System.engine`: which engine serves chat, if any. */
export function engineLabel(engine: string | null): string {
  if (engine === 'nano-engine') return 'Nano Router';
  if (engine === 'pinned-model') return 'без роутера';
  return engine ?? 'без движка';
}
