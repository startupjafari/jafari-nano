import { Cpu, HardDrive, MemoryStick, MonitorCog, RefreshCw, Server } from 'lucide-react';

import { useUi } from '../../app/ui-store';
import { Page } from '../../components/Page';
import { ErrorState, QueryView, Unavailable } from '../../components/states';
import { useApi } from '../../hooks/useApi';
import { bytes, mib, num, resourceProfileLabel } from '../../lib/format';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Meter } from '../../shared/ui/chart/meter';
import { EmptyState } from '../../shared/ui/empty-state';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { MetricTile } from '../../shared/ui/metric-tile';
import { SectionPanel } from '../../shared/ui/section-panel';
import { Skeleton } from '../../shared/ui/skeleton';

const PROFILE_HINT: Record<string, string> = {
  A1: '1 vCPU / 2 ГБ',
  A: '2 vCPU / 2 ГБ',
  B: '4 vCPU / 4 ГБ',
  C: '8 ГБ',
  D: '16 ГБ+, GPU опционально',
};

const TILES = [
  ['Класс устройства', MonitorCog],
  ['Доступно ядер', Cpu],
  ['Память процесса', MemoryStick],
  ['GPU', HardDrive],
] as const;

export function HardwareView() {
  const go = useUi((s) => s.go);
  const hw = useApi((c, signal) => c.hardware({ signal }), [], { intervalMs: 15_000 });
  const system = useApi((c, signal) => c.system({ signal }), []);
  const runtimes = useApi((c, signal) => c.runtimes({ signal }), []);
  const h = hw.data;

  return (
    <Page
      id="hardware"
      actions={
        <Button size="md" variant="outline" onClick={hw.refetch}>
          <RefreshCw aria-hidden />
          Обновить
        </Button>
      }
    >
      {hw.error && !h ? (
        <ErrorState error={hw.error} onRetry={hw.refetch} />
      ) : !h ? (
        // Skeleton of the screen's shape: the tile row, then the panel pairs.
        <div role="status" aria-label="Загрузка" className="flex flex-col gap-4">
          <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
            {TILES.map(([label, icon], i) => (
              <MetricTile key={label} index={i} icon={icon} label={label} value={null} loading />
            ))}
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            {[0, 1, 2, 3].map((i) => (
              <Skeleton key={i} className="min-h-48 rounded-xl" />
            ))}
          </div>
        </div>
      ) : (
        <>
          {hw.error ? <ErrorState error={hw.error} onRetry={hw.refetch} compact /> : null}
          <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
            <MetricTile
              index={0}
              icon={MonitorCog}
              label="Класс устройства"
              value={h.hardware_profile}
              hint={PROFILE_HINT[h.hardware_profile] ?? 'по эффективным лимитам'}
            />
            <MetricTile
              index={1}
              icon={Cpu}
              label="Доступно ядер"
              value={num(h.usable_cores, 1)}
              hint={`${h.snapshot.physical_cores} физ. · ${h.snapshot.logical_cores} лог. · потоков ${h.default_threads}`}
            />
            <MetricTile
              index={2}
              icon={MemoryStick}
              label="Память процесса"
              value={bytes(h.effective_ram_bytes)}
              hint={`свободно ${bytes(h.snapshot.ram_available_bytes)}${h.snapshot.ram_limit_bytes ? ` · cgroup ${bytes(h.snapshot.ram_limit_bytes)}` : ''}`}
            />
            <MetricTile
              index={3}
              icon={HardDrive}
              label="GPU"
              value={h.snapshot.gpus.length === 0 ? 'нет' : String(h.snapshot.gpus.length)}
              hint={
                h.snapshot.gpus.length === 0
                  ? 'инференс на CPU'
                  : h.snapshot.gpus.map((g) => g.name).join(', ')
              }
            />
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <SectionPanel
              title="Процессор"
              subtitle="Что видит процесс демона (с учётом cgroup и affinity)"
            >
              <div className="flex flex-col gap-3">
                <KeyValueList
                  items={[
                    ['Модель', h.snapshot.cpu.model_name ?? 'не определена'],
                    ['Архитектура', h.snapshot.cpu.arch],
                    [
                      'Ядра',
                      `${h.snapshot.physical_cores} физических, ${h.snapshot.logical_cores} логических`,
                    ],
                    [
                      'Affinity',
                      `${h.snapshot.affinity_cores} CPU${h.topology.smt_in_affinity ? ', с SMT' : ''}`,
                    ],
                    [
                      'Квота CPU',
                      h.snapshot.cpu_quota_cores
                        ? `${num(h.snapshot.cpu_quota_cores, 1)} ядра`
                        : 'нет',
                    ],
                    [
                      'Загрузка (1 мин)',
                      h.snapshot.load_avg_1m === null ? null : num(h.snapshot.load_avg_1m, 2),
                    ],
                    ['Метод подсчёта ядер', h.topology.method],
                  ]}
                />
                {h.snapshot.cpu.features.length === 0 ? (
                  <p className="text-xs text-muted-foreground">SIMD-расширения не обнаружены</p>
                ) : (
                  <div className="flex flex-wrap gap-1">
                    {h.snapshot.cpu.features.map((f) => (
                      <Badge key={f} variant="outline">
                        {f}
                      </Badge>
                    ))}
                  </div>
                )}
              </div>
            </SectionPanel>

            <SectionPanel
              title="Память"
              subtitle="Хост и cgroup: размер «коробки», в которой живёт движок"
            >
              <div className="flex flex-col gap-3">
                {h.effective_ram_bytes ? (
                  <Meter
                    label="Занятая память"
                    ratio={1 - h.snapshot.ram_available_bytes / h.effective_ram_bytes}
                    valueText={`${bytes(h.effective_ram_bytes - h.snapshot.ram_available_bytes)} из ${bytes(h.effective_ram_bytes)}`}
                  />
                ) : null}
                <KeyValueList
                  items={[
                    ['RAM хоста', bytes(h.snapshot.host_ram_total_bytes)],
                    ['Доступно сейчас', bytes(h.snapshot.ram_available_bytes)],
                    [
                      'cgroup',
                      h.cgroup ? (
                        <span className="font-mono text-xs">
                          v{h.cgroup.version} {h.cgroup.path}
                        </span>
                      ) : (
                        'нет'
                      ),
                    ],
                    [
                      'memory.max',
                      h.cgroup?.memory_max_bytes ? bytes(h.cgroup.memory_max_bytes) : 'без лимита',
                    ],
                    ['memory.current', bytes(h.cgroup?.memory_current_bytes)],
                    ['memory.peak', bytes(h.cgroup?.memory_peak_bytes)],
                  ]}
                />
              </div>
            </SectionPanel>

            <SectionPanel
              title="GPU и VRAM"
              subtitle="Обнаружение не означает поддержку: её подтверждает сборка рантайма и тест (TD-022)"
              bodyClassName="flex flex-1 flex-col"
            >
              {h.snapshot.gpus.length === 0 ? (
                <EmptyState
                  className="p-6"
                  icon={<MonitorCog className="size-6" aria-hidden />}
                  title="GPU не обнаружен"
                  description="Инференс идёт на CPU. Какие ускорители умеет сборка llama.cpp — в разделе «Рантаймы»."
                />
              ) : (
                <div className="flex flex-col gap-4">
                  {h.snapshot.gpus.map((g) => (
                    <div key={g.index} className="flex flex-col gap-2">
                      <p className="text-sm font-medium">
                        #{g.index} {g.name}{' '}
                        <span className="text-xs font-normal text-muted-foreground">
                          ({g.vendor})
                        </span>
                      </p>
                      {g.vram_total_bytes && g.vram_free_bytes !== null ? (
                        <Meter
                          label={`Занятая VRAM GPU ${g.index}`}
                          ratio={1 - g.vram_free_bytes / g.vram_total_bytes}
                        />
                      ) : null}
                      <p className="text-xs text-muted-foreground">
                        VRAM: свободно {bytes(g.vram_free_bytes)} из {bytes(g.vram_total_bytes)} ·
                        API: {g.apis.join(', ') || 'не найдены'}
                      </p>
                    </div>
                  ))}
                </div>
              )}
            </SectionPanel>

            <SectionPanel
              title="Backends"
              subtitle="Что умеет активная сборка llama.cpp на этой машине"
              bodyClassName="flex flex-1 flex-col"
            >
              <QueryView
                state={runtimes}
                lines={4}
                isEmpty={(d) => !d.runtimes.some((r) => r.id === d.active)}
                empty={{
                  icon: <Server className="size-6" aria-hidden />,
                  title: 'Активной сборки нет',
                  description:
                    'Локальный нейросетевой инференс недоступен, пока не выбрана сборка llama.cpp.',
                  action: (
                    <Button variant="outline" size="md" onClick={() => go('runtimes')}>
                      Открыть «Рантаймы»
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
                        ['Сборка', active.version ?? active.id],
                        ['CPU', active.cpu_variants.join(', ') || 'базовый вариант'],
                        [
                          'GPU-библиотеки в сборке',
                          active.gpu_apis_built.join(', ') || 'нет (CPU-сборка)',
                        ],
                        ['Найдено устройств', String(active.devices.length)],
                      ]}
                    />
                  );
                }}
              </QueryView>
            </SectionPanel>

            <SectionPanel
              title="Профиль и лимиты"
              subtitle="Действующие ограничения движка: класс устройства × ресурсный профиль"
            >
              <QueryView state={system} lines={8}>
                {(sys) => (
                  <KeyValueList
                    items={[
                      [
                        'Профиль',
                        `${sys.hardware_profile} · ${resourceProfileLabel(sys.resource_profile)}`,
                      ],
                      ['Бюджет RAM', mib(sys.limits.ram_budget_mb)],
                      ['Моделей в памяти', String(sys.limits.max_loaded_models)],
                      ['Параллельный инференс', String(sys.limits.max_parallel_inference)],
                      ['Контекст', `${num(sys.limits.max_context_tokens)} токенов`],
                      ['Очередь', String(sys.limits.queue_capacity)],
                      ['Макс. уровень модели', sys.limits.max_neural_tier],
                      ['Кэш промпта рантайма', mib(sys.limits.runtime_cache_ram_mb)],
                    ]}
                  />
                )}
              </QueryView>
            </SectionPanel>

            <div className="flex flex-col gap-4">
              {(h.notes.length > 0 || h.unknown.length > 0) && (
                <SectionPanel
                  title="Заметки обнаружения"
                  subtitle="Где обнаружение пошло запасным путём или не смогло определить значение"
                >
                  <ul className="flex list-disc flex-col gap-1 pl-5 text-xs text-muted-foreground">
                    {h.unknown.map((u) => (
                      <li key={u} className="text-warning">
                        не определено: {u} (значение не используется)
                      </li>
                    ))}
                    {h.notes.map((n) => (
                      <li key={n}>{n}</li>
                    ))}
                  </ul>
                </SectionPanel>
              )}
              <Unavailable
                title="Рекомендации по оптимизации"
                reason="Оптимизатор (Phase 9) пока доступен только из CLI: API не отдаёт его рекомендации."
                endpoints={['GET /api/v1/optimize/recommendations']}
                cli="jafari-nano optimize recommend"
              />
            </div>
          </div>
        </>
      )}
    </Page>
  );
}
