import { RefreshCw } from 'lucide-react';

import { Page, PageGrid, SPAN } from '../../components/Page';
import { KeyValues, Meter, Stat } from '../../components/data';
import { ErrorState, LoadingBlock, Unavailable } from '../../components/states';
import { useApi } from '../../hooks/useApi';
import { bytes, mib, num, resourceProfileLabel } from '../../lib/format';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { SectionPanel } from '../../shared/ui/section-panel';

const PROFILE_HINT: Record<string, string> = {
  A1: '1 vCPU / 2 ГБ',
  A: '2 vCPU / 2 ГБ',
  B: '4 vCPU / 4 ГБ',
  C: '8 ГБ',
  D: '16 ГБ+, GPU опционально',
};

export function HardwareView() {
  const hw = useApi((c, signal) => c.hardware({ signal }), [], { intervalMs: 15_000 });
  const system = useApi((c, signal) => c.system({ signal }), []);
  const runtimes = useApi((c, signal) => c.runtimes({ signal }), []);
  const h = hw.data;
  const sys = system.data;
  const active = runtimes.data?.runtimes.find((r) => r.id === runtimes.data?.active) ?? null;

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
      <PageGrid>
        {hw.error && !h ? (
          <ErrorState className={SPAN.full} error={hw.error} onRetry={hw.refetch} />
        ) : !h ? (
          <div className={SPAN.full}>
            <LoadingBlock lines={8} />
          </div>
        ) : (
          <>
            <Stat
              className={SPAN.quarter}
              label="Класс устройства"
              value={h.hardware_profile}
              caption={`${PROFILE_HINT[h.hardware_profile] ?? ''} · по эффективным лимитам`}
            />
            <Stat
              className={SPAN.quarter}
              label="Доступно ядер"
              value={num(h.usable_cores, 1)}
              caption={`${h.snapshot.physical_cores} физ. · ${h.snapshot.logical_cores} лог. · потоков по умолчанию ${h.default_threads}`}
            />
            <Stat
              className={SPAN.quarter}
              label="Память процесса"
              value={bytes(h.effective_ram_bytes)}
              caption={`свободно ${bytes(h.snapshot.ram_available_bytes)}${h.snapshot.ram_limit_bytes ? ` · лимит cgroup ${bytes(h.snapshot.ram_limit_bytes)}` : ''}`}
            />
            <Stat
              className={SPAN.quarter}
              label="GPU"
              value={h.snapshot.gpus.length === 0 ? 'нет' : String(h.snapshot.gpus.length)}
              caption={
                h.snapshot.gpus.length === 0
                  ? 'инференс на CPU (CPU-first)'
                  : h.snapshot.gpus.map((g) => g.name).join(', ')
              }
            />

            <SectionPanel
              className={SPAN.half}
              title="Процессор"
              subtitle="Что видит процесс демона (с учётом cgroup и affinity)"
            >
              <div className="flex flex-col gap-3">
                <KeyValues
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
                      h.snapshot.load_avg_1m === null ? '—' : num(h.snapshot.load_avg_1m, 2),
                    ],
                    ['Метод подсчёта ядер', h.topology.method],
                  ]}
                />
                <div className="flex flex-wrap gap-1">
                  {h.snapshot.cpu.features.length === 0 ? (
                    <span className="text-caption text-muted-foreground">
                      SIMD-расширения не обнаружены
                    </span>
                  ) : (
                    h.snapshot.cpu.features.map((f) => (
                      <Badge key={f} variant="outline">
                        {f}
                      </Badge>
                    ))
                  )}
                </div>
              </div>
            </SectionPanel>

            <SectionPanel
              className={SPAN.half}
              title="Память"
              subtitle="Хост и cgroup: размер «коробки», в которой живёт движок"
            >
              <div className="flex flex-col gap-3">
                <div className="grid gap-1">
                  <div className="flex justify-between text-caption text-muted-foreground">
                    <span>
                      Занято {bytes((h.effective_ram_bytes ?? 0) - h.snapshot.ram_available_bytes)}
                    </span>
                    <span>из {bytes(h.effective_ram_bytes)}</span>
                  </div>
                  <Meter
                    label="Занятая память"
                    value={
                      h.effective_ram_bytes
                        ? 1 - h.snapshot.ram_available_bytes / h.effective_ram_bytes
                        : null
                    }
                  />
                </div>
                <KeyValues
                  items={[
                    ['RAM хоста', bytes(h.snapshot.host_ram_total_bytes)],
                    ['Доступно сейчас', bytes(h.snapshot.ram_available_bytes)],
                    ['cgroup', h.cgroup ? `v${h.cgroup.version} ${h.cgroup.path}` : 'нет'],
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
              className={SPAN.half}
              title="GPU и VRAM"
              subtitle="Обнаружение не означает поддержку: её подтверждает сборка рантайма и тест (TD-022)"
            >
              {h.snapshot.gpus.length === 0 ? (
                <p className="text-body text-muted-foreground">GPU не обнаружен.</p>
              ) : (
                <div className="flex flex-col gap-3">
                  {h.snapshot.gpus.map((g) => (
                    <div key={g.index} className="flex flex-col gap-1">
                      <p className="text-label">
                        #{g.index} {g.name}{' '}
                        <span className="text-caption text-muted-foreground">({g.vendor})</span>
                      </p>
                      <Meter
                        label={`Занятая VRAM GPU ${g.index}`}
                        value={
                          g.vram_total_bytes && g.vram_free_bytes !== null
                            ? 1 - g.vram_free_bytes / g.vram_total_bytes
                            : null
                        }
                      />
                      <p className="text-caption text-muted-foreground">
                        VRAM: свободно {bytes(g.vram_free_bytes)} из {bytes(g.vram_total_bytes)} ·
                        API: {g.apis.join(', ') || 'не найдены'}
                      </p>
                    </div>
                  ))}
                </div>
              )}
            </SectionPanel>

            <SectionPanel
              className={SPAN.half}
              title="Backends"
              subtitle="Что умеет активная сборка llama.cpp на этой машине"
            >
              {runtimes.error ? (
                <ErrorState error={runtimes.error} onRetry={runtimes.refetch} compact />
              ) : !runtimes.data ? (
                <LoadingBlock />
              ) : !active ? (
                <p className="text-body text-muted-foreground">
                  Активной сборки нет: локальный нейросетевой инференс недоступен (раздел
                  «Рантаймы»).
                </p>
              ) : (
                <KeyValues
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
              )}
            </SectionPanel>

            <SectionPanel
              className={SPAN.half}
              title="Профиль и лимиты"
              subtitle="Действующие ограничения движка: класс устройства × ресурсный профиль"
            >
              {!sys ? (
                <LoadingBlock />
              ) : (
                <KeyValues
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
            </SectionPanel>

            <div className={`${SPAN.half} flex flex-col gap-(--gap)`}>
              {(h.notes.length > 0 || h.unknown.length > 0) && (
                <SectionPanel
                  title="Заметки обнаружения"
                  subtitle="Где обнаружение пошло запасным путём или не смогло определить значение"
                >
                  <ul className="flex list-disc flex-col gap-1 pl-5 text-caption text-muted-foreground">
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
          </>
        )}
      </PageGrid>
    </Page>
  );
}
