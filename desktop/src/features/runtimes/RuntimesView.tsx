import type { ReactNode } from 'react';
import { Globe, Layers, ListOrdered, RefreshCw, RotateCcw, Server } from 'lucide-react';

import { Page } from '../../components/Page';
import { ErrorState, QueryView } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, duration, num } from '../../lib/format';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { EmptyState } from '../../shared/ui/empty-state';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { MetricTile } from '../../shared/ui/metric-tile';
import { SectionPanel } from '../../shared/ui/section-panel';
import {
  Table,
  TableBody,
  TableCell,
  TableEmpty,
  TableHead,
  TableHeader,
  TableRow,
  TableSkeletonRows,
  TableText,
} from '../../shared/ui/table';
import { Tooltip, TooltipContent, TooltipTrigger } from '../../shared/ui/tooltip';

const BUILD_COLS = ['24%', '14%', '14%', '16%', '13%', '19%'] as const;
const LOADED_COLS = ['32%', '14%', '16%', '16%', '22%'] as const;
const ENDPOINT_COLS = ['24%', '18%', '34%', '24%'] as const;

/** A kit table whose header stays in place while rows load (§9.7: `TableSkeletonRows`). */
function DataTable({
  cols,
  head,
  children,
}: {
  cols: readonly string[];
  head: readonly (readonly [string, boolean?])[];
  children: ReactNode;
}) {
  return (
    <Table fixed cols={cols}>
      <TableHeader>
        <TableRow>
          {head.map(([label, numeric]) => (
            <TableHead key={label} numeric={numeric}>
              {label}
            </TableHead>
          ))}
        </TableRow>
      </TableHeader>
      <TableBody>{children}</TableBody>
    </Table>
  );
}

const BUILD_HEAD = [
  ['Сборка'],
  ['Версия'],
  ['GPU API'],
  ['CPU-варианты'],
  ['Устройства', true],
  ['Статус'],
] as const;
const LOADED_HEAD = [
  ['Модель'],
  ['PID', true],
  ['RAM', true],
  ['Простой', true],
  ['Генерации'],
] as const;
const ENDPOINT_HEAD = [['Модель'], ['Провайдер'], ['URL'], ['Удалённая модель']] as const;

const TILES = [
  ['Локальный backend', Server],
  ['Загружено экземпляров', Layers],
  ['Очередь генераций', ListOrdered],
  ['Перезапуски', RotateCcw],
] as const;

export function RuntimesView() {
  const ready = useConnection((s) => s.ready);
  const list = useApi((c, signal) => c.runtimes({ signal }), []);
  const status = useApi((c, signal) => c.runtimeStatus({ signal }), [], { intervalMs: 5_000 });
  const models = useApi((c, signal) => c.models({ signal }), []);
  const st = status.data;
  const statusFailed = Boolean(status.error) && !st;
  const isEndpoint = (m: NonNullable<typeof models.data>[number]) =>
    m.record.spec.source.kind === 'endpoint';
  // The panel body is flush (`p-0`) only around a table: the empty and error states keep
  // the panel's padding.
  const flushBuilds = !(list.error && !list.data) && list.data?.runtimes.length !== 0;
  const flushEndpoints =
    !(models.error && !models.data) && (models.data?.filter(isEndpoint).length ?? 1) > 0;

  return (
    <Page
      id="runtimes"
      actions={
        <Button
          size="md"
          variant="outline"
          onClick={() => {
            list.refetch();
            status.refetch();
          }}
        >
          <RefreshCw aria-hidden />
          Обновить
        </Button>
      }
    >
      {statusFailed ? (
        <ErrorState error={status.error} onRetry={status.refetch} />
      ) : !st ? (
        <div role="status" aria-label="Загрузка" className="grid grid-cols-2 gap-4 xl:grid-cols-4">
          {TILES.map(([label, icon], i) => (
            <MetricTile key={label} index={i} icon={icon} label={label} value={null} loading />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
          <MetricTile
            index={0}
            icon={Server}
            label="Локальный backend"
            value={st.local_backend ?? 'нет'}
            valueTone={st.local_backend ? undefined : 'text-warning'}
            hint={
              st.runtime ? (st.runtime.version ?? st.runtime.id) : (st.note ?? 'рантайм не найден')
            }
          />
          <MetricTile
            index={1}
            icon={Layers}
            label="Загружено экземпляров"
            value={String(st.loaded.length)}
            hint={st.loaded.map((l) => l.id).join(', ') || 'ни одного'}
          />
          <MetricTile
            index={2}
            icon={ListOrdered}
            label="Очередь генераций"
            value={`${st.inference_queue_depth} / ${st.queue_capacity}`}
            hint={`параллельно до ${st.max_parallel_inference}`}
          />
          <MetricTile
            index={3}
            icon={RotateCcw}
            label="Перезапуски"
            value={st.stats ? String(st.stats.restarts) : null}
            valueTone={
              !st.stats
                ? 'text-muted-foreground'
                : st.stats.crashes > 0
                  ? 'text-warning'
                  : undefined
            }
            hint={
              st.stats
                ? `падений ${st.stats.crashes} · запусков ${st.stats.spawns}`
                : 'нет супервизора: рантайм не подключён'
            }
          />
        </div>
      )}

      <SectionPanel
        title="Сборки llama.cpp"
        subtitle={
          list.data ? (
            <>
              Каталог{' '}
              <code className="font-mono" data-selectable>
                {list.data.runtime_dir}
              </code>
              ; каждая сборка проверена запуском --version
            </>
          ) : (
            'Зафиксированные сборки в каталоге рантаймов; каждая проверена запуском --version'
          )
        }
        bodyClassName={flushBuilds ? 'p-0' : 'flex flex-1 flex-col'}
      >
        <QueryView
          state={list}
          isEmpty={(d) => d.runtimes.length === 0}
          empty={{
            icon: <Server className="size-6" aria-hidden />,
            title: 'Сборок нет',
            // The directory itself is in the panel subtitle.
            description:
              'Каталог рантаймов пуст. Без рантайма демон отвечает алгоритмами, поиском и кэшем, но не нейросетью. Проверьте: jafari-nano doctor.',
          }}
          skeleton={
            <DataTable cols={BUILD_COLS} head={BUILD_HEAD}>
              <TableSkeletonRows columns={BUILD_COLS.length} rows={3} />
            </DataTable>
          }
        >
          {(d) => (
            <DataTable cols={BUILD_COLS} head={BUILD_HEAD}>
              {d.runtimes.map((r) => (
                <TableRow key={r.id} className="hover:bg-muted/40">
                  <TableCell>
                    <div className="flex min-w-0 items-center gap-2">
                      <TableText value={r.id} className="font-medium" />
                      {d.active === r.id && (
                        <Badge variant="success" className="shrink-0">
                          активна
                        </Badge>
                      )}
                    </div>
                  </TableCell>
                  <TableCell>
                    <TableText value={r.version} className="font-mono text-xs" />
                  </TableCell>
                  <TableCell>
                    <TableText value={r.gpu_apis_built.join(', ') || 'только CPU'} />
                  </TableCell>
                  <TableCell>
                    <TableText value={r.cpu_variants.join(', ')} />
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{r.devices.length}</TableCell>
                  <TableCell>
                    {r.probe_error ? (
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <Badge
                            variant="destructive"
                            tabIndex={0}
                            className="outline-none focus-visible:ring-4 focus-visible:ring-ring/20"
                          >
                            ошибка проверки
                          </Badge>
                        </TooltipTrigger>
                        <TooltipContent className="max-w-sm">
                          <span className="font-mono break-all">{r.probe_error}</span>
                        </TooltipContent>
                      </Tooltip>
                    ) : (
                      <Badge variant="secondary">проверена</Badge>
                    )}
                  </TableCell>
                </TableRow>
              ))}
            </DataTable>
          )}
        </QueryView>
      </SectionPanel>

      <div className="grid gap-4 lg:grid-cols-2">
        {!statusFailed && (
          <SectionPanel
            title="Загруженные экземпляры"
            subtitle="Дочерние процессы llama-server под супервизором демона"
            bodyClassName={st && st.loaded.length === 0 ? 'flex flex-1 flex-col' : 'p-0'}
          >
            {!st ? (
              <div role="status" aria-label="Загрузка">
                <DataTable cols={LOADED_COLS} head={LOADED_HEAD}>
                  <TableSkeletonRows columns={LOADED_COLS.length} rows={2} />
                </DataTable>
              </div>
            ) : st.loaded.length === 0 ? (
              <EmptyState
                className="p-6"
                icon={<Layers className="size-6" aria-hidden />}
                title="Ни одна модель не загружена"
                description="Модель поднимается по первому запросу к ней или вручную в разделе «Модели»."
              />
            ) : (
              <DataTable cols={LOADED_COLS} head={LOADED_HEAD}>
                {st.loaded.map((l) => (
                  <TableRow key={l.id} className="hover:bg-muted/40">
                    <TableCell>
                      <TableText value={l.id} className="font-medium" />
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs tabular-nums">
                      {l.pid ?? <TableEmpty className="font-sans text-sm" />}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {bytes(
                        l.footprint.weights_bytes +
                          l.footprint.kv_bytes +
                          l.footprint.compute_bytes +
                          l.footprint.overhead_bytes -
                          l.footprint.vram_bytes,
                      )}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {duration(l.idle_secs)}
                    </TableCell>
                    <TableCell className="tabular-nums">
                      {l.active_generations} · аренд {l.leases}
                    </TableCell>
                  </TableRow>
                ))}
              </DataTable>
            )}
          </SectionPanel>
        )}

        <SectionPanel
          title="Внешние серверы"
          subtitle="Модели за OpenAI-совместимыми endpoint'ами (внешний llama-server, Ollama, удалённые API)"
          bodyClassName={flushEndpoints ? 'p-0' : 'flex flex-1 flex-col'}
        >
          <QueryView
            state={models}
            isEmpty={(d) => !d.some(isEndpoint)}
            empty={{
              icon: <Globe className="size-6" aria-hidden />,
              title: 'Внешних серверов нет',
              description:
                'Провайдеры задаются в конфигурации демона, в секции [inference]; удалённые выключены по умолчанию (TD-023).',
            }}
            skeleton={
              <DataTable cols={ENDPOINT_COLS} head={ENDPOINT_HEAD}>
                <TableSkeletonRows columns={ENDPOINT_COLS.length} rows={2} />
              </DataTable>
            }
          >
            {(d) => (
              <DataTable cols={ENDPOINT_COLS} head={ENDPOINT_HEAD}>
                {d.filter(isEndpoint).map((m) => (
                  <TableRow key={m.record.spec.id} className="hover:bg-muted/40">
                    <TableCell>
                      <TableText value={m.record.spec.id} className="font-medium" />
                    </TableCell>
                    <TableCell>
                      <TableText value={m.record.spec.source.provider} />
                    </TableCell>
                    <TableCell>
                      <TableText value={m.record.spec.source.url} className="font-mono text-xs" />
                    </TableCell>
                    <TableCell>
                      <TableText value={m.record.spec.source.remote_model} />
                    </TableCell>
                  </TableRow>
                ))}
              </DataTable>
            )}
          </QueryView>
        </SectionPanel>
      </div>

      <SectionPanel
        title="Диагностика"
        subtitle="Что демон сообщает о рантайме и готовности; полная проверка окружения — jafari-nano doctor"
      >
        <KeyValueList
          items={[
            ['Заметка рантайма', st ? (st.note ?? 'нет') : null],
            [
              'Готовность',
              ready
                ? `${ready.status}${ready.notes.length ? ` — ${ready.notes.join('; ')}` : ''}`
                : null,
            ],
            [
              'Счётчики супервизора',
              !st
                ? null
                : st.stats
                  ? `запусков ${st.stats.spawns}, падений ${st.stats.crashes}, перезапусков ${st.stats.restarts}, мягких отмен ${num(st.stats.graceful_cancels)}, принудительных ${num(st.stats.cancel_kills)}`
                  : 'нет',
            ],
            [
              'Ошибки проверки сборок',
              list.data
                ? list.data.runtimes
                    .filter((r) => r.probe_error)
                    .map((r) => `${r.id}: ${r.probe_error}`)
                    .join('; ') || 'нет'
                : null,
            ],
          ]}
        />
      </SectionPanel>
    </Page>
  );
}
