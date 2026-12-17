import type { ReactNode } from 'react';
import { Globe, Layers, ListOrdered, RefreshCw, RotateCcw, Server } from 'lucide-react';

import { Page } from '../../components/Page';
import { ErrorState, QueryView } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, duration, num } from '../../lib/format';
import { useT } from '../../shared/lib/i18n';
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
import { runtimesMessages } from './messages';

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
  head: readonly (readonly [ColKey, boolean?])[];
  children: ReactNode;
}) {
  const t = useT(runtimesMessages);
  return (
    <Table fixed cols={cols}>
      <TableHeader>
        <TableRow>
          {head.map(([label, numeric]) => (
            <TableHead key={label} numeric={numeric}>
              {t(label)}
            </TableHead>
          ))}
        </TableRow>
      </TableHeader>
      <TableBody>{children}</TableBody>
    </Table>
  );
}

type ColKey = `col.${string}` & keyof typeof runtimesMessages.ru;

const BUILD_HEAD: readonly (readonly [ColKey, boolean?])[] = [
  ['col.build'],
  ['col.version'],
  ['col.gpuApi'],
  ['col.cpuVariants'],
  ['col.devices', true],
  ['col.status'],
];
const LOADED_HEAD: readonly (readonly [ColKey, boolean?])[] = [
  ['col.model'],
  ['col.pid', true],
  ['col.ram', true],
  ['col.idle', true],
  ['col.generations'],
];
const ENDPOINT_HEAD: readonly (readonly [ColKey, boolean?])[] = [
  ['col.model'],
  ['col.provider'],
  ['col.url'],
  ['col.remoteModel'],
];

const TILES = [
  ['tile.backend', Server],
  ['tile.loaded', Layers],
  ['tile.queue', ListOrdered],
  ['tile.restarts', RotateCcw],
] as const;

export function RuntimesView() {
  const ready = useConnection((s) => s.ready);
  const t = useT(runtimesMessages);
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
          {t('refresh')}
        </Button>
      }
    >
      {statusFailed ? (
        <ErrorState error={status.error} onRetry={status.refetch} />
      ) : !st ? (
        <div
          role="status"
          aria-label={t('loading')}
          className="grid grid-cols-2 gap-4 xl:grid-cols-4"
        >
          {TILES.map(([label, icon], i) => (
            <MetricTile key={label} index={i} icon={icon} label={t(label)} value={null} loading />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
          <MetricTile
            index={0}
            icon={Server}
            label={t('tile.backend')}
            value={st.local_backend ?? t('none')}
            valueTone={st.local_backend ? undefined : 'text-warning'}
            hint={st.runtime ? (st.runtime.version ?? st.runtime.id) : (st.note ?? t('noRuntime'))}
          />
          <MetricTile
            index={1}
            icon={Layers}
            label={t('tile.loaded')}
            value={String(st.loaded.length)}
            hint={st.loaded.map((l) => l.id).join(', ') || t('noneLoaded')}
          />
          <MetricTile
            index={2}
            icon={ListOrdered}
            label={t('tile.queue')}
            value={`${st.inference_queue_depth} / ${st.queue_capacity}`}
            hint={t('parallel', { count: st.max_parallel_inference })}
          />
          <MetricTile
            index={3}
            icon={RotateCcw}
            label={t('tile.restarts')}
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
                ? t('restartsHint', { crashes: st.stats.crashes, spawns: st.stats.spawns })
                : t('noSupervisor')
            }
          />
        </div>
      )}

      <SectionPanel
        title={t('builds')}
        subtitle={
          list.data ? (
            <>
              {t('buildsDir').split('{dir}')[0]}
              <code className="font-mono" data-selectable>
                {list.data.runtime_dir}
              </code>
              {t('buildsDir').split('{dir}')[1]}
            </>
          ) : (
            t('buildsSubtitle')
          )
        }
        bodyClassName={flushBuilds ? 'p-0' : 'flex flex-1 flex-col'}
      >
        <QueryView
          state={list}
          isEmpty={(d) => d.runtimes.length === 0}
          empty={{
            icon: <Server className="size-6" aria-hidden />,
            title: t('noBuilds'),
            // The directory itself is in the panel subtitle.
            description: t('noBuildsDesc', { cmd: 'jafari-nano doctor' }),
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
                          {t('active')}
                        </Badge>
                      )}
                    </div>
                  </TableCell>
                  <TableCell>
                    <TableText value={r.version} className="font-mono text-xs" />
                  </TableCell>
                  <TableCell>
                    <TableText value={r.gpu_apis_built.join(', ') || t('cpuOnly')} />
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
                            {t('probeError')}
                          </Badge>
                        </TooltipTrigger>
                        <TooltipContent className="max-w-sm">
                          <span className="font-mono break-all">{r.probe_error}</span>
                        </TooltipContent>
                      </Tooltip>
                    ) : (
                      <Badge variant="secondary">{t('probed')}</Badge>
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
            title={t('loaded')}
            subtitle={t('loadedSubtitle')}
            bodyClassName={st && st.loaded.length === 0 ? 'flex flex-1 flex-col' : 'p-0'}
          >
            {!st ? (
              <div role="status" aria-label={t('loading')}>
                <DataTable cols={LOADED_COLS} head={LOADED_HEAD}>
                  <TableSkeletonRows columns={LOADED_COLS.length} rows={2} />
                </DataTable>
              </div>
            ) : st.loaded.length === 0 ? (
              <EmptyState
                className="p-6"
                icon={<Layers className="size-6" aria-hidden />}
                title={t('noLoaded')}
                description={t('noLoadedDesc')}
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
                      {t('leases', { active: l.active_generations, leases: l.leases })}
                    </TableCell>
                  </TableRow>
                ))}
              </DataTable>
            )}
          </SectionPanel>
        )}

        <SectionPanel
          title={t('endpoints')}
          subtitle={t('endpointsSubtitle')}
          bodyClassName={flushEndpoints ? 'p-0' : 'flex flex-1 flex-col'}
        >
          <QueryView
            state={models}
            isEmpty={(d) => !d.some(isEndpoint)}
            empty={{
              icon: <Globe className="size-6" aria-hidden />,
              title: t('noEndpoints'),
              description: t('noEndpointsDesc'),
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
        title={t('diagnostics')}
        subtitle={t('diagnosticsSubtitle', { cmd: 'jafari-nano doctor' })}
      >
        <KeyValueList
          items={[
            [t('runtimeNote'), st ? (st.note ?? t('none')) : null],
            [
              t('readiness'),
              ready
                ? `${ready.status}${ready.notes.length ? ` — ${ready.notes.join('; ')}` : ''}`
                : null,
            ],
            [
              t('counters'),
              !st
                ? null
                : st.stats
                  ? t('countersValue', {
                      spawns: st.stats.spawns,
                      crashes: st.stats.crashes,
                      restarts: st.stats.restarts,
                      graceful: num(st.stats.graceful_cancels),
                      kills: num(st.stats.cancel_kills),
                    })
                  : t('none'),
            ],
            [
              t('probeErrors'),
              list.data
                ? list.data.runtimes
                    .filter((r) => r.probe_error)
                    .map((r) => `${r.id}: ${r.probe_error}`)
                    .join('; ') || t('none')
                : null,
            ],
          ]}
        />
      </SectionPanel>
    </Page>
  );
}
