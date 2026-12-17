import type { ReactNode } from 'react';
import { Brain, Database, Lightbulb, MessagesSquare, RefreshCw } from 'lucide-react';

import { Page } from '../../components/Page';
import { ErrorState, QueryView, Unavailable } from '../../components/states';
import { useApi } from '../../hooks/useApi';
import { bytes, num, percent } from '../../lib/format';
import { useT } from '../../shared/lib/i18n';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Meter } from '../../shared/ui/chart/meter';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { MetricTile } from '../../shared/ui/metric-tile';
import { SectionPanel } from '../../shared/ui/section-panel';
import { Skeleton } from '../../shared/ui/skeleton';
import {
  Table,
  TableBody,
  TableCell,
  TableEmpty,
  TableHead,
  TableHeader,
  TableRow,
  TableSkeletonRows,
} from '../../shared/ui/table';
import { memoryMessages } from './messages';

const LAYERS = new Set(['exact', 'retrieval', 'computation', 'semantic']);

const TILES = [
  ['tile.memory', Brain],
  ['tile.sessions', MessagesSquare],
  ['tile.facts', Lightbulb],
  ['tile.size', Database],
] as const;

const CACHE_COLS = ['13%', '11%', '11%', '10%', '15%', '9%', '9%', '22%'] as const;
const CACHE_HEAD = [
  ['col.layer'],
  ['col.state'],
  ['col.hits', true],
  ['col.misses', true],
  ['col.hitRate', true],
  ['col.entries', true],
  ['col.size', true],
  ['col.evicted', true],
] as const;

/** Cache layers: the header stays in place while the rows load (§9.7). */
function CacheTable({ children }: { children: ReactNode }) {
  const t = useT(memoryMessages);
  return (
    <Table fixed cols={CACHE_COLS}>
      <TableHeader>
        <TableRow>
          {CACHE_HEAD.map(([label, numeric]) => (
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

export function MemoryView() {
  const memory = useApi((c, signal) => c.memoryStats({ signal }), [], { intervalMs: 10_000 });
  const cache = useApi((c, signal) => c.cacheStats({ signal }), [], { intervalMs: 10_000 });
  const m = memory.data;
  const t = useT(memoryMessages);

  return (
    <Page
      id="memory"
      actions={
        <Button
          size="md"
          variant="outline"
          onClick={() => {
            memory.refetch();
            cache.refetch();
          }}
        >
          <RefreshCw aria-hidden />
          {t('refresh')}
        </Button>
      }
    >
      {memory.error && !m ? (
        <ErrorState error={memory.error} onRetry={memory.refetch} />
      ) : !m ? (
        <div role="status" aria-label={t('loading')} className="flex flex-col gap-4">
          <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
            {TILES.map(([label, icon], i) => (
              <MetricTile key={label} index={i} icon={icon} label={t(label)} value={null} loading />
            ))}
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            <Skeleton className="min-h-56 rounded-xl" />
            <Skeleton className="min-h-56 rounded-xl" />
          </div>
        </div>
      ) : (
        <>
          <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
            <MetricTile
              index={0}
              icon={Brain}
              label={t('tile.memory')}
              value={m.enabled ? t('enabled') : t('disabled')}
              valueTone={m.enabled ? 'text-success' : undefined}
              hint={m.enabled ? t('enabledHint') : 'memory.enabled = false'}
            />
            <MetricTile
              index={1}
              icon={MessagesSquare}
              label={t('tile.sessions')}
              value={num(m.sessions)}
              hint={t('sessionsHint', {
                messages: num(m.messages),
                expired: num(m.sessions_expired),
              })}
            />
            <MetricTile
              index={2}
              icon={Lightbulb}
              label={t('tile.facts')}
              value={num(m.facts)}
              hint={t('factsHint', { evicted: num(m.facts_evicted), refs: num(m.knowledge_refs) })}
            />
            <MetricTile
              index={3}
              icon={Database}
              label={t('tile.size')}
              value={bytes(m.bytes)}
              hint={
                m.max_bytes
                  ? t('sizeHint', { max: bytes(m.max_bytes), pct: percent(m.bytes / m.max_bytes) })
                  : t('noLimit')
              }
              progress={m.max_bytes ? Math.min(100, (m.bytes / m.max_bytes) * 100) : null}
            />
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            <SectionPanel title={t('workTitle')} subtitle={t('workSubtitle')}>
              <div className="flex flex-col gap-3">
                {m.max_bytes > 0 && (
                  <Meter
                    label={t('fill')}
                    ratio={m.bytes / m.max_bytes}
                    valueText={percent(m.bytes / m.max_bytes)}
                  />
                )}
                <KeyValueList
                  items={[
                    [t('appends'), num(m.appends)],
                    [t('contextBuilds'), num(m.context_builds)],
                    [t('truncated'), num(m.truncated_messages)],
                    [t('trimmed'), num(m.trimmed_messages)],
                    [t('compressions'), num(m.compressions)],
                    [t('summaries'), num(m.llm_summaries)],
                  ]}
                />
              </div>
            </SectionPanel>
            <div className="flex flex-col gap-4">
              <Unavailable
                title={t('unavail.items.title')}
                reason={t('unavail.items.reason')}
                endpoints={['GET /api/v1/memory/sessions', 'GET /api/v1/memory/facts']}
              />
              <Unavailable
                title={t('unavail.clear.title')}
                reason={t('unavail.clear.reason')}
                endpoints={['DELETE /api/v1/memory/sessions/{id}', 'POST /api/v1/memory/clear']}
                cli="jafari-nano config show"
              />
            </div>
          </div>
        </>
      )}

      <SectionPanel
        title={t('cachesTitle')}
        subtitle={
          cache.data
            ? cache.data.engine
              ? t('cachesEngine')
              : t('cachesLocal')
            : t('cachesDefault')
        }
        bodyClassName={
          (cache.error && !cache.data) || cache.data?.layers.length === 0
            ? 'flex flex-1 flex-col'
            : 'p-0'
        }
      >
        <QueryView
          state={cache}
          isEmpty={(d) => d.layers.length === 0}
          empty={{
            icon: <Database className="size-6" aria-hidden />,
            title: t('noLayersTitle'),
            description: t('noLayersDesc'),
          }}
          skeleton={
            <CacheTable>
              <TableSkeletonRows columns={CACHE_COLS.length} rows={4} />
            </CacheTable>
          }
        >
          {(d) => (
            <CacheTable>
              {d.layers.map((l) => (
                <TableRow key={l.layer} className="hover:bg-muted/40">
                  <TableCell className="font-medium">
                    {LAYERS.has(l.layer) ? t(`layer.${l.layer}` as 'layer.exact') : l.layer}
                  </TableCell>
                  <TableCell>
                    <Badge variant={l.enabled ? 'success' : 'secondary'}>
                      {l.enabled ? t('on') : t('off')}
                    </Badge>
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{num(l.hits)}</TableCell>
                  <TableCell className="text-right tabular-nums">{num(l.misses)}</TableCell>
                  <TableCell className="text-right tabular-nums">
                    {l.hits + l.misses === 0 ? <TableEmpty /> : percent(l.hit_rate, 1)}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{num(l.entries)}</TableCell>
                  <TableCell className="text-right tabular-nums">{bytes(l.bytes)}</TableCell>
                  <TableCell className="text-right tabular-nums">
                    {num(l.evictions)} / {num(l.expirations)}
                  </TableCell>
                </TableRow>
              ))}
            </CacheTable>
          )}
        </QueryView>
      </SectionPanel>
    </Page>
  );
}
