import { Gauge, MessageSquare, RefreshCw, RotateCcw, Split, Timer, TrendingUp } from 'lucide-react';

import { NanoApiError } from '../../api/errors';
import { normalizeRouterStats } from '../../api/router';
import { useUi } from '../../app/ui-store';
import { Page } from '../../components/Page';
import { ErrorState, Unavailable } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { ms, num, routeLabel, us } from '../../lib/format';
import { INTL_LOCALE, useLocale, useT } from '../../shared/lib/i18n';
import { cn } from '../../shared/lib/utils';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { BarList } from '../../shared/ui/chart';
import { EmptyState } from '../../shared/ui/empty-state';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { MetricTile } from '../../shared/ui/metric-tile';
import { SectionPanel } from '../../shared/ui/section-panel';
import { Skeleton } from '../../shared/ui/skeleton';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
  TableText,
} from '../../shared/ui/table';
import { routerMessages } from './messages';

const STAGES = new Set(['detector', 'classifier', 'fallback', 'forced']);

function bars(data: Record<string, number>, label: (k: string) => string) {
  return Object.entries(data).map(([key, value]) => ({ key, label: label(key), value }));
}

/** Loading: the shape of the screen — four tiles and four panels. */
function RouterSkeleton() {
  const t = useT(routerMessages);
  return (
    <div role="status" aria-label={t('loading')} className="flex flex-col gap-4">
      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        {[Split, TrendingUp, RotateCcw, Timer].map((icon, i) => (
          <MetricTile key={i} icon={icon} label="" value={null} loading />
        ))}
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        {Array.from({ length: 4 }, (_, i) => (
          <Skeleton key={i} className="h-48 rounded-xl motion-reduce:animate-none" />
        ))}
      </div>
    </div>
  );
}

export function RouterView() {
  const go = useUi((s) => s.go);
  const t = useT(routerMessages);
  const locale = useLocale();
  const timeFmt = new Intl.DateTimeFormat(INTL_LOCALE[locale], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
  const stageLabel = (k: string) =>
    STAGES.has(k) ? t(`stage.${k}` as keyof typeof routerMessages.ru) : k;
  const ready = useConnection((s) => s.ready);
  const chat = ready?.capabilities.chat ?? false;
  const routing = chat && ready?.capabilities.router === true;
  const stats = useApi(
    async (c, signal) => normalizeRouterStats(await c.routerStats({ signal })),
    [],
    {
      intervalMs: 5_000,
      enabled: routing,
    },
  );

  if (!routing || (stats.error instanceof NanoApiError && stats.error.code === 'unsupported')) {
    return (
      <Page id="router">
        <Unavailable
          title={t('unavailable')}
          reason={t(chat ? 'pinnedReason' : 'noEngineReason', {
            notes: ready?.notes.join(' ') ?? '',
          })}
          endpoints={[t('endpointEngine')]}
        />
      </Page>
    );
  }

  const r = stats.data?.router ?? null;
  const e = stats.data?.engine ?? null;
  const recent = stats.data?.recent ?? [];

  return (
    <Page
      id="router"
      actions={
        <Button size="md" variant="outline" onClick={stats.refetch}>
          <RefreshCw aria-hidden />
          {t('refresh')}
        </Button>
      }
    >
      {stats.error && !stats.data ? (
        <ErrorState error={stats.error} onRetry={stats.refetch} />
      ) : !stats.data ? (
        <RouterSkeleton />
      ) : !r ? (
        <Unavailable title={t('unknownFormat')} reason={t('unknownFormatReason')} />
      ) : (
        <>
          {stats.error ? <ErrorState error={stats.error} onRetry={stats.refetch} compact /> : null}
          <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
            <MetricTile
              icon={Split}
              label={t('decisions')}
              value={num(r.decisions)}
              hint={t('decisionsHint', { len: r.history_len, capacity: r.history_capacity })}
              index={0}
            />
            <MetricTile
              icon={TrendingUp}
              tone={r.escalations > 0 ? 'text-warning' : undefined}
              label={t('escalations')}
              value={num(r.escalations)}
              valueTone={r.escalations > 0 ? 'text-warning' : undefined}
              hint={t('escalationsHint')}
              index={1}
            />
            <MetricTile
              icon={RotateCcw}
              label={t('replans')}
              value={num(r.replans)}
              hint={t('replansHint')}
              index={2}
            />
            <MetricTile
              icon={Timer}
              label={t('decisionTime')}
              value={r.latency.n ? us(r.latency.p50_us) : null}
              hint={
                r.latency.n
                  ? t('decisionTimeHint', {
                      p99: us(r.latency.p99_us),
                      max: us(r.latency.max_us),
                    })
                  : t('noDecisions')
              }
              index={3}
            />
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <SectionPanel title={t('routes')} subtitle={t('routesSubtitle')}>
              <BarList items={bars(r.by_route, routeLabel)} emptyText={t('noDecisionsYet')} />
            </SectionPanel>
            <SectionPanel title={t('classes')} subtitle={t('classesSubtitle')}>
              <BarList items={bars(r.by_class, (k) => k)} emptyText={t('noDecisionsYet')} />
            </SectionPanel>
            <SectionPanel
              title={t('whoDecided')}
              subtitle={t('whoDecidedSubtitle')}
              bodyClassName="flex flex-col gap-4"
            >
              <BarList items={bars(r.by_stage, stageLabel)} emptyText={t('noDecisionsYet')} />
              {Object.keys(r.by_detector).length > 0 && (
                <div className="flex flex-col gap-2">
                  <p className="text-sm font-medium">{t('detectors')}</p>
                  <BarList items={bars(r.by_detector, (k) => k.replace(/^detector:/, ''))} />
                </div>
              )}
              <p className="text-xs text-muted-foreground">
                {t('classifier', { size: num(r.classifier_bytes / 1024, 1) }).split('{id}')[0]}
                <code className="font-mono" data-selectable>
                  {r.classifier_id}
                </code>
                {t('classifier', { size: num(r.classifier_bytes / 1024, 1) }).split('{id}')[1]}
              </p>
            </SectionPanel>
            <SectionPanel
              title={t('engine')}
              subtitle={t('engineSubtitle')}
              bodyClassName="flex flex-col"
            >
              {e ? (
                <KeyValueList
                  className="grid-cols-[minmax(8rem,14rem)_1fr]"
                  items={[
                    [
                      t('requests'),
                      t('requestsValue', {
                        total: num(e.requests),
                        ok: num(e.succeeded),
                        errors: num(e.errors),
                      }),
                    ],
                    [
                      t('errorsByCode'),
                      Object.entries(e.errors_by_code)
                        .map(([k, v]) => `${k}: ${v}`)
                        .join(', ') || t('none'),
                    ],
                    [
                      t('finalRoutes'),
                      Object.entries(e.by_route)
                        .map(([k, v]) => `${routeLabel(k)}: ${v}`)
                        .join(', ') || t('none'),
                    ],
                    [t('escalationsReplans'), `${num(e.escalations)} / ${num(e.replans)}`],
                    [t('degraded'), num(e.degraded)],
                    [
                      t('latency'),
                      e.latency.n
                        ? t('latencyValue', {
                            avg: ms(e.latency.avg_ms),
                            p95: ms(e.latency.p95_ms),
                          })
                        : t('noData'),
                    ],
                  ]}
                />
              ) : (
                <EmptyState
                  className="p-6"
                  icon={<Gauge className="size-6" aria-hidden />}
                  title={t('noEngineStats')}
                  description={t('noEngineStatsDesc')}
                />
              )}
            </SectionPanel>
          </div>

          <SectionPanel
            title={t('history')}
            subtitle={t('historySubtitle')}
            bodyClassName={recent.length > 0 ? 'p-0' : 'flex flex-col gap-3'}
          >
            {recent.length === 0 ? (
              r.history_len > 0 ? (
                <Unavailable
                  title={t('noRecords')}
                  reason={t('noRecordsReason', { count: r.history_len })}
                  endpoints={[t('endpointRecent')]}
                />
              ) : (
                <EmptyState
                  icon={<MessageSquare className="size-6" aria-hidden />}
                  title={t('noDecisionsYet')}
                  description={t('noDecisionsDesc')}
                  action={
                    <Button size="md" variant="outline" onClick={() => go('playground')}>
                      {t('openPlayground')}
                    </Button>
                  }
                />
              )
            ) : (
              <Table fixed scrollBody cols={['10%', 'auto', '17%', '11%', '13%', '12%', '14%']}>
                <TableHeader>
                  <TableRow>
                    <TableHead className="truncate">{t('col.time')}</TableHead>
                    <TableHead className="truncate">{t('col.request')}</TableHead>
                    <TableHead className="truncate">{t('col.route')}</TableHead>
                    <TableHead className="truncate">{t('col.class')}</TableHead>
                    <TableHead numeric className="truncate">
                      {t('col.confidence')}
                    </TableHead>
                    <TableHead className="truncate">{t('col.decidedBy')}</TableHead>
                    <TableHead numeric className="truncate">
                      {t('col.decisionTime')}
                    </TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {recent.map((d, i) => (
                    <TableRow key={`${d.unix_ms}-${i}`}>
                      <TableCell className="tabular-nums">
                        <TableText value={timeFmt.format(new Date(d.unix_ms))} />
                      </TableCell>
                      <TableCell data-selectable>
                        <TableText value={d.preview} />
                      </TableCell>
                      <TableCell>
                        <Badge>{routeLabel(d.route)}</Badge>
                      </TableCell>
                      <TableCell>
                        <TableText value={d.class} />
                      </TableCell>
                      <TableCell className="text-right tabular-nums">
                        {num(d.confidence * 100)} %
                      </TableCell>
                      <TableCell data-selectable>
                        <TableText value={d.decided_by} className="font-mono text-xs" />
                      </TableCell>
                      <TableCell className="text-right tabular-nums">{us(d.latency_us)}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
            <p
              className={cn(
                'text-xs text-muted-foreground',
                recent.length > 0 && 'border-t border-border px-4 py-3',
              )}
            >
              {t('footnote')}
            </p>
          </SectionPanel>
        </>
      )}
    </Page>
  );
}
