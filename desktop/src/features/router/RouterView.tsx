import { Gauge, MessageSquare, RefreshCw, RotateCcw, Split, Timer, TrendingUp } from 'lucide-react';

import { NanoApiError } from '../../api/errors';
import { normalizeRouterStats } from '../../api/router';
import { useUi } from '../../app/ui-store';
import { Page } from '../../components/Page';
import { ErrorState, Unavailable } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { ms, num, routeLabel, us } from '../../lib/format';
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

const STAGE_LABELS: Record<string, string> = {
  detector: 'Детекторы',
  classifier: 'Классификатор',
  fallback: 'Запасной путь',
  forced: 'Принудительно',
};

const timeFmt = new Intl.DateTimeFormat('ru-RU', {
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
});

function bars(data: Record<string, number>, label: (k: string) => string) {
  return Object.entries(data).map(([key, value]) => ({ key, label: label(key), value }));
}

/** Loading: the shape of the screen — four tiles and four panels. */
function RouterSkeleton() {
  return (
    <div role="status" aria-label="Загрузка" className="flex flex-col gap-4">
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
          title="Маршрутизатор недоступен"
          reason={
            chat
              ? `Демон отвечает закреплённой моделью без Nano Router (движок pinned-model): статистики маршрутизации нет, GET /api/v1/router/stats отвечает 501. ${ready?.notes.join(' ') ?? ''}`
              : `Демон работает без движка: GET /api/v1/router/stats не смонтирован. ${ready?.notes.join(' ') ?? ''}`
          }
          endpoints={['GET /api/v1/router/stats (движок nano-engine)']}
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
          Обновить
        </Button>
      }
    >
      {stats.error && !stats.data ? (
        <ErrorState error={stats.error} onRetry={stats.refetch} />
      ) : !stats.data ? (
        <RouterSkeleton />
      ) : !r ? (
        <Unavailable
          title="Неизвестный формат статистики"
          reason="Ответ GET /api/v1/router/stats не похож ни на RouterStats, ни на EngineStats; Desktop не показывает то, чего не понимает."
        />
      ) : (
        <>
          {stats.error ? <ErrorState error={stats.error} onRetry={stats.refetch} compact /> : null}
          <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
            <MetricTile
              icon={Split}
              label="Решений"
              value={num(r.decisions)}
              hint={`в истории ${r.history_len} из ${r.history_capacity}`}
              index={0}
            />
            <MetricTile
              icon={TrendingUp}
              tone={r.escalations > 0 ? 'text-warning' : undefined}
              label="Эскалации"
              value={num(r.escalations)}
              valueTone={r.escalations > 0 ? 'text-warning' : undefined}
              hint="после провала валидации"
              index={1}
            />
            <MetricTile
              icon={RotateCcw}
              label="Перепланирования"
              value={num(r.replans)}
              hint="маршрут неприменим"
              index={2}
            />
            <MetricTile
              icon={Timer}
              label="Время решения"
              value={r.latency.n ? us(r.latency.p50_us) : null}
              hint={
                r.latency.n
                  ? `p99 ${us(r.latency.p99_us)} · макс ${us(r.latency.max_us)}`
                  : 'решений ещё не было'
              }
              index={3}
            />
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <SectionPanel
              title="Маршруты"
              subtitle="Какой путь решения выбирался (с запуска демона)"
            >
              <BarList items={bars(r.by_route, routeLabel)} emptyText="Решений ещё не было" />
            </SectionPanel>
            <SectionPanel title="Классы задач" subtitle="Как маршрутизатор классифицировал запросы">
              <BarList items={bars(r.by_class, (k) => k)} emptyText="Решений ещё не было" />
            </SectionPanel>
            <SectionPanel
              title="Кто решал"
              subtitle="Стадия, принявшая решение: детектор, классификатор, запасной путь"
              bodyClassName="flex flex-col gap-4"
            >
              <BarList
                items={bars(r.by_stage, (k) => STAGE_LABELS[k] ?? k)}
                emptyText="Решений ещё не было"
              />
              {Object.keys(r.by_detector).length > 0 && (
                <div className="flex flex-col gap-2">
                  <p className="text-sm font-medium">Детекторы</p>
                  <BarList items={bars(r.by_detector, (k) => k.replace(/^detector:/, ''))} />
                </div>
              )}
              <p className="text-xs text-muted-foreground">
                Классификатор{' '}
                <code className="font-mono" data-selectable>
                  {r.classifier_id}
                </code>{' '}
                · {num(r.classifier_bytes / 1024, 1)} КиБ
              </p>
            </SectionPanel>
            <SectionPanel
              title="Движок и валидация"
              subtitle="Итоги исполнения: ошибки, упрощения, эскалации валидации"
              bodyClassName="flex flex-col"
            >
              {e ? (
                <KeyValueList
                  className="grid-cols-[minmax(8rem,14rem)_1fr]"
                  items={[
                    [
                      'Запросов',
                      `${num(e.requests)} (успешно ${num(e.succeeded)}, ошибок ${num(e.errors)})`,
                    ],
                    [
                      'Ошибки по кодам',
                      Object.entries(e.errors_by_code)
                        .map(([k, v]) => `${k}: ${v}`)
                        .join(', ') || 'нет',
                    ],
                    [
                      'Итоговые маршруты',
                      Object.entries(e.by_route)
                        .map(([k, v]) => `${routeLabel(k)}: ${v}`)
                        .join(', ') || 'нет',
                    ],
                    ['Эскалации / перепланирования', `${num(e.escalations)} / ${num(e.replans)}`],
                    ['Упрощено из-за нагрузки', num(e.degraded)],
                    [
                      'Задержка',
                      e.latency.n
                        ? `средняя ${ms(e.latency.avg_ms)}, p95 ${ms(e.latency.p95_ms)}`
                        : 'нет данных',
                    ],
                  ]}
                />
              ) : (
                <EmptyState
                  className="p-6"
                  icon={<Gauge className="size-6" aria-hidden />}
                  title="Итогов движка нет"
                  description="API отдаёт только статистику маршрутизатора, без итогов движка (успехи, ошибки, упрощения). Ответы по отдельности видны в Playground."
                />
              )}
            </SectionPanel>
          </div>

          <SectionPanel
            title="История решений"
            subtitle="Последние решения (до 48 символов запроса); хранится в памяти демона до перезапуска"
            bodyClassName={recent.length > 0 ? 'p-0' : 'flex flex-col gap-3'}
          >
            {recent.length === 0 ? (
              r.history_len > 0 ? (
                <Unavailable
                  title="Записи истории не переданы"
                  reason={`Демон хранит ${r.history_len} решений, но ответ API не содержит самих записей.`}
                  endpoints={['GET /api/v1/router/stats (поле recent: DecisionRecord[])']}
                />
              ) : (
                <EmptyState
                  icon={<MessageSquare className="size-6" aria-hidden />}
                  title="Решений ещё не было"
                  description="Задайте вопрос в Playground — решение маршрутизатора появится здесь."
                  action={
                    <Button size="md" variant="outline" onClick={() => go('playground')}>
                      Открыть Playground
                    </Button>
                  }
                />
              )
            ) : (
              <Table fixed scrollBody cols={['10%', 'auto', '17%', '11%', '13%', '12%', '14%']}>
                <TableHeader>
                  <TableRow>
                    <TableHead className="truncate">Время</TableHead>
                    <TableHead className="truncate">Запрос</TableHead>
                    <TableHead className="truncate">Маршрут</TableHead>
                    <TableHead className="truncate">Класс</TableHead>
                    <TableHead numeric className="truncate">
                      Уверенность
                    </TableHead>
                    <TableHead className="truncate">Решил</TableHead>
                    <TableHead numeric className="truncate">
                      Время решения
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
              Модель, причины и результат валидации по каждому ответу — под ответом в Playground
              («Почему этот маршрут»).
            </p>
          </SectionPanel>
        </>
      )}
    </Page>
  );
}
