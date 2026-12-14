import { RefreshCw } from 'lucide-react';

import { NanoApiError } from '../../api/errors';
import { normalizeRouterStats } from '../../api/router';
import { Page, PageGrid, SPAN } from '../../components/Page';
import { Bars, KeyValues, Stat, Table } from '../../components/data';
import { ErrorState, LoadingBlock, Unavailable } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { ms, num, routeLabel, us } from '../../lib/format';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { SectionPanel } from '../../shared/ui/section-panel';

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

export function RouterView() {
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
        <PageGrid>
          <Unavailable
            className={SPAN.full}
            title="Маршрутизатор недоступен"
            reason={
              chat
                ? `Демон отвечает закреплённой моделью без Nano Router (движок pinned-model): статистики маршрутизации нет, GET /api/v1/router/stats отвечает 501. ${ready?.notes.join(' ') ?? ''}`
                : `Демон работает без движка: GET /api/v1/router/stats не смонтирован. ${ready?.notes.join(' ') ?? ''}`
            }
            endpoints={['GET /api/v1/router/stats (движок nano-engine)']}
          />
        </PageGrid>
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
      <PageGrid>
        {stats.error && !stats.data ? (
          <ErrorState className={SPAN.full} error={stats.error} onRetry={stats.refetch} />
        ) : !stats.data ? (
          <div className={SPAN.full}>
            <LoadingBlock lines={6} />
          </div>
        ) : !r ? (
          <Unavailable
            className={SPAN.full}
            title="Неизвестный формат статистики"
            reason="Ответ GET /api/v1/router/stats не похож ни на RouterStats, ни на EngineStats; Desktop не показывает то, чего не понимает."
          />
        ) : (
          <>
            <Stat
              className={SPAN.quarter}
              label="Решений"
              value={num(r.decisions)}
              caption={`в истории ${r.history_len} из ${r.history_capacity}`}
            />
            <Stat
              className={SPAN.quarter}
              label="Эскалации"
              value={num(r.escalations)}
              tone={r.escalations > 0 ? 'warn' : undefined}
              caption="перепланирования после провала валидации"
            />
            <Stat
              className={SPAN.quarter}
              label="Перепланирования"
              value={num(r.replans)}
              caption="маршрут не смог ответить (NotApplicable)"
            />
            <Stat
              className={SPAN.quarter}
              label="Время решения"
              value={r.latency.n ? us(r.latency.p50_us) : null}
              caption={
                r.latency.n
                  ? `p99 ${us(r.latency.p99_us)} · макс ${us(r.latency.max_us)}`
                  : 'решений ещё не было'
              }
            />

            <SectionPanel
              className={SPAN.half}
              title="Маршруты"
              subtitle="Какой путь решения выбирался (с запуска демона)"
            >
              <Bars data={r.by_route} label={routeLabel} />
            </SectionPanel>
            <SectionPanel
              className={SPAN.half}
              title="Классы задач"
              subtitle="Как маршрутизатор классифицировал запросы"
            >
              <Bars data={r.by_class} label={(k) => k} />
            </SectionPanel>
            <SectionPanel
              className={SPAN.half}
              title="Кто решал"
              subtitle="Стадия, принявшая решение: детектор, классификатор, запасной путь"
            >
              <div className="flex flex-col gap-4">
                <Bars data={r.by_stage} label={(k) => STAGE_LABELS[k] ?? k} />
                {Object.keys(r.by_detector).length > 0 && (
                  <div>
                    <p className="mb-2 text-label">Детекторы</p>
                    <Bars data={r.by_detector} label={(k) => k.replace(/^detector:/, '')} />
                  </div>
                )}
                <p className="text-caption text-muted-foreground">
                  Классификатор <code className="font-mono">{r.classifier_id}</code> ·{' '}
                  {num(r.classifier_bytes / 1024, 1)} КиБ
                </p>
              </div>
            </SectionPanel>
            <SectionPanel
              className={SPAN.half}
              title="Движок и валидация"
              subtitle="Итоги исполнения: ошибки, упрощения, эскалации валидации"
            >
              {e ? (
                <KeyValues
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
                <p className="text-body text-muted-foreground">
                  API отдаёт только статистику маршрутизатора, без итогов движка (успехи, ошибки,
                  упрощения). Ответы по отдельности видны в Playground.
                </p>
              )}
            </SectionPanel>

            <SectionPanel
              className={SPAN.full}
              title="История решений"
              subtitle="Последние решения (до 48 символов запроса); хранится в памяти демона до перезапуска"
              bodyClassName="px-2 py-1"
            >
              {recent.length === 0 ? (
                r.history_len > 0 ? (
                  <Unavailable
                    title="Записи истории не переданы"
                    reason={`Демон хранит ${r.history_len} решений, но ответ API не содержит самих записей.`}
                    endpoints={['GET /api/v1/router/stats (поле recent: DecisionRecord[])']}
                  />
                ) : (
                  <p className="px-2 py-2 text-body text-muted-foreground">
                    Решений ещё не было: задайте вопрос в Playground.
                  </p>
                )
              ) : (
                <Table
                  head={[
                    'Время',
                    'Запрос',
                    'Маршрут',
                    'Класс',
                    'Уверенность',
                    'Решил',
                    'Время решения',
                  ]}
                  rows={recent.map((d) => [
                    <span key="t" className="tabular-nums">
                      {timeFmt.format(new Date(d.unix_ms))}
                    </span>,
                    <span
                      key="p"
                      className="block max-w-72 truncate"
                      title={d.preview}
                      data-selectable
                    >
                      {d.preview}
                    </span>,
                    <Badge key="r">{routeLabel(d.route)}</Badge>,
                    d.class,
                    `${num(d.confidence * 100)} %`,
                    <code key="b" className="font-mono text-mono">
                      {d.decided_by}
                    </code>,
                    us(d.latency_us),
                  ])}
                />
              )}
              <p className="px-2 py-2 text-caption text-muted-foreground">
                Модель, причины и результат валидации по каждому ответу — под ответом в Playground
                («Почему этот маршрут»).
              </p>
            </SectionPanel>
          </>
        )}
      </PageGrid>
    </Page>
  );
}
