import { useState } from 'react';
import { Copy, KeyRound, Play, RefreshCw, Square } from 'lucide-react';
import { toast } from 'sonner';

import { parsePrometheus, sumOf } from '../../api/metrics';
import { Page, PageGrid, SPAN } from '../../components/Page';
import { KeyValues, Stat, Table } from '../../components/data';
import { ErrorState, LoadingBlock, QueryView, Unavailable } from '../../components/states';
import { daemonLog } from '../../daemon/bridge';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { duration, num } from '../../lib/format';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Input } from '../../shared/ui/input';
import { SectionPanel } from '../../shared/ui/section-panel';

interface RouteTraffic {
  route: string;
  total: number;
  errors: number;
}

function trafficByRoute(text: string): {
  routes: RouteTraffic[];
  rejected: Record<string, number>;
  inFlight: number | null;
} {
  const s = parsePrometheus(text);
  const map = new Map<string, RouteTraffic>();
  for (const x of s) {
    if (x.name !== 'nano_http_requests_total') continue;
    const route = x.labels.route ?? '?';
    const r = map.get(route) ?? { route, total: 0, errors: 0 };
    r.total += x.value;
    if (!(x.labels.status ?? '').startsWith('2')) r.errors += x.value;
    map.set(route, r);
  }
  const rejected: Record<string, number> = {};
  for (const x of s)
    if (x.name === 'nano_http_rejected_total') rejected[x.labels.reason ?? '?'] = x.value;
  return {
    routes: [...map.values()].sort((a, b) => b.total - a.total),
    rejected,
    inFlight: sumOf(s, 'nano_http_in_flight'),
  };
}

export function ApiView() {
  const conn = useConnection();
  const system = useApi((c, signal) => c.system({ signal }), [], { intervalMs: 10_000 });
  const traffic = useApi(async (c, signal) => trafficByRoute(await c.metricsText({ signal })), [], {
    intervalMs: 10_000,
  });
  const spec = useApi((c, signal) => c.openapi({ signal }), []);
  const [key, setKey] = useState('');
  const [log, setLog] = useState<string[] | null>(null);
  const sys = system.data;
  const isSidecar = conn.mode === 'tauri' && conn.daemon?.owner === 'sidecar';
  const authRequired = conn.ready?.capabilities.auth_required ?? sys?.api.auth_required ?? false;

  return (
    <Page id="api">
      <PageGrid>
        <Stat
          className={SPAN.quarter}
          label="Сервер"
          value={conn.phase === 'connected' ? 'Работает' : 'Нет связи'}
          tone={conn.phase === 'connected' ? 'ok' : 'bad'}
          caption={
            conn.health
              ? `v${conn.health.version} · ${duration(conn.health.uptime_secs)}`
              : (conn.error ?? '')
          }
        />
        <Stat
          className={SPAN.quarter}
          label="Адрес"
          value={conn.baseUrl.replace(/^https?:\/\//, '')}
          caption={sys ? `bind ${sys.api.bind}, порт ${sys.api.port}` : 'адрес подключения Desktop'}
        />
        <Stat
          className={SPAN.quarter}
          label="Авторизация"
          value={authRequired ? 'по ключу' : 'нет'}
          caption={
            authRequired
              ? conn.apiKey
                ? 'ключ введён (только в памяти)'
                : 'нужен ключ — введите ниже'
              : 'только localhost (127.0.0.1)'
          }
          tone={authRequired && !conn.apiKey ? 'warn' : undefined}
        />
        <Stat
          className={SPAN.quarter}
          label="Демон запущен"
          value={
            conn.mode === 'browser'
              ? 'вне Desktop'
              : conn.daemon?.owner === 'sidecar'
                ? 'Desktop'
                : conn.daemon?.owner === 'external'
                  ? 'отдельно'
                  : '—'
          }
          caption={
            conn.mode === 'browser'
              ? 'браузерный режим: управление процессом недоступно'
              : isSidecar
                ? 'sidecar: остановится при выходе из Desktop'
                : 'Desktop его не остановит'
          }
        />

        <SectionPanel
          className={SPAN.half}
          title="Подключение"
          subtitle="Desktop находит демон по daemon.json или запускает jafari-nano serve сам"
        >
          <div className="flex flex-col gap-3">
            <KeyValues
              items={[
                [
                  'URL',
                  <code key="u" className="font-mono text-mono">
                    {conn.baseUrl}
                  </code>,
                ],
                ['PID', conn.daemon?.pid ?? sys?.pid ?? '—'],
                ['Каталог данных', conn.daemon?.dataDir ?? sys?.data_dir ?? '—'],
                [
                  'Бинарник',
                  conn.daemon?.binary ?? (conn.mode === 'browser' ? 'не применяется' : 'не найден'),
                ],
              ]}
            />
            {conn.mode === 'tauri' && (
              <div className="flex flex-wrap gap-2">
                {conn.phase !== 'connected' && (
                  <Button
                    size="md"
                    onClick={() => void conn.start()}
                    loading={conn.phase === 'starting'}
                    disabled={conn.busy}
                  >
                    <Play aria-hidden />
                    Запустить
                  </Button>
                )}
                {isSidecar && conn.daemon?.status === 'running' && (
                  <Button
                    size="md"
                    variant="destructive"
                    onClick={() => void conn.stop()}
                    disabled={conn.busy}
                  >
                    <Square aria-hidden />
                    Остановить sidecar
                  </Button>
                )}
                <Button
                  size="md"
                  variant="outline"
                  onClick={() => void conn.connect()}
                  disabled={conn.busy}
                >
                  <RefreshCw aria-hidden />
                  Переподключиться
                </Button>
              </div>
            )}
            <form
              className="flex flex-wrap items-center gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                conn.setApiKey(key);
                setKey('');
                toast.success(key.trim() ? 'Ключ применён' : 'Ключ убран');
              }}
            >
              <Input
                aria-label="API-ключ"
                type="password"
                autoComplete="off"
                placeholder={conn.apiKey ? '•••••••• (введён)' : 'API-ключ (если демон требует)'}
                value={key}
                onChange={(e) => setKey(e.target.value)}
                className="w-72"
              />
              <Button size="md" variant="outline" type="submit">
                <KeyRound aria-hidden />
                {key.trim() ? 'Применить' : conn.apiKey ? 'Убрать ключ' : 'Применить'}
              </Button>
            </form>
          </div>
        </SectionPanel>

        <SectionPanel
          className={SPAN.half}
          title="Лимиты"
          subtitle="Защита демона: размер тела, частота, параллельность, тайм-ауты"
        >
          {system.error && !sys ? (
            <ErrorState error={system.error} onRetry={system.refetch} compact />
          ) : !sys ? (
            <LoadingBlock />
          ) : (
            <KeyValues
              items={[
                ['Размер тела', `${num(sys.api.max_body_kb)} КиБ`],
                ['Частота', `${num(sys.api.rate_limit_per_minute)} запросов в минуту на клиента`],
                ['Параллельных запросов', num(sys.api.max_concurrent_requests)],
                ['Тайм-аут запроса', `${num(sys.api.request_timeout_secs)} с`],
                ['Всего HTTP-запросов', `${num(sys.http_requests_total)} (включая опросы Desktop)`],
              ]}
            />
          )}
        </SectionPanel>

        <div className={`${SPAN.half} flex flex-col gap-(--gap)`}>
          <Unavailable
            title="API-ключи"
            reason="Ключи создаются и отзываются только в CLI: секрет показывается один раз и хранится хэшем. API управления ключами нет."
            endpoints={['GET /api/v1/keys', 'POST /api/v1/keys', 'DELETE /api/v1/keys/{id}']}
            cli="jafari-nano api-keys create · api-keys list · api-keys revoke <id>"
          />
          <Unavailable
            title="Журнал демона"
            reason="API не отдаёт логи. Демон пишет их в <data_dir>/logs/jafari-nano.log (если включён logging.to_file)."
            endpoints={['GET /api/v1/logs']}
            cli="jafari-nano logs"
          />
          {isSidecar && (
            <SectionPanel
              title="Вывод sidecar"
              subtitle="Последние строки stderr процесса, запущенного Desktop"
              actions={
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={async () => setLog(await daemonLog().catch(() => []))}
                >
                  <RefreshCw aria-hidden />
                  Показать
                </Button>
              }
            >
              {log === null ? (
                <p className="text-body text-muted-foreground">Нажмите «Показать».</p>
              ) : log.length === 0 ? (
                <p className="text-body text-muted-foreground">Вывода нет.</p>
              ) : (
                <pre
                  className="max-h-72 overflow-auto rounded-md bg-muted p-2 font-mono text-mono"
                  data-selectable
                >
                  {log.join('\n')}
                </pre>
              )}
            </SectionPanel>
          )}
        </div>

        <SectionPanel
          className={SPAN.half}
          title="Трафик"
          subtitle="Запросы по маршрутам с запуска демона (GET /metrics)"
          bodyClassName="px-2 py-1"
        >
          <QueryView
            state={traffic}
            isEmpty={(d) => d.routes.length === 0}
            empty={{ title: 'Запросов не было' }}
          >
            {(d) => (
              <>
                <Table
                  head={['Маршрут', 'Запросов', 'Не 2xx']}
                  rows={d.routes.map((r) => [
                    <code key="r" className="font-mono text-mono">
                      {r.route}
                    </code>,
                    num(r.total),
                    r.errors ? (
                      <span key="e" className="text-destructive">
                        {num(r.errors)}
                      </span>
                    ) : (
                      '0'
                    ),
                  ])}
                />
                {Object.keys(d.rejected).length > 0 && (
                  <p className="px-2 py-2 text-caption text-muted-foreground">
                    Отклонено охраной:{' '}
                    {Object.entries(d.rejected)
                      .map(([k, v]) => `${k} ${v}`)
                      .join(', ')}
                  </p>
                )}
              </>
            )}
          </QueryView>
        </SectionPanel>

        <SectionPanel
          className={SPAN.full}
          title="Документация"
          subtitle="Спецификация OpenAPI, которую отдаёт сам демон (GET /openapi.json)"
          bodyClassName="px-2 py-1"
          actions={
            <Button
              size="sm"
              variant="ghost"
              onClick={async () => {
                try {
                  await navigator.clipboard.writeText(`${conn.baseUrl}/openapi.json`);
                  toast.success('Адрес скопирован');
                } catch {
                  toast.error('Буфер обмена недоступен');
                }
              }}
            >
              <Copy aria-hidden />
              Адрес спецификации
            </Button>
          }
        >
          <QueryView
            state={spec}
            isEmpty={(d) => Object.keys(d.paths ?? {}).length === 0}
            empty={{
              title: 'Спецификация пока пустая',
              description:
                'Демон отдаёт OpenAPI-документ без путей: docs/api/openapi.json ещё не заполнен (Phase 11).',
            }}
          >
            {(d) => (
              <Table
                head={['Метод', 'Путь', 'Описание']}
                rows={Object.entries(d.paths).flatMap(([path, ops]) =>
                  Object.entries(ops)
                    .filter(([m]) => ['get', 'post', 'put', 'delete', 'patch'].includes(m))
                    .map(([method, op]) => [
                      <Badge
                        key="m"
                        variant={
                          method === 'get'
                            ? 'secondary'
                            : method === 'delete'
                              ? 'destructive'
                              : 'default'
                        }
                      >
                        {method.toUpperCase()}
                      </Badge>,
                      <code key="p" className="font-mono text-mono" data-selectable>
                        {path}
                      </code>,
                      <span key="s" className="text-caption text-muted-foreground">
                        {op.summary ?? op.description ?? ''}
                      </span>,
                    ]),
                )}
              />
            )}
          </QueryView>
        </SectionPanel>
      </PageGrid>
    </Page>
  );
}
