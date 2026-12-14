import { useState } from 'react';
import { AppWindow, Copy, Globe, KeyRound, Play, RefreshCw, Server, Square } from 'lucide-react';
import { toast } from 'sonner';

import { parsePrometheus, sumOf } from '../../api/metrics';
import type { OpenApiDoc } from '../../api/types';
import { Page } from '../../components/Page';
import { QueryView, Unavailable } from '../../components/states';
import { daemonLog } from '../../daemon/bridge';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { duration, num } from '../../lib/format';
import { cn } from '../../shared/lib/utils';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { CodeBlock } from '../../shared/ui/code-block';
import { Input } from '../../shared/ui/input';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { Label } from '../../shared/ui/label';
import { MetricTile } from '../../shared/ui/metric-tile';
import { SectionPanel } from '../../shared/ui/section-panel';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
  TableSkeletonRows,
  TableText,
} from '../../shared/ui/table';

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
  const address = hostPort(conn.baseUrl);
  const authRequired = conn.ready?.capabilities.auth_required ?? sys?.api.auth_required ?? false;

  return (
    <Page id="api">
      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        <MetricTile
          icon={Server}
          label="Сервер"
          value={conn.phase === 'connected' ? 'Работает' : 'Нет связи'}
          valueTone={conn.phase === 'connected' ? 'text-success' : 'text-destructive'}
          hint={
            conn.health
              ? `v${conn.health.version} · ${duration(conn.health.uptime_secs)}`
              : (conn.error ?? undefined)
          }
          index={0}
        />
        <MetricTile
          icon={Globe}
          label="Адрес"
          // Host in the value, port in the hint: «127.0.0.1:18690» does not fit a quarter tile.
          value={address.host}
          hint={
            sys
              ? `порт ${address.port} · bind ${sys.api.bind}:${sys.api.port}`
              : `порт ${address.port} · адрес подключения Desktop`
          }
          index={1}
        />
        <MetricTile
          icon={KeyRound}
          label="Авторизация"
          value={authRequired ? 'по ключу' : 'нет'}
          valueTone={authRequired && !conn.apiKey ? 'text-warning' : undefined}
          hint={
            authRequired
              ? conn.apiKey
                ? 'ключ введён (только в памяти)'
                : 'нужен ключ — введите ниже'
              : 'только localhost (127.0.0.1)'
          }
          index={2}
        />
        <MetricTile
          icon={AppWindow}
          label="Демон запущен"
          value={
            conn.mode === 'browser'
              ? 'вне Desktop'
              : conn.daemon?.owner === 'sidecar'
                ? 'Desktop'
                : conn.daemon?.owner === 'external'
                  ? 'отдельно'
                  : null
          }
          hint={
            conn.mode === 'browser'
              ? 'браузерный режим: управление процессом недоступно'
              : isSidecar
                ? 'sidecar: остановится при выходе из Desktop'
                : 'Desktop его не остановит'
          }
          index={3}
        />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <SectionPanel
          title="Подключение"
          subtitle="Desktop находит демон по daemon.json или запускает jafari-nano serve сам"
        >
          <div className="flex flex-col gap-4">
            <KeyValueList
              items={[
                ['URL', tech(conn.baseUrl)],
                ['PID', tech(conn.daemon?.pid ?? sys?.pid)],
                ['Каталог данных', tech(conn.daemon?.dataDir ?? sys?.data_dir)],
                [
                  'Бинарник',
                  conn.daemon?.binary
                    ? tech(conn.daemon.binary)
                    : conn.mode === 'browser'
                      ? 'не применяется'
                      : 'не найден',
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
              className="flex flex-col gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                conn.setApiKey(key);
                setKey('');
                toast.success(key.trim() ? 'Ключ применён' : 'Ключ убран');
              }}
            >
              <Label htmlFor="api-key">API-ключ</Label>
              <div className="flex items-center gap-2">
                <Input
                  id="api-key"
                  type="password"
                  autoComplete="off"
                  size="md"
                  placeholder={conn.apiKey ? '•••••••• (введён)' : 'Если демон требует ключ'}
                  value={key}
                  onChange={(e) => setKey(e.target.value)}
                  className="min-w-0 flex-1"
                />
                <Button size="md" variant="outline" type="submit">
                  <KeyRound aria-hidden />
                  {key.trim() ? 'Применить' : conn.apiKey ? 'Убрать ключ' : 'Применить'}
                </Button>
              </div>
            </form>
          </div>
        </SectionPanel>

        <SectionPanel
          title="Лимиты"
          subtitle="Защита демона: размер тела, частота, параллельность, тайм-ауты"
        >
          <QueryView state={system} lines={5}>
            {(d) => (
              <KeyValueList
                items={[
                  ['Размер тела', `${num(d.api.max_body_kb)} КиБ`],
                  ['Частота', `${num(d.api.rate_limit_per_minute)} запросов в минуту на клиента`],
                  ['Параллельных запросов', num(d.api.max_concurrent_requests)],
                  ['Тайм-аут запроса', `${num(d.api.request_timeout_secs)} с`],
                  ['Всего HTTP-запросов', `${num(d.http_requests_total)} (включая опросы Desktop)`],
                ]}
              />
            )}
          </QueryView>
        </SectionPanel>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="flex flex-col gap-4">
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
                <p className="text-sm text-muted-foreground">Нажмите «Показать».</p>
              ) : log.length === 0 ? (
                <p className="text-sm text-muted-foreground">Вывода нет.</p>
              ) : (
                <CodeBlock className="max-h-72">{log.join('\n')}</CodeBlock>
              )}
            </SectionPanel>
          )}
        </div>

        <SectionPanel
          title="Трафик"
          subtitle="Запросы по маршрутам с запуска демона (GET /metrics)"
          className="self-start"
          bodyClassName="flex flex-col p-0"
        >
          <QueryView
            state={traffic}
            isEmpty={(d) => d.routes.length === 0}
            empty={{
              title: 'Запросов не было',
              description: 'Маршруты появятся здесь после первых запросов к демону.',
            }}
            skeleton={
              <Table fixed cols={ROUTE_COLS}>
                <TrafficHead />
                <TableBody>
                  <TableSkeletonRows columns={3} rows={4} />
                </TableBody>
              </Table>
            }
          >
            {(d) => (
              <>
                <Table fixed cols={ROUTE_COLS}>
                  <TrafficHead />
                  <TableBody>
                    {d.routes.map((r) => (
                      <TableRow key={r.route}>
                        <TableCell>
                          <TableText value={r.route} className="font-mono text-xs" />
                        </TableCell>
                        <TableCell className="text-right tabular-nums">{num(r.total)}</TableCell>
                        <TableCell
                          className={cn(
                            'text-right tabular-nums',
                            r.errors > 0 && 'text-destructive',
                          )}
                        >
                          {num(r.errors)}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
                {Object.keys(d.rejected).length > 0 && (
                  <p className="border-t border-border px-4 py-3 text-xs text-muted-foreground">
                    Отклонено охраной:{' '}
                    {Object.entries(d.rejected)
                      .map(([k, v]) => `${k} ${num(v)}`)
                      .join(', ')}
                  </p>
                )}
              </>
            )}
          </QueryView>
        </SectionPanel>
      </div>

      <SectionPanel
        title="Документация"
        subtitle="Спецификация OpenAPI, которую отдаёт сам демон (GET /openapi.json)"
        bodyClassName="flex flex-col p-0"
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
          skeleton={
            <Table fixed cols={DOC_COLS}>
              <DocsHead />
              <TableBody>
                <TableSkeletonRows columns={3} rows={6} />
              </TableBody>
            </Table>
          }
        >
          {(d) => (
            <Table fixed cols={DOC_COLS}>
              <DocsHead />
              <TableBody>
                {operations(d.paths).map(({ path, method, summary }) => (
                  <TableRow key={`${method} ${path}`}>
                    <TableCell>
                      <Badge
                        variant={
                          method === 'get'
                            ? 'secondary'
                            : method === 'delete'
                              ? 'destructive'
                              : 'default'
                        }
                      >
                        {method.toUpperCase()}
                      </Badge>
                    </TableCell>
                    <TableCell>
                      <TableText value={path} className="font-mono text-xs" />
                    </TableCell>
                    <TableCell>
                      <TableText value={summary} className="text-muted-foreground" />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </QueryView>
      </SectionPanel>
    </Page>
  );
}

/** `http://127.0.0.1:8690` → host and port (the scheme's default port when none is given). */
function hostPort(url: string): { host: string; port: string } {
  const m = /^(https?):\/\/(\[[^\]]+\]|[^/:]+)(?::(\d+))?/.exec(url);
  if (!m) return { host: url, port: '—' };
  return { host: m[2]!, port: m[3] ?? (m[1] === 'https' ? '443' : '80') };
}

/** A technical value in the key-value list (URL, PID, path): mono, read character by character (D8). */
function tech(v: string | number | null | undefined) {
  return v === null || v === undefined || v === '' ? null : (
    <code className="font-mono text-xs">{v}</code>
  );
}

function TrafficHead() {
  return (
    <TableHeader>
      <TableRow>
        <TableHead>Маршрут</TableHead>
        <TableHead numeric>Запросов</TableHead>
        <TableHead numeric>Не 2xx</TableHead>
      </TableRow>
    </TableHeader>
  );
}

const ROUTE_COLS = ['50%', '25%', '25%'] as const;
const DOC_COLS = ['10%', '40%', '50%'] as const;

function DocsHead() {
  return (
    <TableHeader>
      <TableRow>
        <TableHead>Метод</TableHead>
        <TableHead>Путь</TableHead>
        <TableHead>Описание</TableHead>
      </TableRow>
    </TableHeader>
  );
}

const METHODS = ['get', 'post', 'put', 'delete', 'patch'];

/** The spec's operations in document order: one row per method of each path. */
function operations(
  paths: OpenApiDoc['paths'],
): { path: string; method: string; summary: string | null }[] {
  return Object.entries(paths).flatMap(([path, ops]) =>
    Object.entries(ops)
      .filter(([m]) => METHODS.includes(m))
      .map(([method, op]) => ({ path, method, summary: op.summary ?? op.description ?? null })),
  );
}
