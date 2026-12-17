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
import { useT } from '../../shared/lib/i18n';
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
import { apiViewMessages } from './messages';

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
  const t = useT(apiViewMessages);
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
          label={t('tile.server')}
          value={conn.phase === 'connected' ? t('running') : t('offline')}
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
          label={t('tile.address')}
          // Host in the value, port in the hint: «127.0.0.1:18690» does not fit a quarter tile.
          value={address.host}
          hint={
            sys
              ? t('portBind', { port: address.port, bind: `${sys.api.bind}:${sys.api.port}` })
              : conn.mode === 'web'
                ? t('portWeb', { port: address.port })
                : t('portDesktop', { port: address.port })
          }
          index={1}
        />
        <MetricTile
          icon={KeyRound}
          label={t('tile.auth')}
          value={authRequired ? t('byKey') : t('none')}
          valueTone={authRequired && !conn.apiKey ? 'text-warning' : undefined}
          hint={
            authRequired ? (conn.apiKey ? t('keyEntered') : t('keyNeeded')) : t('localhostOnly')
          }
          index={2}
        />
        <MetricTile
          icon={AppWindow}
          label={t('tile.started')}
          value={
            conn.mode === 'browser'
              ? t('outsideDesktop')
              : conn.mode === 'web'
                ? t('thisServer')
                : conn.daemon?.owner === 'sidecar'
                  ? 'Desktop'
                  : conn.daemon?.owner === 'external'
                    ? t('startedSeparately')
                    : null
          }
          hint={
            conn.mode === 'browser'
              ? t('browserHint')
              : conn.mode === 'web'
                ? t('webHint')
                : isSidecar
                  ? t('sidecarHint')
                  : t('externalHint')
          }
          index={3}
        />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <SectionPanel
          title={t('connTitle')}
          subtitle={
            conn.mode === 'web'
              ? t('connSubtitleWeb')
              : conn.mode === 'browser'
                ? t('connSubtitleBrowser')
                : t('connSubtitle', { cmd: 'jafari-nano serve' })
          }
        >
          <div className="flex flex-col gap-4">
            <KeyValueList
              items={[
                ['URL', tech(conn.baseUrl)],
                ['PID', tech(conn.daemon?.pid ?? sys?.pid)],
                [t('dataDir'), tech(conn.daemon?.dataDir ?? sys?.data_dir)],
                [
                  t('binary'),
                  conn.daemon?.binary
                    ? tech(conn.daemon.binary)
                    : conn.mode !== 'tauri'
                      ? t('notApplicable')
                      : t('notFound'),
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
                    {t('start')}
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
                    {t('stopSidecar')}
                  </Button>
                )}
                <Button
                  size="md"
                  variant="outline"
                  onClick={() => void conn.connect()}
                  disabled={conn.busy}
                >
                  <RefreshCw aria-hidden />
                  {t('reconnect')}
                </Button>
              </div>
            )}
            <form
              className="flex flex-col gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                conn.setApiKey(key);
                setKey('');
                toast.success(key.trim() ? t('keyApplied') : t('keyRemoved'));
              }}
            >
              <Label htmlFor="api-key">{t('apiKey')}</Label>
              <div className="flex items-center gap-2">
                <Input
                  id="api-key"
                  type="password"
                  autoComplete="off"
                  size="md"
                  placeholder={conn.apiKey ? t('keyPlaceholderSet') : t('keyPlaceholder')}
                  value={key}
                  onChange={(e) => setKey(e.target.value)}
                  className="min-w-0 flex-1"
                />
                <Button size="md" variant="outline" type="submit">
                  <KeyRound aria-hidden />
                  {key.trim() ? t('apply') : conn.apiKey ? t('removeKey') : t('apply')}
                </Button>
              </div>
            </form>
          </div>
        </SectionPanel>

        <SectionPanel title={t('limitsTitle')} subtitle={t('limitsSubtitle')}>
          <QueryView state={system} lines={5}>
            {(d) => (
              <KeyValueList
                items={[
                  [t('bodySize'), t('bodySizeValue', { kb: num(d.api.max_body_kb) })],
                  [t('rate'), t('rateValue', { n: num(d.api.rate_limit_per_minute) })],
                  [t('concurrent'), num(d.api.max_concurrent_requests)],
                  [t('timeout'), t('timeoutValue', { n: num(d.api.request_timeout_secs) })],
                  [t('httpTotal'), t('httpTotalValue', { n: num(d.http_requests_total) })],
                ]}
              />
            )}
          </QueryView>
        </SectionPanel>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="flex flex-col gap-4">
          <Unavailable
            title={t('unavail.keys.title')}
            reason={t('unavail.keys.reason')}
            endpoints={['GET /api/v1/keys', 'POST /api/v1/keys', 'DELETE /api/v1/keys/{id}']}
            cli="jafari-nano api-keys create · api-keys list · api-keys revoke <id>"
          />
          <Unavailable
            title={t('unavail.logs.title')}
            reason={t('unavail.logs.reason', { file: '<data_dir>/logs/jafari-nano.log' })}
            endpoints={['GET /api/v1/logs']}
            cli="jafari-nano logs"
          />
          {isSidecar && (
            <SectionPanel
              title={t('sidecarOutTitle')}
              subtitle={t('sidecarOutSubtitle')}
              actions={
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={async () => setLog(await daemonLog().catch(() => []))}
                >
                  <RefreshCw aria-hidden />
                  {t('show')}
                </Button>
              }
            >
              {log === null ? (
                <p className="text-sm text-muted-foreground">{t('pressShow')}</p>
              ) : log.length === 0 ? (
                <p className="text-sm text-muted-foreground">{t('noOutput')}</p>
              ) : (
                <CodeBlock className="max-h-72">{log.join('\n')}</CodeBlock>
              )}
            </SectionPanel>
          )}
        </div>

        <SectionPanel
          title={t('trafficTitle')}
          subtitle={t('trafficSubtitle')}
          className="self-start"
          bodyClassName="flex flex-col p-0"
        >
          <QueryView
            state={traffic}
            isEmpty={(d) => d.routes.length === 0}
            empty={{
              title: t('noRequestsTitle'),
              description: t('noRequestsDesc'),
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
                    {t('rejected')}{' '}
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
        title={t('docsTitle')}
        subtitle={t('docsSubtitle')}
        bodyClassName="flex flex-col p-0"
        actions={
          <Button
            size="sm"
            variant="ghost"
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(`${conn.baseUrl}/openapi.json`);
                toast.success(t('addressCopied'));
              } catch {
                toast.error(t('clipboardUnavailable'));
              }
            }}
          >
            <Copy aria-hidden />
            {t('specAddress')}
          </Button>
        }
      >
        <QueryView
          state={spec}
          isEmpty={(d) => Object.keys(d.paths ?? {}).length === 0}
          empty={{
            title: t('specEmptyTitle'),
            description: t('specEmptyDesc'),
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
  const t = useT(apiViewMessages);
  return (
    <TableHeader>
      <TableRow>
        <TableHead>{t('col.route')}</TableHead>
        <TableHead numeric>{t('col.requests')}</TableHead>
        <TableHead numeric>{t('col.non2xx')}</TableHead>
      </TableRow>
    </TableHeader>
  );
}

const ROUTE_COLS = ['50%', '25%', '25%'] as const;
const DOC_COLS = ['10%', '40%', '50%'] as const;

function DocsHead() {
  const t = useT(apiViewMessages);
  return (
    <TableHeader>
      <TableRow>
        <TableHead>{t('col.method')}</TableHead>
        <TableHead>{t('col.path')}</TableHead>
        <TableHead>{t('col.description')}</TableHead>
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
