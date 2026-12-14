import type { ReactNode } from 'react';
import { Brain, Database, Lightbulb, MessagesSquare, RefreshCw } from 'lucide-react';

import { Page } from '../../components/Page';
import { ErrorState, QueryView, Unavailable } from '../../components/states';
import { useApi } from '../../hooks/useApi';
import { bytes, num, percent } from '../../lib/format';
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

const LAYER_LABELS: Record<string, string> = {
  exact: 'Точный',
  retrieval: 'Поиск',
  computation: 'Вычисления',
  semantic: 'Семантический',
};

const TILES = [
  ['Память', Brain],
  ['Сессии', MessagesSquare],
  ['Факты', Lightbulb],
  ['Размер', Database],
] as const;

const CACHE_COLS = ['13%', '11%', '11%', '10%', '15%', '9%', '9%', '22%'] as const;
const CACHE_HEAD = [
  ['Слой'],
  ['Состояние'],
  ['Попадания', true],
  ['Промахи', true],
  ['Доля попаданий', true],
  ['Записей', true],
  ['Размер', true],
  ['Вытеснено / истекло', true],
] as const;

/** Cache layers: the header stays in place while the rows load (§9.7). */
function CacheTable({ children }: { children: ReactNode }) {
  return (
    <Table fixed cols={CACHE_COLS}>
      <TableHeader>
        <TableRow>
          {CACHE_HEAD.map(([label, numeric]) => (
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

export function MemoryView() {
  const memory = useApi((c, signal) => c.memoryStats({ signal }), [], { intervalMs: 10_000 });
  const cache = useApi((c, signal) => c.cacheStats({ signal }), [], { intervalMs: 10_000 });
  const m = memory.data;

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
          Обновить
        </Button>
      }
    >
      {memory.error && !m ? (
        <ErrorState error={memory.error} onRetry={memory.refetch} />
      ) : !m ? (
        <div role="status" aria-label="Загрузка" className="flex flex-col gap-4">
          <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
            {TILES.map(([label, icon], i) => (
              <MetricTile key={label} index={i} icon={icon} label={label} value={null} loading />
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
              label="Память"
              value={m.enabled ? 'включена' : 'выключена'}
              valueTone={m.enabled ? 'text-success' : undefined}
              hint={m.enabled ? 'сессионная память движка' : 'memory.enabled = false'}
            />
            <MetricTile
              index={1}
              icon={MessagesSquare}
              label="Сессии"
              value={num(m.sessions)}
              hint={`сообщений ${num(m.messages)} · истекло ${num(m.sessions_expired)}`}
            />
            <MetricTile
              index={2}
              icon={Lightbulb}
              label="Факты"
              value={num(m.facts)}
              hint={`вытеснено ${num(m.facts_evicted)} · ссылок на знания ${num(m.knowledge_refs)}`}
            />
            <MetricTile
              index={3}
              icon={Database}
              label="Размер"
              value={bytes(m.bytes)}
              hint={
                m.max_bytes
                  ? `из ${bytes(m.max_bytes)} (${percent(m.bytes / m.max_bytes)})`
                  : 'без лимита'
              }
              progress={m.max_bytes ? Math.min(100, (m.bytes / m.max_bytes) * 100) : null}
            />
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            <SectionPanel
              title="Работа памяти"
              subtitle="Счётчики с запуска демона: как память собирает контекст и ужимает историю"
            >
              <div className="flex flex-col gap-3">
                {m.max_bytes > 0 && (
                  <Meter
                    label="Заполнение памяти"
                    ratio={m.bytes / m.max_bytes}
                    valueText={percent(m.bytes / m.max_bytes)}
                  />
                )}
                <KeyValueList
                  items={[
                    ['Добавлено сообщений', num(m.appends)],
                    ['Сборок контекста', num(m.context_builds)],
                    ['Обрезано длинных сообщений', num(m.truncated_messages)],
                    ['Вытеснено из окна', num(m.trimmed_messages)],
                    ['Сжатий истории', num(m.compressions)],
                    ['Резюме моделью', num(m.llm_summaries)],
                  ]}
                />
              </div>
            </SectionPanel>
            <div className="flex flex-col gap-4">
              <Unavailable
                title="Сессии и факты по отдельности"
                reason="API отдаёт только агрегаты памяти: список сессий, их содержимое и факты из Desktop не видны."
                endpoints={['GET /api/v1/memory/sessions', 'GET /api/v1/memory/facts']}
              />
              <Unavailable
                title="Очистка и TTL"
                reason="Очистить память или поменять сроки хранения через API нельзя; TTL задаётся в разделе [memory] конфигурации."
                endpoints={['DELETE /api/v1/memory/sessions/{id}', 'POST /api/v1/memory/clear']}
                cli="jafari-nano config show"
              />
            </div>
          </div>
        </>
      )}

      <SectionPanel
        title="Кэши"
        subtitle={
          cache.data
            ? cache.data.engine
              ? 'Кэши движка: реальный трафик запросов'
              : 'Движок не подключён: счётчики только этого процесса, без трафика чата'
            : 'Слои кэша движка'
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
            title: 'Слоёв кэша нет',
            description:
              'Демон не сообщил ни одного слоя. Слои настраиваются в разделе [cache] конфигурации.',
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
                  <TableCell className="font-medium">{LAYER_LABELS[l.layer] ?? l.layer}</TableCell>
                  <TableCell>
                    <Badge variant={l.enabled ? 'success' : 'secondary'}>
                      {l.enabled ? 'вкл.' : 'выкл.'}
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
