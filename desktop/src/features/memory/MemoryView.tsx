import { RefreshCw } from 'lucide-react';

import { Page, PageGrid, SPAN } from '../../components/Page';
import { KeyValues, Meter, Stat, Table } from '../../components/data';
import { ErrorState, LoadingBlock, Unavailable } from '../../components/states';
import { useApi } from '../../hooks/useApi';
import { bytes, num, percent } from '../../lib/format';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { SectionPanel } from '../../shared/ui/section-panel';

const LAYER_LABELS: Record<string, string> = {
  exact: 'Точный',
  retrieval: 'Поиск',
  computation: 'Вычисления',
  semantic: 'Семантический',
};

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
      <PageGrid>
        {memory.error && !m ? (
          <ErrorState className={SPAN.full} error={memory.error} onRetry={memory.refetch} />
        ) : !m ? (
          <div className={SPAN.full}>
            <LoadingBlock lines={4} />
          </div>
        ) : (
          <>
            <Stat
              className={SPAN.quarter}
              label="Память"
              value={m.enabled ? 'включена' : 'выключена'}
              tone={m.enabled ? 'ok' : undefined}
              caption={
                m.enabled ? 'сессионная память движка' : 'memory.enabled = false в конфигурации'
              }
            />
            <Stat
              className={SPAN.quarter}
              label="Сессии"
              value={num(m.sessions)}
              caption={`сообщений ${num(m.messages)} · истекло ${num(m.sessions_expired)}`}
            />
            <Stat
              className={SPAN.quarter}
              label="Факты"
              value={num(m.facts)}
              caption={`вытеснено ${num(m.facts_evicted)} · ссылок на знания ${num(m.knowledge_refs)}`}
            />
            <Stat
              className={SPAN.quarter}
              label="Размер"
              value={bytes(m.bytes)}
              caption={
                m.max_bytes
                  ? `из ${bytes(m.max_bytes)} (${percent(m.bytes / m.max_bytes)})`
                  : 'без лимита'
              }
            />
            <SectionPanel
              className={SPAN.half}
              title="Работа памяти"
              subtitle="Счётчики с запуска демона: как память собирает контекст и ужимает историю"
            >
              <div className="flex flex-col gap-3">
                {m.max_bytes > 0 && (
                  <Meter label="Заполнение памяти" value={m.bytes / m.max_bytes} />
                )}
                <KeyValues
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
            <div className={`${SPAN.half} flex flex-col gap-(--gap)`}>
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
          </>
        )}

        <SectionPanel
          className={SPAN.full}
          title="Кэши"
          subtitle={
            cache.data
              ? cache.data.engine
                ? 'Кэши движка: реальный трафик запросов'
                : 'Движок не подключён: счётчики только этого процесса, без трафика чата'
              : 'Слои кэша движка'
          }
          bodyClassName="px-2 py-1"
        >
          {cache.error && !cache.data ? (
            <ErrorState error={cache.error} onRetry={cache.refetch} compact />
          ) : !cache.data ? (
            <LoadingBlock />
          ) : (
            <Table
              empty="Слоёв кэша нет."
              head={[
                'Слой',
                'Состояние',
                'Попадания',
                'Промахи',
                'Доля попаданий',
                'Записей',
                'Размер',
                'Вытеснено / истекло',
              ]}
              rows={cache.data.layers.map((l) => [
                <span key="l" className="font-medium">
                  {LAYER_LABELS[l.layer] ?? l.layer}
                </span>,
                <Badge key="e" variant={l.enabled ? 'success' : 'secondary'}>
                  {l.enabled ? 'вкл.' : 'выкл.'}
                </Badge>,
                num(l.hits),
                num(l.misses),
                l.hits + l.misses === 0 ? '—' : percent(l.hit_rate, 1),
                num(l.entries),
                bytes(l.bytes),
                `${num(l.evictions)} / ${num(l.expirations)}`,
              ])}
            />
          )}
        </SectionPanel>
      </PageGrid>
    </Page>
  );
}
