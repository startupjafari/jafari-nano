import { RefreshCw, Server } from 'lucide-react';

import { Page, PageGrid, SPAN } from '../../components/Page';
import { KeyValues, Stat, Table } from '../../components/data';
import { ErrorState, LoadingBlock, QueryView } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, duration, num } from '../../lib/format';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { SectionPanel } from '../../shared/ui/section-panel';

export function RuntimesView() {
  const ready = useConnection((s) => s.ready);
  const list = useApi((c, signal) => c.runtimes({ signal }), []);
  const status = useApi((c, signal) => c.runtimeStatus({ signal }), [], { intervalMs: 5_000 });
  const models = useApi((c, signal) => c.models({ signal }), []);
  const st = status.data;
  const endpoints = (models.data ?? []).filter((m) => m.record.spec.source.kind === 'endpoint');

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
          Обновить
        </Button>
      }
    >
      <PageGrid>
        {status.error && !st ? (
          <ErrorState className={SPAN.full} error={status.error} onRetry={status.refetch} />
        ) : !st ? (
          <div className={SPAN.full}>
            <LoadingBlock lines={4} />
          </div>
        ) : (
          <>
            <Stat
              className={SPAN.quarter}
              label="Локальный backend"
              value={st.local_backend ?? 'нет'}
              tone={st.local_backend ? undefined : 'warn'}
              caption={
                st.runtime
                  ? (st.runtime.version ?? st.runtime.id)
                  : (st.note ?? 'рантайм не найден')
              }
            />
            <Stat
              className={SPAN.quarter}
              label="Загружено экземпляров"
              value={st.loaded.length}
              caption={st.loaded.map((l) => l.id).join(', ') || 'ни одного'}
            />
            <Stat
              className={SPAN.quarter}
              label="Очередь генераций"
              value={`${st.inference_queue_depth} / ${st.queue_capacity}`}
              caption={`параллельно до ${st.max_parallel_inference}`}
            />
            <Stat
              className={SPAN.quarter}
              label="Перезапуски"
              value={st.stats ? st.stats.restarts : null}
              tone={st.stats && st.stats.crashes > 0 ? 'warn' : undefined}
              caption={
                st.stats
                  ? `падений ${st.stats.crashes} · запусков ${st.stats.spawns} · снято при отмене ${st.stats.cancel_kills}`
                  : 'супервизора нет: локальный рантайм не подключён'
              }
            />
          </>
        )}

        <SectionPanel
          className={SPAN.full}
          title="Сборки llama.cpp"
          subtitle="Зафиксированные сборки в каталоге рантаймов; каждая проверена запуском --version"
          bodyClassName="px-2 py-1"
        >
          <QueryView
            state={list}
            isEmpty={(d) => d.runtimes.length === 0}
            empty={{
              icon: <Server className="size-5" />,
              title: 'Сборок нет',
              description: list.data
                ? `Каталог ${list.data.runtime_dir} пуст. Без рантайма демон отвечает алгоритмами, поиском и кэшем, но не нейросетью. Проверьте: jafari-nano doctor.`
                : undefined,
            }}
          >
            {(d) => (
              <>
                <p className="px-2 pb-2 text-caption text-muted-foreground" data-selectable>
                  {d.runtime_dir}
                </p>
                <Table
                  head={['Сборка', 'Версия', 'GPU API', 'CPU-варианты', 'Устройства', 'Статус']}
                  rows={d.runtimes.map((r) => [
                    <span key="id" className="font-medium" data-selectable>
                      {r.id}
                      {d.active === r.id && (
                        <Badge className="ml-2" variant="success">
                          активна
                        </Badge>
                      )}
                    </span>,
                    <span key="v" className="text-caption" data-selectable>
                      {r.version ?? '—'}
                    </span>,
                    r.gpu_apis_built.join(', ') || 'только CPU',
                    <span key="cpu" className="text-caption">
                      {r.cpu_variants.join(', ') || '—'}
                    </span>,
                    r.devices.length,
                    r.probe_error ? (
                      <span key="e" className="text-caption text-destructive">
                        {r.probe_error}
                      </span>
                    ) : (
                      <Badge key="ok" variant="secondary">
                        проверена
                      </Badge>
                    ),
                  ])}
                />
              </>
            )}
          </QueryView>
        </SectionPanel>

        <SectionPanel
          className={SPAN.half}
          title="Загруженные экземпляры"
          subtitle="Дочерние процессы llama-server под супервизором демона"
          bodyClassName="px-2 py-1"
        >
          {!st ? (
            <LoadingBlock />
          ) : (
            <Table
              empty="Ни одна модель не загружена."
              head={['Модель', 'PID', 'RAM', 'Простой', 'Генерации']}
              rows={st.loaded.map((l) => [
                <span key="id" className="font-medium">
                  {l.id}
                </span>,
                l.pid ?? '—',
                bytes(
                  l.footprint.weights_bytes +
                    l.footprint.kv_bytes +
                    l.footprint.compute_bytes +
                    l.footprint.overhead_bytes -
                    l.footprint.vram_bytes,
                ),
                duration(l.idle_secs),
                `${l.active_generations} · аренд ${l.leases}`,
              ])}
            />
          )}
        </SectionPanel>

        <SectionPanel
          className={SPAN.half}
          title="Внешние серверы"
          subtitle="Модели за OpenAI-совместимыми endpoint'ами (внешний llama-server, Ollama, удалённые API)"
        >
          {models.error ? (
            <ErrorState error={models.error} onRetry={models.refetch} compact />
          ) : !models.data ? (
            <LoadingBlock />
          ) : endpoints.length === 0 ? (
            <p className="text-body text-muted-foreground">
              Не настроены. Провайдеры задаются в конфигурации демона (
              <code className="font-mono">[inference]</code>); удалённые выключены по умолчанию
              (TD-023).
            </p>
          ) : (
            <Table
              head={['Модель', 'Провайдер', 'URL', 'Удалённая модель']}
              rows={endpoints.map((m) => [
                m.record.spec.id,
                m.record.spec.source.provider ?? '—',
                <span key="u" className="font-mono text-mono" data-selectable>
                  {m.record.spec.source.url}
                </span>,
                m.record.spec.source.remote_model ?? '—',
              ])}
            />
          )}
        </SectionPanel>

        <SectionPanel
          className={SPAN.full}
          title="Диагностика"
          subtitle="Что демон сообщает о рантайме и готовности; полная проверка окружения — jafari-nano doctor"
        >
          <KeyValues
            items={[
              ['Заметка рантайма', st?.note ?? 'нет'],
              [
                'Готовность',
                ready
                  ? `${ready.status}${ready.notes.length ? ` — ${ready.notes.join('; ')}` : ''}`
                  : '—',
              ],
              [
                'Счётчики супервизора',
                st?.stats
                  ? `запусков ${st.stats.spawns}, падений ${st.stats.crashes}, перезапусков ${st.stats.restarts}, мягких отмен ${num(st.stats.graceful_cancels)}, принудительных ${num(st.stats.cancel_kills)}`
                  : 'нет',
              ],
              [
                'Ошибки проверки сборок',
                list.data
                  ? list.data.runtimes
                      .filter((r) => r.probe_error)
                      .map((r) => `${r.id}: ${r.probe_error}`)
                      .join('; ') || 'нет'
                  : '—',
              ],
            ]}
          />
        </SectionPanel>
      </PageGrid>
    </Page>
  );
}
