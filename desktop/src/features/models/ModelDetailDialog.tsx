import { CircleCheck, CircleX, FileQuestion, SlidersHorizontal, TriangleAlert } from 'lucide-react';

import type { RuntimeLimits } from '../../api/types';
import { ErrorState, LoadingBlock } from '../../components/states';
import { useApi } from '../../hooks/useApi';
import { bytes, duration, modelStateLabel, ms, num } from '../../lib/format';
import { Alert, AlertDescription, AlertTitle } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { Meter } from '../../shared/ui/chart';
import { EmptyState } from '../../shared/ui/empty-state';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { Modal } from '../../shared/ui/modal';

/** One label column for every list in the dialog: the values line up across sections. */
const KV_COLS = 'grid-cols-[11rem_1fr]';

function limitsItems(l: RuntimeLimits): [string, string][] {
  return [
    ['Потоки', `${l.threads} (batch ${l.threads_batch})`],
    ['Контекст', `${num(l.context_tokens)} токенов`],
    ['Параллельные слоты', String(l.parallel_slots)],
    ['Кэш промпта', l.cache_ram_mb ? `${num(l.cache_ram_mb)} МиБ` : 'выкл.'],
    ['Слои на GPU', l.gpu_layers === null ? 'решает backend' : String(l.gpu_layers)],
    ['KV-кэш', l.kv_cache_type ?? 'f16'],
    ['--no-repack', l.no_repack ? 'да' : 'нет'],
    ['Лимит RAM процесса', l.ram_limit_bytes ? bytes(l.ram_limit_bytes) : 'нет'],
  ];
}

/** Model detail: registry record, live state, compatibility report, runtime settings. */
export function ModelDetailDialog({ id, onClose }: { id: string; onClose: () => void }) {
  const detail = useApi((c, signal) => c.model(id, { signal }), [id]);
  const d = detail.data;
  const comp = d?.compatibility ?? null;
  const file = d ? (d.record.path ?? d.record.spec.source.url ?? null) : null;
  return (
    <Modal size="2xl" title={id} onClose={onClose}>
      <div className="flex flex-col gap-6">
        <p className="text-sm text-muted-foreground">
          Запись реестра, совместимость с этой машиной и параметры рантайма.
        </p>
        {detail.error && !d ? (
          <ErrorState error={detail.error} onRetry={detail.refetch} />
        ) : !d ? (
          <LoadingBlock lines={9} />
        ) : (
          <>
            <KeyValueList
              className={KV_COLS}
              items={[
                ['Состояние', modelStateLabel(d.state.state)],
                ['Файл', file ? <code className="font-mono text-xs break-all">{file}</code> : null],
                ['Установка', d.record.install],
                [
                  'SHA-256',
                  d.record.spec.sha256 ? (
                    <code className="font-mono text-xs break-all">{d.record.spec.sha256}</code>
                  ) : (
                    'нет'
                  ),
                ],
                [
                  'Контекст обучения',
                  d.record.spec.context_length
                    ? `${num(d.record.spec.context_length)} токенов`
                    : null,
                ],
                ['Слоёв', d.record.spec.n_layers ?? null],
                ['Возможности', d.record.spec.capabilities.join(', ')],
                ['Лицензия', d.record.spec.license?.name ?? null],
                ['Последняя ошибка', d.record.last_error ?? 'нет'],
              ]}
            />

            <section className="flex flex-col gap-3" aria-label="Отчёт о совместимости">
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-semibold">Совместимость</h3>
                {comp &&
                  (comp.compatible ? (
                    <Badge variant="success">
                      <CircleCheck className="size-3.5" aria-hidden /> совместима
                    </Badge>
                  ) : (
                    <Badge variant="destructive">
                      <CircleX className="size-3.5" aria-hidden /> не подходит
                    </Badge>
                  ))}
              </div>
              {d.compatibility_error ? (
                <Alert variant="destructive">
                  <TriangleAlert aria-hidden />
                  <AlertTitle>Отчёт не построен</AlertTitle>
                  <AlertDescription>
                    <p>
                      {d.compatibility_error.message}{' '}
                      <code className="font-mono text-xs" data-selectable>
                        ({d.compatibility_error.code})
                      </code>
                    </p>
                  </AlertDescription>
                </Alert>
              ) : comp ? (
                <>
                  <div className="flex flex-col gap-2">
                    <KeyValueList
                      className={KV_COLS}
                      items={[
                        [
                          'RAM',
                          `нужно ${bytes(comp.required_ram_bytes)} · доступно ${bytes(comp.available_ram_bytes)}`,
                        ],
                      ]}
                    />
                    {comp.available_ram_bytes > 0 && (
                      <Meter
                        label="Требуемая RAM от доступной"
                        ratio={comp.required_ram_bytes / comp.available_ram_bytes}
                      />
                    )}
                  </div>
                  <KeyValueList
                    className={KV_COLS}
                    items={[
                      ...(comp.required_vram_bytes > 0
                        ? ([
                            [
                              'VRAM',
                              `нужно ${bytes(comp.required_vram_bytes)} · доступно ${bytes(comp.available_vram_bytes)}`,
                            ],
                          ] as const)
                        : []),
                      ['Backend', comp.backend],
                      ['Рантайм', comp.runtime],
                      ['Устройство', comp.device],
                      [
                        'Оценка памяти',
                        `веса ${bytes(comp.footprint.weights_bytes)} · KV ${bytes(comp.footprint.kv_bytes)} · вычисления ${bytes(
                          comp.footprint.compute_bytes,
                        )} · накладные ${bytes(comp.footprint.overhead_bytes)}`,
                      ],
                    ]}
                  />
                  {comp.blockers.length > 0 && (
                    <Alert variant="destructive">
                      <CircleX aria-hidden />
                      <AlertTitle>Что мешает загрузке</AlertTitle>
                      <AlertDescription>
                        <ul className="list-disc pl-5">
                          {comp.blockers.map((b) => (
                            <li key={b}>{b}</li>
                          ))}
                        </ul>
                      </AlertDescription>
                    </Alert>
                  )}
                  {comp.warnings.length > 0 && (
                    <Alert variant="warning">
                      <TriangleAlert aria-hidden />
                      <AlertTitle>Предупреждения</AlertTitle>
                      <AlertDescription>
                        <ul className="list-disc pl-5">
                          {comp.warnings.map((w) => (
                            <li key={w}>{w}</li>
                          ))}
                        </ul>
                      </AlertDescription>
                    </Alert>
                  )}
                </>
              ) : (
                <EmptyState
                  className="flex-none p-6"
                  icon={<FileQuestion className="size-6" aria-hidden />}
                  title="Отчёт не сформирован"
                  description="Демон не вернул отчёт о совместимости этой модели с машиной."
                />
              )}
            </section>

            <section className="flex flex-col gap-3" aria-label="Параметры рантайма">
              <h3 className="text-sm font-semibold">Параметры рантайма</h3>
              {d.loaded ? (
                <>
                  <p className="text-xs text-muted-foreground">
                    Загружена: {d.loaded.backend}, PID {d.loaded.pid ?? '—'}, загрузка{' '}
                    {ms(d.loaded.load_ms)}, в памяти {duration(d.loaded.loaded_secs)}, простой{' '}
                    {duration(d.loaded.idle_secs)}, генераций {d.loaded.active_generations}.
                  </p>
                  <KeyValueList className={KV_COLS} items={limitsItems(d.loaded.limits)} />
                </>
              ) : comp?.recommended ? (
                <>
                  <p className="text-xs text-muted-foreground">
                    Рекомендуемые демоном для этой машины (модель не загружена):
                  </p>
                  <KeyValueList className={KV_COLS} items={limitsItems(comp.recommended)} />
                </>
              ) : (
                <EmptyState
                  className="flex-none p-6"
                  icon={<SlidersHorizontal className="size-6" aria-hidden />}
                  title="Рекомендаций нет"
                  description="Модель не загружена; рекомендаций нет."
                />
              )}
              <p className="text-xs text-muted-foreground">
                Меняются в конфигурации демона (раздел{' '}
                <code className="font-mono" data-selectable>
                  [inference]
                </code>
                ,{' '}
                <code className="font-mono" data-selectable>
                  jafari-nano config show
                </code>
                ): API не принимает правки параметров рантайма.
              </p>
            </section>
          </>
        )}
      </div>
    </Modal>
  );
}
