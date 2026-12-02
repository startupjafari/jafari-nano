import { CircleCheck, CircleX } from 'lucide-react';

import type { RuntimeLimits } from '../../api/types';
import { KeyValues, Meter } from '../../components/data';
import { ErrorState, LoadingBlock } from '../../components/states';
import { useApi } from '../../hooks/useApi';
import { bytes, duration, modelStateLabel, ms, num } from '../../lib/format';
import { Badge } from '../../shared/ui/badge';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '../../shared/ui/dialog';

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
export function ModelDetailDialog({ id, onClose }: { id: string | null; onClose: () => void }) {
  const detail = useApi((c, signal) => c.model(id ?? '', { signal }), [id], {
    enabled: id !== null,
  });
  const d = detail.data;
  const comp = d?.compatibility ?? null;
  return (
    <Dialog open={id !== null} onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle>{id}</DialogTitle>
          <DialogDescription>
            Запись реестра, совместимость с этой машиной и параметры рантайма.
          </DialogDescription>
        </DialogHeader>
        {detail.error ? (
          <ErrorState error={detail.error} onRetry={detail.refetch} />
        ) : !d ? (
          <LoadingBlock lines={6} />
        ) : (
          <div className="flex flex-col gap-4">
            <KeyValues
              items={[
                ['Состояние', modelStateLabel(d.state.state)],
                ['Файл', d.record.path ?? d.record.spec.source.url ?? '—'],
                ['Установка', d.record.install],
                [
                  'SHA-256',
                  d.record.spec.sha256 ? (
                    <code className="font-mono text-mono break-all">{d.record.spec.sha256}</code>
                  ) : (
                    'нет'
                  ),
                ],
                [
                  'Контекст обучения',
                  d.record.spec.context_length
                    ? `${num(d.record.spec.context_length)} токенов`
                    : '—',
                ],
                ['Слоёв', d.record.spec.n_layers ?? '—'],
                ['Возможности', d.record.spec.capabilities.join(', ') || '—'],
                ['Лицензия', d.record.spec.license?.name ?? '—'],
                ['Последняя ошибка', d.record.last_error ?? 'нет'],
              ]}
            />

            <section className="flex flex-col gap-2" aria-label="Отчёт о совместимости">
              <div className="flex items-center gap-2">
                <p className="text-heading">Совместимость</p>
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
                <p className="text-body text-destructive">
                  {d.compatibility_error.message} ({d.compatibility_error.code})
                </p>
              ) : comp ? (
                <>
                  <div className="grid gap-1">
                    <div className="flex justify-between text-caption text-muted-foreground">
                      <span>RAM: нужно {bytes(comp.required_ram_bytes)}</span>
                      <span>доступно {bytes(comp.available_ram_bytes)}</span>
                    </div>
                    <Meter
                      label="Требуемая RAM от доступной"
                      value={
                        comp.available_ram_bytes
                          ? comp.required_ram_bytes / comp.available_ram_bytes
                          : null
                      }
                    />
                  </div>
                  {comp.required_vram_bytes > 0 && (
                    <p className="text-caption text-muted-foreground">
                      VRAM: нужно {bytes(comp.required_vram_bytes)}, доступно{' '}
                      {bytes(comp.available_vram_bytes)}
                    </p>
                  )}
                  <KeyValues
                    items={[
                      ['Backend', comp.backend ?? '—'],
                      ['Рантайм', comp.runtime ?? '—'],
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
                    <ul className="list-disc pl-5 text-body text-destructive">
                      {comp.blockers.map((b) => (
                        <li key={b}>{b}</li>
                      ))}
                    </ul>
                  )}
                  {comp.warnings.length > 0 && (
                    <ul className="list-disc pl-5 text-caption text-warning">
                      {comp.warnings.map((w) => (
                        <li key={w}>{w}</li>
                      ))}
                    </ul>
                  )}
                </>
              ) : (
                <p className="text-body text-muted-foreground">Отчёт не сформирован.</p>
              )}
            </section>

            <section className="flex flex-col gap-2" aria-label="Параметры рантайма">
              <p className="text-heading">Параметры рантайма</p>
              {d.loaded ? (
                <>
                  <p className="text-caption text-muted-foreground">
                    Загружена: {d.loaded.backend}, PID {d.loaded.pid ?? '—'}, загрузка{' '}
                    {ms(d.loaded.load_ms)}, в памяти {duration(d.loaded.loaded_secs)}, простой{' '}
                    {duration(d.loaded.idle_secs)}, генераций {d.loaded.active_generations}.
                  </p>
                  <KeyValues items={limitsItems(d.loaded.limits)} />
                </>
              ) : comp?.recommended ? (
                <>
                  <p className="text-caption text-muted-foreground">
                    Рекомендуемые демоном для этой машины (модель не загружена):
                  </p>
                  <KeyValues items={limitsItems(comp.recommended)} />
                </>
              ) : (
                <p className="text-body text-muted-foreground">
                  Модель не загружена; рекомендаций нет.
                </p>
              )}
              <p className="text-caption text-muted-foreground">
                Меняются в конфигурации демона (раздел{' '}
                <code className="font-mono">[inference]</code>,{' '}
                <code className="font-mono">jafari-nano config show</code>): API не принимает правки
                параметров рантайма.
              </p>
            </section>
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}
