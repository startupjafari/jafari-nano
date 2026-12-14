import { useState } from 'react';
import { Activity, Copy, Download, Play } from 'lucide-react';
import { toast } from 'sonner';

import { describeError } from '../../api/errors';
import type { BenchMetric, BenchSummary } from '../../api/types';
import { JobCard, useJobRunner } from '../../components/JobCard';
import { Page, PageGrid, SPAN } from '../../components/Page';
import { Table } from '../../components/data';
import { QueryView } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { isoTime, num, percent } from '../../lib/format';
import { cn } from '../../shared/lib/utils';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Checkbox } from '../../shared/ui/checkbox';
import { Input } from '../../shared/ui/input';
import { Label } from '../../shared/ui/label';
import { SectionPanel } from '../../shared/ui/section-panel';
import { compareResults, exportFileName } from './compare';

function intOrUndef(v: string): number | undefined {
  const n = Number.parseInt(v, 10);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}

function downloadJson(name: string, value: unknown) {
  const blob = new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function BenchmarkView() {
  const client = useConnection((s) => s.client);
  const list = useApi((c, signal) => c.benchList(50, true, { signal }), []);
  const runner = useJobRunner((job) => {
    if (job.state === 'succeeded') toast.success('Бенчмарк завершён');
    list.refetch();
  });
  const [filter, setFilter] = useState('');
  const [rounds, setRounds] = useState('10');
  const [iters, setIters] = useState('200');
  const [label, setLabel] = useState('');
  const [picked, setPicked] = useState<string[]>([]);

  const results = list.data?.results ?? [];
  const byFile = new Map(results.map((r) => [r.file, r]));
  const selected = picked.map((f) => byFile.get(f)).filter((r): r is BenchSummary => !!r);
  const toggle = (file: string) =>
    setPicked((p) => (p.includes(file) ? p.filter((x) => x !== file) : [...p.slice(-1), file]));

  return (
    <Page id="benchmark">
      <PageGrid>
        <SectionPanel
          className={SPAN.half}
          title="Запуск"
          subtitle="Внутри демона выполняется только набор micro: остальные запускают свой llama-server и остаются в CLI"
        >
          <form
            className="grid gap-3"
            onSubmit={(e) => {
              e.preventDefault();
              if (!client) return;
              void runner.run(() =>
                client.benchRun({
                  suite: 'micro',
                  filter: filter.trim() || undefined,
                  rounds: intOrUndef(rounds),
                  iters: intOrUndef(iters),
                  label: label.trim() || undefined,
                }),
              );
            }}
          >
            <div className="grid grid-cols-2 gap-3">
              <div className="grid gap-1">
                <Label htmlFor="b-filter">Фильтр сценариев</Label>
                <Input
                  id="b-filter"
                  value={filter}
                  onChange={(e) => setFilter(e.target.value)}
                  placeholder="все"
                  spellCheck={false}
                />
              </div>
              <div className="grid gap-1">
                <Label htmlFor="b-label">Метка</Label>
                <Input
                  id="b-label"
                  value={label}
                  onChange={(e) => setLabel(e.target.value)}
                  placeholder="необязательно"
                />
              </div>
              <div className="grid gap-1">
                <Label htmlFor="b-rounds">Раунды (1–100)</Label>
                <Input
                  id="b-rounds"
                  inputMode="numeric"
                  value={rounds}
                  onChange={(e) => setRounds(e.target.value)}
                />
              </div>
              <div className="grid gap-1">
                <Label htmlFor="b-iters">Итерации (1–100 000)</Label>
                <Input
                  id="b-iters"
                  inputMode="numeric"
                  value={iters}
                  onChange={(e) => setIters(e.target.value)}
                />
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Button
                size="md"
                type="submit"
                disabled={!client || runner.active}
                loading={runner.starting}
              >
                <Play aria-hidden />
                Запустить micro
              </Button>
              <span className="text-caption text-muted-foreground">
                runtime / service / quality:{' '}
                <code className="font-mono">jafari-nano benchmark &lt;suite&gt;</code>
              </span>
            </div>
          </form>
        </SectionPanel>

        <SectionPanel
          className={SPAN.half}
          title="Текущий запуск"
          subtitle="Задача демона: прогресс, отмена, итог"
        >
          {runner.error ? (
            <p className="text-body text-destructive">{describeError(runner.error)}</p>
          ) : runner.job ? (
            <div className="flex flex-col gap-3">
              <JobCard job={runner.job} onCancel={() => void runner.cancel()} />
              {runner.job.state === 'succeeded' && <RunSummary result={runner.job.result} />}
            </div>
          ) : (
            <p className="text-body text-muted-foreground">Запусков в этой сессии не было.</p>
          )}
        </SectionPanel>

        <SectionPanel
          className={SPAN.full}
          title="История"
          subtitle={
            list.data
              ? `Файлы результатов (JSON schema v1) в ${list.data.results_dir}; отметьте два для сравнения`
              : 'Файлы результатов (JSON schema v1) в каталоге бенчмарков демона'
          }
          bodyClassName="px-2 py-1"
        >
          <QueryView
            state={list}
            isEmpty={(d) => d.results.length === 0}
            empty={{
              icon: <Activity className="size-5" />,
              title: 'Результатов нет',
              description:
                'Запустите micro здесь или любой набор из CLI — результаты появятся в этом списке.',
            }}
          >
            {(d) => (
              <>
                <Table
                  head={['', 'Сценарий', 'Набор', 'Создан', 'Модель', 'Статус', 'Метрик', '']}
                  rows={d.results.map((r) => [
                    <Checkbox
                      key="c"
                      aria-label={`Сравнить ${r.name}`}
                      checked={picked.includes(r.file)}
                      onCheckedChange={() => toggle(r.file)}
                    />,
                    <span key="n" className="font-medium" title={r.file}>
                      {r.name}
                    </span>,
                    r.suite,
                    isoTime(r.created_utc),
                    r.model ?? '—',
                    <span key="s" className="flex gap-1">
                      <Badge
                        variant={
                          r.status === 'ok'
                            ? 'success'
                            : r.status === 'failed'
                              ? 'destructive'
                              : 'warning'
                        }
                      >
                        {r.status}
                      </Badge>
                      {r.noisy && <Badge variant="warning">шумно</Badge>}
                    </span>,
                    r.metrics.length,
                    <div key="x" className="flex justify-end gap-1">
                      <Button
                        size="sm"
                        variant="ghost"
                        icon
                        aria-label={`Скачать JSON ${r.file}`}
                        disabled={!r.result}
                        onClick={() =>
                          r.result &&
                          downloadJson(
                            exportFileName(r.result, r.file.replace(/\.json$/, '')),
                            r.result,
                          )
                        }
                      >
                        <Download aria-hidden />
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        icon
                        aria-label={`Копировать JSON ${r.file}`}
                        disabled={!r.result}
                        onClick={async () => {
                          try {
                            await navigator.clipboard.writeText(JSON.stringify(r.result, null, 2));
                            toast.success('JSON скопирован');
                          } catch {
                            toast.error('Буфер обмена недоступен');
                          }
                        }}
                      >
                        <Copy aria-hidden />
                      </Button>
                    </div>,
                  ])}
                />
                {d.skipped.length > 0 && (
                  <p className="px-2 py-2 text-caption text-muted-foreground">
                    Пропущены файлы не по схеме v1: {d.skipped.join(', ')}
                  </p>
                )}
              </>
            )}
          </QueryView>
        </SectionPanel>

        <SectionPanel
          className={SPAN.full}
          title="Сравнение"
          subtitle="Медианы двух результатов; зелёный — лучше по направлению метрики, красный — хуже"
          bodyClassName="px-2 py-1"
        >
          {selected.length < 2 ? (
            <p className="px-2 py-2 text-body text-muted-foreground">
              Отметьте в истории два результата.
            </p>
          ) : !selected[0]?.result || !selected[1]?.result ? (
            <p className="px-2 py-2 text-body text-muted-foreground">
              Полные документы результатов не получены.
            </p>
          ) : (
            <Table
              head={['Метрика', 'Ед.', selected[0].name + ' (A)', selected[1].name + ' (B)', 'Δ']}
              rows={compareResults(selected[0].result, selected[1].result).map((r) => [
                <span key="m" className="font-mono text-mono">
                  {r.metric}
                  {r.noisy && (
                    <Badge variant="warning" className="ml-2">
                      шумно
                    </Badge>
                  )}
                </span>,
                r.unit,
                <span key="a" className="tabular-nums">
                  {num(r.a, 2)}
                </span>,
                <span key="b" className="tabular-nums">
                  {num(r.b, 2)}
                </span>,
                <span
                  key="d"
                  className={cn(
                    'tabular-nums',
                    r.improved === true && 'text-success',
                    r.improved === false && 'text-destructive',
                  )}
                >
                  {r.delta === null ? '—' : `${r.delta > 0 ? '+' : ''}${percent(r.delta, 1)}`}
                </span>,
              ])}
            />
          )}
        </SectionPanel>
      </PageGrid>
    </Page>
  );
}

/** Summary returned by the `benchmark_run` job (`run_micro` in nano-api). */
function RunSummary({ result }: { result: unknown }) {
  if (typeof result !== 'object' || result === null) return null;
  const r = result as {
    file?: string;
    noisy?: boolean;
    metrics?: Record<string, Partial<BenchMetric>>;
  };
  const metrics = Object.entries(r.metrics ?? {});
  return (
    <div className="flex flex-col gap-2">
      {r.file && (
        <p className="text-caption text-muted-foreground" data-selectable>
          Файл: <code className="font-mono">{r.file}</code>
          {r.noisy ? ' · результат помечен как шумный' : ''}
        </p>
      )}
      <Table
        head={['Метрика', 'Медиана', 'p95', 'CV', 'n']}
        rows={metrics.map(([k, m]) => [
          <span key="k" className="font-mono text-mono">
            {k}
          </span>,
          `${num(m.median ?? null, 2)} ${m.unit ?? ''}`,
          num(m.p95 ?? null, 2),
          m.cv === undefined ? '—' : percent(m.cv, 1),
          num(m.n ?? null),
        ])}
      />
    </div>
  );
}
