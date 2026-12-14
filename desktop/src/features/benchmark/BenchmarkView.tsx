import { useState, type ReactNode } from 'react';
import { Activity, Copy, Download, FileQuestion, GitCompareArrows, Play } from 'lucide-react';
import { toast } from 'sonner';

import type { BenchMetric, BenchSummary } from '../../api/types';
import { JobCard, useJobRunner } from '../../components/JobCard';
import { Page } from '../../components/Page';
import { QueryView } from '../../components/states';
import { useJobErrorToast } from '../../components/useJobErrorToast';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { isoTime, num, percent } from '../../lib/format';
import { cn } from '../../shared/lib/utils';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Card } from '../../shared/ui/card';
import { Checkbox } from '../../shared/ui/checkbox';
import { EmptyState } from '../../shared/ui/empty-state';
import { FieldError } from '../../shared/ui/field-error';
import { Input } from '../../shared/ui/input';
import { Label } from '../../shared/ui/label';
import { SectionPanel } from '../../shared/ui/section-panel';
import {
  Table,
  TableBody,
  TableCell,
  TableEmpty,
  TableHead,
  TableHeader,
  TableRow,
  TableSkeletonRows,
  TableText,
} from '../../shared/ui/table';
import { Tooltip, TooltipContent, TooltipTrigger } from '../../shared/ui/tooltip';
import { compareResults, exportFileName } from './compare';

/**
 * A count field: empty means "the daemon's default"; anything else must be an integer in
 * `[1, max]`. Returns the value to send or the field error.
 */
function countField(v: string, max: number): { value: number | undefined; error: string | null } {
  const t = v.trim();
  if (t === '') return { value: undefined, error: null };
  const n = Number(t);
  if (!Number.isInteger(n) || n < 1 || n > max)
    return { value: undefined, error: `Нужно целое 1–${num(max)}` };
  return { value: n, error: null };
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

/** An icon button with its name in a tooltip (DESIGN_RULES §6.1). */
function IconAction({
  label,
  disabled,
  onClick,
  children,
}: {
  label: string;
  disabled?: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button
          size="sm"
          variant="ghost"
          icon
          aria-label={label}
          disabled={disabled}
          onClick={onClick}
        >
          {children}
        </Button>
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

/** History table frame: the header stays while the rows load (§10.7 p. 7). */
function HistoryTable({ children }: { children: ReactNode }) {
  return (
    <Table fixed scrollBody cols={['2.75rem', 'auto', '9%', '18%', '14%', '12%', '9%', '6.5rem']}>
      <TableHeader>
        <TableRow>
          <TableHead>
            <span className="sr-only">Сравнить</span>
          </TableHead>
          <TableHead className="truncate">Сценарий</TableHead>
          <TableHead className="truncate">Набор</TableHead>
          <TableHead className="truncate">Создан</TableHead>
          <TableHead className="truncate">Модель</TableHead>
          <TableHead className="truncate">Статус</TableHead>
          <TableHead numeric className="truncate">
            Метрик
          </TableHead>
          <TableHead>
            <span className="sr-only">Экспорт</span>
          </TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>{children}</TableBody>
    </Table>
  );
}

export function BenchmarkView() {
  const client = useConnection((s) => s.client);
  const list = useApi((c, signal) => c.benchList(50, true, { signal }), []);
  const runner = useJobRunner((job) => {
    if (job.state === 'succeeded') toast.success('Бенчмарк завершён');
    list.refetch();
  });
  useJobErrorToast('bench-run', runner.error);
  const [filter, setFilter] = useState('');
  const [rounds, setRounds] = useState('10');
  const [iters, setIters] = useState('200');
  const [label, setLabel] = useState('');
  const [submitted, setSubmitted] = useState(false);
  const [picked, setPicked] = useState<string[]>([]);

  const roundsField = countField(rounds, 100);
  const itersField = countField(iters, 100_000);
  const roundsError = submitted ? roundsField.error : null;
  const itersError = submitted ? itersField.error : null;

  const results = list.data?.results ?? [];
  const byFile = new Map(results.map((r) => [r.file, r]));
  const selected = picked.map((f) => byFile.get(f)).filter((r): r is BenchSummary => !!r);
  const toggle = (file: string) =>
    setPicked((p) => (p.includes(file) ? p.filter((x) => x !== file) : [...p.slice(-1), file]));
  const comparable =
    selected.length === 2 && selected[0]?.result && selected[1]?.result
      ? ([selected[0], selected[1]] as const)
      : null;
  // A table reaches the panel's edges; the empty and error states keep the panel padding.
  const historyBare = list.data ? list.data.results.length > 0 : !list.error;

  return (
    <Page id="benchmark">
      <div className="grid gap-4 xl:grid-cols-2">
        <SectionPanel
          title="Запуск"
          subtitle="Внутри демона выполняется только набор micro: остальные запускают свой llama-server и остаются в CLI"
        >
          <form
            className="flex flex-col gap-4"
            noValidate
            onSubmit={(e) => {
              e.preventDefault();
              setSubmitted(true);
              if (!client || roundsField.error || itersField.error) return;
              setSubmitted(false);
              void runner.run(() =>
                client.benchRun({
                  suite: 'micro',
                  filter: filter.trim() || undefined,
                  rounds: roundsField.value,
                  iters: itersField.value,
                  label: label.trim() || undefined,
                }),
              );
            }}
          >
            <div className="grid grid-cols-2 gap-4">
              <div className="flex flex-col gap-2">
                <Label htmlFor="b-filter">Фильтр сценариев</Label>
                <Input
                  id="b-filter"
                  value={filter}
                  onChange={(e) => setFilter(e.target.value)}
                  placeholder="все"
                  spellCheck={false}
                />
              </div>
              <div className="flex flex-col gap-2">
                <Label htmlFor="b-label">Метка</Label>
                <Input
                  id="b-label"
                  value={label}
                  onChange={(e) => setLabel(e.target.value)}
                  placeholder="необязательно"
                />
              </div>
              <div className="flex flex-col gap-2">
                <Label htmlFor="b-rounds">Раунды</Label>
                <Input
                  id="b-rounds"
                  inputMode="numeric"
                  placeholder="по умолчанию"
                  value={rounds}
                  onChange={(e) => setRounds(e.target.value)}
                  aria-invalid={roundsError ? true : undefined}
                  aria-describedby="b-rounds-hint"
                />
                <p id="b-rounds-hint" className="text-xs text-muted-foreground">
                  от 1 до 100
                </p>
                <FieldError>{roundsError}</FieldError>
              </div>
              <div className="flex flex-col gap-2">
                <Label htmlFor="b-iters">Итерации</Label>
                <Input
                  id="b-iters"
                  inputMode="numeric"
                  placeholder="по умолчанию"
                  value={iters}
                  onChange={(e) => setIters(e.target.value)}
                  aria-invalid={itersError ? true : undefined}
                  aria-describedby="b-iters-hint"
                />
                <p id="b-iters-hint" className="text-xs text-muted-foreground">
                  от 1 до 100 000
                </p>
                <FieldError>{itersError}</FieldError>
              </div>
            </div>
            <div className="flex items-center justify-between gap-2">
              <p className="min-w-0 text-xs text-muted-foreground">
                runtime / service / quality:{' '}
                <code className="font-mono" data-selectable>
                  jafari-nano benchmark &lt;suite&gt;
                </code>
              </p>
              <Button
                size="md"
                type="submit"
                disabled={!client || (runner.active && !runner.starting)}
                loading={runner.starting}
              >
                <Play aria-hidden />
                Запустить micro
              </Button>
            </div>
          </form>
        </SectionPanel>

        <SectionPanel
          title="Текущий запуск"
          subtitle="Задача демона: прогресс, отмена, итог"
          bodyClassName="flex flex-col gap-3"
        >
          {runner.job ? (
            <>
              <JobCard job={runner.job} onCancel={() => void runner.cancel()} />
              {runner.job.state === 'succeeded' && <RunSummary result={runner.job.result} />}
            </>
          ) : (
            <EmptyState
              className="p-6"
              icon={<Play className="size-6" aria-hidden />}
              title="Запусков в этой сессии не было"
              description="Запустите micro — прогресс, отмена и итог появятся здесь."
            />
          )}
        </SectionPanel>
      </div>

      <SectionPanel
        title="История"
        subtitle={
          list.data
            ? `Файлы результатов (JSON schema v1) в ${list.data.results_dir}; отметьте два для сравнения`
            : 'Файлы результатов (JSON schema v1) в каталоге бенчмарков демона'
        }
        bodyClassName={historyBare ? 'p-0' : 'flex flex-col'}
      >
        <QueryView
          state={list}
          isEmpty={(d) => d.results.length === 0}
          skeleton={
            <HistoryTable>
              <TableSkeletonRows columns={8} rows={4} />
            </HistoryTable>
          }
          empty={{
            icon: <Activity className="size-6" aria-hidden />,
            title: 'Результатов нет',
            description:
              'Запустите micro здесь или любой набор из CLI — результаты появятся в этом списке.',
          }}
        >
          {(d) => (
            <>
              <HistoryTable>
                {d.results.map((r) => (
                  <TableRow key={r.file}>
                    <TableCell>
                      <Checkbox
                        aria-label={`Сравнить ${r.name}`}
                        checked={picked.includes(r.file)}
                        onCheckedChange={() => toggle(r.file)}
                      />
                    </TableCell>
                    <TableCell data-selectable>
                      <TableText value={r.name} className="font-medium" />
                      <TableText
                        value={r.file}
                        className="font-mono text-xs text-muted-foreground"
                      />
                    </TableCell>
                    <TableCell>
                      <TableText value={r.suite} />
                    </TableCell>
                    <TableCell className="tabular-nums">
                      <TableText value={isoTime(r.created_utc)} />
                    </TableCell>
                    <TableCell>
                      <TableText value={r.model} />
                    </TableCell>
                    <TableCell>
                      <span className="flex flex-wrap gap-1">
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
                      </span>
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{r.metrics.length}</TableCell>
                    <TableCell>
                      <div className="flex justify-end gap-1">
                        <IconAction
                          label={`Скачать JSON ${r.file}`}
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
                        </IconAction>
                        <IconAction
                          label={`Копировать JSON ${r.file}`}
                          disabled={!r.result}
                          onClick={async () => {
                            try {
                              await navigator.clipboard.writeText(
                                JSON.stringify(r.result, null, 2),
                              );
                              toast.success('JSON скопирован');
                            } catch {
                              toast.error('Буфер обмена недоступен');
                            }
                          }}
                        >
                          <Copy aria-hidden />
                        </IconAction>
                      </div>
                    </TableCell>
                  </TableRow>
                ))}
              </HistoryTable>
              {d.skipped.length > 0 && (
                <p className="border-t border-border px-4 py-3 text-xs text-muted-foreground">
                  Пропущены файлы не по схеме v1:{' '}
                  <span className="font-mono" data-selectable>
                    {d.skipped.join(', ')}
                  </span>
                </p>
              )}
            </>
          )}
        </QueryView>
      </SectionPanel>

      <SectionPanel
        title="Сравнение"
        subtitle="Медианы двух результатов; зелёный — лучше по направлению метрики, красный — хуже"
        bodyClassName={comparable ? 'p-0' : 'flex flex-col'}
      >
        {selected.length < 2 ? (
          <EmptyState
            className="p-6"
            icon={<GitCompareArrows className="size-6" aria-hidden />}
            title="Отметьте в истории два результата"
            description="Сравнение покажет медианы метрик обоих запусков и разницу между ними."
          />
        ) : !comparable ? (
          <EmptyState
            className="p-6"
            icon={<FileQuestion className="size-6" aria-hidden />}
            title="Полные документы результатов не получены"
            description="Демон вернул только сводку файлов: сравнить медианы не из чего."
          />
        ) : (
          <Table fixed cols={['34%', '10%', '20%', '20%', '16%']}>
            <TableHeader>
              <TableRow>
                <TableHead className="truncate">Метрика</TableHead>
                <TableHead className="truncate">Ед.</TableHead>
                <TableHead numeric>
                  <TableText value={`${comparable[0].name} (A)`} />
                </TableHead>
                <TableHead numeric>
                  <TableText value={`${comparable[1].name} (B)`} />
                </TableHead>
                <TableHead numeric className="truncate">
                  Δ
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {compareResults(comparable[0].result!, comparable[1].result!).map((r) => (
                <TableRow key={r.metric}>
                  <TableCell data-selectable>
                    <span className="flex min-w-0 items-center gap-2">
                      <TableText value={r.metric} className="min-w-0 font-mono text-xs" />
                      {r.noisy && <Badge variant="warning">шумно</Badge>}
                    </span>
                  </TableCell>
                  <TableCell>
                    <TableText value={r.unit} />
                  </TableCell>
                  <TableCell className="text-right tabular-nums">
                    {r.a === null ? <TableEmpty /> : num(r.a, 2)}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">
                    {r.b === null ? <TableEmpty /> : num(r.b, 2)}
                  </TableCell>
                  <TableCell
                    className={cn(
                      'text-right tabular-nums',
                      r.improved === true && 'text-success',
                      r.improved === false && 'text-destructive',
                    )}
                  >
                    {r.delta === null ? (
                      <TableEmpty />
                    ) : (
                      `${r.delta > 0 ? '+' : ''}${percent(r.delta, 1)}`
                    )}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </SectionPanel>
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
  const value = (v: number | null | undefined, text: string) =>
    v === null || v === undefined ? <TableEmpty /> : text;
  return (
    <div className="flex flex-col gap-2">
      {r.file && (
        <p className="text-xs text-muted-foreground">
          Файл:{' '}
          <code className="font-mono" data-selectable>
            {r.file}
          </code>
          {r.noisy ? ' · результат помечен как шумный' : ''}
        </p>
      )}
      <Card className="gap-0 py-0">
        <Table fixed cols={['40%', '24%', '14%', '12%', '10%']}>
          <TableHeader>
            <TableRow>
              <TableHead className="truncate">Метрика</TableHead>
              <TableHead numeric className="truncate">
                Медиана
              </TableHead>
              <TableHead numeric className="truncate">
                p95
              </TableHead>
              <TableHead numeric className="truncate">
                CV
              </TableHead>
              <TableHead numeric className="truncate">
                n
              </TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {metrics.map(([k, m]) => (
              <TableRow key={k}>
                <TableCell data-selectable>
                  <TableText value={k} className="font-mono text-xs" />
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  {value(m.median, `${num(m.median ?? null, 2)} ${m.unit ?? ''}`.trim())}
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  {value(m.p95, num(m.p95 ?? null, 2))}
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  {value(m.cv, percent(m.cv ?? null, 1))}
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  {value(m.n, num(m.n ?? null))}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </Card>
    </div>
  );
}
