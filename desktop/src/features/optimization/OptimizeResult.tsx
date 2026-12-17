import { Boxes, ShieldCheck, ShieldX } from 'lucide-react';

import type {
  GenomeOptimizeResult,
  OptimizeAttempt,
  OptimizeQuality,
  OptimizeSpeed,
  OptimizeThresholds,
} from '../../api/platform';
import { useUi } from '../../app/ui-store';
import { ServerPath } from '../../components/ServerPath';
import { bytes, duration, num } from '../../lib/format';
import { INTL_LOCALE, getLocale, useT, type Translate } from '../../shared/lib/i18n';
import { Alert, AlertDescription, AlertTitle } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { SectionPanel } from '../../shared/ui/section-panel';
import {
  Table,
  TableBody,
  TableCell,
  TableEmpty,
  TableHead,
  TableHeader,
  TableRow,
} from '../../shared/ui/table';
import { optimizationMessages } from './messages';

type T = Translate<typeof optimizationMessages.ru>;

/** A decimal with up to `digits` fraction digits in the interface language; dash if unknown. */
function dec(v: number | null | undefined, digits: number): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return new Intl.NumberFormat(INTL_LOCALE[getLocale()], { maximumFractionDigits: digits }).format(
    v,
  );
}

const kl = (v: number | null | undefined) => dec(v, 4);
const ratio = (v: number | null | undefined) => dec(v, 3);

/** The quality the verdict is about: the kept model, or the last attempt when none passed. */
function shownAttempt(r: GenomeOptimizeResult): OptimizeAttempt | null {
  const attempts = r.report.guard.attempts;
  if (r.passed) {
    const kept = r.report.guard.kept;
    const keptAttempt = kept !== null ? attempts[kept] : undefined;
    return keptAttempt ?? [...attempts].reverse().find((a) => a.passed) ?? null;
  }
  return attempts.at(-1) ?? null;
}

/**
 * A finished optimization: the Quality Guard verdict first (PASS — the model is registered,
 * with a way to it; FAIL — nothing was registered, the true numbers of the last attempt), then
 * quality against the thresholds, size and runtime representation, speed, attempts, timings and
 * the report files on the server.
 */
export function OptimizeResult({ result }: { result: GenomeOptimizeResult }) {
  const t = useT(optimizationMessages);
  const go = useUi((s) => s.go);
  const { report } = result;
  const attempt = shownAttempt(result);
  const quality: OptimizeQuality | null = result.passed
    ? (report.quality_after ?? attempt?.quality ?? null)
    : (attempt?.quality ?? report.quality_after);
  const thresholds = report.guard.thresholds;
  const model = result.passed ? result.model : null;
  const fileBytes = report.output_bytes ?? attempt?.file_bytes ?? null;
  const bodyBits = report.body_bits ?? attempt?.body_bits ?? null;

  return (
    <section
      className="flex flex-col gap-4"
      aria-label={t('res.title')}
      data-optimize-result={result.passed ? 'passed' : 'failed'}
    >
      <Alert variant={result.passed ? 'success' : 'destructive'} data-verdict="">
        {result.passed ? <ShieldCheck aria-hidden /> : <ShieldX aria-hidden />}
        <AlertTitle className="text-base font-semibold">
          {result.passed ? t('res.pass') : t('res.fail')}
        </AlertTitle>
        <AlertDescription>
          {result.passed ? (
            <p>
              {model
                ? t('res.passBody', { id: model.spec.id })
                : t('res.passNoModel', { status: result.status })}
            </p>
          ) : (
            <>
              <p className="font-medium">{t('res.failBody')}</p>
              {attempt && (
                <p data-last-attempt="">
                  {t('res.failNumbers', {
                    n: attempt.iteration,
                    kl: kl(attempt.quality.mean_kl),
                    ppl: ratio(attempt.quality.ppl_ratio),
                    top1: ratio(attempt.quality.top1_agreement),
                    bits: dec(attempt.body_bits, 2),
                    size: bytes(attempt.file_bytes),
                  })}
                </p>
              )}
            </>
          )}
        </AlertDescription>
      </Alert>

      {model && (
        <SectionPanel
          title={t('res.model')}
          subtitle={t('res.modelSubtitle')}
          actions={
            <Button size="sm" variant="outline" onClick={() => go('models')}>
              <Boxes aria-hidden />
              {t('res.openModels')}
            </Button>
          }
        >
          <KeyValueList
            className="grid-cols-[12rem_1fr]"
            items={[
              [
                t('result.id'),
                <code key="i" className="font-mono text-xs" data-model-id={model.spec.id}>
                  {model.spec.id}
                </code>,
              ],
              [t('result.name'), model.spec.display_name],
              [t('result.format'), String(model.spec.format).toUpperCase()],
              [t('result.path'), model.path ? <ServerPath key="p" path={model.path} /> : null],
            ]}
          />
        </SectionPanel>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <SectionPanel
          title={t('res.quality')}
          subtitle={
            attempt
              ? result.passed
                ? t('res.qualityKept', { n: attempt.iteration })
                : t('res.qualityLast', { n: attempt.iteration })
              : t('res.qualityNone')
          }
          bodyClassName="flex flex-col gap-4"
        >
          <QualityTable t={t} quality={quality} thresholds={thresholds} />
          <KeyValueList
            items={[
              [
                t('res.ppl'),
                quality
                  ? t('res.beforeAfter', {
                      before: dec(quality.ppl_ref, 2),
                      after: dec(quality.ppl, 2),
                    })
                  : null,
              ],
              [
                t('res.top1Accuracy'),
                report.quality_before && quality
                  ? t('res.beforeAfter', {
                      before: ratio(report.quality_before.top1_accuracy),
                      after: ratio(quality.top1_accuracy),
                    })
                  : null,
              ],
              [t('res.predictedKl'), report.predicted_kl === null ? null : kl(report.predicted_kl)],
              [t('res.tokensScored'), quality ? num(quality.tokens_scored) : null],
            ]}
          />
        </SectionPanel>

        <SectionPanel title={t('res.size')} subtitle={t('res.sizeSubtitle')}>
          <KeyValueList
            className="grid-cols-[12rem_1fr]"
            items={[
              [
                t('res.file'),
                fileBytes === null
                  ? null
                  : t('res.fileVsSource', {
                      size: bytes(fileBytes),
                      source: bytes(report.source.bytes),
                      x: dec(report.source.bytes / fileBytes, 1),
                    }),
              ],
              [t('res.effectiveBits'), dec(report.effective_bits_file, 2)],
              [
                t('res.bodyBits'),
                report.targets.body_bits === null
                  ? dec(bodyBits, 2)
                  : t('res.bodyBitsTarget', {
                      bits: dec(bodyBits, 2),
                      target: dec(report.targets.body_bits, 2),
                    }),
              ],
              [t('res.params'), num(report.source.total_params)],
              [
                t('res.runtime'),
                report.runtime
                  ? t('res.runtimeTensors', {
                      native: report.runtime.native_tensors,
                      decoded: report.runtime.decoded_tensors,
                    })
                  : null,
              ],
              [
                t('res.weightsRam'),
                report.runtime ? bytes(report.runtime.runtime_weight_bytes) : null,
              ],
              [
                t('res.formats'),
                report.runtime && Object.keys(report.runtime.formats).length > 0 ? (
                  <span key="f" className="font-mono text-xs">
                    {Object.entries(report.runtime.formats)
                      .map(([f, n]) => `${f} × ${n}`)
                      .join(', ')}
                  </span>
                ) : null,
              ],
            ]}
          />
        </SectionPanel>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <SpeedPanel t={t} before={report.speed_before} after={report.speed_after} />
        <SectionPanel title={t('res.targets')} subtitle={t('res.targetsSubtitle')}>
          <KeyValueList
            className="grid-cols-[12rem_1fr]"
            items={[
              [
                t('res.profile'),
                <code key="p" className="font-mono text-xs">
                  {report.targets.profile}
                </code>,
              ],
              [t('res.resolvedFrom'), report.targets.resolved_from],
              [t('res.nativeOnly'), report.targets.native_only ? t('yes') : t('no')],
              [t('res.embeddings'), report.targets.embeddings],
              [t('res.maxRepairs'), num(report.targets.max_repairs)],
              [t('res.architecture'), report.source.architecture],
            ]}
          />
        </SectionPanel>
      </div>

      <AttemptsTable t={t} attempts={report.guard.attempts} kept={report.guard.kept} />

      <div className="grid gap-4 lg:grid-cols-2">
        <SectionPanel
          title={t('res.timings')}
          subtitle={t('res.total', { time: duration(report.optimization_seconds) })}
          bodyClassName="p-0"
        >
          <Table fixed cols={['40%', '20%', '20%', '20%']}>
            <TableHeader>
              <TableRow>
                <TableHead>{t('res.colStage')}</TableHead>
                <TableHead numeric>{t('res.colWall')}</TableHead>
                <TableHead numeric>{t('res.colCpu')}</TableHead>
                <TableHead>{t('res.colResumed')}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {report.stages.map((s) => (
                <TableRow key={s.stage} data-timing={s.stage}>
                  <TableCell className="truncate">{stageLabel(t, s.stage)}</TableCell>
                  <TableCell className="text-right tabular-nums">{dec(s.seconds, 1)}</TableCell>
                  <TableCell className="text-right tabular-nums">
                    {s.cpu_seconds === null ? <TableEmpty /> : dec(s.cpu_seconds, 1)}
                  </TableCell>
                  <TableCell>
                    {s.resumed ? <Badge variant="info">{t('res.resumed')}</Badge> : null}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </SectionPanel>
        <SectionPanel title={t('res.reports')} subtitle={t('res.reportsSubtitle')}>
          <KeyValueList
            className="grid-cols-[6rem_1fr]"
            items={[
              [t('res.reportJson'), <ServerPath key="j" path={result.report_json} />],
              [t('res.reportMd'), <ServerPath key="m" path={result.report_md} />],
            ]}
          />
        </SectionPanel>
      </div>
    </section>
  );
}

function stageLabel(t: T, stage: string): string {
  const key = `stage.${stage}` as keyof typeof optimizationMessages.ru;
  return key in optimizationMessages.ru ? t(key) : stage;
}

/** The three guarded metrics, each against its threshold (the Quality Guard's rule). */
function QualityTable({
  t,
  quality,
  thresholds,
}: {
  t: T;
  quality: OptimizeQuality | null;
  thresholds: OptimizeThresholds;
}) {
  const rows: { key: string; label: string; value: string; limit: string; ok: boolean | null }[] = [
    {
      key: 'kl',
      label: t('res.kl'),
      value: kl(quality?.mean_kl),
      limit: `≤ ${kl(thresholds.max_kl)}`,
      ok: quality ? quality.mean_kl <= thresholds.max_kl : null,
    },
    {
      key: 'ppl',
      label: t('res.pplRatio'),
      value: ratio(quality?.ppl_ratio),
      limit: `≤ ${ratio(thresholds.max_ppl_ratio)}`,
      ok: quality ? quality.ppl_ratio <= thresholds.max_ppl_ratio : null,
    },
    {
      key: 'top1',
      label: t('res.top1'),
      value: ratio(quality?.top1_agreement),
      limit: `≥ ${ratio(thresholds.min_top1)}`,
      ok: quality ? quality.top1_agreement >= thresholds.min_top1 : null,
    },
  ];
  return (
    <Table fixed cols={['40%', '20%', '20%', '20%']} data-table="quality">
      <TableHeader>
        <TableRow>
          <TableHead>{t('res.colMetric')}</TableHead>
          <TableHead numeric>{t('res.colValue')}</TableHead>
          <TableHead numeric>{t('res.colThreshold')}</TableHead>
          <TableHead>{t('res.colVerdict')}</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((r) => (
          <TableRow key={r.key} data-metric={r.key}>
            <TableCell className="truncate">{r.label}</TableCell>
            <TableCell className="text-right tabular-nums">{r.value}</TableCell>
            <TableCell className="text-right tabular-nums">{r.limit}</TableCell>
            <TableCell>
              {r.ok === null ? (
                <TableEmpty />
              ) : (
                <Badge variant={r.ok ? 'success' : 'destructive'}>
                  {r.ok ? t('res.within') : t('res.over')}
                </Badge>
              )}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

function SpeedPanel({
  t,
  before,
  after,
}: {
  t: T;
  before: OptimizeSpeed | null;
  after: OptimizeSpeed | null;
}) {
  if (!before && !after) {
    return (
      <SectionPanel title={t('res.speed')} subtitle={t('res.speedSubtitle')}>
        <p className="text-sm text-muted-foreground">{t('res.speedNone')}</p>
      </SectionPanel>
    );
  }
  const change =
    before && after && before.decode_tokens_per_second > 0
      ? after.decode_tokens_per_second / before.decode_tokens_per_second - 1
      : null;
  const rows: [string, string, string, string][] = [
    [
      'decode',
      t('res.decode'),
      dec(before?.decode_tokens_per_second, 1),
      dec(after?.decode_tokens_per_second, 1),
    ],
    [
      'prefill',
      t('res.prefill'),
      dec(before?.prefill_tokens_per_second, 1),
      dec(after?.prefill_tokens_per_second, 1),
    ],
    ['ttft', t('res.ttft'), dec(before?.ttft_seconds, 3), dec(after?.ttft_seconds, 3)],
    ['weights', t('res.weightsRam'), bytes(before?.weight_bytes), bytes(after?.weight_bytes)],
  ];
  return (
    <SectionPanel
      title={t('res.speed')}
      subtitle={
        change === null
          ? t('res.speedSubtitle')
          : t('res.decodeChange', { pct: `${change >= 0 ? '+' : ''}${dec(change * 100, 0)}` })
      }
      bodyClassName="flex flex-col gap-3"
    >
      <Table fixed cols={['40%', '30%', '30%']} data-table="speed">
        <TableHeader>
          <TableRow>
            <TableHead>{t('res.colMetric')}</TableHead>
            <TableHead numeric>{t('res.colBefore')}</TableHead>
            <TableHead numeric>{t('res.colAfter')}</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map(([k, label, b, a]) => (
            <TableRow key={k} data-speed={k}>
              <TableCell className="truncate">{label}</TableCell>
              <TableCell className="text-right tabular-nums">{b}</TableCell>
              <TableCell className="text-right tabular-nums">{a}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      <p className="text-xs text-muted-foreground">{t('res.speedNote')}</p>
    </SectionPanel>
  );
}

/** Every Quality Guard attempt with its true numbers and the reasons it failed. */
function AttemptsTable({
  t,
  attempts,
  kept,
}: {
  t: T;
  attempts: OptimizeAttempt[];
  kept: number | null;
}) {
  return (
    <SectionPanel
      title={t('res.attempts')}
      subtitle={t('res.attemptsSubtitle', { count: attempts.length })}
      bodyClassName="p-0"
    >
      <Table
        fixed
        cols={['6%', '15%', '8%', '10%', '9%', '8%', '8%', '10%', '26%']}
        data-table="attempts"
      >
        <TableHeader>
          <TableRow>
            <TableHead numeric>{t('res.colIteration')}</TableHead>
            <TableHead>{t('res.colMethod')}</TableHead>
            <TableHead numeric>{t('res.colBits')}</TableHead>
            <TableHead numeric>{t('res.colFile')}</TableHead>
            <TableHead numeric>{t('res.colKl')}</TableHead>
            <TableHead numeric>{t('res.colPpl')}</TableHead>
            <TableHead numeric>{t('res.colTop1')}</TableHead>
            <TableHead>{t('res.colPassed')}</TableHead>
            <TableHead>{t('res.colFailures')}</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {attempts.map((a, i) => (
            <TableRow key={a.iteration} data-attempt={a.iteration}>
              <TableCell className="text-right tabular-nums">{a.iteration}</TableCell>
              <TableCell className="truncate font-mono text-xs" title={a.method}>
                {a.method}
              </TableCell>
              <TableCell className="text-right tabular-nums">{dec(a.body_bits, 2)}</TableCell>
              <TableCell className="text-right tabular-nums">{bytes(a.file_bytes)}</TableCell>
              <TableCell className="text-right tabular-nums">{kl(a.quality.mean_kl)}</TableCell>
              <TableCell className="text-right tabular-nums">
                {ratio(a.quality.ppl_ratio)}
              </TableCell>
              <TableCell className="text-right tabular-nums">
                {ratio(a.quality.top1_agreement)}
              </TableCell>
              <TableCell>
                <Badge variant={a.passed ? 'success' : 'destructive'}>
                  {a.passed ? (i === kept ? t('res.kept') : t('res.passed')) : t('res.rejected')}
                </Badge>
              </TableCell>
              <TableCell className="text-xs break-words" data-selectable>
                {a.failures.length > 0 ? a.failures.join('; ') : <TableEmpty />}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </SectionPanel>
  );
}
